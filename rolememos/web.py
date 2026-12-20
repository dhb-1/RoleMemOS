"""监控面板: FastAPI + SSE，同屏展示 Agent 状态/就绪队列/上下文事件与 Token/权限判定/执行日志。"""
from __future__ import annotations

import asyncio
import json
from collections import deque
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse

from .config import ROOT

STATIC = Path(__file__).resolve().parent / "static"


class MonitorHub:
    def __init__(self, store):
        self.store = store
        self.engine = None
        self.runtime = None
        self.game = None
        self.state: dict = {}
        self.logs: deque = deque(maxlen=600)
        self.perms: deque = deque(maxlen=200)
        self.scheduler: dict = {}
        self.subs: list[asyncio.Queue] = []
        self.running = False

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self.subs.append(q)
        return q

    def _broadcast(self, msg: dict) -> None:
        for q in list(self.subs):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                pass

    def _channel_counts(self, bus) -> dict:
        d = getattr(bus, "deliveries", {})
        public = d.get("public", 0)
        faction = sum(v for k, v in d.items() if k.startswith("faction:"))
        personal = sum(v for k, v in d.items() if k.startswith("seat:"))
        return {"public": public, "faction": faction, "personal": personal,
                "private": getattr(bus, "private_delivered", 0)}

    def _kernel_stats(self, st) -> dict:
        try:
            ev = len(self.store.all_events(st.game_id))
            committed = len(self.store.committed_actions(st.game_id))
            cps = self.store.checkpoint_count(st.game_id)
            cstats = self.store.context_stats(st.game_id)
            return {"events": ev, "committed_actions": committed, "checkpoints": cps,
                    "avg_ctx_tokens": round(cstats.get("avg_used") or 0),
                    "max_ctx_tokens": round(cstats.get("max_used") or 0),
                    "ctx_steps": cstats.get("c") or 0}
        except Exception:
            return {}

    # observer interface
    def on_update(self, engine, bus, runtime, **kw) -> None:
        self.engine = engine
        self.runtime = runtime
        st = engine.st
        roles_cn = {}
        try:
            from .events import ROLE_CN
            roles_cn = {s: ROLE_CN[r] for s, r in st.roles.items()}
        except Exception:
            roles_cn = {s: r for s, r in st.roles.items()}
        stats = {}
        if runtime is not None and getattr(runtime, "gateway", None) is not None:
            stats = {"denied": runtime.gateway.denied, "accepted": runtime.gateway.accepted,
                     "fallbacks": runtime.fallbacks,
                     "llm_calls": getattr(runtime, "tasks_executed", 0)}
        self.state = {
            "game_id": st.game_id,
            "mode": getattr(runtime.context, "mode", "") if runtime and runtime.context else "",
            "round": st.round,
            "phase": st.phase,
            "stage": kw.get("stage", ""),
            "alive": sorted(st.alive),
            "roles": roles_cn,
            "sheriff": st.sheriff,
            "winner": st.winner,
            "wolf_kill_target": st.wolf_kill_target,
            "antidote_used": st.antidote_used,
            "poison_used": st.poison_used,
            "stats": stats,
            "bus": self._channel_counts(bus),
            "kernel": self._kernel_stats(st),
            "scheduler": self.scheduler,
            "done": kw.get("done", False),
        }
        self._broadcast({"type": "state", "state": self.state})

    def on_schedule(self, snapshot, phase, counts) -> None:
        self.scheduler = {"phase": phase, "counts": counts, "tasks": snapshot}
        if self.state:
            self.state["scheduler"] = self.scheduler
        self._broadcast({"type": "schedule", "schedule": self.scheduler})

    def on_task(self, seat, task, decision, result, ctx) -> None:
        role = self.engine.role(seat) if self.engine else ""
        ok = bool(result.get("ok"))
        rec = {
            "kind": "task",
            "seat": seat,
            "role": role,
            "phase": task.phase,
            "action": task.action_type,
            "ok": ok,
            "reason": result.get("reason", ""),
            "fallback": decision.fallback,
            "action_used": decision.action,
            "selected": len(ctx.selected),
            "candidates": ctx.candidates,
            "budget": self.runtime.config.runtime.token_budget if self.runtime else 0,
            "protected_tokens": ctx.protected_tokens,
            "memory_tokens": ctx.memory_tokens,
            "tokens": ctx.tokens_used,
            "rationale": ctx.rationale,
            "latency": round(decision.latency, 2),
            "selected_details": getattr(ctx, "selected_details", []),
            "mode": ctx.mode,
        }
        self.logs.appendleft(rec)
        perm = {"seat": seat, "role": role, "phase": task.phase, "action": task.action_type,
                "allow": ok, "reason": result.get("reason", "")}
        self.perms.appendleft(perm)
        self._broadcast({"type": "task", "task": rec, "perm": perm})


def create_app(cfg, auto_start: bool = False, mode: str = "b2") -> FastAPI:
    from .store import StateStore
    from .game import Game

    app = FastAPI(title="RoleMemOS Monitor")
    db = str(ROOT / "data" / "rolememos.db")
    store = StateStore(db)
    hub = MonitorHub(store)
    app.state.hub = hub
    app.state.cfg = cfg
    app.state.store = store

    async def _run_game(m: str):
        if hub.running:
            return
        hub.running = True
        try:
            game = Game(cfg, mode=m, observer=hub)
            hub.game = game
            await game.run()
        finally:
            hub.running = False

    @app.on_event("startup")
    async def _startup():
        if auto_start:
            asyncio.create_task(_run_game(mode))

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/api/state")
    async def state():
        return JSONResponse(hub.state or {})

    @app.post("/api/start")
    async def start(request: Request):
        m = request.query_params.get("mode", mode)
        if hub.running:
            return {"status": "already_running"}
        asyncio.create_task(_run_game(m))
        return {"status": "started", "mode": m}

    def _event_dict(e) -> dict:
        return {
            "seq": e.seq, "round": e.round, "phase": e.phase, "source": e.source,
            "speaker": e.speaker, "content": e.content, "kind": e.kind,
            "scope": e.visibility.get("scope"), "data": e.raw, "t": e.created,
        }

    def _game_summary(row: dict) -> dict:
        from .events import ROLE_CN
        gid = row["game_id"]
        snap = store.load_state(gid) or {}
        roles_cn = {s: ROLE_CN.get(r, r) for s, r in (snap.get("roles") or {}).items()}
        evs = store.all_events(gid)
        return {
            "game_id": gid,
            "mode": row.get("mode") or "b2",
            "status": row.get("status") or "",
            "winner": row.get("winner"),
            "created": row.get("created") or 0,
            "rounds": max((e.round for e in evs), default=0),
            "events": len(evs),
            "public_events": sum(1 for e in evs if e.visibility.get("scope") == "public"),
            "roles": roles_cn,
            "alive": snap.get("alive") or [],
        }

    @app.get("/api/events")
    async def events(limit: int = 80, scope: str = "all"):
        # 观察者默认上帝视角：公开与私密事件一并下发；scope=public 可切回公众视角。
        if hub.engine is None:
            return JSONResponse([])
        gid = hub.engine.game_id
        evs = [e for e in store.all_events(gid) if e.kind != "identity"]
        if scope == "public":
            evs = [e for e in evs if e.visibility.get("scope") == "public"]
        return JSONResponse([_event_dict(e) for e in evs[-limit:]])

    @app.get("/api/games")
    async def games():
        return JSONResponse([_game_summary(r) for r in store.list_games()])

    @app.get("/api/replay/{gid}")
    async def replay_meta(gid: str):
        row = next((r for r in store.list_games() if r["game_id"] == gid), None)
        if row is None:
            return JSONResponse({"error": "not_found"}, status_code=404)
        return JSONResponse(_game_summary(row))

    @app.get("/api/replay/{gid}/events")
    async def replay_events(gid: str, scope: str = "all"):
        out = []
        for e in store.all_events(gid):
            if e.kind == "identity":
                continue
            if scope == "public" and e.visibility.get("scope") != "public":
                continue
            out.append(_event_dict(e))
        return JSONResponse(out)

    @app.get("/api/replay/{gid}/kernel")
    async def replay_kernel(gid: str):
        """回放用内核遥测：按时间轴重建调度、上下文换页、网关裁决与统计。"""
        state = store.load_state(gid)
        if state is None:
            return JSONResponse({"error": "not_found"}, status_code=404)
        actions = []
        for a in store.committed_actions(gid):
            try:
                res = json.loads(a.get("result") or "{}")
            except Exception:
                res = {}
            actions.append({
                "ts": a.get("committed") or a.get("created") or 0,
                "seat": a.get("seat"), "action": a.get("action_type"),
                "ok": bool(res.get("ok")), "reason": res.get("reason", ""),
            })
        actions.sort(key=lambda x: x["ts"])
        contexts = [{
            "ts": c["ts"], "seat": c["seat"], "phase": c["phase"],
            "round": (c["round"] if "round" in c.keys() else 0) or 0, "mode": c["mode"],
            "budget": c["budget"], "used": c["used"], "candidates": c["candidates"],
            "selected": c["selected"], "rationale": c.get("rationale") or "",
            "latency": c.get("latency") or 0,
        } for c in store.context_rows(gid)]
        stats = store.context_stats(gid)
        return JSONResponse({
            "actions": actions, "contexts": contexts,
            "events": len(store.all_events(gid)),
            "committed": len(actions),
            "checkpoints": store.checkpoint_count(gid),
            "avg_ctx_tokens": round(stats.get("avg_used") or 0),
            "max_ctx_tokens": round(stats.get("max_used") or 0),
        })

    @app.get("/api/context")
    async def context(seat: int | None = None):
        if hub.engine is None:
            return JSONResponse({})
        gid = hub.engine.game_id
        return JSONResponse(store.latest_context(gid, seat) or {})

    @app.get("/api/log")
    async def log():
        return JSONResponse(list(hub.logs))

    @app.get("/api/stream")
    async def stream():
        q = hub.subscribe()

        async def gen():
            yield f"data: {json.dumps({'type':'state','state':hub.state}, ensure_ascii=False)}\n\n"
            while True:
                try:
                    item = await asyncio.wait_for(q.get(), timeout=15)
                    yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield ": ka\n\n"
                except asyncio.CancelledError:
                    break

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app
