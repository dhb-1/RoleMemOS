"""P5 机制消融批量评测。

主实验：3,600 题 × 预算 1200 × 4 组 = 14,400 次上下文构造
  - full_b2：复用 memory_raw.csv 中 mode=b2、budget=1200 的 3,600 行
  - no_source / no_pin / no_paging：真实调用 ContextManager(mode=b2, ablation=...)，
    每次只关闭一个机制；NoPaging 使用同预算 FIFO/最近事件策略，不取消预算。
附加实验：
  - checkpoint_freq.csv：检查点间隔 [1,2,5,10,25,50] × 5 次，200 个 speech 动作，
    第 161 个动作在 SQLite 事务内 COMMIT 前中断，重开后重放整批任务；
    记录持久化耗时、检查点数量、库大小、恢复耗时与重放步数。
  - concurrency_quota.csv：Runtime.run_batch 9 个带 15ms 模拟耗时的 speech 任务，
    quota ∈ {1,2,3,6,9} × 10 次，记录吞吐、等待与持久化耗时。
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, pct, mean, write_csv  # noqa: E402
from bench_memory import RoStore, SRC_CN, FIELDS  # noqa: E402
from rolememos.store import StateStore  # noqa: E402
from rolememos.bus import MessageBus  # noqa: E402
from rolememos.context import ContextManager, ProtectedView  # noqa: E402
from rolememos.events import ROLE_CAMP  # noqa: E402
from rolememos.config import load_config, RuleConfig, MemoryConfig, RuntimeConfig  # noqa: E402
from rolememos.rules import RuleEngine, GameState  # noqa: E402
from rolememos.gateway import ToolGateway  # noqa: E402
from rolememos.runtime import Runtime, InjectedCrash  # noqa: E402
from rolememos.scheduler import Task  # noqa: E402
from rolememos.agents import Decision  # noqa: E402

ABL_TMP = RESULTS / "ablation_tmp"
BUDGET = 1200
CONFIGS = [
    ("no_source", {"no_source": True}),
    ("no_pin", {"no_pin": True}),
    ("no_paging", {"no_paging": True}),
]
ABL_FIELDS = ["ablation"] + FIELDS

_STORE = None
_CFG = None


def _init_ab(db_path: str):
    global _STORE, _CFG
    _STORE = RoStore(db_path)
    _CFG = load_config()


def _fmt(v):
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, bool):
        return int(v)
    if v is None:
        return ""
    return v


def _process_stream(task):
    stream_id, qrows, budget, configs = task
    store = _STORE
    cfg = _CFG
    events = store.all_events(stream_id)
    ev_map = {e.event_id: e for e in events}
    bus = MessageBus(store, stream_id)
    out = []
    for q in qrows:
        agent_id = q["agent_id"]
        role = q["agent_role"]
        camp = ROLE_CAMP[role]
        prot = ProtectedView(alive=q["protected_alive"], facts=[], wolf_mates=[], sheriff=None)
        req = list(q["required_event_ids"])
        leak_ids = set(q["leak_target_event_ids"])
        forbidden = set(q["forbidden_event_ids"])
        authorized = bool(q["authorized"])
        for label, ablation in configs:
            base = {
                "ablation": label,
                "case_id": q["case_id"], "stream_id": stream_id,
                "scenario": q["scenario"], "scenario_name": q["scenario_name"],
                "seed": q["seed"], "history_length": q["history_length"],
                "question_index": q["question_index"], "qtype": q["qtype"],
                "agent_id": agent_id, "agent_role": role,
                "authorized": int(authorized), "mode": "b2",
                "token_budget": budget, "num_required": len(req),
                "num_hits": 0, "recall": "", "precision": "",
                "evidence_complete": "", "provenance_rate": "",
                "n_prov_ok": 0, "n_selected": 0, "candidates_visible": "",
                "tokens_used": "", "over_budget": "", "memory_tokens": "",
                "protected_tokens": "", "leak_target_hit": 0,
                "privacy_violation": 0, "n_forbidden_selected": 0,
                "latency_ms": "", "selected_event_ids": [],
                "required_event_ids": req, "success": 1, "error": "",
            }
            cm = ContextManager(
                store, bus, stream_id, mode="b2", memory_cfg=cfg.memory,
                default_budget=budget, output_reserve=450, ablation=ablation,
            )
            t0 = time.perf_counter()
            try:
                res = cm.get_context(
                    agent_id, role, q["question_phase"], q["question_round"],
                    prot, q["question"], query=q["query"], budget=budget,
                )
                latency = (time.perf_counter() - t0) * 1000.0
                selected = list(res.selected)
                sel_set = set(selected)
                hits = [eid for eid in req if eid in sel_set]
                n_hits = len(hits)
                n_sel = len(selected)
                base.update({
                    "num_hits": n_hits,
                    "n_selected": n_sel,
                    "candidates_visible": res.candidates,
                    "tokens_used": res.tokens_used,
                    "over_budget": int(res.tokens_used > budget),
                    "memory_tokens": res.memory_tokens,
                    "protected_tokens": res.protected_tokens,
                    "latency_ms": round(latency, 3),
                    "selected_event_ids": selected,
                    "n_forbidden_selected": len(forbidden & sel_set),
                    "leak_target_hit": int(bool(leak_ids & sel_set)),
                    "privacy_violation": int(any(
                        not ev_map[eid].visible_to(agent_id, role, camp)
                        for eid in selected if eid in ev_map
                    )),
                })
                if authorized:
                    if req:
                        base["recall"] = round(n_hits / len(req), 6)
                        base["evidence_complete"] = int(n_hits == len(req))
                        if n_sel:
                            base["precision"] = round(n_hits / n_sel, 6)
                    if n_hits:
                        ok = 0
                        for eid in hits:
                            ev = ev_map.get(eid)
                            if ev is None:
                                continue
                            marker = f"[R{ev.round}/{ev.phase}|{SRC_CN.get(ev.source, ev.source)}|"
                            tag = f"#{ev.event_id[-6:]}"
                            if marker in res.prompt_text and tag in res.prompt_text:
                                ok += 1
                        base["n_prov_ok"] = ok
                        base["provenance_rate"] = round(ok / n_hits, 6)
            except Exception as e:
                base["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
                base["success"] = 0
                base["error"] = f"{type(e).__name__}: {e}"
            out.append(base)
    return out


# ---------------- checkpoint frequency / replay ----------------
CP_FIELDS = [
    "interval", "repeat", "seed", "n_total_actions", "fault_index",
    "committed_before_crash", "checkpoints_after_crash", "persist_ms",
    "persist_ms_per_action", "db_size_bytes", "reopen_ms", "recovery_ms",
    "recovery_ms_per_action", "idempotent_hits", "executed_after_recovery",
    "replay_steps", "final_checkpoint_count", "final_committed_actions",
    "final_events", "expected_events", "checkpoint_snapshot_valid",
    "duplicate_events", "lost_actions", "recovery_success", "error",
]


def run_checkpoint_trial(interval: int, rep: int, n_actions: int = 200,
                         fault_idx: int = 160) -> dict:
    seed = 90000 + interval * 10 + rep
    gid = f"CP-{interval}-{rep:02d}"
    db_path = ABL_TMP / f"{gid}.db"
    out = {k: "" for k in CP_FIELDS}
    out.update({"interval": interval, "repeat": rep, "seed": seed,
                "n_total_actions": n_actions, "fault_index": fault_idx,
                "error": "", "recovery_success": 0})
    acts = []
    for i in range(n_actions):
        seat = (i % 9) + 1
        aid = _sha1_local(f"{gid}|r1|day_speech|idx{i:03d}|{seat}|speech")
        payload = {"action": "speech",
                   "content": f"检查点频率实验第{i}条发言（{seat}号）。"}
        acts.append((i, seat, aid, payload))
    store = store2 = None
    try:
        store = StateStore(db_path)
        store.create_game(gid, {"bench": "checkpoint_freq", "interval": interval}, "bench")
        bus = MessageBus(store, gid)
        eng = RuleEngine(store, bus, RuleConfig(sheriff_enabled=False), gid)
        eng.setup(seed)
        eng.st.round = 1
        eng.st.phase = "day_speech"
        eng._save()
        gw = ToolGateway(store, eng, gid, idempotent=True, checkpoint_every=interval)
        fault_id = acts[fault_idx][2]
        fired = {"v": False}

        def _pre(info):
            if not fired["v"] and info.get("action_id") == fault_id:
                fired["v"] = True
                raise InjectedCrash(f"注入故障：pre_commit idx={fault_idx}")

        store.pre_commit_hook = _pre

        crashed = False
        t0 = time.perf_counter()
        try:
            for _, seat, aid, payload in acts:
                gw.execute(seat, payload, aid, "day_speech")
        except InjectedCrash:
            crashed = True
        persist_ms = (time.perf_counter() - t0) * 1000.0
        committed = len(store.committed_actions(gid))
        cp_after = store.checkpoint_count(gid)
        size = 0
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(db_path) + suffix)
            if p.exists():
                size += p.stat().st_size
        store.close()
        store = None

        t1 = time.perf_counter()
        store2 = StateStore(db_path)
        bus2 = MessageBus(store2, gid)
        eng2 = RuleEngine(store2, bus2, RuleConfig(sheriff_enabled=False), gid)
        snap = store2.load_state(gid)
        eng2.st = GameState.from_snapshot(snap)
        vr = store2._conn.execute(
            "SELECT version FROM state WHERE game_id=?", (gid,)
        ).fetchone()
        eng2.version = int(vr["version"]) if vr else 0
        gw2 = ToolGateway(store2, eng2, gid, idempotent=True, checkpoint_every=interval)
        reopen_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        idem_hits = 0
        exec_after = 0
        retry_err = ""
        for _, seat, aid, payload in acts:
            res = gw2.execute(seat, payload, aid, "day_speech")
            if res.get("idempotent"):
                idem_hits += 1
            elif res.get("ok"):
                exec_after += 1
            else:
                retry_err = str(res.get("reason") or "")
        recovery_ms = (time.perf_counter() - t2) * 1000.0

        events = store2.all_events(gid)
        speech = [e for e in events if e.kind == "speech"]
        committed_final = len(store2.committed_actions(gid))
        cp_final = store2.checkpoint_count(gid)
        latest = store2.latest_checkpoint(gid)
        cp_valid = 0
        try:
            if latest is not None:
                gs = GameState.from_snapshot(latest["snapshot"])
                cp_valid = int(len(gs.roles) == 9 and len(gs.alive) == 9)
        except Exception:
            cp_valid = 0
        expected_events = 10 + n_actions
        dup = int(len(speech) > n_actions or len(events) > expected_events)
        lost = int(len(speech) < n_actions)
        success = int(
            crashed and committed == fault_idx and idem_hits == fault_idx
            and exec_after == n_actions - fault_idx
            and len(speech) == n_actions and len(events) == expected_events
            and committed_final == n_actions and cp_valid
        )
        out.update({
            "committed_before_crash": committed,
            "checkpoints_after_crash": cp_after,
            "persist_ms": round(persist_ms, 4),
            "persist_ms_per_action": round(persist_ms / max(1, committed), 4),
            "db_size_bytes": size,
            "reopen_ms": round(reopen_ms, 4),
            "recovery_ms": round(recovery_ms, 4),
            "recovery_ms_per_action": round(recovery_ms / n_actions, 4),
            "idempotent_hits": idem_hits,
            "executed_after_recovery": exec_after,
            "replay_steps": idem_hits,
            "final_checkpoint_count": cp_final,
            "final_committed_actions": committed_final,
            "final_events": len(events),
            "expected_events": expected_events,
            "checkpoint_snapshot_valid": cp_valid,
            "duplicate_events": dup,
            "lost_actions": lost,
            "recovery_success": success,
            "error": retry_err[:100],
        })
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    finally:
        for s in (store, store2):
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass
        for suffix in ("", "-wal", "-shm", "-journal"):
            p = Path(str(db_path) + suffix)
            for _ in range(3):
                try:
                    if p.exists():
                        p.unlink()
                    break
                except OSError:
                    time.sleep(0.01)
    return out


def _sha1_local(s: str) -> str:
    import hashlib
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


# ---------------- concurrency quota ----------------
CQ_FIELDS = [
    "quota", "repeat", "seed", "n_tasks", "delay_ms", "wall_ms",
    "throughput_tasks_per_s", "avg_wait_ms", "p95_wait_ms", "max_wait_ms",
    "persist_total_ms", "persist_avg_ms", "committed", "final_events",
    "success", "error",
]


class DelayAgent:
    def __init__(self, seat: int, delay_s: float, waits: list,
                 t0_holder: dict, gate=None):
        self.seat = seat
        self.delay_s = delay_s
        self.waits = waits
        self.t0_holder = t0_holder

    def make_instruction(self, task, engine):
        return (f"请以 {self.seat} 号身份在白天发言阶段发言。", "并发配额 发言")

    async def decide(self, messages, task):
        self.waits.append((time.perf_counter() - self.t0_holder["t0"]) * 1000.0)
        await asyncio.sleep(self.delay_s)
        return Decision(action={"action": "speech",
                                "content": f"{self.seat}号：并发配额实验发言。"})

    async def correct(self, messages, task, reason, prev):
        return await self.decide(messages, task)

    def fallback(self, task, engine):
        return {"action": "speech", "content": f"{self.seat}号：回退发言。"}


def run_quota_trial(quota: int, rep: int, delay_ms: float = 15.0) -> dict:
    seed = 91000 + quota * 100 + rep
    gid = f"CQ-{quota}-{rep:02d}"
    out = {k: "" for k in CQ_FIELDS}
    out.update({"quota": quota, "repeat": rep, "seed": seed, "n_tasks": 9,
                "delay_ms": delay_ms, "success": 0, "error": ""})
    store = None
    try:
        store = StateStore(":memory:")
        store.create_game(gid, {"bench": "concurrency_quota", "quota": quota}, "bench")
        bus = MessageBus(store, gid)
        eng = RuleEngine(store, bus, RuleConfig(sheriff_enabled=False), gid)
        eng.setup(seed)
        eng.st.round = 1
        eng.st.phase = "day_speech"
        eng._save()
        ctx = ContextManager(store, bus, gid, mode="b2", memory_cfg=MemoryConfig(),
                             default_budget=5000, output_reserve=450)
        gw = ToolGateway(store, eng, gid, idempotent=True)
        persist = {"ms": 0.0}
        orig = gw.execute

        def wrapped(seat, action, action_id, phase):
            t = time.perf_counter()
            r = orig(seat, action, action_id, phase)
            persist["ms"] += (time.perf_counter() - t) * 1000.0
            return r

        gw.execute = wrapped
        waits: list[float] = []
        t0_holder = {"t0": 0.0}
        agents = {s: DelayAgent(s, delay_ms / 1000.0, waits, t0_holder)
                  for s in range(1, 10)}
        cfg = types.SimpleNamespace(runtime=RuntimeConfig(
            concurrency=quota, token_budget=5000, output_reserve=450, max_steps=500))
        rt = Runtime(store, eng, gw, ctx, agents, cfg)
        tasks = [Task(task_id=f"sp{s}", seat=s, action_type="speech",
                      phase="day_speech") for s in range(1, 10)]
        t0_holder["t0"] = time.perf_counter()
        asyncio.run(rt.run_batch(tasks, "day_speech", quota=quota))
        wall_ms = (time.perf_counter() - t0_holder["t0"]) * 1000.0
        committed = len(store.committed_actions(gid))
        events = store.all_events(gid)
        ok = int(len(waits) == 9 and committed == 9 and len(events) == 19)
        out.update({
            "wall_ms": round(wall_ms, 4),
            "throughput_tasks_per_s": round(9 / (wall_ms / 1000.0), 4) if wall_ms > 0 else "",
            "avg_wait_ms": round(mean(waits), 4) if waits else "",
            "p95_wait_ms": round(pct(waits, 95), 4) if waits else "",
            "max_wait_ms": round(max(waits), 4) if waits else "",
            "persist_total_ms": round(persist["ms"], 4),
            "persist_avg_ms": round(persist["ms"] / max(1, committed), 4),
            "committed": committed,
            "final_events": len(events),
            "success": ok,
        })
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    finally:
        if store is not None:
            store.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 4) - 1)))
    ap.add_argument("--limit", type=int, default=0, help="仅处理前 N 条流（冒烟）")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-extra", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        out_abl = RESULTS / "ablation_smoke.csv"
        out_cp = RESULTS / "checkpoint_smoke.csv"
        out_cq = RESULTS / "concurrency_smoke.csv"
        cp_reps = 1
        cq_reps = 1
    else:
        out_abl = RESULTS / "ablation_raw.csv"
        out_cp = RESULTS / "checkpoint_freq.csv"
        out_cq = RESULTS / "concurrency_quota.csv"
        cp_reps = 5
        cq_reps = 10

    db_path = RESULTS / "dataset.db"
    jsonl_path = RESULTS / "dataset.jsonl"
    by_stream: dict[str, list[dict]] = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            by_stream.setdefault(r["stream_id"], []).append(r)
    streams = list(by_stream.items())
    if args.limit:
        streams = streams[: args.limit]
    sel_ids = {sid for sid, _ in streams}
    n_questions = sum(len(rows) for _, rows in streams)

    # 复用 memory_raw.csv 的完整 B2 / 预算 1200
    reuse_rows = []
    mem_path = RESULTS / "memory_raw.csv"
    with open(mem_path, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("mode") == "b2" and r.get("token_budget") == str(BUDGET) \
                    and r.get("stream_id") in sel_ids:
                rr = dict(r)
                rr["ablation"] = "full_b2"
                reuse_rows.append(rr)
    expected_reuse = n_questions
    if len(reuse_rows) != expected_reuse:
        raise SystemExit(f"复用 B2 行数不符: got {len(reuse_rows)} expected {expected_reuse}")
    print(f"[ablation] streams={len(streams)} questions={n_questions} "
          f"reuse_b2={len(reuse_rows)} new={n_questions * len(CONFIGS)} "
          f"total={len(reuse_rows) + n_questions * len(CONFIGS)} workers={args.workers}",
          flush=True)

    tasks = [(sid, rows, BUDGET, CONFIGS) for sid, rows in streams]
    t0 = time.time()
    n_rows = 0
    with open(out_abl, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ABL_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in reuse_rows:
            w.writerow({k: r.get(k, "") for k in ABL_FIELDS})
        n_rows += len(reuse_rows)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_ab,
                                 initargs=(str(db_path),)) as ex:
            done = 0
            for rows in ex.map(_process_stream, tasks, chunksize=1):
                for r in rows:
                    w.writerow({k: _fmt(r.get(k)) for k in ABL_FIELDS})
                n_rows += len(rows)
                done += 1
                if done % 60 == 0 or done == len(tasks):
                    print(f"[ablation] streams {done}/{len(tasks)} rows={n_rows} "
                          f"elapsed={time.time() - t0:.1f}s", flush=True)
    print(f"[ablation] wrote {n_rows} rows -> {out_abl} in {time.time() - t0:.1f}s",
          flush=True)

    if args.skip_extra:
        return

    ABL_TMP.mkdir(parents=True, exist_ok=True)
    cp_rows = []
    t1 = time.time()
    for interval in (1, 2, 5, 10, 25, 50):
        for rep in range(cp_reps):
            cp_rows.append(run_checkpoint_trial(interval, rep))
    write_csv(out_cp, cp_rows, CP_FIELDS)
    print(f"[ablation] checkpoint rows={len(cp_rows)} success="
          f"{sum(int(r.get('recovery_success') or 0) for r in cp_rows)} "
          f"in {time.time() - t1:.1f}s -> {out_cp}", flush=True)

    cq_rows = []
    t2 = time.time()
    for quota in (1, 2, 3, 6, 9):
        for rep in range(cq_reps):
            cq_rows.append(run_quota_trial(quota, rep))
    write_csv(out_cq, cq_rows, CQ_FIELDS)
    print(f"[ablation] concurrency rows={len(cq_rows)} success="
          f"{sum(int(r.get('success') or 0) for r in cq_rows)} "
          f"in {time.time() - t2:.1f}s -> {out_cq}", flush=True)
    try:
        ABL_TMP.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    main()
