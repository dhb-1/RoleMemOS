"""Game 编排：驱动 9 人局的完整昼夜流程，串联内核各模块。"""
from __future__ import annotations

import random
import time
import uuid

from .agents import LLMAgent
from .bus import MessageBus
from .config import Config
from .context import ContextManager
from .events import (
    WEREWOLF, SEER, WITCH, HUNTER, ROLE_CAMP, ROLE_CN, WOLF_CAMP,
    SOURCE_SYSTEM, VIS_PUBLIC,
)
from .gateway import ToolGateway
from .llm import LLMClient
from .rules import RuleEngine
from .runtime import Runtime, InjectedCrash
from .scheduler import Task
from .store import StateStore


class Game:
    def __init__(self, cfg: Config, mode: str = "b2", seed: int | None = None,
                 store: StateStore | None = None, game_id: str | None = None,
                 observer=None):
        self.cfg = cfg
        self.mode = mode
        self.seed = cfg.seed if seed is None else seed
        self.game_id = game_id or f"g-{uuid.uuid4().hex[:10]}"
        self.owns_store = store is None
        self.store = store or StateStore(self._db_path())
        self.observer = observer
        self.bus = MessageBus(self.store, self.game_id)
        self.engine = RuleEngine(self.store, self.bus, cfg.rules, self.game_id)
        self.llm = LLMClient(cfg.api)
        self.rng = random.Random(self.seed)
        self.agents: dict[int, LLMAgent] = {}
        self.context: ContextManager | None = None
        self.gateway: ToolGateway | None = None
        self.runtime: Runtime | None = None
        self.steps = 0
        self.max_rounds = 14

    def _db_path(self) -> str:
        from .config import ROOT
        return str(ROOT / "data" / "rolememos.db")

    def _init_components(self) -> None:
        self.engine.setup(self.seed)
        self.agents = {
            seat: LLMAgent(seat, self.engine.role(seat), self.llm,
                           random.Random(self.seed * 100 + seat))
            for seat in self.engine.st.alive
        }
        self.context = ContextManager(
            self.store, self.bus, self.game_id, self.mode, self.cfg.memory,
            self.cfg.runtime.token_budget, self.cfg.runtime.output_reserve,
        )
        self.gateway = ToolGateway(self.store, self.engine, self.game_id)
        self.runtime = Runtime(self.store, self.engine, self.gateway, self.context,
                               self.agents, self.cfg, self.observer)

    # ---------- helpers ----------
    def _task(self, seat: int, action_type: str, phase: str, deps=None, payload=None) -> Task:
        tid = f"r{self.engine.st.round}-{phase}-{seat}-{action_type}"
        return Task(task_id=tid, seat=seat, action_type=action_type, phase=phase,
                    deps=set(deps or []), payload=payload or {})

    def _seat_of_role(self, role: str) -> int | None:
        for s in self.engine.st.alive:
            if self.engine.role(s) == role:
                return s
        return None

    def _any_seat_of_role(self, role: str) -> int | None:
        for s, r in self.engine.st.roles.items():
            if r == role:
                return s
        return None

    def _bump(self, n: int = 1) -> None:
        self.steps += n

    def _observe(self, **kw) -> None:
        if self.observer:
            try:
                self.observer.on_update(self.engine, self.bus, self.runtime, **kw)
            except Exception:
                pass

    # ---------- run ----------
    async def run(self) -> dict:
        config_dict = {"mode": self.mode, "seed": self.seed,
                       "rules": self.cfg.rules.__dict__, "runtime": self.cfg.runtime.__dict__}
        self.store.create_game(self.game_id, config_dict, self.mode)
        self._init_components()
        self.engine.st.round = 1
        self.engine.st.phase = "night"
        t0 = time.time()
        try:
            while self.engine.st.winner is None and self.engine.st.round <= self.max_rounds \
                    and self.steps < self.cfg.runtime.max_steps:
                await self._night()
                if self.engine.st.winner:
                    break
                await self._day()
                if self.engine.st.winner:
                    break
                self.engine.st.round += 1
            if self.engine.st.winner is None:
                self.engine.st.winner = "draw"
            self.store.finish_game(self.game_id, self.engine.st.winner)
        finally:
            await self.llm.aclose()
        if self.engine.st.winner != "draw":
            self._announce_end()
        elapsed = time.time() - t0
        self._observe(done=True)
        return self._result(elapsed)

    # ---------- night ----------
    async def _night(self) -> None:
        st = self.engine.st
        st.phase = "night"
        self._observe(stage="night_start")
        self._emit("night", "night_fall", "🌙 天黑请闭眼，狼人请睁眼……", importance=0.7)
        st.wolf_kill_target = None
        st.wolf_kill_done = False
        st.save_target = None
        st.poison_target = None
        st.witch_acted = False
        st.votes = {}
        st.runoff = {}
        st.day_terminated = False
        st.exploded = False

        tasks: list[Task] = []
        wolf_task = None
        wolves = self.engine.alive_wolves()
        if wolves:
            lead = min(wolves)
            wolf_task = self._task(lead, "wolf_kill", "night")
            tasks.append(wolf_task)
        seer = self._seat_of_role(SEER)
        if seer:
            tasks.append(self._task(seer, "seer_check", "night"))
        witch = self._seat_of_role(WITCH)
        if witch:
            deps = [wolf_task.task_id] if wolf_task else []
            tasks.append(self._task(witch, "witch_action", "night", deps=deps))

        await self.runtime.run_batch(tasks, "night")
        self._bump(len(tasks))
        self.engine.resolve_night()
        self._observe(stage="night_done")

    # ---------- day ----------
    async def _day(self) -> None:
        st = self.engine.st
        st.phase = "day"
        if st.round == 1 and self.cfg.rules.sheriff_enabled:
            await self._sheriff_election()

        await self._dawn()
        if st.winner:
            return

        await self._day_speeches()
        if self.engine.check_win():
            return
        if not st.day_terminated:
            await self._day_vote()
            if st.winner:
                return
        else:
            self._emit("day", "day_terminated", "白天天亮因自爆提前结束。", importance=0.6)

    async def _dawn(self) -> None:
        st = self.engine.st
        night_deaths = list(st.night_deaths)
        self.engine.announce_dawn(night_deaths, st.round)
        applied = self.engine.commit_night_deaths()
        self._observe(stage="dawn")

        # 猎人夜间被刀 → 开枪
        if st.hunter_can_shoot and not st.hunter_shot_done:
            hunter = self._any_seat_of_role(HUNTER)
            if hunter and (hunter not in st.alive):
                await self.runtime.run_batch([self._task(hunter, "hunter_shot", "hunter")], "hunter")
                self.engine.commit_night_deaths()
                self._bump()
        if self.engine.check_win():
            return

        # 首夜/后续夜间死亡遗言
        dead_seats = [d["seat"] for d in applied]
        if dead_seats and (st.round == 1 and self.cfg.rules.first_night_last_words
                           or self.cfg.rules.later_night_last_words and st.round > 1):
            for seat in dead_seats:
                await self.runtime.run_batch([self._task(seat, "last_words", "dawn")], "dawn")
                self._bump()
        self.engine.check_win()
        self._observe(stage="dawn_done")

    async def _day_speeches(self) -> None:
        st = self.engine.st
        order = sorted(st.alive)
        for seat in order:
            if st.day_terminated or st.winner:
                return
            if seat not in st.alive:
                continue
            await self.runtime.run_batch([self._task(seat, "speech", "day_speech")], "day_speech")
            self._bump()
            self._observe(stage="speech", seat=seat)

    async def _day_vote(self) -> None:
        st = self.engine.st
        st.votes = {}
        alive = sorted(st.alive)
        tasks = [self._task(seat, "vote", "day_vote") for seat in alive]
        await self.runtime.run_batch(tasks, "day_vote")
        self._bump(len(tasks))

        res = self.engine.resolve_vote(alive)
        self._emit_vote("day.vote", "放逐投票", st.votes, res)
        if res.get("tie") and self.cfg.rules.tie_rerun and res.get("leaders"):
            leaders = res["leaders"]
            st.runoff = {}
            rtasks = [self._task(seat, "runoff_vote", "day_runoff", payload={"candidates": leaders})
                      for seat in alive if seat in st.alive]
            await self.runtime.run_batch(rtasks, "day_runoff")
            self._bump(len(rtasks))
            res = self.engine.resolve_runoff(alive, leaders)
            self._emit_vote("day.runoff", f"PK 复投（{'、'.join(str(x) for x in leaders)}）",
                            st.runoff, res)

        if res.get("exiled"):
            seat = res["exiled"]
            self.engine.exile(seat)
            self._observe(stage="exile", seat=seat)
            # 被放逐者遗言
            await self.runtime.run_batch([self._task(seat, "last_words", "day_exile")], "day_exile")
            self._bump()
            # 猎人被放逐 → 先开枪（可能带走最后一狼），再判胜
            if st.hunter_can_shoot and not st.hunter_shot_done:
                hunter = self._any_seat_of_role(HUNTER)
                if hunter and hunter not in st.alive:
                    await self.runtime.run_batch([self._task(hunter, "hunter_shot", "hunter")], "hunter")
                    self.engine.commit_night_deaths()
                    self._bump()
            self.engine.check_win()
        else:
            self._emit("day.exile", "vote_result",
                       "放逐投票平票或全弃票，本轮无人出局。", importance=0.8, pinned=True)
        self._observe(stage="vote_done")

    # ---------- sheriff (可选) ----------
    async def _sheriff_election(self) -> None:
        st = self.engine.st
        st.sheriff_candidates = []
        alive = sorted(st.alive)
        signup_tasks = [self._task(seat, "sheriff_signup", "day_sheriff") for seat in alive]
        await self.runtime.run_batch(signup_tasks, "day_sheriff")
        self._bump(len(signup_tasks))
        cands = list(st.sheriff_candidates)
        if not cands:
            self._emit("day.sheriff", "no_sheriff", "无人上警，本局无警长。", importance=0.6)
            return
        for seat in cands:
            await self.runtime.run_batch([self._task(seat, "speech", "day_sheriff")], "day_sheriff")
            self._bump()
        voters = [s for s in alive if s not in cands]
        st.sheriff_votes = {}
        vtasks = [self._task(s, "sheriff_vote", "day_sheriff", payload={"candidates": cands})
                  for s in voters]
        if vtasks:
            await self.runtime.run_batch(vtasks, "day_sheriff")
            self._bump(len(vtasks))
        tally: dict[int, int] = {}
        for v, t in st.sheriff_votes.items():
            if t in cands:
                tally[t] = tally.get(t, 0) + 1
        if tally:
            top = max(tally.values())
            leaders = [s for s, c in tally.items() if c == top]
            st.sheriff = leaders[0] if len(leaders) == 1 else None
        self._emit("day.sheriff", "sheriff_result",
                   f"警长竞选结果：{st.sheriff} 号当选。" if st.sheriff else "警长竞选平票，本局无警长。",
                   importance=0.9, pinned=True)

    # ---------- output ----------
    def _emit(self, phase: str, kind: str, content: str, importance: float = 0.5,
              pinned: bool = False, raw: dict | None = None) -> None:
        self.engine.emit(phase, kind, SOURCE_SYSTEM, None, content, VIS_PUBLIC,
                         raw=raw, importance=importance, tags=[kind], pinned=pinned)

    def _emit_vote(self, phase: str, label: str, votes: dict[int, int],
                   res: dict) -> None:
        pairs = []
        for v in sorted(votes):
            t = votes.get(v)
            pairs.append(f"{v}→{t}" if t else f"{v}弃票")
        tally = res.get("tally") or {}

        def fmt(c):
            return int(c) if float(c).is_integer() else c

        tally_s = "、".join(f"{s}号{fmt(c)}票"
                            for s, c in sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))) \
            if tally else "无人得票"
        content = f"{label}：{('、'.join(pairs) or '无人投票')}；票型 {tally_s}"
        if res.get("tie"):
            content += f"，{res.get('leaders') or []} 平票，进入 PK 复投。"
        else:
            content += "。"
        self._emit(phase, "vote_cast", content, importance=0.85,
                   raw={"votes": {str(k): v for k, v in votes.items()},
                        "tally": {str(k): fmt(c) for k, c in tally.items()},
                        "label": label, "tie": bool(res.get("tie"))})


    def _announce_end(self) -> None:
        w = self.engine.st.winner
        name = "狼人阵营" if w == WOLF_CAMP else "好人阵营"
        self._emit("over", "game_over", f"游戏结束，{name}获胜！", importance=1.0)

    def _result(self, elapsed: float) -> dict:
        events = self.store.all_events(self.game_id)
        public = [
            {"seq": e.seq, "round": e.round, "phase": e.phase, "source": e.source,
             "speaker": e.speaker, "content": e.content}
            for e in events if e.visibility.get("scope") == "public"
        ]
        ctx_stats = self.store.context_stats(self.game_id)
        return {
            "game_id": self.game_id,
            "mode": self.mode,
            "winner": self.engine.st.winner,
            "rounds": self.engine.st.round,
            "elapsed": round(elapsed, 2),
            "steps": self.steps,
            "roles": {s: ROLE_CN[r] for s, r in self.engine.st.roles.items()},
            "alive": sorted(self.engine.st.alive),
            "llm_calls": self.llm.calls,
            "llm_errors": self.llm.errors,
            "fallbacks": self.runtime.fallbacks if self.runtime else 0,
            "denied": self.gateway.denied if self.gateway else 0,
            "prompt_tokens": self.llm.total_prompt_tokens,
            "completion_tokens": self.llm.total_completion_tokens,
            "ctx_stats": ctx_stats,
            "bus": {"public": self.bus.public_published, "private": self.bus.private_delivered},
            "public_events": public,
        }
