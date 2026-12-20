"""Runtime: 驱动 Agent Run 的核心循环。

Build Context → LLM Decide → Tool Execute(校验/幂等) → Update State → Checkpoint。
支持并发配额、越权纠正、确定性回退、故障注入与恢复。
"""
from __future__ import annotations

import asyncio

from .agents import LLMAgent, Decision
from .context import ContextManager
from .gateway import ToolGateway
from .llm import LLMError
from .rules import RuleEngine
from .scheduler import Scheduler, Task
from .tokens import count_tokens


class InjectedCrash(RuntimeError):
    pass


class Runtime:
    def __init__(self, store, engine: RuleEngine, gateway: ToolGateway,
                 context: ContextManager, agents: dict[int, LLMAgent], config,
                 observer=None):
        self.store = store
        self.engine = engine
        self.gateway = gateway
        self.context = context
        self.agents = agents
        self.config = config
        self.observer = observer
        self.fault: dict | None = None
        self.current_scheduler = None
        self.tasks_executed = 0
        self.fallbacks = 0
        self.llm_errors = 0
        self.denials = 0

    def _notify_schedule(self, sched, phase: str) -> None:
        if self.observer and hasattr(self.observer, "on_schedule"):
            try:
                self.observer.on_schedule(sched.snapshot(), phase, sched.status_counts())
            except Exception:
                pass

    # ---------- fault injection ----------
    def arm_fault(self, seat: int, action_type: str, stage: str) -> None:
        self.fault = {"seat": seat, "action_type": action_type, "stage": stage, "fired": False}

    def _maybe_crash(self, seat: int, action_type: str, stage: str) -> None:
        f = self.fault
        if f and not f["fired"] and f["seat"] == seat and f["action_type"] == action_type and f["stage"] == stage:
            f["fired"] = True
            raise InjectedCrash(f"注入故障：{stage} seat={seat} {action_type}")

    # ---------- batch execution ----------
    async def run_batch(self, tasks: list[Task], phase: str, quota: int | None = None) -> None:
        if not tasks:
            return
        quota = quota or self.config.runtime.concurrency
        sched = Scheduler()
        sched.add_batch(tasks)
        self.current_scheduler = sched
        inflight: dict[str, asyncio.Task] = {}
        self._notify_schedule(sched, phase)
        while True:
            for tid in list(inflight):
                fut = inflight[tid]
                if fut.done():
                    exc = fut.exception()
                    sched.mark(tid, "failed" if exc else "done")
                    del inflight[tid]
                    if exc:
                        self._notify_schedule(sched, phase)
                        raise exc
            if sched.all_done() and not inflight:
                break
            ready = sched.ready(len(inflight), quota)
            for t in ready:
                sched.mark(t.task_id, "running")
                inflight[t.task_id] = asyncio.create_task(self._execute_task(t, phase))
            self._notify_schedule(sched, phase)
            if not ready and inflight:
                await asyncio.wait(list(inflight.values()), return_when=asyncio.FIRST_COMPLETED)
            elif not ready and not inflight:
                for t in sched.tasks.values():
                    if t.status in ("waiting", "ready"):
                        t.status = "skipped"
                self._notify_schedule(sched, phase)
                break
        self._notify_schedule(sched, phase)

    async def _execute_task(self, task: Task, phase: str) -> Decision:
        seat = task.seat
        role = self.engine.role(seat)
        agent = self.agents[seat]
        protected = self.engine.protected_view(seat)
        instruction, query = agent.make_instruction(task, self.engine)
        budget = self.config.runtime.token_budget

        ctx = self.context.get_context(
            seat, role, task.phase, self.engine.st.round, protected, instruction, query, budget)

        # LLM 决策（含一次错误回退）
        try:
            decision = await agent.decide(ctx.messages, task)
        except LLMError:
            self.llm_errors += 1
            decision = Decision(action=agent.fallback(task, self.engine), fallback=True, attempts=1)

        action_id = f"{self.engine.game_id}|r{self.engine.st.round}|{phase}|{seat}|{task.action_type}"
        action_id = self._stable_id(action_id)

        # 故障注入：执行前
        self._maybe_crash(seat, task.action_type, "before_execute")
        result = self.gateway.execute(seat, decision.action, action_id, phase)

        # 越权/非法 → 纠正一次 → 回退
        if not result.get("ok"):
            self.denials += 1
            try:
                d2 = await agent.correct(ctx.messages, task, result.get("reason", ""), decision.action)
                result = self.gateway.execute(seat, d2.action, action_id, phase)
                decision = d2
            except LLMError:
                self.llm_errors += 1
                result = {"ok": False, "reason": "纠正失败"}
            if not result.get("ok"):
                self.fallbacks += 1
                fb = agent.fallback(task, self.engine)
                result = self.gateway.execute(seat, fb, action_id, phase)
                decision = Decision(action=fb, fallback=True, attempts=decision.attempts + 1)

        if decision.fallback:
            self.fallbacks += 1

        # 故障注入：提交后
        self._maybe_crash(seat, task.action_type, "after_commit")

        self.tasks_executed += 1
        self.store.log_context(
            self.engine.game_id, seat, task.phase, self.context.mode,
            budget, ctx.tokens_used, ctx.candidates, ctx.selected_details, ctx.rationale,
            ctx.prompt_text, decision.latency, round_=self.engine.st.round,
        )
        if self.observer:
            try:
                self.observer.on_task(seat, task, decision, result, ctx)
            except Exception:
                pass
        return decision

    @staticmethod
    def _stable_id(s: str) -> str:
        import hashlib
        return hashlib.sha1(s.encode("utf-8")).hexdigest()
