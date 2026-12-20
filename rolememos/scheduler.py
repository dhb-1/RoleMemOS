"""Scheduler: READY/WAITING 队列，按阶段依赖、优先级与并发配额分发。"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Task:
    task_id: str
    seat: int
    action_type: str
    phase: str
    deps: set[str] = field(default_factory=set)
    priority: int = 0
    payload: dict = field(default_factory=dict)
    status: str = "waiting"  # waiting/ready/running/done/failed/skipped
    result: dict | None = None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id, "seat": self.seat, "action_type": self.action_type,
            "phase": self.phase, "deps": sorted(self.deps), "priority": self.priority,
            "status": self.status,
        }


class Scheduler:
    def __init__(self):
        self.tasks: dict[str, Task] = {}

    def add(self, task: Task) -> None:
        if not task.deps:
            task.status = "ready"
        self.tasks[task.task_id] = task

    def add_batch(self, tasks: list[Task]) -> None:
        for t in tasks:
            self.add(t)

    def _refresh(self) -> None:
        done = {tid for tid, t in self.tasks.items() if t.status in ("done", "skipped")}
        for t in self.tasks.values():
            if t.status == "waiting" and t.deps <= done:
                t.status = "ready"

    def ready(self, running: int, quota: int) -> list[Task]:
        self._refresh()
        slots = max(0, quota - running)
        if slots == 0:
            return []
        cand = [t for t in self.tasks.values() if t.status == "ready"]
        cand.sort(key=lambda t: (-t.priority, t.task_id))
        return cand[:slots]

    def mark(self, task_id: str, status: str, result: dict | None = None) -> None:
        t = self.tasks.get(task_id)
        if t:
            t.status = status
            if result is not None:
                t.result = result

    def all_done(self) -> bool:
        return all(t.status in ("done", "skipped", "failed") for t in self.tasks.values())

    def status_counts(self) -> dict:
        counts: dict[str, int] = {}
        for t in self.tasks.values():
            counts[t.status] = counts.get(t.status, 0) + 1
        return counts

    def snapshot(self) -> list[dict]:
        return [t.to_dict() for t in self.tasks.values()]
