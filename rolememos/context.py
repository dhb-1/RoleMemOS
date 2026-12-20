"""ContextManager: 权限过滤 + 来源标注 + 三级记忆 + Token 预算换页。

三种模式：
- b0: 仅身份提示词 + 最近 N 条授权可见消息（无专门检索/换页）
- b1: 相同可见规则 + 相关性检索/摘要（常规记忆基线）
- b2: RoleMemOS —— 受保护状态 + 工作上下文 + 持久事件库，按
      相关性/重要度/新近度/Token 成本综合打分并在预算内换入，保留来源与事件引用。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .events import Event, ROLE_CAMP, WOLF_CAMP
from .roles import system_prompt
from .tokens import count_tokens

_ASCII = re.compile(r"[a-z0-9]+")
_CJK_RUN = re.compile(r"[一-鿿]+")


def _tokens(text: str) -> set[str]:
    text = text.lower()
    out: set[str] = set(_ASCII.findall(text))
    for run in _CJK_RUN.findall(text):
        for i in range(len(run) - 1):
            out.add(run[i : i + 2])
        if len(run) == 1:
            out.add(run)
    return out


def relevance(query: str, text: str) -> float:
    q, t = _tokens(query), _tokens(text)
    if not q or not t:
        return 0.0
    inter = len(q & t)
    return inter / math.sqrt(len(q) * len(t) + 1e-9)


@dataclass
class ProtectedView:
    alive: list[int]
    facts: list[str] = field(default_factory=list)
    wolf_mates: list[int] = field(default_factory=list)
    sheriff: int | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class ContextResult:
    messages: list[dict]
    selected: list[str]
    candidates: int
    tokens_used: int
    protected_tokens: int
    memory_tokens: int
    rationale: str
    prompt_text: str
    mode: str
    selected_details: list = field(default_factory=list)


class ContextManager:
    def __init__(self, store, bus, game_id: str, mode: str = "b2",
                 memory_cfg=None, default_budget: int = 5000, output_reserve: int = 450,
                 ablation: dict | None = None):
        self.store = store
        self.bus = bus
        self.game_id = game_id
        self.mode = mode
        self.memory_cfg = memory_cfg
        self.default_budget = default_budget
        self.output_reserve = output_reserve
        ab = ablation or {}
        self.use_source_labels = not ab.get("no_source", False)
        self.use_pin = not ab.get("no_pin", False)
        self.use_paging = not ab.get("no_paging", False)
        self._current_seq = 0

    def set_seq(self, seq: int) -> None:
        self._current_seq = seq

    # ---------- public ----------
    def get_context(self, seat: int, role: str, phase: str, round_: int,
                    protected: ProtectedView, task_instruction: str,
                    query: str = "", budget: int | None = None,
                    system_prompt_override: str | None = None) -> ContextResult:
        budget = budget or self.default_budget
        camp = ROLE_CAMP[role]
        visible = self.store.visible_events(self.game_id, seat, role, camp)
        self._current_seq = max([e.seq for e in visible], default=self._current_seq)

        sys_prompt = system_prompt_override if system_prompt_override is not None \
            else system_prompt(seat, role)
        protected_text = self._render_protected(seat, role, protected, round_, phase)
        base_tokens = count_tokens(sys_prompt) + count_tokens(protected_text) + count_tokens(task_instruction)
        remaining = max(200, budget - self.output_reserve - base_tokens)

        if self.mode == "b0":
            selected_events, rationale, mem_tokens = self._select_b0(visible, remaining)
        elif self.mode == "b1":
            selected_events, rationale, mem_tokens = self._select_b1(visible, query, remaining)
        else:
            selected_events, rationale, mem_tokens = self._select_b2(visible, query, remaining, protected)

        memory_text = self._render_memory(selected_events, visible, query)
        user_content = (
            f"{protected_text}\n\n"
            f"【你的可见记忆】\n{memory_text if memory_text else '（暂无历史）'}\n\n"
            f"【任务】\n{task_instruction}"
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ]
        used = count_tokens(sys_prompt) + count_tokens(user_content)
        details = [
            {"event_id": e.event_id, "source": e.source, "speaker": e.speaker,
             "round": e.round, "phase": e.phase, "kind": e.kind,
             "preview": e.content[:70], "tokens": count_tokens(e.render())}
            for e in selected_events
        ]
        return ContextResult(
            messages=messages,
            selected=[e.event_id for e in selected_events],
            candidates=len(visible),
            tokens_used=used,
            protected_tokens=count_tokens(protected_text),
            memory_tokens=count_tokens(memory_text),
            rationale=rationale,
            prompt_text=user_content,
            mode=self.mode,
            selected_details=details,
        )

    # ---------- protected ----------
    def _render_protected(self, seat: int, role: str, p: ProtectedView, round_: int, phase: str) -> str:
        lines = [f"【当前局势】第 {round_} 轮 · {phase}；存活玩家：{sorted(p.alive)}。"]
        if p.sheriff:
            lines.append(f"警长：{p.sheriff} 号（1.5 票）。")
        if p.wolf_mates:
            lines.append(f"狼队友：{sorted(p.wolf_mates)}（仅你与狼队可见）。")
        if p.facts:
            lines.append("【你的私有信息】" + "；".join(p.facts))
        return "\n".join(lines)

    # ---------- selectors ----------
    def _select_b0(self, visible: list[Event], remaining: int):
        n = getattr(self.memory_cfg, "b0_recent", 12)
        recent = visible[-n:]
        chosen, used = [], 0
        for e in reversed(recent):
            cost = count_tokens(e.render()) + 2
            if used + cost > remaining:
                break
            chosen.append(e)
            used += cost
        chosen.sort(key=lambda e: e.seq)
        return chosen, f"B0：取最近 {len(chosen)} 条授权可见消息，无检索/换页", used

    def _select_b1(self, visible: list[Event], query: str, remaining: int):
        recent_n = getattr(self.memory_cfg, "b1_recent", 6)
        recent = visible[-recent_n:]
        pool = [e for e in visible if e not in recent]
        scored = sorted(pool, key=lambda e: (relevance(query, e.content), e.seq), reverse=True)
        chosen = list(recent)
        used = sum(count_tokens(e.render()) + 2 for e in chosen)
        for e in scored:
            cost = count_tokens(e.render()) + 2
            if used + cost > remaining:
                continue
            chosen.append(e)
            used += cost
        chosen.sort(key=lambda e: e.seq)
        return chosen, f"B1：最近 {len(recent)} 条 + 相关性检索，朴素拼接", used

    def _select_b2(self, visible: list[Event], query: str, remaining: int, p: ProtectedView):
        cur = self._current_seq or (visible[-1].seq if visible else 1)
        pinned = [e for e in visible if e.pinned] if self.use_pin else []
        recent = visible[-4:]
        used = 0
        chosen: list[Event] = []
        seen: set[str] = set()

        def add(e: Event) -> bool:
            nonlocal used
            if e.event_id in seen:
                return True
            cost = count_tokens(e.render()) + 3
            if used + cost > remaining:
                return False
            chosen.append(e)
            seen.add(e.event_id)
            used += cost
            return True

        if not self.use_paging:
            # 消融 NoPaging：同预算下改用最近事件（FIFO/近因）策略，保留固定关键事件与来源标注
            for e in pinned:
                add(e)
            for e in reversed(visible):
                if e.event_id in seen:
                    continue
                cost = count_tokens(e.render()) + 3
                if used + cost > remaining:
                    break
                chosen.append(e)
                seen.add(e.event_id)
                used += cost
            chosen.sort(key=lambda e: e.seq)
            self._overflow = [e for e in visible if e.event_id not in seen]
            rationale = (
                f"NoPaging：固定关键事件 {len(pinned)} + 最近事件 FIFO 填充，"
                f"同预算 {remaining} 下不做相关性/重要度换页。"
            )
            return chosen, rationale, used

        for e in pinned:
            add(e)
        for e in reversed(recent):
            add(e)

        cand = [e for e in visible if e.event_id not in seen]
        def score(e: Event) -> float:
            rel = relevance(query, e.content + " " + " ".join(e.tags))
            rec = math.exp(-max(0, cur - e.seq) / 18.0)
            cost_norm = (count_tokens(e.render()) + 3) / max(1, remaining)
            return 0.45 * rel + 0.28 * e.importance + 0.20 * rec - 0.12 * cost_norm

        ranked = sorted(cand, key=score, reverse=True)
        dropped = 0
        for e in ranked:
            if not add(e):
                dropped += 1
        chosen.sort(key=lambda e: e.seq)
        rationale = (
            f"B2：受保护状态 + 固定关键事件 {len(pinned)} + 工作上下文 {len(recent)}；"
            f"预算内按 相关性/重要度/新近度/Token成本 换入，候选 {len(cand)}，"
            f"未入 {dropped}（已折叠为带引用摘要）。"
        )
        self._overflow = [e for e in ranked if e.event_id not in seen]
        return chosen, rationale, used

    # ---------- rendering ----------
    def _render_memory(self, chosen: list[Event], visible: list[Event], query: str) -> str:
        if not chosen:
            return ""
        if self.mode == "b2" and self.use_source_labels:
            lines = [e.render() for e in chosen]
            overflow = getattr(self, "_overflow", [])
            if overflow:
                refs = ", ".join("#" + e.event_id[-6:] for e in overflow[:12])
                lines.append(f"（更早还有 {len(overflow)} 条事件已折叠，引用：{refs}）")
            return "\n".join(lines)
        # B0/B1 或消融 NoSource：无显式来源标注
        return "\n".join(f"{('R%d' % e.round)} {e.speaker or '系统'}: {e.content}" for e in chosen)
