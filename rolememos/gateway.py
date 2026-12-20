"""Tool Gateway: 在动作进入规则引擎前强制校验角色、阶段、参数与目标。

即使 Agent 在提示词层面被“诱导”，非法动作也会在此被拒绝——
这是“提示词约束”与“内核强制执行”的本质区别。

评测扩展（默认不改变原有行为）：
- idempotent=False：关闭 action_id 幂等短路（用于无幂等恢复基线）；
- checkpoint_every：每 k 个已接受动作写一次检查点（用于检查点频率实验）；
- hooks：before_execute / after_apply / after_commit 故障注入钩子；
- 动作执行与规则事件、状态快照、检查点在同一 SQLite 事务内原子提交。
"""
from __future__ import annotations

from .events import WEREWOLF, SEER, WITCH, HUNTER
from .rules import RuleEngine


class ToolGateway:
    def __init__(self, store, engine: RuleEngine, game_id: str,
                 idempotent: bool = True, checkpoint_every: int = 1):
        self.store = store
        self.engine = engine
        self.game_id = game_id
        self.idempotent = idempotent
        self.checkpoint_every = max(1, int(checkpoint_every))
        self.denied = 0
        self.accepted = 0
        self.denied_log: list[dict] = []
        self.hooks: dict = {}
        self._exec_count = 0

    def _reject(self, seat: int, action: dict, reason: str, phase: str) -> dict:
        self.denied += 1
        rec = {"seat": seat, "phase": phase, "action": action, "reason": reason}
        self.denied_log.append(rec)
        self.store.audit(self.game_id, seat, "deny", rec)
        return {"ok": False, "reason": reason}

    @staticmethod
    def _as_int(action: dict, key: str = "target"):
        raw = action.get(key)
        if raw is None or raw == "":
            return 0, None
        if isinstance(raw, bool):
            return None, f"参数非法：{key} 不能为布尔值"
        try:
            if isinstance(raw, float) and not raw.is_integer():
                raise ValueError
            return int(raw), None
        except (TypeError, ValueError):
            return None, f"参数非法：{key} 必须为整数"

    def _call_hook(self, stage: str, seat: int, action: dict, action_id: str) -> None:
        hook = self.hooks.get(stage)
        if callable(hook):
            hook({"stage": stage, "seat": seat,
                  "action_type": str(action.get("action") or action.get("action_type")),
                  "action_id": action_id})

    def _validate(self, seat: int, action: dict, phase: str) -> str | None:
        st = self.engine.st
        role = self.engine.role(seat)
        at = action.get("action") or action.get("action_type")
        if seat not in st.alive and at not in ("hunter_shot", "last_words", "badge"):
            return "你已出局，不能行动"
        if at == "wolf_kill":
            if role != WEREWOLF:
                return "只有狼人能刀人"
            if phase != "night":
                return "当前不是夜间刀人阶段"
            t, err = self._as_int(action)
            if err:
                return err
            if t < 0:
                return f"目标 {t} 非法"
            if t and t not in st.alive:
                return f"目标 {t} 号不在场"
            return None
        if at == "seer_check":
            if role != SEER:
                return "只有预言家能查验"
            if phase != "night":
                return "当前不是夜间查验阶段"
            t, err = self._as_int(action)
            if err:
                return err
            if not t or t not in st.alive:
                return f"查验目标 {t} 非法"
            if t == seat:
                return "不能查验自己"
            return None
        if at == "witch_action":
            if role != WITCH:
                return "只有女巫能用技能"
            if phase != "night":
                return "当前不是夜间用药阶段"
            if not st.wolf_kill_done:
                return "尚未得知刀口，不能行动"
            if action.get("save") and st.antidote_used:
                return "解药已用完"
            p, err = self._as_int(action, "poison")
            if err:
                return err
            if action.get("poison") and st.poison_used:
                return "毒药已用完"
            if action.get("save") and action.get("poison"):
                return "同夜只能用一瓶药"
            if p:
                if p not in st.alive:
                    return f"毒杀目标 {p} 号不在场"
                if p == seat:
                    return "不能毒杀自己"
            return None
        if at == "hunter_shot":
            if role != HUNTER:
                return "只有猎人能开枪"
            t, err = self._as_int(action)
            if err:
                return err
            if t < 0:
                return f"开枪目标 {t} 号不在场"
            if t and t not in st.alive:
                return f"开枪目标 {t} 号不在场"
            if t == seat:
                return "不能开枪打自己"
            return None
        if at == "speech":
            if seat not in st.alive:
                return "已出局不能发言"
            if phase not in ("day_speech", "day_sheriff"):
                return "当前不是发言阶段"
            return None
        if at == "last_words":
            return None
        if at in ("vote", "runoff_vote"):
            if seat not in st.alive:
                return "已出局不能投票"
            want = ("day_vote", "day_runoff") if at == "vote" else ("day_runoff",)
            if phase not in want:
                return "当前不是白天投票阶段"
            t, err = self._as_int(action)
            if err:
                return err
            if t < 0:
                return f"投票目标 {t} 号不在场"
            if t and t not in st.alive:
                return f"投票目标 {t} 号不在场"
            if t == seat:
                return "不能投票给自己"
            return None
        if at == "explode":
            if role != WEREWOLF:
                return "只有狼人能自爆"
            if phase != "day_speech":
                return "当前不能自爆"
            return None
        if at in ("sheriff_signup", "sheriff_vote", "badge"):
            if at == "sheriff_signup" and seat not in st.alive:
                return "已出局不能上警"
            if at == "sheriff_vote":
                if seat not in st.alive:
                    return "已出局不能投票"
                t, err = self._as_int(action)
                if err:
                    return err
                if t and t not in st.alive:
                    return f"目标 {t} 号不在场"
            if at == "badge":
                t, err = self._as_int(action)
                if err:
                    return err
                if t and t not in st.alive:
                    return f"目标 {t} 号不在场"
            return None
        return f"未知动作 {at}"

    def execute(self, seat: int, action: dict, action_id: str, phase: str) -> dict:
        if not isinstance(action, dict):
            return self._reject(seat, {"raw": repr(action)}, "动作格式非法", phase)
        # 幂等：已提交则直接返回
        existing = self.store.get_action(action_id)
        if self.idempotent and existing and existing["status"] == "committed":
            import json
            return {"ok": True, "idempotent": True, "result": json.loads(existing["result"])}

        at = action.get("action") or action.get("action_type")
        self.store.begin_action(action_id, self.game_id, seat, str(at), action)
        reason = self._validate(seat, action, phase)
        if reason:
            return self._reject(seat, action, reason, phase)

        self._call_hook("before_execute", seat, action, action_id)
        self.store.begin_tx()
        try:
            before_seq = self.store.last_seq(self.game_id)
            result = self.engine.apply_action(seat, action, phase)
            if not result.get("ok", True):
                self.store.rollback_tx()
                return self._reject(seat, action, result.get("reason", "执行失败"), phase)
            self._call_hook("after_apply", seat, action, action_id)
            new_events = self.store.all_events(self.game_id, before_seq + 1)
            self.accepted += 1
            self._exec_count += 1
            make_cp = (self.checkpoint_every <= 1) or (self._exec_count % self.checkpoint_every == 0)
            self.store.commit_action(
                action_id, result, [e.event_id for e in new_events],
                self.game_id, self.engine.st.to_snapshot(), self.engine.version,
                make_checkpoint=make_cp,
            )
            self.engine.version += 1
        except BaseException:
            self.store.rollback_tx()
            raise
        self._call_hook("after_commit", seat, action, action_id)
        return result
