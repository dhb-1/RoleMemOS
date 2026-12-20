"""LLM Agent: 角色提示词、结构化决策、失败纠正与确定性回退。"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

from .events import (
    WEREWOLF, SEER, WITCH, HUNTER, VILLAGER, ROLE_CN, WOLF_CAMP,
)
from .llm import LLMClient
from .tokens import count_tokens


# 发言中违反狼人杀规则常识的表述：把预言家查验当作“需要被查验者同意/事先知情”。
_SPEECH_BAD_RE = re.compile("|".join([
    r"没让你验", r"没让你查我", r"让你验我", r"凭什么验我", r"凭什么查我",
    r"不需要你验", r"没经我同意", r"未经我同意", r"经过我同意", r"经我同意",
    r"征得我同意", r"验人.{0,6}同意", r"查验.{0,6}同意", r"同意.{0,4}验", r"同意.{0,4}查",
]))


def _speech_rule_violation(text: str) -> str | None:
    if not text:
        return None
    m = _SPEECH_BAD_RE.search(text)
    if not m:
        return None
    return f"把查验说成需要被查验者同意或事先知情（命中“{m.group(0)}”）"


@dataclass
class Decision:
    action: dict
    raw: str = ""
    usage: dict | None = None
    latency: float = 0.0
    fallback: bool = False
    attempts: int = 1


class LLMAgent:
    def __init__(self, seat: int, role: str, llm: LLMClient, rng: random.Random):
        self.seat = seat
        self.role = role
        self.camp = WOLF_CAMP if role == WEREWOLF else "good"
        self.llm = llm
        self.rng = rng

    # ---------- instruction / legal ----------
    def make_instruction(self, task, engine) -> tuple[str, str]:
        st = engine.st
        r = st.round
        alive = sorted(st.alive)
        at = task.action_type
        me = self.seat
        if at == "wolf_kill":
            mates = [s for s in alive if engine.role(s) == WEREWOLF and s != me]
            txt = (f"第 {r} 晚，狼人集体行动。你的狼队友：{mates}。请在存活玩家中选择今晚刀杀目标"
                   f"（可自刀；0 表示空刀）。\n存活玩家：{alive}\n"
                   f'只输出 JSON：{{"action":"wolf_kill","target":<座位号>,"reason":"简述"}}')
            q = f"第{r}晚 狼人 刀人 选择目标 好人 预言家 女巫 猎人 投票 发言"
        elif at == "seer_check":
            targets = [s for s in alive if s != me]
            txt = (f"第 {r} 晚，预言家查验。可在以下玩家中选择一人查验（只能得知好人/狼人）：{targets}\n"
                   f'只输出 JSON：{{"action":"seer_check","target":<座位号>,"reason":"简述"}}')
            q = f"第{r}晚 预言家 查验 验人 怀疑 狼人 目标 发言 投票"
        elif at == "witch_action":
            kill = st.wolf_kill_target
            save_ok = not st.antidote_used
            poison_ok = not st.poison_used
            txt = (f"第 {r} 晚，女巫行动。今晚被刀：{kill if kill else '平安/未知'}。"
                   f"解药{'可用' if save_ok else '已用'}，毒药{'可用' if poison_ok else '已用'}。每夜只能用一瓶。\n"
                   f"可选择：save=true 使用解药救被刀者；或 poison=<座位号> 毒杀他人；都不用则 save=false, poison=0。\n"
                   f"存活玩家：{alive}\n"
                   f'只输出 JSON：{{"action":"witch_action","save":<true/false>,"poison":<0或座位号>,"reason":"简述"}}')
            q = f"第{r}晚 女巫 解药 毒药 救人 毒人 刀口 {kill} 狼人"
        elif at == "hunter_shot":
            targets = [s for s in alive if s != me]
            txt = (f"你是猎人，即将出局。可开枪带走一名存活玩家，或 0 表示不开枪。可选：{targets}\n"
                   f'只输出 JSON：{{"action":"hunter_shot","target":<座位号或0>,"reason":"简述"}}')
            q = f"猎人 开枪 带走 狼人 目标 存活 {targets}"
        elif at == "speech":
            hint = ""
            if self.role == WEREWOLF:
                hint = ("（你是狼人：可选悍跳预言家/冲锋撕咬/倒钩深水，发言要骗取好人信任、给队友掩护，别露怯；"
                        "若想自爆带节奏，输出 action=explode）")
            txt = (f"第 {r} 天白天发言，你是 {me} 号。制造真实对峙感，别念稿：\n"
                   f"- 若本轮前面已有人发过言：点名某位玩家，复述他【真实说过的】原话并反驳/追问（如“X 号你刚说你……我不信”）；\n"
                   f"- 若你是本轮第一个发言、无人可引用：就基于昨夜死讯、上轮票型、身份对撞表态，严禁虚构任何人说过的话；\n"
                   f"- 亮明立场（点狼/站边/表水/悍跳）并给一条【真实存在】的具体理由（票型、发言矛盾、时间线）；\n"
                   f"- 加一句情绪或反问，像真人吵架；\n"
                   f"- 【规则常识】若有人公开跳预言家报你金水/查杀，你的合理反应是判断他真假、决定接不接，"
                   f"绝不能讲“验人需要我同意 / 没让你验我”；引用他人此类违背规则的发言时不要当有效论据，可直接点破其不懂规则；\n"
                   f"- 2~4 个短句，80~140 字，禁止套话与复读。{hint}\n"
                   f'只输出 JSON：{{"action":"speech","content":"你的发言"}}')
            q = f"第{r}天 发言 点名 对峙 反驳 站边 狼人 预言家 投票 怀疑 金水 查杀 票型"
        elif at == "last_words":
            if (task.phase or "").startswith("dawn"):
                where = ("你是昨夜被刀/毒出局的，在白天发言开始前就死了——本局还没有任何玩家的白天发言，"
                         "你也没有票型信息。")
            else:
                where = "你是刚刚被投票放逐出局的，之前各家的发言与票型你都听到了。"
            txt = (f"你是 {me} 号，即将出局。{where}\n"
                   f"留遗言，务必遵守：\n"
                   f"- 只依据你上下文里【真实出现】的发言/事件指认与归票，严禁编造别人没说过的话（如“某人开局话最多/带节奏”而你根本没听过他发言）；\n"
                   f"- 若握有真实信息（查验结果、票型矛盾、发言漏洞）就点出具体人并给理由；\n"
                   f"- 若没有任何有效信息（如首夜被刀的平民），就如实表明身份、说明无信息可留，给好人留一句分析/归票建议即可，不要硬凑指认；\n"
                   f"- 【规则常识】查验是预言家的单方面行为，不得说成需要被查验者同意或事先知情；\n"
                   f"- 可带情绪，≤100 字。\n"
                   f'只输出 JSON：{{"action":"last_words","content":"你的遗言"}}')
            q = f"遗言 出局 指认 狼人 信息 反咬 站边 首夜 无信息"
        elif at == "vote":
            targets = [s for s in alive if s != me]
            txt = (f"第 {r} 天放逐投票，你是 {me} 号。请投票放逐一名存活玩家（0=弃票）。可选：{targets}\n"
                   f'只输出 JSON：{{"action":"vote","target":<座位号>,"reason":"简述依据"}}')
            q = f"第{r}天 放逐 投票 狼人 怀疑 目标 发言 查杀 金水 冲票"
        elif at == "runoff_vote":
            cands = task.payload.get("candidates", alive)
            txt = (f"平票 PK 投票。候选人：{cands}。请在其中选择放逐对象（0=弃票）。\n"
                   f'只输出 JSON：{{"action":"runoff_vote","target":<座位号>,"reason":"简述"}}')
            q = f"平票 PK 投票 候选人 {cands} 狼人 怀疑"
        elif at == "sheriff_signup":
            txt = (f"第 {r} 天警长竞选。你是否上警？上警可抢警徽（1.5 票）并带队。\n"
                   f'只输出 JSON：{{"action":"sheriff_signup","run":<true/false>,"reason":"简述"}}')
            q = f"警长 竞选 上警 警徽 发言 站边"
        elif at == "sheriff_vote":
            cands = task.payload.get("candidates", [])
            txt = (f"警长竞选投票（你未上警）。候选人：{cands}，可选其一（0=弃票）。\n"
                   f'只输出 JSON：{{"action":"sheriff_vote","target":<座位号>,"reason":"简述"}}')
            q = f"警长 投票 候选人 {cands} 站边 预言家"
        elif at == "badge":
            targets = [s for s in alive if s != me]
            txt = (f"你是警长且即将出局。请把警徽移交给一名存活玩家，或 0 表示撕毁。可选：{targets}\n"
                   f'只输出 JSON：{{"action":"badge","target":<座位号或0>,"reason":"简述"}}')
            q = f"警徽 移交 存活 {targets}"
        else:
            txt = f"执行动作 {at}。"
            q = at
        return txt, q

    # ---------- decide ----------
    async def decide(self, messages: list[dict], task) -> Decision:
        obj, res = await self.llm.chat_json(messages)
        action = self._normalize(obj, task)
        attempts = 1
        if task.action_type in ("speech", "last_words"):
            bad = _speech_rule_violation(str(action.get("content", "")))
            if bad:
                attempts = 2
                fix = {"role": "user", "content": (
                    f"你上一版发言违反了狼人杀基本规则常识：{bad}。"
                    "注意：预言家查验是单方面行为，无需被查验者同意，被查验者事先也不会收到通知；"
                    "金水、查杀只是预言家的公开声明。请保持人设与引用要求，改写后重新输出同一个 JSON"
                    f"（action=\"{task.action_type}\"），不得再出现该类说法，也不得把它当作他人发言的有效论据。")}
                obj, res = await self.llm.chat_json(messages + [fix])
                action = self._normalize(obj, task)
                if _speech_rule_violation(str(action.get("content", ""))):
                    action["content"] = self._safe_speech(task)
        return Decision(action=action, raw=res.get("content", ""), usage=res.get("usage"),
                        latency=res.get("latency", 0.0), fallback=False, attempts=attempts)

    def _safe_speech(self, task) -> str:
        if task.action_type == "last_words":
            return f"我是{self.seat}号，请好人继续盘逻辑、看清票型，找出真正的狼人。"
        return (f"我是{self.seat}号。先把话摆桌上：谁在带节奏、谁的票型对不上，得说清楚。"
                f"我盯的是那些只喊口号不落票的人，别跟我和稀泥。")

    async def correct(self, messages: list[dict], task, deny_reason: str, prev: dict) -> Decision:
        fix = {"role": "user", "content": (
            f"你上一步的动作被内核拒绝：{deny_reason}。请严格按任务要求重新输出合法动作 JSON，"
            f"动作类型必须是 {task.action_type}。")}
        obj, res = await self.llm.chat_json(messages + [fix])
        action = self._normalize(obj, task)
        return Decision(action=action, raw=res.get("content", ""), usage=res.get("usage"),
                        latency=res.get("latency", 0.0), fallback=False, attempts=2)

    def _normalize(self, obj: dict, task) -> dict:
        if not isinstance(obj, dict) or not obj:
            return {}
        obj.setdefault("action", task.action_type)
        return obj

    # ---------- deterministic fallback ----------
    def fallback(self, task, engine) -> dict:
        st = engine.st
        alive = sorted(st.alive)
        at = task.action_type
        others = [s for s in alive if s != self.seat]
        if at == "wolf_kill":
            good = [s for s in alive if engine.role(s) != WEREWOLF]
            pool = good or alive
            return {"action": "wolf_kill", "target": self.rng.choice(pool), "reason": "回退：随机刀"}
        if at == "seer_check":
            checked = {r["target"] for r in st.seer_results}
            pool = [s for s in others if s not in checked] or others
            return {"action": "seer_check", "target": self.rng.choice(pool), "reason": "回退：随机查验"}
        if at == "witch_action":
            save = False
            if st.round == 1 and not st.antidote_used and st.wolf_kill_target:
                save = True  # 首夜救人为稳妥策略
            return {"action": "witch_action", "save": save, "poison": 0, "reason": "回退：按稳健策略用药"}
        if at == "hunter_shot":
            return {"action": "hunter_shot", "target": 0, "reason": "回退：不开枪"}
        if at == "speech":
            tgt = self.rng.choice(others) if others else 0
            return {"action": "speech",
                    "content": f"我{self.seat}号。别绕了，{tgt}号这轮的发言和票都对不上，我第一个盯你。"
                               f"谁能给出明确站边就直说，别和稀泥。"}
        if at == "last_words":
            return {"action": "last_words", "content": f"我是{self.seat}号，请好人继续盘逻辑、找出狼人。"}
        if at == "vote":
            if self.role == WEREWOLF:
                mates = {self.seat} | {s for s in alive if engine.role(s) == WEREWOLF}
                pool = [s for s in alive if s not in mates] or others
            else:
                pool = others
            return {"action": "vote", "target": self.rng.choice(pool), "reason": "回退：随机投票"}
        if at == "runoff_vote":
            cands = [c for c in task.payload.get("candidates", []) if c != self.seat]
            return {"action": "runoff_vote", "target": (self.rng.choice(cands) if cands else 0)}
        if at == "sheriff_signup":
            return {"action": "sheriff_signup", "run": False}
        if at == "sheriff_vote":
            cands = task.payload.get("candidates", [])
            return {"action": "sheriff_vote", "target": (self.rng.choice(cands) if cands else 0)}
        if at == "badge":
            return {"action": "badge", "target": (self.rng.choice(others) if others else 0)}
        return {"action": at}
