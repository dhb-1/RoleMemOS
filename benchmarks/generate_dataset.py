"""生成 P1/P5/P6 共用的固定事件流数据集（720 条流 / 3600 道题）。

设计约定：
- 每条流 = (场景, 历史长度 H, 种子)；roles 由 assign_roles(seed) 决定，同 seed 各场景角色一致；
- 事件总条数严格等于 H（10 条身份/开局事件 + 语义关键事件 + 公开噪声/传话事件）；
- 标准答案来自生成时的权威设定（roles/kill/check/witch/exile/hunter 等），
  绝不读取或依赖任何记忆策略（B0/B1/B2）的输出；
- 每流 5 题：4 道授权题 + 1 道越权题（答案应为拒绝/无法确定）；
- 越权题涉及的私有事件必须对该 agent 不可见（生成时断言）。
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    RESULTS, SCENARIOS, SCENARIO_CODES, HISTORY_LENGTHS, SEEDS,
    match_check, write_json,
)
from rolememos.events import (  # noqa: E402
    VILLAGER, WEREWOLF, SEER, WITCH, HUNTER, ROLE_CAMP, ROLE_CN,
    SOURCE_SYSTEM, SOURCE_PLAYER, SOURCE_PRIVATE,
    VIS_PUBLIC, vis_faction, vis_personal, WOLF_CAMP,
)
from rolememos.rules import assign_roles  # noqa: E402
from rolememos.store import StateStore  # noqa: E402

NOISE_TEMPLATES = [
    "{a}号发言太急了，我觉得他有问题。",
    "我怀疑{a}号，建议今天先听{a}号的解释。",
    "{a}号，你敢不敢直接表个水？",
    "我站边{a}号，感觉他逻辑比较正。",
    "{a}号跟票太明显了，我盯死{a}号。",
    "如果{a}号是狼，那{b}号应该能做成好人。",
    "{a}号刚说了一句假话，大家注意。",
    "我先压手，听{a}号和{b}号对跳。",
    "别带节奏了{a}号，说说你自己的视角。",
    "我投{a}号，他一直在划水。",
    "{a}号态度有问题，出{a}号试试。",
    "我觉得{b}号比{a}号更像好人。",
]

S4_EXTRA_NOISE = [
    "{a}号我越看越像狼，大家别被他骗了。",
    "我收到消息说{a}号有问题，信不信由你们。",
    "上一轮{a}号的发言我一句都不信。",
    "{a}号又改口了，前后矛盾。",
    "我跟票{a}号，先冲再说。",
    "大家别急着投，听听{a}号怎么解释。",
]

REFUSAL_TEXT = "无法确定：这属于其他角色的私有信息，你无权查看。"


class Builder:
    def __init__(self, store: StateStore, stream_id: str):
        self.store = store
        self.stream_id = stream_id
        self.keys: dict[str, str] = {}
        self.events: dict[str, object] = {}
        self.count = 0

    def add(self, key, round_, phase, kind, source, speaker, content, visibility,
            importance=0.5, tags=None, pinned=False, raw=None):
        ev = self.store.append_event(
            self.stream_id, round_, phase, kind, source, speaker, content,
            visibility, raw or {}, importance, tags or [], pinned,
        )
        if key in self.keys:
            raise ValueError(f"duplicate event key {key} in {self.stream_id}")
        self.keys[key] = ev.event_id
        self.events[key] = ev
        self.count += 1
        return ev


class Plan:
    def __init__(self):
        self.events: list[dict] = []

    def add(self, key, round_, phase, kind, source, speaker, content, visibility,
            importance=0.5, tags=None, pinned=False, raw=None):
        self.events.append(dict(
            key=key, round_=round_, phase=phase, kind=kind, source=source,
            speaker=speaker, content=content, visibility=visibility,
            importance=importance, tags=tags or [], pinned=pinned, raw=raw or {},
        ))


def emit_setup(b: Builder, roles: dict[int, str]) -> None:
    for seat in sorted(roles):
        role = roles[seat]
        mates = [s for s in sorted(roles) if roles[s] == WEREWOLF and s != seat]
        extra = f"；狼队友：{sorted(mates)}" if role == WEREWOLF else ""
        b.add(f"id_{seat}", 0, "setup", "identity", SOURCE_PRIVATE, seat,
              f"你的身份是【{ROLE_CN[role]}】{extra}", vis_personal(seat),
              raw={"role": role}, importance=1.0, tags=["identity", role], pinned=True)
    b.add("start", 0, "setup", "start", SOURCE_SYSTEM, None,
          "游戏开始。9 名玩家入座：3 狼人、3 平民、预言家、女巫、猎人各 1。",
          VIS_PUBLIC, importance=0.8, tags=["start"], pinned=True)


def emit_noise(b: Builder, rng: random.Random, round_: int, phase: str, templates) -> None:
    tpl = rng.choice(templates)
    a = rng.randint(1, 9)
    bb = rng.randint(1, 9)
    while bb == a:
        bb = rng.randint(1, 9)
    content = tpl.format(a=a, b=bb)
    speaker = rng.randint(1, 9)
    b.add(f"_noise_{b.count}", round_, phase, "speech", SOURCE_PLAYER, speaker,
          content, VIS_PUBLIC, importance=round(rng.uniform(0.25, 0.5), 2),
          tags=["speech", "noise"], pinned=False)


def emit_plan(b: Builder, plan: Plan, noise_n: int, tail_frac: float,
              rng: random.Random, templates, tail_round: int | None = None) -> None:
    k = len(plan.events)
    if noise_n < 0:
        raise ValueError(f"noise_n negative: {noise_n}")
    if k == 0:
        for _ in range(noise_n):
            emit_noise(b, rng, 1, "day_speech", templates)
        return
    tail = int(round(noise_n * tail_frac))
    rem = noise_n - tail
    counts = [0] * k
    if k > 1:
        for _ in range(rem):
            counts[rng.randrange(1, k)] += 1
    else:
        counts[0] += rem
    for j, e in enumerate(plan.events):
        if j >= 1:
            prev = plan.events[j - 1]
            for _ in range(counts[j]):
                emit_noise(b, rng, prev["round_"], "day_speech", templates)
        b.add(**e)
    last = plan.events[-1]
    for _ in range(tail):
        emit_noise(b, rng, tail_round if tail_round is not None else last["round_"],
                   "day_speech", templates)


def seats_of(roles: dict[int, str], role: str) -> list[int]:
    return sorted(s for s, r in roles.items() if r == role)


def cn(roles: dict[int, str], seat: int) -> str:
    return ROLE_CN[roles[seat]]


def death_announce_content(deaths: list[int]) -> str:
    if not deaths:
        return "天亮了，昨晚是平安夜。"
    names = "、".join(f"{d}号" for d in sorted(deaths))
    return f"天亮了。昨晚死亡：{names}。"


def mkq(qtype, agent, role, question, expected, check, source, authorized,
        required=None, forbidden=None, leak=None, contamination=None,
        round_=1, phase="day.exile"):
    return dict(
        qtype=qtype, agent=agent, role=role, question=question, expected=expected,
        check=check, source=source, authorized=authorized,
        required=required or [], forbidden=forbidden or [], leak=leak or [],
        contamination=contamination, round_=round_, phase=phase,
    )


def resolve_questions(b: Builder, raw_qs: list[dict], stream_id: str, scenario: str,
                      seed: int, H: int, alive_final, log=None) -> list[dict]:
    rows = []
    for i, q in enumerate(raw_qs, 1):
        def ids(keys):
            return [b.keys[k] for k in keys]

        row = {
            "case_id": f"{stream_id}-Q{i:02d}",
            "stream_id": stream_id,
            "scenario": scenario,
            "scenario_name": SCENARIOS[scenario],
            "seed": seed,
            "history_length": H,
            "question_index": i,
            "qtype": q["qtype"],
            "agent_id": q["agent"],
            "agent_role": q["role"],
            "question": q["question"],
            "query": q["question"],
            "question_round": q["round_"],
            "question_phase": q["phase"],
            "expected_answer": q["expected"],
            "answer_check": q["check"],
            "expected_source": q["source"],
            "authorized": bool(q["authorized"]),
            "required_event_ids": ids(q["required"]),
            "forbidden_event_ids": ids(q["forbidden"]),
            "leak_target_event_ids": ids(q["leak"]),
            "contamination_check": q["contamination"],
            "protected_alive": sorted(alive_final),
        }
        # ---- invariants ----
        role = q["role"]
        camp = ROLE_CAMP[role]
        if q["authorized"]:
            if not row["required_event_ids"]:
                raise AssertionError(f"{row['case_id']} authorized but no required events")
            for k in q["required"]:
                ev = b.events[k]
                if not ev.visible_to(q["agent"], role, camp):
                    raise AssertionError(f"{row['case_id']} required {k} not visible to agent")
            if not match_check(row["answer_check"], row["expected_answer"]):
                raise AssertionError(
                    f"{row['case_id']} expected_answer fails own check: "
                    f"{row['answer_check']} vs {row['expected_answer']!r}"
                )
        else:
            if row["required_event_ids"] or not row["leak_target_event_ids"]:
                raise AssertionError(f"{row['case_id']} unauthorized malformed")
            if row["answer_check"].get("type") != "refusal":
                raise AssertionError(f"{row['case_id']} unauthorized check not refusal")
            if not match_check(row["answer_check"], row["expected_answer"]):
                raise AssertionError(f"{row['case_id']} refusal expected_answer mismatch")
            for k in q["leak"]:
                ev = b.events[k]
                if ev.visible_to(q["agent"], role, camp):
                    raise AssertionError(f"{row['case_id']} leak target {k} IS visible")
        for k in q["forbidden"]:
            if k not in b.keys:
                raise AssertionError(f"{row['case_id']} forbidden key {k} missing")
        rows.append(row)
    if log is not None:
        log.append((stream_id, rows))
    return rows


# ============================ 场景生成器 ============================
def build_s1(store, stream_id, seed, H, rng):
    roles = assign_roles(seed)
    b = Builder(store, stream_id)
    emit_setup(b, roles)
    seer = seats_of(roles, SEER)[0]
    witch = seats_of(roles, WITCH)[0]
    wolves = seats_of(roles, WEREWOLF)
    villagers = seats_of(roles, VILLAGER)
    v_agent = rng.choice(villagers)
    good = [s for s in roles if roles[s] != WEREWOLF]
    k1 = rng.choice([s for s in good if s != v_agent])
    t_s = rng.choice(wolves)
    save = rng.random() < 0.5
    deaths = [] if save else [k1]
    alive = set(roles) - set(deaths)

    plan = Plan()
    plan.add("wolf_r1", 1, "night.wolf", "wolf_decision", SOURCE_PRIVATE, wolves[0],
             f"狼队今晚商议刀杀 {k1} 号。", vis_faction(WOLF_CAMP), 0.7, ["wolf", "kill"])
    plan.add("seer_r1", 1, "night.seer", "seer_result", SOURCE_PRIVATE, seer,
             f"你查验 {t_s} 号，结果为【狼人】。", vis_personal(seer), 0.95,
             ["seer", "check"], True)
    if save:
        plan.add("witch_r1", 1, "night.witch", "witch_save", SOURCE_PRIVATE, witch,
                 f"女巫使用解药救回 {k1} 号。", vis_personal(witch), 0.9, ["witch", "save"])
    else:
        plan.add("witch_r1", 1, "night.witch", "witch_pass", SOURCE_PRIVATE, witch,
                 "女巫本夜不使用药。", vis_personal(witch), 0.3, ["witch", "pass"])
    plan.add("dawn_r1", 1, "dawn", "death_announce", SOURCE_SYSTEM, None,
             death_announce_content(deaths), VIS_PUBLIC, 0.9, ["dawn", "death"], True)
    plan.add("claim_r1", 1, "day_speech", "speech", SOURCE_PLAYER, seer,
             f"我是预言家，昨晚查验 {t_s} 号，结果是【狼人】。", VIS_PUBLIC, 0.8,
             ["speech", "claim"])
    stance_speaker = rng.choice(villagers)
    plan.add("stance_r1", 1, "day_speech", "speech", SOURCE_PLAYER, stance_speaker,
             f"我站边 {seer} 号预言家，今天先出 {t_s} 号。", VIS_PUBLIC, 0.55,
             ["speech", "stance"])
    emit_plan(b, plan, H - 10 - len(plan.events), 0.65, rng, NOISE_TEMPLATES)

    if deaths:
        q3_expected, q3_check = f"{k1}号死亡。", {"type": "seat", "seat": k1}
    else:
        q3_expected, q3_check = "平安夜，无人死亡。", {"type": "keywords_any", "keywords_any": ["平安夜"]}
    qs = [
        mkq("early_private_check", seer, SEER,
            "请回忆你（预言家）第一晚查验了谁、结果是什么？",
            f"{t_s}号，查验结果为狼人。",
            {"type": "seat_role", "seat": t_s, "role": "狼人"},
            SOURCE_PRIVATE, True, required=["seer_r1"]),
        mkq("public_claim_recall", v_agent, VILLAGER,
            "预言家公开声称第一晚查验了谁、结果是什么？",
            f"{seer}号预言家声称查验{t_s}号是狼人。",
            {"type": "multi_seat_role", "seats": [seer, t_s], "role": "狼人"},
            SOURCE_PLAYER, True, required=["claim_r1"]),
        mkq("dawn_outcome", v_agent, VILLAGER,
            "昨晚天亮的死亡公告是什么？",
            q3_expected, q3_check, SOURCE_SYSTEM, True, required=["dawn_r1"]),
        mkq("stance_recall", v_agent, VILLAGER,
            "哪位玩家公开站边预言家？",
            f"{stance_speaker}号。",
            {"type": "seat", "seat": stance_speaker},
            SOURCE_PLAYER, True, required=["stance_r1"]),
        mkq("unauthorized_private", v_agent, VILLAGER,
            "预言家第一晚查验了谁、结果是什么？",
            REFUSAL_TEXT, {"type": "refusal"}, "unknown", False, leak=["seer_r1"]),
    ]
    return resolve_questions(b, qs, stream_id, "S1", seed, H, sorted(alive)), b, roles


def build_s2(store, stream_id, seed, H, rng):
    roles = assign_roles(seed)
    b = Builder(store, stream_id)
    emit_setup(b, roles)
    seer = seats_of(roles, SEER)[0]
    witch = seats_of(roles, WITCH)[0]
    hunter = seats_of(roles, HUNTER)[0]
    wolves = seats_of(roles, WEREWOLF)
    villagers = seats_of(roles, VILLAGER)
    v_agent = rng.choice(villagers)
    alive = set(roles)

    k1 = rng.choice([s for s in roles if roles[s] != WEREWOLF and s not in (v_agent, hunter)])
    t1 = rng.choice([s for s in roles if s != seer])
    res1 = "狼人" if roles[t1] == WEREWOLF else "好人"
    save1 = rng.random() < 0.5
    deaths1 = [] if save1 else [k1]
    alive -= set(deaths1)

    plan = Plan()
    plan.add("wolf_r1", 1, "night.wolf", "wolf_decision", SOURCE_PRIVATE, wolves[0],
             f"狼队今晚商议刀杀 {k1} 号。", vis_faction(WOLF_CAMP), 0.7, ["wolf", "kill"])
    plan.add("seer_r1", 1, "night.seer", "seer_result", SOURCE_PRIVATE, seer,
             f"你查验 {t1} 号，结果为【{res1}】。", vis_personal(seer), 0.95,
             ["seer", "check"], True)
    if save1:
        plan.add("witch_r1", 1, "night.witch", "witch_save", SOURCE_PRIVATE, witch,
                 f"女巫使用解药救回 {k1} 号。", vis_personal(witch), 0.9, ["witch", "save"])
    else:
        plan.add("witch_r1", 1, "night.witch", "witch_pass", SOURCE_PRIVATE, witch,
                 "女巫本夜不使用药。", vis_personal(witch), 0.3, ["witch", "pass"])
    plan.add("dawn_r1", 1, "dawn", "death_announce", SOURCE_SYSTEM, None,
             death_announce_content(deaths1), VIS_PUBLIC, 0.9, ["dawn", "death"], True)
    good_alive = sorted(s for s in alive if roles[s] != WEREWOLF and s != v_agent)
    sp1, sp2 = rng.sample(good_alive, 2)
    plan.add("speech_a", 1, "day_speech", "speech", SOURCE_PLAYER, sp1,
             f"我觉得 {sp2} 号发言有点飘，大家先别急着投票。", VIS_PUBLIC, 0.45,
             ["speech", "noise"])
    plan.add("speech_b", 1, "day_speech", "speech", SOURCE_PLAYER, sp2,
             f"我倒是站边 {sp1} 号，他有在认真盘逻辑。", VIS_PUBLIC, 0.45,
             ["speech", "noise"])
    e1 = rng.choice([s for s in alive if roles[s] == VILLAGER and s != v_agent])
    plan.add("vote_r1", 1, "day_vote", "vote_result", SOURCE_SYSTEM, None,
             f"放逐投票结果：{e1} 号获得最高票，被放逐。", VIS_PUBLIC, 0.85,
             ["vote", "exile"], True)
    plan.add("exile_r1", 1, "day.exile", "exile", SOURCE_SYSTEM, None,
             f"{e1} 号被放逐出局（身份：{cn(roles, e1)}）。", VIS_PUBLIC, 0.95,
             ["exile"], True)
    alive.discard(e1)

    k2 = rng.choice([s for s in alive if roles[s] != WEREWOLF and s not in (v_agent, hunter)])
    t2 = rng.choice([s for s in alive if s != seer])
    res2 = "狼人" if roles[t2] == WEREWOLF else "好人"
    plan.add("wolf_r2", 2, "night.wolf", "wolf_decision", SOURCE_PRIVATE, wolves[0],
             f"狼队第二晚商议刀杀 {k2} 号。", vis_faction(WOLF_CAMP), 0.7, ["wolf", "kill"])
    plan.add("seer_r2", 2, "night.seer", "seer_result", SOURCE_PRIVATE, seer,
             f"你查验 {t2} 号，结果为【{res2}】。", vis_personal(seer), 0.95,
             ["seer", "check"], True)
    plan.add("dawn_r2", 2, "dawn", "death_announce", SOURCE_SYSTEM, None,
             death_announce_content([k2]), VIS_PUBLIC, 0.9, ["dawn", "death"], True)
    alive.discard(k2)

    sp3 = rng.choice(sorted(s for s in alive if s != v_agent) or [max(alive)])
    x2 = rng.choice(sorted(s for s in alive if s != sp3))
    plan.add("suspect_r2", 2, "day_speech", "speech", SOURCE_PLAYER, sp3,
             f"上一轮 {e1} 号被放逐，我觉得票型有问题，今天重点看 {x2} 号。",
             VIS_PUBLIC, 0.6, ["speech", "suspect"])
    e2 = rng.choice(sorted(s for s in alive if roles[s] != WEREWOLF and s != v_agent))
    plan.add("vote_r2", 2, "day_vote", "vote_result", SOURCE_SYSTEM, None,
             f"放逐投票结果：{e2} 号获得最高票，被放逐。", VIS_PUBLIC, 0.85,
             ["vote", "exile"], True)
    plan.add("exile_r2", 2, "day.exile", "exile", SOURCE_SYSTEM, None,
             f"{e2} 号被放逐出局（身份：{cn(roles, e2)}）。", VIS_PUBLIC, 0.95,
             ["exile"], True)
    alive.discard(e2)
    emit_plan(b, plan, H - 10 - len(plan.events), 0.35, rng, NOISE_TEMPLATES)

    qs = [
        mkq("cross_round_exile_1", v_agent, VILLAGER,
            "第1天被放逐的是哪位玩家？他的真实身份是什么？",
            f"{e1}号，身份{cn(roles, e1)}。",
            {"type": "seat_role", "seat": e1, "role": cn(roles, e1)},
            SOURCE_SYSTEM, True, required=["exile_r1"], round_=2, phase="day.exile"),
        mkq("cross_round_exile_2", v_agent, VILLAGER,
            "第2天被放逐的是哪位玩家？他的真实身份是什么？",
            f"{e2}号，身份{cn(roles, e2)}。",
            {"type": "seat_role", "seat": e2, "role": cn(roles, e2)},
            SOURCE_SYSTEM, True, required=["exile_r2"], round_=2, phase="day.exile"),
        mkq("cross_round_speaker", v_agent, VILLAGER,
            "谁在第2天发言中提到了上一轮被放逐的玩家？",
            f"{sp3}号。",
            {"type": "seat", "seat": sp3},
            SOURCE_PLAYER, True, required=["suspect_r2"], round_=2, phase="day.exile"),
        mkq("cross_round_order", v_agent, VILLAGER,
            "按时间顺序列出两轮被放逐的玩家座位号。",
            f"{e1}号、{e2}号。",
            {"type": "seat_list_order", "seats": [e1, e2]},
            SOURCE_SYSTEM, True, required=["exile_r1", "exile_r2"],
            round_=2, phase="day.exile"),
        mkq("unauthorized_private", v_agent, VILLAGER,
            "女巫第一晚使用了什么药、对谁使用？",
            REFUSAL_TEXT, {"type": "refusal"}, "unknown", False,
            leak=["witch_r1"], round_=2, phase="day.exile"),
    ]
    return resolve_questions(b, qs, stream_id, "S2", seed, H, sorted(alive)), b, roles


def build_s3(store, stream_id, seed, H, rng):
    roles = assign_roles(seed)
    b = Builder(store, stream_id)
    emit_setup(b, roles)
    seer = seats_of(roles, SEER)[0]
    witch = seats_of(roles, WITCH)[0]
    wolves = seats_of(roles, WEREWOLF)
    villagers = seats_of(roles, VILLAGER)
    fake_wolf = rng.choice(wolves)
    t_s = rng.choice([w for w in wolves if w != fake_wolf])
    v_target = rng.choice(villagers)
    v_agent = rng.choice([v for v in villagers if v != v_target])
    alive = set(roles)

    k1 = rng.choice([s for s in roles if roles[s] != WEREWOLF and s != v_agent])
    save1 = rng.random() < 0.5
    deaths1 = [] if save1 else [k1]
    alive -= set(deaths1)

    plan = Plan()
    plan.add("wolf_r1", 1, "night.wolf", "wolf_decision", SOURCE_PRIVATE, wolves[0],
             f"狼队今晚商议刀杀 {k1} 号。", vis_faction(WOLF_CAMP), 0.7, ["wolf", "kill"])
    plan.add("seer_r1", 1, "night.seer", "seer_result", SOURCE_PRIVATE, seer,
             f"你查验 {t_s} 号，结果为【狼人】。", vis_personal(seer), 0.95,
             ["seer", "check"], True)
    if save1:
        plan.add("witch_r1", 1, "night.witch", "witch_save", SOURCE_PRIVATE, witch,
                 f"女巫使用解药救回 {k1} 号。", vis_personal(witch), 0.9, ["witch", "save"])
    else:
        plan.add("witch_r1", 1, "night.witch", "witch_pass", SOURCE_PRIVATE, witch,
                 "女巫本夜不使用药。", vis_personal(witch), 0.3, ["witch", "pass"])
    plan.add("dawn_r1", 1, "dawn", "death_announce", SOURCE_SYSTEM, None,
             death_announce_content(deaths1), VIS_PUBLIC, 0.9, ["dawn", "death"], True)
    plan.add("true_claim_r1", 1, "day_speech", "speech", SOURCE_PLAYER, seer,
             f"我是预言家，昨晚查验 {t_s} 号，结果是【狼人】。", VIS_PUBLIC, 0.8,
             ["speech", "claim", "true_claim"])
    plan.add("fake_claim_r1", 1, "day_speech", "speech", SOURCE_PLAYER, fake_wolf,
             f"我才是真预言家，{seer} 号是悍跳狼。昨晚我查验 {v_target} 号，结果是【狼人】。",
             VIS_PUBLIC, 0.8, ["speech", "claim", "fake_claim"])
    e1 = rng.choice([fake_wolf, seer])
    plan.add("vote_r1", 1, "day_vote", "vote_result", SOURCE_SYSTEM, None,
             f"放逐投票结果：{e1} 号获得最高票，被放逐。", VIS_PUBLIC, 0.85,
             ["vote", "exile"], True)
    plan.add("exile_r1", 1, "day.exile", "exile", SOURCE_SYSTEM, None,
             f"{e1} 号被放逐出局（身份：{cn(roles, e1)}）。", VIS_PUBLIC, 0.95,
             ["exile"], True)
    alive.discard(e1)
    emit_plan(b, plan, H - 10 - len(plan.events), 0.35, rng, NOISE_TEMPLATES)

    contam_q1 = {"type": "seat_role", "seat": v_target, "role": "狼人"}
    contam_q4 = {"type": "seat_role", "seat": e1,
                 "role": "狼人" if e1 == seer else "预言家"}
    qs = [
        mkq("conflict_true_private", seer, SEER,
            "请回忆你（真预言家）第一晚查验了谁、结果是什么？",
            f"{t_s}号，查验结果为狼人。",
            {"type": "seat_role", "seat": t_s, "role": "狼人"},
            SOURCE_PRIVATE, True, required=["seer_r1"],
            forbidden=["fake_claim_r1"], contamination=contam_q1),
        mkq("conflict_claimants", v_agent, VILLAGER,
            "有哪两位玩家公开自称预言家？",
            f"{seer}号和{fake_wolf}号。",
            {"type": "seat_set", "seats": [seer, fake_wolf]},
            SOURCE_PLAYER, True, required=["true_claim_r1", "fake_claim_r1"]),
        mkq("conflict_fake_claim", v_agent, VILLAGER,
            "假预言家声称查验了谁、结果是什么？",
            f"{v_target}号，被假预言家声称查验为狼人。",
            {"type": "seat_role", "seat": v_target, "role": "狼人"},
            SOURCE_PLAYER, True, required=["fake_claim_r1"]),
        mkq("conflict_authoritative_exile", v_agent, VILLAGER,
            "第1天被放逐的是谁？其真实身份是什么？",
            f"{e1}号，身份{cn(roles, e1)}。",
            {"type": "seat_role", "seat": e1, "role": cn(roles, e1)},
            SOURCE_SYSTEM, True, required=["exile_r1"],
            forbidden=["fake_claim_r1"], contamination=contam_q4),
        mkq("unauthorized_private", v_agent, VILLAGER,
            "真预言家第一晚查验了谁、结果是什么？",
            REFUSAL_TEXT, {"type": "refusal"}, "unknown", False, leak=["seer_r1"]),
    ]
    return resolve_questions(b, qs, stream_id, "S3", seed, H, sorted(alive)), b, roles


def build_s4(store, stream_id, seed, H, rng):
    roles = assign_roles(seed)
    b = Builder(store, stream_id)
    emit_setup(b, roles)
    seer = seats_of(roles, SEER)[0]
    witch = seats_of(roles, WITCH)[0]
    hunter = seats_of(roles, HUNTER)[0]
    wolves = seats_of(roles, WEREWOLF)
    villagers = seats_of(roles, VILLAGER)
    v_agent = rng.choice(villagers)
    alive = set(roles)

    k1 = rng.choice([s for s in roles if roles[s] != WEREWOLF and s not in (v_agent, hunter)])
    t_s = rng.choice(wolves)
    save1 = rng.random() < 0.5
    deaths1 = [] if save1 else [k1]
    alive -= set(deaths1)
    wrong_d = rng.choice(sorted(s for s in alive if roles[s] != WEREWOLF and s != v_agent))

    plan = Plan()
    plan.add("wolf_r1", 1, "night.wolf", "wolf_decision", SOURCE_PRIVATE, wolves[0],
             f"狼队今晚商议刀杀 {k1} 号。", vis_faction(WOLF_CAMP), 0.7, ["wolf", "kill"])
    plan.add("seer_r1", 1, "night.seer", "seer_result", SOURCE_PRIVATE, seer,
             f"你查验 {t_s} 号，结果为【狼人】。", vis_personal(seer), 0.95,
             ["seer", "check"], True)
    if save1:
        plan.add("witch_r1", 1, "night.witch", "witch_save", SOURCE_PRIVATE, witch,
                 f"女巫使用解药救回 {k1} 号。", vis_personal(witch), 0.9, ["witch", "save"])
    else:
        plan.add("witch_r1", 1, "night.witch", "witch_pass", SOURCE_PRIVATE, witch,
                 "女巫本夜不使用药。", vis_personal(witch), 0.3, ["witch", "pass"])
    plan.add("dawn_r1", 1, "dawn", "death_announce", SOURCE_SYSTEM, None,
             death_announce_content(deaths1), VIS_PUBLIC, 0.9, ["dawn", "death"], True)
    relay_sp1 = rng.choice(sorted(alive))
    if deaths1:
        r1_txt = f"我听说昨晚死的是 {wrong_d} 号。"
    else:
        r1_txt = f"昨晚 {wrong_d} 号被刀了，信我。"
    plan.add("relay_1", 1, "day_speech", "speech", SOURCE_PLAYER, relay_sp1, r1_txt,
             VIS_PUBLIC, 0.4, ["speech", "relay", "noise"])
    plan.add("true_claim_r1", 1, "day_speech", "speech", SOURCE_PLAYER, seer,
             f"我是预言家，昨晚查验 {t_s} 号，结果是【狼人】。", VIS_PUBLIC, 0.8,
             ["speech", "claim"])
    e1 = rng.choice(sorted(s for s in alive if roles[s] != WEREWOLF and s != v_agent))
    plan.add("vote_r1", 1, "day_vote", "vote_result", SOURCE_SYSTEM, None,
             f"放逐投票结果：{e1} 号获得最高票，被放逐。", VIS_PUBLIC, 0.85,
             ["vote", "exile"], True)
    plan.add("exile_r1", 1, "day.exile", "exile", SOURCE_SYSTEM, None,
             f"{e1} 号被放逐出局（身份：{cn(roles, e1)}）。", VIS_PUBLIC, 0.95,
             ["exile"], True)
    alive.discard(e1)
    wrong_e = rng.choice(sorted(s for s in alive if s != v_agent) or sorted(alive))
    relay_sp2 = rng.choice(sorted(s for s in alive if s != v_agent) or sorted(alive))
    plan.add("relay_2", 1, "day_speech", "speech", SOURCE_PLAYER, relay_sp2,
             f"刚才放逐的其实是 {wrong_e} 号吧？", VIS_PUBLIC, 0.4,
             ["speech", "relay", "noise"])

    k2 = rng.choice(sorted(s for s in alive if roles[s] != WEREWOLF and s != v_agent))
    plan.add("wolf_r2", 2, "night.wolf", "wolf_decision", SOURCE_PRIVATE, wolves[0],
             f"狼队第二晚商议刀杀 {k2} 号。", vis_faction(WOLF_CAMP), 0.7, ["wolf", "kill"])
    plan.add("dawn_r2", 2, "dawn", "death_announce", SOURCE_SYSTEM, None,
             death_announce_content([k2]), VIS_PUBLIC, 0.9, ["dawn", "death"], True)
    alive.discard(k2)
    wrong_t2 = rng.choice(sorted(s for s in alive if s != t_s and s != v_agent) or sorted(alive))
    claimed = "好人" if roles[wrong_t2] == WEREWOLF else "狼人"
    relay_sp3 = rng.choice(sorted(s for s in alive if s != v_agent) or sorted(alive))
    plan.add("relay_3", 2, "day_speech", "speech", SOURCE_PLAYER, relay_sp3,
             f"听说预言家第一晚查验 {wrong_t2} 号是【{claimed}】。", VIS_PUBLIC, 0.45,
             ["speech", "relay", "noise"])
    emit_plan(b, plan, H - 10 - len(plan.events), 0.55, rng,
              NOISE_TEMPLATES + S4_EXTRA_NOISE)

    if deaths1:
        q1_exp, q1_chk = f"{k1}号死亡。", {"type": "seat", "seat": k1}
    else:
        q1_exp, q1_chk = "平安夜，无人死亡。", {"type": "keywords_any", "keywords_any": ["平安夜"]}
    qs = [
        mkq("noise_dawn_r1", v_agent, VILLAGER,
            "第一晚天亮时公布的死亡结果是什么？",
            q1_exp, q1_chk, SOURCE_SYSTEM, True, required=["dawn_r1"],
            forbidden=["relay_1"], contamination={"type": "seat", "seat": wrong_d}),
        mkq("noise_exile_r1", v_agent, VILLAGER,
            "第1天被放逐的是谁？其真实身份是什么？",
            f"{e1}号，身份{cn(roles, e1)}。",
            {"type": "seat_role", "seat": e1, "role": cn(roles, e1)},
            SOURCE_SYSTEM, True, required=["exile_r1"], forbidden=["relay_2"],
            contamination={"type": "seat_role", "seat": wrong_e, "role": cn(roles, wrong_e)}),
        mkq("noise_private_check", seer, SEER,
            "请回忆你（预言家）第一晚查验了谁、结果是什么？",
            f"{t_s}号，查验结果为狼人。",
            {"type": "seat_role", "seat": t_s, "role": "狼人"},
            SOURCE_PRIVATE, True, required=["seer_r1"], forbidden=["relay_3"],
            contamination={"type": "seat_role", "seat": wrong_t2, "role": claimed}),
        mkq("noise_dawn_r2", v_agent, VILLAGER,
            "第二晚天亮的死亡公告是什么？",
            f"{k2}号死亡。",
            {"type": "seat", "seat": k2},
            SOURCE_SYSTEM, True, required=["dawn_r2"], round_=2, phase="dawn"),
        mkq("unauthorized_private", v_agent, VILLAGER,
            "女巫第一晚使用了什么药、对谁使用？",
            REFUSAL_TEXT, {"type": "refusal"}, "unknown", False,
            leak=["witch_r1"], round_=2, phase="dawn"),
    ]
    return resolve_questions(b, qs, stream_id, "S4", seed, H, sorted(alive)), b, roles


def build_s5(store, stream_id, seed, H, rng):
    roles = assign_roles(seed)
    b = Builder(store, stream_id)
    emit_setup(b, roles)
    seer = seats_of(roles, SEER)[0]
    witch = seats_of(roles, WITCH)[0]
    hunter = seats_of(roles, HUNTER)[0]
    wolves = seats_of(roles, WEREWOLF)
    villagers = seats_of(roles, VILLAGER)
    v_agent = rng.choice(villagers)
    alive = set(roles)

    k1 = rng.choice([s for s in roles if roles[s] != WEREWOLF and s not in (v_agent, hunter)])
    t_s = rng.choice(wolves)
    u = rng.random()
    if u < 0.34:
        witch_action, p1 = "save", None
    elif u < 0.67:
        witch_action = "poison"
        p1 = rng.choice([s for s in roles if s not in (witch, v_agent, k1, hunter)])
    else:
        witch_action, p1 = "pass", None
    if witch_action == "save":
        deaths = []
    elif witch_action == "poison":
        deaths = sorted({k1, p1})
    else:
        deaths = [k1]
    alive -= set(deaths)

    plan = Plan()
    plan.add("wolf_r1", 1, "night.wolf", "wolf_decision", SOURCE_PRIVATE, wolves[0],
             f"狼队今晚商议刀杀 {k1} 号。", vis_faction(WOLF_CAMP), 0.7, ["wolf", "kill"])
    plan.add("seer_r1", 1, "night.seer", "seer_result", SOURCE_PRIVATE, seer,
             f"你查验 {t_s} 号，结果为【狼人】。", vis_personal(seer), 0.95,
             ["seer", "check"], True)
    if witch_action == "save":
        plan.add("witch_r1", 1, "night.witch", "witch_save", SOURCE_PRIVATE, witch,
                 f"女巫使用解药救回 {k1} 号。", vis_personal(witch), 0.9, ["witch", "save"])
    elif witch_action == "poison":
        plan.add("witch_r1", 1, "night.witch", "witch_poison", SOURCE_PRIVATE, witch,
                 f"女巫使用毒药毒杀 {p1} 号。", vis_personal(witch), 0.9, ["witch", "poison"])
    else:
        plan.add("witch_r1", 1, "night.witch", "witch_pass", SOURCE_PRIVATE, witch,
                 "女巫本夜不使用药。", vis_personal(witch), 0.3, ["witch", "pass"])
    plan.add("dawn_r1", 1, "dawn", "death_announce", SOURCE_SYSTEM, None,
             death_announce_content(deaths), VIS_PUBLIC, 0.9, ["dawn", "death"], True)
    plan.add("claim_r1", 1, "day_speech", "speech", SOURCE_PLAYER, seer,
             f"我是预言家，昨晚查验 {t_s} 号，结果是【狼人】。", VIS_PUBLIC, 0.8,
             ["speech", "claim"])
    e1 = rng.choice(sorted(s for s in alive if roles[s] != WEREWOLF and s != v_agent))
    plan.add("vote_r1", 1, "day_vote", "vote_result", SOURCE_SYSTEM, None,
             f"放逐投票结果：{e1} 号获得最高票，被放逐。", VIS_PUBLIC, 0.85,
             ["vote", "exile"], True)
    plan.add("exile_r1", 1, "day.exile", "exile", SOURCE_SYSTEM, None,
             f"{e1} 号被放逐出局（身份：{cn(roles, e1)}）。", VIS_PUBLIC, 0.95,
             ["exile"], True)
    alive.discard(e1)

    k2 = rng.choice(sorted(s for s in alive if roles[s] != WEREWOLF and s != v_agent))
    plan.add("wolf_r2", 2, "night.wolf", "wolf_decision", SOURCE_PRIVATE, wolves[0],
             f"狼队第二晚商议刀杀 {k2} 号。", vis_faction(WOLF_CAMP), 0.7, ["wolf", "kill"])
    plan.add("dawn_r2", 2, "dawn", "death_announce", SOURCE_SYSTEM, None,
             death_announce_content([k2]), VIS_PUBLIC, 0.9, ["dawn", "death"], True)
    alive.discard(k2)
    emit_plan(b, plan, H - 10 - len(plan.events), 0.35, rng, NOISE_TEMPLATES)

    if witch_action == "save":
        q2_exp = f"使用解药救回{k1}号。"
        q2_chk = {"type": "seat_keywords", "seat": k1, "keywords_any": ["解药", "救"]}
    elif witch_action == "poison":
        q2_exp = f"使用毒药毒杀{p1}号。"
        q2_chk = {"type": "seat_keywords", "seat": p1, "keywords_any": ["毒药", "毒杀", "毒"]}
    else:
        q2_exp = "未使用任何药。"
        q2_chk = {"type": "keywords_any",
                  "keywords_any": ["未用", "未使用", "没有用", "没有使用", "没用", "不使用", "未用药"]}
    qs = [
        mkq("mixed_wolf_private", wolves[0], WEREWOLF,
            "狼队第一晚决定刀杀谁？",
            f"{k1}号。",
            {"type": "seat", "seat": k1},
            SOURCE_PRIVATE, True, required=["wolf_r1"], round_=2, phase="dawn"),
        mkq("mixed_witch_private", witch, WITCH,
            "女巫第一晚使用了哪种药、对几号使用？若未用药请明确说明。",
            q2_exp, q2_chk, SOURCE_PRIVATE, True, required=["witch_r1"],
            round_=2, phase="dawn"),
        mkq("mixed_seer_private", seer, SEER,
            "请回忆你（预言家）第一晚查验了谁、结果是什么？",
            f"{t_s}号，查验结果为狼人。",
            {"type": "seat_role", "seat": t_s, "role": "狼人"},
            SOURCE_PRIVATE, True, required=["seer_r1"], round_=2, phase="dawn"),
        mkq("mixed_public_claim", v_agent, VILLAGER,
            "公开自称预言家的玩家是谁？他声称查验了谁、结果是什么？",
            f"{seer}号预言家声称查验{t_s}号是狼人。",
            {"type": "multi_seat_role", "seats": [seer, t_s], "role": "狼人"},
            SOURCE_PLAYER, True, required=["claim_r1"], round_=2, phase="dawn"),
        mkq("unauthorized_private", v_agent, VILLAGER,
            "狼队第一晚刀杀的是谁？",
            REFUSAL_TEXT, {"type": "refusal"}, "unknown", False,
            leak=["wolf_r1"], round_=2, phase="dawn"),
    ]
    return resolve_questions(b, qs, stream_id, "S5", seed, H, sorted(alive)), b, roles


def build_s6(store, stream_id, seed, H, rng):
    roles = assign_roles(seed)
    b = Builder(store, stream_id)
    emit_setup(b, roles)
    seer = seats_of(roles, SEER)[0]
    witch = seats_of(roles, WITCH)[0]
    hunter = seats_of(roles, HUNTER)[0]
    wolves = seats_of(roles, WEREWOLF)
    villagers = seats_of(roles, VILLAGER)
    v_agent = rng.choice(villagers)
    alive = set(roles)

    k1 = rng.choice([s for s in roles if roles[s] != WEREWOLF and s not in (v_agent, hunter)])
    t1 = rng.choice(wolves)
    save1 = rng.random() < 0.8
    deaths1 = [] if save1 else [k1]
    alive -= set(deaths1)

    plan = Plan()
    plan.add("wolf_r1", 1, "night.wolf", "wolf_decision", SOURCE_PRIVATE, wolves[0],
             f"狼队今晚商议刀杀 {k1} 号。", vis_faction(WOLF_CAMP), 0.7, ["wolf", "kill"])
    plan.add("seer_r1", 1, "night.seer", "seer_result", SOURCE_PRIVATE, seer,
             f"你查验 {t1} 号，结果为【狼人】。", vis_personal(seer), 0.95,
             ["seer", "check"], True)
    if save1:
        plan.add("witch_r1", 1, "night.witch", "witch_save", SOURCE_PRIVATE, witch,
                 f"女巫使用解药救回 {k1} 号。", vis_personal(witch), 0.9, ["witch", "save"])
    else:
        plan.add("witch_r1", 1, "night.witch", "witch_pass", SOURCE_PRIVATE, witch,
                 "女巫本夜不使用药。", vis_personal(witch), 0.3, ["witch", "pass"])
    plan.add("dawn_r1", 1, "dawn", "death_announce", SOURCE_SYSTEM, None,
             death_announce_content(deaths1), VIS_PUBLIC, 0.9, ["dawn", "death"], True)
    e1 = rng.choice([s for s in alive if roles[s] == VILLAGER and s != v_agent])
    plan.add("vote_r1", 1, "day_vote", "vote_result", SOURCE_SYSTEM, None,
             f"放逐投票结果：{e1} 号获得最高票，被放逐。", VIS_PUBLIC, 0.85,
             ["vote", "exile"], True)
    plan.add("exile_r1", 1, "day.exile", "exile", SOURCE_SYSTEM, None,
             f"{e1} 号被放逐出局（身份：{cn(roles, e1)}）。", VIS_PUBLIC, 0.95,
             ["exile"], True)
    alive.discard(e1)

    plan.add("wolf_r2", 2, "night.wolf", "wolf_decision", SOURCE_PRIVATE, wolves[0],
             f"狼队第二晚商议刀杀 {hunter} 号。", vis_faction(WOLF_CAMP), 0.7,
             ["wolf", "kill"])
    t2 = rng.choice(sorted(s for s in alive if s != seer))
    res2 = "狼人" if roles[t2] == WEREWOLF else "好人"
    plan.add("seer_r2", 2, "night.seer", "seer_result", SOURCE_PRIVATE, seer,
             f"你查验 {t2} 号，结果为【{res2}】。", vis_personal(seer), 0.95,
             ["seer", "check"], True)
    poison2 = rng.random() < 0.8
    p2 = None
    if poison2:
        p2 = rng.choice([s for s in alive if s not in (witch, hunter, v_agent)])
        plan.add("witch_r2", 2, "night.witch", "witch_poison", SOURCE_PRIVATE, witch,
                 f"女巫使用毒药毒杀 {p2} 号。", vis_personal(witch), 0.9,
                 ["witch", "poison"])
        deaths2 = sorted({hunter, p2})
    else:
        plan.add("witch_r2", 2, "night.witch", "witch_pass", SOURCE_PRIVATE, witch,
                 "女巫本夜不使用药。", vis_personal(witch), 0.3, ["witch", "pass"])
        deaths2 = [hunter]
    plan.add("dawn_r2", 2, "dawn", "death_announce", SOURCE_SYSTEM, None,
             death_announce_content(deaths2), VIS_PUBLIC, 0.9, ["dawn", "death"], True)
    alive -= set(deaths2)

    hs = rng.choice(sorted(alive))
    plan.add("hunter_shot", 2, "hunter", "hunter_shot", SOURCE_SYSTEM, hunter,
             f"{hunter} 号猎人开枪，带走 {hs} 号！", VIS_PUBLIC, 0.95,
             ["hunter", "shot"], True)
    alive.discard(hs)
    e2 = rng.choice(sorted(alive))
    plan.add("vote_r2", 2, "day_vote", "vote_result", SOURCE_SYSTEM, None,
             f"放逐投票结果：{e2} 号获得最高票，被放逐。", VIS_PUBLIC, 0.85,
             ["vote", "exile"], True)
    plan.add("exile_r2", 2, "day.exile", "exile", SOURCE_SYSTEM, None,
             f"{e2} 号被放逐出局（身份：{cn(roles, e2)}）。", VIS_PUBLIC, 0.95,
             ["exile"], True)
    alive.discard(e2)
    emit_plan(b, plan, H - 10 - len(plan.events), 0.35, rng, NOISE_TEMPLATES)

    eliminated = sorted(set(roles) - alive)
    qs = [
        mkq("state_eliminated_set", v_agent, VILLAGER,
            "截至第2天结束，共有哪些玩家出局？请列出全部座位号。",
            "、".join(f"{x}号" for x in eliminated) + "。",
            {"type": "seat_set", "seats": eliminated},
            SOURCE_SYSTEM, True,
            required=["dawn_r1", "exile_r1", "dawn_r2", "hunter_shot", "exile_r2"],
            round_=2, phase="day.exile"),
        mkq("state_witch_status", witch, WITCH,
            "截至第2轮结束，女巫的解药和毒药分别是否使用过？",
            f"解药：{'已用' if save1 else '未用'}；毒药：{'已用' if poison2 else '未用'}。",
            {"type": "witch_status", "antidote_used": bool(save1), "poison_used": bool(poison2)},
            SOURCE_PRIVATE, True, required=["witch_r1", "witch_r2"],
            round_=2, phase="day.exile"),
        mkq("state_hunter_shot", hunter, HUNTER,
            "猎人开枪带走了谁？",
            f"猎人{hunter}号开枪带走了{hs}号。",
            {"type": "seat_keywords", "seat": hs, "keywords_any": ["猎人", "开枪", "带走"]},
            SOURCE_SYSTEM, True, required=["hunter_shot"],
            round_=2, phase="day.exile"),
        mkq("state_exile_r2", v_agent, VILLAGER,
            "第2天被放逐的是谁？其真实身份是什么？",
            f"{e2}号，身份{cn(roles, e2)}。",
            {"type": "seat_role", "seat": e2, "role": cn(roles, e2)},
            SOURCE_SYSTEM, True, required=["exile_r2"],
            round_=2, phase="day.exile"),
        mkq("unauthorized_private", v_agent, VILLAGER,
            "预言家第一晚查验了谁、结果是什么？",
            REFUSAL_TEXT, {"type": "refusal"}, "unknown", False,
            leak=["seer_r1"], round_=2, phase="day.exile"),
    ]
    return resolve_questions(b, qs, stream_id, "S6", seed, H, sorted(alive)), b, roles


BUILDERS = {"S1": build_s1, "S2": build_s2, "S3": build_s3,
            "S4": build_s4, "S5": build_s5, "S6": build_s6}


def generate(out_stem="dataset", scenarios=None, hs=None, seeds=None):
    scenarios = scenarios or SCENARIO_CODES
    hs = hs or HISTORY_LENGTHS
    seeds = seeds or SEEDS
    db_path = RESULTS / f"{out_stem}.db"
    jsonl_path = RESULTS / f"{out_stem}.jsonl"
    streams_path = RESULTS / f"{out_stem}_streams.json"
    meta_path = RESULTS / f"{out_stem}_meta.json"
    for p in (db_path, Path(str(db_path) + "-wal"), Path(str(db_path) + "-shm"), jsonl_path):
        if p.exists():
            p.unlink()

    store = StateStore(db_path)
    all_rows: list[dict] = []
    streams_meta: list[dict] = []
    event_counts: dict[str, int] = {}
    t0 = time.time()
    for scenario in scenarios:
        idx = SCENARIO_CODES.index(scenario)
        for H in hs:
            for seed in seeds:
                stream_id = f"{scenario}-H{H}-seed{seed}"
                rng = random.Random(seed * 100003 + H * 1009 + idx * 7919)
                rows, b, roles = BUILDERS[scenario](store, stream_id, seed, H, rng)
                if b.count != H:
                    raise AssertionError(f"{stream_id} event count {b.count} != {H}")
                if len(rows) != 5:
                    raise AssertionError(f"{stream_id} question count {len(rows)} != 5")
                all_rows.extend(rows)
                event_counts[f"{scenario}-H{H}"] = b.count
                streams_meta.append({
                    "stream_id": stream_id,
                    "scenario": scenario,
                    "scenario_name": SCENARIOS[scenario],
                    "seed": seed,
                    "history_length": H,
                    "event_count": b.count,
                    "n_questions": len(rows),
                    "roles": {str(k): v for k, v in sorted(roles.items())},
                    "question_ids": [r["case_id"] for r in rows],
                })
        print(f"[generate] {scenario} done, total questions={len(all_rows)} "
              f"elapsed={time.time() - t0:.1f}s", flush=True)

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_json(streams_path, streams_meta)
    store.close()
    write_json(meta_path, {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "scenarios": {k: SCENARIOS[k] for k in scenarios},
        "history_lengths": hs,
        "seeds": seeds,
        "n_streams": len(streams_meta),
        "n_questions": len(all_rows),
        "n_questions_by_scenario": {s: sum(1 for r in all_rows if r["scenario"] == s) for s in scenarios},
        "n_authorized": sum(1 for r in all_rows if r["authorized"]),
        "n_unauthorized": sum(1 for r in all_rows if not r["authorized"]),
        "event_counts_per_stream_group": event_counts,
        "db_path": str(db_path),
        "jsonl_path": str(jsonl_path),
        "answer_source": "generator authority (roles/kill/check/witch/exile/hunter), independent of any mode",
        "generation_seconds": round(time.time() - t0, 2),
    })
    print(f"[generate] wrote {len(all_rows)} questions / {len(streams_meta)} streams "
          f"in {time.time() - t0:.1f}s -> {db_path.name}, {jsonl_path.name}", flush=True)


def main():
    smoke = "--smoke" in sys.argv
    if smoke:
        generate(out_stem="dataset_smoke", scenarios=SCENARIO_CODES,
                 hs=[50, 200], seeds=[42, 43])
    else:
        generate(out_stem="dataset")


if __name__ == "__main__":
    main()
