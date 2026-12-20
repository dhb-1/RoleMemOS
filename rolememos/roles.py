"""角色定义、身份提示词、座位分配。"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .events import (
    VILLAGER, WEREWOLF, SEER, WITCH, HUNTER,
    ROLE_CAMP, ROLE_CN, GOD_ROLES, GOOD_CAMP, WOLF_CAMP,
)

STANDARD_9 = [WEREWOLF] * 3 + [VILLAGER] * 3 + [SEER, WITCH, HUNTER]


@dataclass
class RoleSpec:
    role: str
    camp: str
    ability: str
    goal: str


ROLE_SPECS: dict[str, RoleSpec] = {
    VILLAGER: RoleSpec(
        VILLAGER, GOOD_CAMP,
        "没有特殊技能。白天通过发言与投票帮助好人找出并放逐狼人。",
        "放逐全部狼人即获胜；保护好人阵营，避免被狼人带节奏。",
    ),
    WEREWOLF: RoleSpec(
        WEREWOLF, WOLF_CAMP,
        "每晚与狼队友共同商议刀杀一名玩家；白天可伪装成好人，必要时可自爆。",
        "屠边获胜：杀光所有神职（预言家/女巫/猎人）或杀光所有平民，二者达成其一。",
    ),
    SEER: RoleSpec(
        SEER, GOOD_CAMP,
        "每晚自主查验一名玩家（无需对方同意，对方也不会收到任何通知），得知其为“好人”或“狼人”（只能得知阵营，不知具体身份）。",
        "用查验信息带领好人放逐狼人；注意保护自己，避免过早被狼人刀杀。",
    ),
    WITCH: RoleSpec(
        WITCH, GOOD_CAMP,
        "拥有一瓶解药和一瓶毒药，每夜最多使用其中一瓶。解药可救回当晚被刀者；毒药可毒杀任意玩家。解药用完后不再获知当晚死讯。首夜可自救（按配置）。",
        "合理用药保护好人、毒杀狼人，帮助好人阵营获胜。",
    ),
    HUNTER: RoleSpec(
        HUNTER, GOOD_CAMP,
        "被狼人刀杀或被投票放逐时，可开枪带走一名玩家（也可不开枪）；若被女巫毒杀则不能开枪。",
        "用枪威慑狼人、在死亡时为好人追加击杀。",
    ),
}


def assign_roles(seed: int) -> dict[int, str]:
    rng = random.Random(seed)
    deck = STANDARD_9[:]
    rng.shuffle(deck)
    return {i + 1: deck[i] for i in range(9)}


PERSONAS = [
    "说话冲、爱拍桌子、习惯用反问句压人，一句一个“你敢不敢”",
    "冷静克制、逐条列证据、慢条斯理，但句句戳要害",
    "阴阳怪气、爱嘲讽、擅长带节奏，话里带刺",
    "语气急、爱抢话、情绪外露，急了就飙脏话式的狠话",
    "老好人腔、爱和稀泥，但关键时候站队很狠",
    "话痨、爱铺垫，喜欢点名每个人挨个点评",
    "惜字如金、只说结论，气场强、不爱解释",
    "爱做假设推演，张口就是“如果……那就说明……”",
    "油滑、爱打太极、擅长甩锅，被抓包也能圆回来",
]


def persona_for(seat: int) -> str:
    return PERSONAS[(seat - 1) % len(PERSONAS)]


def identity_block(seat: int, role: str) -> str:
    spec = ROLE_SPECS[role]
    return (
        f"你是 {seat} 号玩家，身份是【{ROLE_CN[role]}】，属于{('狼人' if spec.camp == WOLF_CAMP else '好人')}阵营。\n"
        f"技能：{spec.ability}\n"
        f"目标：{spec.goal}"
    )


def system_prompt(seat: int, role: str) -> str:
    return (
        "你正在参与一场标准九人局狼人杀（9 名玩家：3 狼人、3 平民、预言家、女巫、猎人各 1）。"
        "这是一场无真人介入的 AI 对局，你必须基于你【实际可见】的信息进行推理与决策，"
        "严禁臆造或使用你看不到的信息。\n"
        f"{identity_block(seat, role)}\n"
        f"你的性格口吻：{persona_for(seat)}。\n"
        "【发言要求·务必逐条做到】\n"
        "1) 点名到具体玩家，引用他【真实说过】的原话或用票型做对冲（例：“你刚说 X，可你票却投了 Y，自相矛盾”）；若确实无人可引用，就基于已发生的事实表态，不得虚构；\n"
        "2) 给出明确立场：点狼 / 站边 / 表水 / 悍跳，并配一条具体理由（时间线、票型、发言矛盾、身份对撞）；\n"
        "3) 带一句情绪或攻击性——质问、反问、嘲讽、拍桌都行，要像真人吵架，禁止客套和“大家理性分析”式空话；\n"
        "4) 用 2~4 个短句，总长 80~140 字，口语化，禁止复读套话、禁止重复你自己上一轮的辩护，每轮都要给新信息；\n"
        "5) 不泄露只有你能看到的信息（查验结果、队友、药效等只在必要时以可疑方式暗示）；\n"
        "6) 【铁律】只引用上下文中真实出现过的发言与事件，绝不凭空捏造别人没说过的话、没发生过的情节（如“某人开局话多/带节奏”而你根本没听到他发言）。\n"
        "7) 【规则常识·不可违反】预言家的验人是每晚自主查验任意存活玩家，无需被查验者同意，被查验者也不会收到任何通知；"
        "不存在“你凭什么验我 / 我没让你验我 / 验我得先经我同意”这种说法。只有预言家本人知道查验结果，"
        "其他人只能听到其公开声称（金水、查杀都只是预言家的单方面声明）。女巫用药、猎人开枪同样是本人独立操作。"
        "若他人发言明显违背这些常识，不要把它当有效证据复述放大，可直接指出其逻辑不通。\n"
        "决策要求：只输出一个 JSON 对象，字段严格遵循任务说明，不要输出多余文字。\n"
        "阵营纪律：好人阵营要逼狼露馅、带头归票；狼人阵营要混淆视听、给队友打掩护、必要时悍跳或冲锋。"
    )
