"""事件模型：来源感知、可见范围、可审计。"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field, asdict

# 角色
VILLAGER = "villager"
WEREWOLF = "werewolf"
SEER = "seer"
WITCH = "witch"
HUNTER = "hunter"

GOD_ROLES = {SEER, WITCH, HUNTER}
WOLF_CAMP = "werewolf"
GOOD_CAMP = "good"

ROLE_CAMP = {
    VILLAGER: GOOD_CAMP,
    WEREWOLF: WOLF_CAMP,
    SEER: GOOD_CAMP,
    WITCH: GOOD_CAMP,
    HUNTER: GOOD_CAMP,
}

ROLE_CN = {
    VILLAGER: "平民",
    WEREWOLF: "狼人",
    SEER: "预言家",
    WITCH: "女巫",
    HUNTER: "猎人",
}

# 事件来源
SOURCE_SYSTEM = "system_fact"      # 系统事实（死亡、票型、裁决）
SOURCE_PLAYER = "player_claim"     # 玩家声明（发言、自称）
SOURCE_PRIVATE = "private_obs"     # 私有观察（查验、用药、狼队信息）

# 可见范围
VIS_PUBLIC = {"scope": "public"}
VIS_DEAD = {"scope": "dead"}


def vis_faction(camp: str) -> dict:
    return {"scope": "faction", "camp": camp}


def vis_personal(*seats: int) -> dict:
    return {"scope": "personal", "seats": list(seats)}


def vis_role(*roles: str) -> dict:
    return {"scope": "role", "roles": list(roles)}


@dataclass
class Event:
    event_id: str
    game_id: str
    seq: int
    round: int
    phase: str
    kind: str
    source: str
    speaker: int | None
    content: str
    visibility: dict
    raw: dict = field(default_factory=dict)
    importance: float = 0.5
    tags: list[str] = field(default_factory=list)
    pinned: bool = False
    created: float = field(default_factory=time.time)

    def visible_to(self, seat: int, role: str, camp: str) -> bool:
        scope = self.visibility.get("scope", "public")
        if scope == "public":
            return True
        if scope == "faction":
            return camp == self.visibility.get("camp")
        if scope == "personal":
            return seat in self.visibility.get("seats", [])
        if scope == "role":
            return role in self.visibility.get("roles", [])
        return False

    def channel(self) -> str:
        scope = self.visibility.get("scope", "public")
        if scope == "public":
            return "public"
        if scope == "faction":
            return f"faction:{self.visibility.get('camp')}"
        if scope == "personal":
            seats = self.visibility.get("seats", [])
            return f"seat:{seats[0]}" if len(seats) == 1 else "seat:multi"
        if scope == "role":
            roles = self.visibility.get("roles", [])
            return f"role:{roles[0]}" if len(roles) == 1 else "role:multi"
        return "unknown"

    def to_row(self) -> dict:
        import json

        return {
            "event_id": self.event_id,
            "game_id": self.game_id,
            "seq": self.seq,
            "round": self.round,
            "phase": self.phase,
            "kind": self.kind,
            "source": self.source,
            "speaker": self.speaker,
            "content": self.content,
            "visibility": json.dumps(self.visibility, ensure_ascii=False),
            "raw": json.dumps(self.raw, ensure_ascii=False),
            "importance": self.importance,
            "tags": json.dumps(self.tags, ensure_ascii=False),
            "pinned": int(self.pinned),
            "created": self.created,
        }

    @staticmethod
    def from_row(row: dict) -> "Event":
        import json

        return Event(
            event_id=row["event_id"],
            game_id=row["game_id"],
            seq=row["seq"],
            round=row["round"],
            phase=row["phase"],
            kind=row["kind"],
            source=row["source"],
            speaker=row["speaker"],
            content=row["content"],
            visibility=json.loads(row["visibility"]),
            raw=json.loads(row["raw"]),
            importance=row["importance"],
            tags=json.loads(row["tags"]),
            pinned=bool(row["pinned"]),
            created=row["created"],
        )

    def render(self) -> str:
        """渲染为可读记忆条目，带来源标注。"""
        src = {
            SOURCE_SYSTEM: "系统事实",
            SOURCE_PLAYER: "玩家声明",
            SOURCE_PRIVATE: "私有观察",
        }.get(self.source, self.source)
        who = f"{self.speaker}号" if self.speaker else "系统"
        tag = f"#{self.event_id[-6:]}"
        return f"[R{self.round}/{self.phase}|{src}|{who}|{tag}] {self.content}"


def new_event(game_id: str, seq: int, round_: int, phase: str, kind: str,
              source: str, speaker: int | None, content: str, visibility: dict,
              raw: dict | None = None, importance: float = 0.5,
              tags: list[str] | None = None, pinned: bool = False) -> Event:
    return Event(
        event_id=uuid.uuid4().hex,
        game_id=game_id,
        seq=seq,
        round=round_,
        phase=phase,
        kind=kind,
        source=source,
        speaker=speaker,
        content=content,
        visibility=visibility,
        raw=raw or {},
        importance=importance,
        tags=tags or [],
        pinned=pinned,
    )
