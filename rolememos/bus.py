"""Message Bus: 公开 / 阵营 / 个人 频道，只向对应玩家投递私有消息。"""
from __future__ import annotations

from collections import defaultdict

from .events import Event, SOURCE_PRIVATE
from .store import StateStore


class MessageBus:
    def __init__(self, store: StateStore, game_id: str):
        self.store = store
        self.game_id = game_id
        self.deliveries: dict[str, int] = defaultdict(int)
        self.private_delivered = 0
        self.public_published = 0

    def channels_for(self, seat: int, role: str, camp: str) -> set[str]:
        ch = {"public"}
        if camp == "werewolf":
            ch.add("faction:werewolf")
        ch.add(f"seat:{seat}")
        ch.add(f"role:{role}")
        return ch

    def _event_channels(self, ev: Event) -> set[str]:
        scope = ev.visibility.get("scope")
        if scope == "public":
            return {"public"}
        if scope == "faction":
            return {f"faction:{ev.visibility.get('camp')}"}
        if scope == "personal":
            return {f"seat:{s}" for s in ev.visibility.get("seats", [])}
        if scope == "role":
            return {f"role:{r}" for r in ev.visibility.get("roles", [])}
        return set()

    def publish(self, ev: Event) -> set[str]:
        chans = self._event_channels(ev)
        for c in chans:
            self.deliveries[c] += 1
        if "public" in chans:
            self.public_published += 1
        if ev.source == SOURCE_PRIVATE:
            self.private_delivered += len(chans)
        return chans

    def fetch(self, seat: int, role: str, camp: str, since_seq: int = 0) -> list[Event]:
        """按频道订阅拉取该玩家可见的消息（权限在 Event.visible_to 中强制）。"""
        subs = self.channels_for(seat, role, camp)
        out: list[Event] = []
        for ev in self.store.all_events(self.game_id, since_seq):
            if self._event_channels(ev) & subs:
                out.append(ev)
        return out
