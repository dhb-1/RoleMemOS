"""九人局狼人杀规则引擎（真实状态机）。

配置：3 狼人 + 3 平民 + 预言家 + 女巫 + 猎人。
胜负：屠边。狼人杀光全部神职或全部平民即胜；好人放逐全部狼人即胜；
同夜同时满足时按“狼刀优先”判狼人胜。

本模块只负责权威状态与结算；调度/上下文/权限由内核负责。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

from .events import (
    Event, WEREWOLF, VILLAGER, SEER, WITCH, HUNTER, GOD_ROLES,
    GOOD_CAMP, WOLF_CAMP, ROLE_CAMP, ROLE_CN,
    SOURCE_SYSTEM, SOURCE_PLAYER, SOURCE_PRIVATE,
    VIS_PUBLIC, vis_faction, vis_personal,
)
from .config import RuleConfig
from .roles import assign_roles


@dataclass
class GameState:
    game_id: str
    roles: dict[int, str] = field(default_factory=dict)
    alive: list[int] = field(default_factory=list)
    round: int = 0
    phase: str = "setup"
    sheriff: int | None = None
    sheriff_enabled: bool = False
    # night
    wolf_kill_target: int | None = None
    wolf_kill_done: bool = False
    seer_results: list[dict] = field(default_factory=list)
    antidote_used: bool = False
    poison_used: bool = False
    save_target: int | None = None
    poison_target: int | None = None
    witch_acted: bool = False
    # pending / resolution
    pending_deaths: list[dict] = field(default_factory=list)  # {seat, cause}
    night_deaths: list[int] = field(default_factory=list)
    # day
    votes: dict[int, int] = field(default_factory=dict)
    runoff: dict[int, int] = field(default_factory=dict)
    day_terminated: bool = False
    speech_order: list[int] = field(default_factory=list)
    # hunter
    hunter_can_shoot: bool = False
    hunter_shot_done: bool = False
    # sheriff election
    sheriff_candidates: list[int] = field(default_factory=list)
    sheriff_votes: dict[int, int] = field(default_factory=dict)
    # outcome
    winner: str | None = None
    exploded: bool = False

    def to_snapshot(self) -> dict:
        d = asdict(self)
        d["roles"] = {str(k): v for k, v in self.roles.items()}
        return d

    @classmethod
    def from_snapshot(cls, d: dict) -> "GameState":
        d = dict(d)
        d["roles"] = {int(k): v for k, v in d.get("roles", {}).items()}
        return cls(**d)


class RuleEngine:
    def __init__(self, store, bus, config: RuleConfig, game_id: str):
        self.store = store
        self.bus = bus
        self.cfg = config
        self.game_id = game_id
        self.st = GameState(game_id=game_id, sheriff_enabled=config.sheriff_enabled)
        self.version = 0

    # ---------- helpers ----------
    def emit(self, phase: str, kind: str, source: str, speaker: int | None, content: str,
             visibility: dict, raw: dict | None = None, importance: float = 0.5,
             tags: list[str] | None = None, pinned: bool = False) -> Event:
        ev = self.store.append_event(self.game_id, self.st.round, phase, kind, source, speaker,
                                     content, visibility, raw, importance, tags, pinned)
        self.bus.publish(ev)
        return ev

    def role(self, seat: int) -> str:
        return self.st.roles.get(seat, VILLAGER)

    def camp(self, seat: int) -> str:
        return ROLE_CAMP.get(self.role(seat), GOOD_CAMP)

    def alive_wolves(self) -> list[int]:
        return [s for s in self.st.alive if self.role(s) == WEREWOLF]

    def alive_gods(self) -> list[int]:
        return [s for s in self.st.alive if self.role(s) in GOD_ROLES]

    def alive_villagers(self) -> list[int]:
        return [s for s in self.st.alive if self.role(s) == VILLAGER]

    def alive_non_wolves(self) -> list[int]:
        return [s for s in self.st.alive if self.role(s) != WEREWOLF]

    # ---------- setup ----------
    def setup(self, seed: int) -> None:
        self.st.roles = assign_roles(seed)
        self.st.alive = sorted(self.st.roles.keys())
        self.st.round = 0
        self.st.phase = "setup"
        # 身份下发（仅本人可见）
        for seat in self.st.alive:
            role = self.role(seat)
            mates = [s for s in self.st.alive if self.role(s) == WEREWOLF and s != seat]
            extra = f"；狼队友：{sorted(mates)}" if role == WEREWOLF else ""
            self.emit("setup", "identity", SOURCE_PRIVATE, seat,
                      f"你的身份是【{ROLE_CN[role]}】{extra}",
                      vis_personal(seat), {"role": role}, importance=1.0, pinned=True,
                      tags=["identity", role])
        self.emit("setup", "start", SOURCE_SYSTEM, None,
                  "游戏开始。9 名玩家入座：3 狼人、3 平民、预言家、女巫、猎人各 1。",
                  VIS_PUBLIC, importance=0.8, pinned=True, tags=["start"])
        self._save()

    def _save(self) -> None:
        self.version += 1
        self.store.save_state(self.game_id, self.st.to_snapshot(), self.version)

    # ---------- protected view ----------
    def protected_view(self, seat: int):
        from .context import ProtectedView
        role = self.role(seat)
        facts: list[str] = []
        wolf_mates: list[int] = []
        if role == WEREWOLF:
            wolf_mates = [s for s in self.st.alive if self.role(s) == WEREWOLF and s != seat]
        if role == SEER:
            for r in self.st.seer_results:
                tag = "狼人" if r["is_wolf"] else "好人"
                facts.append(f"第{r['round']}晚查验 {r['target']} 号 = {tag}")
        if role == WITCH:
            facts.append(f"解药：{'已用' if self.st.antidote_used else '未用'}；"
                         f"毒药：{'已用' if self.st.poison_used else '未用'}")
            if not self.st.antidote_used and self.st.wolf_kill_target and not self.st.witch_acted \
               and self.st.phase == "night":
                facts.append(f"今晚 {self.st.wolf_kill_target} 号被狼人刀杀（可用解药救）")
        if role == HUNTER:
            facts.append("你被狼刀或被放逐时可开枪；被毒杀则不能。")
        return ProtectedView(
            alive=sorted(self.st.alive), facts=facts, wolf_mates=wolf_mates,
            sheriff=self.st.sheriff,
        )

    # ---------- night apply ----------
    def apply_action(self, seat: int, action: dict, phase: str) -> dict:
        """执行一个已通过网关校验的动作，返回结果。"""
        at = action.get("action") or action.get("action_type")
        if at == "wolf_kill":
            target = int(action.get("target") or 0)
            self.st.wolf_kill_target = target if target > 0 else None
            self.st.wolf_kill_done = True
            wolves = [s for s in sorted(self.st.alive) if self.role(s) == WEREWOLF]
            mate_txt = "/".join(f"{s}号" for s in wolves)
            self.emit("night.wolf", "wolf_decision", SOURCE_PRIVATE, seat,
                      f"狼队（{mate_txt}）今晚刀杀 {target} 号" if target > 0
                      else f"狼队（{mate_txt}）今晚空刀",
                      vis_faction(WOLF_CAMP), {"target": target}, importance=0.7,
                      tags=["wolf", "kill"])
            # 女巫获知死讯（解药未用时）
            witch = self._seat_of_role(WITCH)
            if witch and target > 0 and not self.st.antidote_used:
                self.emit("night.wolf", "kill_notice", SOURCE_PRIVATE, None,
                          f"今晚 {target} 号被狼人刀杀。",
                          vis_personal(witch), {"kill": target}, importance=0.9,
                          tags=["witch", "kill_notice"])
            self._save()
            return {"ok": True, "target": target}

        if at == "seer_check":
            target = int(action.get("target") or 0)
            is_wolf = self.role(target) == WEREWOLF
            self.st.seer_results.append({"round": self.st.round, "target": target, "is_wolf": is_wolf})
            self.emit("night.seer", "seer_result", SOURCE_PRIVATE, seat,
                      f"你查验 {target} 号，结果为【{'狼人' if is_wolf else '好人'}】",
                      vis_personal(seat), {"target": target, "is_wolf": is_wolf},
                      importance=0.95, pinned=True, tags=["seer", "check"])
            self._save()
            return {"ok": True, "target": target, "is_wolf": is_wolf}

        if at == "witch_action":
            save = bool(action.get("save"))
            poison = int(action.get("poison") or 0)
            if save and poison:
                return {"ok": False, "reason": "同夜只能用一瓶药"}
            if save:
                if self.st.antidote_used:
                    return {"ok": False, "reason": "解药已用完"}
                self.st.save_target = self.st.wolf_kill_target
                self.st.antidote_used = True
                self.emit("night.witch", "witch_save", SOURCE_PRIVATE, seat,
                          f"女巫使用解药救回 {self.st.save_target} 号。",
                          vis_personal(seat), {"save": self.st.save_target},
                          importance=0.9, tags=["witch", "save"])
            elif poison:
                if self.st.poison_used:
                    return {"ok": False, "reason": "毒药已用完"}
                self.st.poison_target = poison
                self.st.poison_used = True
                self.emit("night.witch", "witch_poison", SOURCE_PRIVATE, seat,
                          f"女巫使用毒药毒杀 {poison} 号。",
                          vis_personal(seat), {"poison": poison},
                          importance=0.9, tags=["witch", "poison"])
            else:
                self.emit("night.witch", "witch_pass", SOURCE_PRIVATE, seat,
                          "女巫本夜不使用药。", vis_personal(seat), {}, importance=0.3,
                          tags=["witch", "pass"])
            self.st.witch_acted = True
            self._save()
            return {"ok": True, "save": save, "poison": poison}

        if at == "hunter_shot":
            target = int(action.get("target") or 0)
            if target > 0:
                self.st.pending_deaths.append({"seat": target, "cause": "shot"})
                self.emit("hunter", "hunter_shot", SOURCE_SYSTEM, seat,
                          f"{seat} 号猎人开枪，带走 {target} 号！",
                          VIS_PUBLIC, {"target": target}, importance=0.95, pinned=True,
                          tags=["hunter", "shot"])
            else:
                self.emit("hunter", "hunter_skip", SOURCE_SYSTEM, seat,
                          f"{seat} 号猎人选择不开枪。", VIS_PUBLIC, importance=0.6,
                          tags=["hunter", "skip"])
            self.st.hunter_shot_done = True
            self._save()
            return {"ok": True, "target": target}

        if at == "speech" or at == "last_words":
            content = str(action.get("content") or "").strip()[:300]
            kind = "last_words" if at == "last_words" else "speech"
            self.emit(phase, kind, SOURCE_PLAYER, seat, content, VIS_PUBLIC,
                      {"content": content}, importance=0.5, tags=["speech"])
            self._save()
            return {"ok": True}

        if at == "vote":
            target = int(action.get("target") or 0)
            self.st.votes[seat] = target
            return {"ok": True, "target": target}

        if at == "runoff_vote":
            target = int(action.get("target") or 0)
            self.st.runoff[seat] = target
            return {"ok": True, "target": target}

        if at == "sheriff_signup":
            if bool(action.get("run")) and seat not in self.st.sheriff_candidates:
                self.st.sheriff_candidates.append(seat)
                self.emit("day.sheriff", "sheriff_signup", SOURCE_PLAYER, seat,
                          f"{seat} 号上警竞选警长。", VIS_PUBLIC, {"run": True},
                          importance=0.6, tags=["sheriff"])
            return {"ok": True}

        if at == "sheriff_vote":
            self.st.sheriff_votes[seat] = int(action.get("target") or 0)
            return {"ok": True}

        if at == "badge":
            target = int(action.get("target") or 0)
            if target > 0:
                self.st.sheriff = target
                self.emit("day", "badge_pass", SOURCE_SYSTEM, seat,
                          f"警徽移交给 {target} 号。", VIS_PUBLIC, {"target": target},
                          importance=0.8, pinned=True, tags=["sheriff"])
            else:
                self.st.sheriff = None
                self.emit("day", "badge_tear", SOURCE_SYSTEM, seat,
                          "警徽被撕毁，此后无警长。", VIS_PUBLIC, importance=0.7,
                          pinned=True, tags=["sheriff"])
            self._save()
            return {"ok": True}

        if at == "explode":
            self.st.exploded = True
            self.st.day_terminated = True
            self._kill(seat, "explode")
            self.emit(phase, "explode", SOURCE_SYSTEM, seat,
                      f"{seat} 号狼人自爆！白天立即结束。", VIS_PUBLIC, {"seat": seat},
                      importance=1.0, pinned=True, tags=["explode"])
            self._save()
            return {"ok": True}

        return {"ok": False, "reason": f"未知动作 {at}"}

    def _seat_of_role(self, role: str) -> int | None:
        for s in self.st.alive:
            if self.role(s) == role:
                return s
        return None

    def _kill(self, seat: int, cause: str) -> None:
        if seat in self.st.alive:
            self.st.alive.remove(seat)

    # ---------- night resolve ----------
    def resolve_night(self) -> list[dict]:
        deaths: dict[int, str] = {}
        k = self.st.wolf_kill_target
        if k and self.st.save_target == k:
            k = None  # 被解药救回
        if k:
            deaths[k] = "wolf"
        p = self.st.poison_target
        if p:
            deaths.setdefault(p, "poison")
        self.st.pending_deaths = [{"seat": s, "cause": c} for s, c in deaths.items()]
        self.st.night_deaths = [s for s in deaths]
        return self.st.pending_deaths

    def commit_night_deaths(self) -> list[dict]:
        """夜间死亡落地（在黎明公布后调用）。"""
        applied = []
        for d in self.st.pending_deaths:
            seat, cause = d["seat"], d["cause"]
            if seat in self.st.alive:
                # 猎人被狼刀/自爆可开枪；被毒不能
                if self.role(seat) == HUNTER and cause in ("wolf", "shot"):
                    self.st.hunter_can_shoot = True
                    self.st.hunter_shot_done = False
                self._kill(seat, cause)
                applied.append(d)
        self.st.pending_deaths = []
        return applied

    # ---------- day ----------
    def announce_dawn(self, deaths: list[int], round_: int) -> None:
        if not deaths:
            self.emit("dawn", "death_announce", SOURCE_SYSTEM, None,
                      "天亮了，昨晚是平安夜。", VIS_PUBLIC, {"deaths": []},
                      importance=0.85, pinned=True, tags=["dawn", "death"])
        else:
            names = "、".join(f"{d}号" for d in sorted(deaths))
            self.emit("dawn", "death_announce", SOURCE_SYSTEM, None,
                      f"天亮了。昨晚死亡：{names}。", VIS_PUBLIC, {"deaths": sorted(deaths)},
                      importance=0.9, pinned=True, tags=["dawn", "death"])

    def resolve_vote(self, alive: list[int]) -> dict:
        tally: dict[int, int] = {}
        for voter, tgt in self.st.votes.items():
            if voter in alive and tgt and tgt in alive:
                w = 1.5 if (self.st.sheriff == voter) else 1.0
                tally[tgt] = tally.get(tgt, 0) + w
        if not tally:
            return {"exiled": 0, "tally": {}, "tie": False}
        top = max(tally.values())
        leaders = [s for s, v in tally.items() if v == top]
        if len(leaders) == 1:
            return {"exiled": leaders[0], "tally": tally, "tie": False}
        return {"exiled": 0, "tally": tally, "tie": True, "leaders": leaders}

    def resolve_runoff(self, alive: list[int], candidates: list[int]) -> dict:
        tally: dict[int, int] = {}
        for voter, tgt in self.st.runoff.items():
            if voter in alive and tgt in candidates:
                w = 1.5 if (self.st.sheriff == voter) else 1.0
                tally[tgt] = tally.get(tgt, 0) + w
        if not tally:
            return {"exiled": 0, "tally": {}, "tie": True, "leaders": candidates}
        top = max(tally.values())
        leaders = [s for s, v in tally.items() if v == top]
        if len(leaders) == 1:
            return {"exiled": leaders[0], "tally": tally, "tie": False}
        return {"exiled": 0, "tally": tally, "tie": True, "leaders": leaders}

    def exile(self, seat: int) -> str | None:
        """放逐一名玩家，返回其身份。"""
        role = self.role(seat)
        self._kill(seat, "vote")
        self.emit("day.exile", "exile", SOURCE_SYSTEM, None,
                  f"{seat} 号被放逐出局（身份：{ROLE_CN[role]}）。",
                  VIS_PUBLIC, {"seat": seat, "role": role}, importance=0.95,
                  pinned=True, tags=["exile"])
        if role == HUNTER:
            self.st.hunter_can_shoot = True
            self.st.hunter_shot_done = False
        return role

    # ---------- win ----------
    def check_win(self) -> str | None:
        wolves, gods, villagers = self.alive_wolves(), self.alive_gods(), self.alive_villagers()
        if not gods or not villagers:
            self.st.winner = WOLF_CAMP
        elif not wolves:
            self.st.winner = GOOD_CAMP
        else:
            self.st.winner = None
        return self.st.winner
