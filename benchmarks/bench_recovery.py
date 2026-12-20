"""P4 故障恢复与一致性批量评测。

实验 A：1,200 次真实子进程故障注入
  3 动作 {vote, seer_check, witch_action} × 2 策略 {no_idempotent, idempotent}
  × 4 故障位置 {F1 执行前, F2 规则状态已改但未落盘, F3 SQLite 事务内 COMMIT 前, F4 COMMIT 后}
  × 50 样本 = 1,200。每个样本独立 SQLite 库，子进程以 os._exit 真实退出；
  父进程重开数据库，检查故障窗口、以同一 action_id 重试，验证恰好一次/状态/日志/检查点/后续任务。
  无幂等基线策略显式定义为 at-least-once 重试（重新执行已提交动作）。

实验 B：Runtime 自动恢复 4 位置 × 25 = 100，以及二次故障 4 位置 × 10 = 40
  9 个 speech 任务 + stub Agent，真实 Scheduler 与 Runtime.run_batch(quota=1)；
  用 InjectedCrash 在对应位置中断，重建 Store/Engine/Gateway/Runtime 后继续同一批任务。
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, mean  # noqa: E402

from rolememos.store import StateStore  # noqa: E402
from rolememos.bus import MessageBus  # noqa: E402
from rolememos.rules import RuleEngine, GameState  # noqa: E402
from rolememos.gateway import ToolGateway  # noqa: E402
from rolememos.context import ContextManager  # noqa: E402
from rolememos.runtime import Runtime, InjectedCrash  # noqa: E402
from rolememos.scheduler import Task  # noqa: E402
from rolememos.agents import Decision  # noqa: E402
from rolememos.config import RuleConfig, MemoryConfig, RuntimeConfig  # noqa: E402
from rolememos.roles import assign_roles  # noqa: E402
from rolememos.events import SEER, WITCH, WEREWOLF  # noqa: E402
import types  # noqa: E402

RECOVERY_DIR = RESULTS / "recovery_tmp"
ACTIONS = ["vote", "seer_check", "witch_action"]
STRATEGIES = ["no_idempotent", "idempotent"]
POSITIONS = ["F1", "F2", "F3", "F4"]
EXIT_CODES = {"F1": 11, "F2": 17, "F3": 18, "F4": 19}
SAMPLES = 50
RT_SAMPLES = 25
RT_DOUBLE = 10

FIELDS = [
    "experiment", "case_id", "action_type", "strategy", "position", "sample", "seed",
    "actor_seat", "target_seat", "phase", "fault_window_expected", "child_exit_code",
    "fault_injected_ok", "pre_retry_status", "pre_state_changed", "pre_event_count",
    "pre_checkpoint_count", "pre_effect_count", "fault_window_correct", "action_id",
    "reopen_ms", "retry_ms", "total_recovery_ms", "replay_steps",
    "retry_ok", "retry_reason", "retry_idempotent_hit", "retry_executed",
    "final_effect_count", "final_event_count", "expected_event_count",
    "n_committed_actions", "audit_denials_after", "checkpoint_count_final",
    "lost_action", "duplicate_settlement", "duplicate_effect",
    "state_correct", "events_correct", "logs_consistent",
    "checkpoint_consistent", "follow_up_ok", "success", "strict_success", "error",
]


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def _action_id(gid: str, phase: str, actor: int, atype: str) -> str:
    return _sha1(f"{gid}|r1|{phase}|{actor}|{atype}")


def normalize_snapshot(snap: dict) -> dict:
    d = copy.deepcopy(snap)
    d["roles"] = {int(k): v for k, v in (d.get("roles") or {}).items()}
    for key in ("votes", "runoff", "sheriff_votes"):
        d[key] = {int(k): v for k, v in (d.get(key) or {}).items()}
    return d


def build_spec(action: str, strategy: str, pos: str, sample: int) -> dict:
    ai = ACTIONS.index(action)
    pi = POSITIONS.index(pos)
    seed = 50000 + ai * 10000 + pi * 1000 + sample
    roles = assign_roles(seed)
    alive = list(range(1, 10))
    spec = {
        "action": action, "strategy": strategy, "position": pos, "sample": sample,
        "seed": seed, "save": False, "prep_target": None, "target_seat": None,
    }
    if action == "vote":
        actor = (sample % 9) + 1
        target = (actor % 9) + 1
        phase = "day_vote"
        payload = {"action": "vote", "target": target}
    elif action == "seer_check":
        actor = next(s for s in alive if roles[s] == SEER)
        cands = [s for s in alive if s != actor]
        target = cands[sample % len(cands)]
        phase = "night"
        payload = {"action": "seer_check", "target": target}
    elif action == "witch_action":
        actor = next(s for s in alive if roles[s] == WITCH)
        cands = [s for s in alive if s != actor]
        prep_target = cands[sample % len(cands)]
        save = (sample % 2 == 0)
        poison_target = cands[(sample + 1) % len(cands)]
        phase = "night"
        if save:
            payload = {"action": "witch_action", "save": True, "poison": 0}
            target = prep_target
        else:
            payload = {"action": "witch_action", "save": False, "poison": poison_target}
            target = poison_target
        spec["save"] = save
        spec["prep_target"] = prep_target
    else:
        raise ValueError(action)
    gid = f"REC-{action}-{pos}-{strategy}-{sample:02d}"
    spec.update({
        "game_id": gid, "case_id": gid, "phase": phase,
        "actor_seat": actor, "target_seat": target, "action_payload": payload,
        "action_id": _action_id(gid, phase, actor, action),
    })
    return spec


def initial_snapshot(spec: dict) -> dict:
    store = StateStore(":memory:")
    try:
        bus = MessageBus(store, spec["game_id"])
        eng = RuleEngine(store, bus, RuleConfig(sheriff_enabled=False), spec["game_id"])
        eng.setup(spec["seed"])
        eng.st.round = 1
        eng.st.phase = spec["phase"]
        if spec["action"] == "witch_action":
            eng.st.wolf_kill_done = True
            eng.st.wolf_kill_target = spec["prep_target"]
        eng._save()
        return store.load_state(spec["game_id"])
    finally:
        store.close()


def expected_final(spec: dict, init_norm: dict) -> dict:
    exp = copy.deepcopy(init_norm)
    action = spec["action"]
    actor = spec["actor_seat"]
    if action == "vote":
        exp["votes"] = {actor: spec["target_seat"]}
    elif action == "seer_check":
        is_wolf = init_norm["roles"][spec["target_seat"]] == WEREWOLF
        exp["seer_results"].append({
            "round": 1, "target": spec["target_seat"], "is_wolf": is_wolf,
        })
    elif action == "witch_action":
        if spec["save"]:
            exp["save_target"] = spec["prep_target"]
            exp["antidote_used"] = True
        else:
            exp["poison_target"] = spec["target_seat"]
            exp["poison_used"] = True
        exp["witch_acted"] = True
    return exp


def effect_count(norm: dict, spec: dict) -> int:
    action = spec["action"]
    actor = spec["actor_seat"]
    if action == "vote":
        return 1 if norm["votes"].get(actor) == spec["target_seat"] else 0
    if action == "seer_check":
        return sum(1 for r in norm["seer_results"] if r.get("target") == spec["target_seat"])
    if spec["save"]:
        return 1 if (norm["antidote_used"] and norm["save_target"] == spec["prep_target"]) else 0
    return 1 if (norm["poison_used"] and norm["poison_target"] == spec["target_seat"]) else 0


def expected_new_events(spec: dict) -> int:
    return 0 if spec["action"] == "vote" else 1


def fault_window_expected(pos: str) -> str:
    return "committed_after_action" if pos == "F4" else "pending_before_commit"


# ---------------- child process ----------------
def child_main(spec_path: str) -> None:
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    db = spec["db_path"]
    gid = spec["game_id"]
    store = StateStore(db)
    store.create_game(gid, {"bench": "recovery", "position": spec["position"]}, "bench")
    bus = MessageBus(store, gid)
    eng = RuleEngine(store, bus, RuleConfig(sheriff_enabled=False), gid)
    eng.setup(spec["seed"])
    eng.st.round = 1
    eng.st.phase = spec["phase"]
    if spec["action"] == "witch_action":
        eng.st.wolf_kill_done = True
        eng.st.wolf_kill_target = spec["prep_target"]
    eng._save()
    gw = ToolGateway(store, eng, gid, idempotent=(spec["strategy"] == "idempotent"))
    pos = spec["position"]
    code = EXIT_CODES[pos]
    if pos == "F1":
        gw.hooks["before_execute"] = lambda info: os._exit(code)
    elif pos == "F2":
        gw.hooks["after_apply"] = lambda info: os._exit(code)
    elif pos == "F3":
        store.pre_commit_hook = lambda info: os._exit(code)
    elif pos == "F4":
        gw.hooks["after_commit"] = lambda info: os._exit(code)
    gw.execute(spec["actor_seat"], spec["action_payload"], spec["action_id"], spec["phase"])
    # 若未按预期崩溃，以 0 退出供父进程识别
    sys.exit(0)


# ---------------- experiment A: parent side ----------------
def _cleanup_db(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm", "-journal"):
        p = Path(str(db_path) + suffix)
        for _ in range(3):
            try:
                if p.exists():
                    p.unlink()
                break
            except OSError:
                time.sleep(0.01)


def run_fault_sample(spec: dict) -> dict:
    base = {k: "" for k in FIELDS}
    base.update({
        "experiment": "fault_injection", "case_id": spec["case_id"],
        "action_type": spec["action"], "strategy": spec["strategy"],
        "position": spec["position"], "sample": spec["sample"], "seed": spec["seed"],
        "actor_seat": spec["actor_seat"], "target_seat": spec["target_seat"],
        "phase": spec["phase"], "fault_window_expected": fault_window_expected(spec["position"]),
        "action_id": spec["action_id"],
        "lost_action": 0, "duplicate_settlement": 0, "duplicate_effect": 0,
        "success": 0, "strict_success": 0, "follow_up_ok": 0, "error": "",
    })
    db_path = RECOVERY_DIR / f"{spec['case_id']}.db"
    spec["db_path"] = str(db_path)
    spec_path = RECOVERY_DIR / f"{spec['case_id']}.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")

    init_norm = normalize_snapshot(initial_snapshot(spec))
    exp_norm = expected_final(spec, init_norm)
    new_ev = expected_new_events(spec)
    total_ev = 10 + new_ev

    error = ""
    t_child = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--child", str(spec_path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
        exit_code = proc.returncode
        child_stderr = proc.stderr.decode("utf-8", errors="replace")[-500:]
    except Exception as e:
        exit_code = -1
        child_stderr = ""
        error = f"child: {type(e).__name__}: {e}"
    expected_code = EXIT_CODES[spec["position"]]
    base["child_exit_code"] = exit_code
    base["fault_injected_ok"] = int(exit_code == expected_code)
    if exit_code != expected_code and not error:
        error = f"child_exit={exit_code} expected={expected_code} {child_stderr}"

    store = None
    try:
        t0 = time.perf_counter()
        store = StateStore(db_path)
        row = store.get_action(spec["action_id"])
        pre_status = row["status"] if row else ""
        raw_snap = store.load_state(spec["game_id"])
        pre_norm = normalize_snapshot(raw_snap)
        pre_events = store.all_events(spec["game_id"])
        pre_cp = store.checkpoint_count(spec["game_id"])
        pre_eff = effect_count(pre_norm, spec)
        bus = MessageBus(store, spec["game_id"])
        eng = RuleEngine(store, bus, RuleConfig(sheriff_enabled=False), spec["game_id"])
        eng.st = GameState.from_snapshot(raw_snap)
        ver_row = store._conn.execute(
            "SELECT version FROM state WHERE game_id=?", (spec["game_id"],)
        ).fetchone()
        eng.version = int(ver_row["version"]) if ver_row else 0

        if spec["position"] == "F4":
            window_ok = (pre_status == "committed" and pre_norm == exp_norm
                         and len(pre_events) == total_ev and pre_cp == 1
                         and pre_eff == 1)
        else:
            window_ok = (pre_status == "pending" and pre_norm == init_norm
                         and len(pre_events) == 10 and pre_cp == 0 and pre_eff == 0)
        base.update({
            "pre_retry_status": pre_status,
            "pre_state_changed": int(pre_norm != init_norm),
            "pre_event_count": len(pre_events),
            "pre_checkpoint_count": pre_cp,
            "pre_effect_count": pre_eff,
            "fault_window_correct": int(window_ok),
        })

        gw = ToolGateway(store, eng, spec["game_id"],
                         idempotent=(spec["strategy"] == "idempotent"))
        reopen_ms = (time.perf_counter() - t0) * 1000.0

        retry_meta = {"executed": False}
        gw.hooks["before_execute"] = lambda info: retry_meta.__setitem__("executed", True)
        t1 = time.perf_counter()
        try:
            retry_res = gw.execute(spec["actor_seat"], spec["action_payload"],
                                   spec["action_id"], spec["phase"])
            retry_ok = bool(retry_res.get("ok"))
            retry_reason = str(retry_res.get("reason") or "")
            retry_idem_hit = bool(retry_res.get("idempotent"))
        except Exception as e:
            retry_ok = False
            retry_idem_hit = False
            retry_reason = f"{type(e).__name__}: {e}"
        retry_ms = (time.perf_counter() - t1) * 1000.0
        retry_executed = bool(retry_meta["executed"])

        final_raw = store.load_state(spec["game_id"])
        final_norm = normalize_snapshot(final_raw)
        events = store.all_events(spec["game_id"])
        cp_count = store.checkpoint_count(spec["game_id"])
        latest_cp = store.latest_checkpoint(spec["game_id"])
        action_row = store.get_action(spec["action_id"])
        committed = store.committed_actions(spec["game_id"])
        audit_denials = len(store.audit_rows(spec["game_id"], "deny"))

        final_eff = effect_count(final_norm, spec)
        exp_ev_ids = json.loads(action_row["event_ids"]) if action_row and action_row["event_ids"] else []
        state_correct = int(final_norm == exp_norm)
        events_correct = int(len(events) == total_ev)
        logs_consistent = int(
            events_correct and len(committed) == 1 and action_row is not None
            and action_row["status"] == "committed"
            and len(exp_ev_ids) == new_ev
        )
        duplicate_effect = int(final_eff > 1 or len(events) > total_ev)
        duplicate_settlement = int(retry_executed and pre_status == "committed")
        lost = int(final_eff < 1)
        cp_consistent = int(
            cp_count == 1 and latest_cp is not None
            and normalize_snapshot(latest_cp["snapshot"]) == final_norm
        )

        # 故障后继续执行后续任务（新增不同 action_id 的发言）
        gw.hooks.clear()
        follow_id = _sha1(spec["case_id"] + "|follow")
        try:
            fres = gw.execute(spec["actor_seat"],
                              {"action": "speech", "content": "恢复后继续执行后续任务。"},
                              follow_id, "day_speech")
            follow_ok = int(bool(fres.get("ok")))
            if not follow_ok and not error:
                error = f"follow_up: {fres.get('reason')}"
        except Exception as e:
            follow_ok = 0
            if not error:
                error = f"follow_up: {type(e).__name__}: {e}"

        success = int(not lost and not duplicate_effect and state_correct
                      and logs_consistent and window_ok)
        strict = int(success and retry_ok and not duplicate_settlement)
        base.update({
            "reopen_ms": round(reopen_ms, 4),
            "retry_ms": round(retry_ms, 4),
            "total_recovery_ms": round(reopen_ms + retry_ms, 4),
            "replay_steps": 1,
            "retry_ok": int(retry_ok),
            "retry_reason": retry_reason[:200],
            "retry_idempotent_hit": int(retry_idem_hit),
            "retry_executed": int(retry_executed),
            "final_effect_count": final_eff,
            "final_event_count": len(events),
            "expected_event_count": total_ev,
            "n_committed_actions": len(committed),
            "audit_denials_after": audit_denials,
            "checkpoint_count_final": cp_count,
            "lost_action": lost,
            "duplicate_settlement": duplicate_settlement,
            "duplicate_effect": duplicate_effect,
            "state_correct": state_correct,
            "events_correct": events_correct,
            "logs_consistent": logs_consistent,
            "checkpoint_consistent": cp_consistent,
            "follow_up_ok": follow_ok,
            "success": success,
            "strict_success": strict,
            "error": error[:300],
        })
    except Exception as e:
        base["error"] = (error + f"; parent: {type(e).__name__}: {e}")[:300]
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:
                pass
        try:
            spec_path.unlink()
        except OSError:
            pass
        _cleanup_db(db_path)
    return base


# ---------------- experiment B: Runtime auto recovery ----------------
class StubAgent:
    def __init__(self, seat: int):
        self.seat = seat

    def make_instruction(self, task, engine):
        return (f"请以 {self.seat} 号玩家身份在白天发言阶段发言。", "发言 白天 恢复")

    async def decide(self, messages, task):
        return Decision(action={"action": "speech",
                                "content": f"{self.seat}号：恢复后继续发言。"})

    async def correct(self, messages, task, reason, prev):
        return Decision(action={"action": "speech",
                                "content": f"{self.seat}号：纠正后发言。"})

    def fallback(self, task, engine):
        return {"action": "speech", "content": f"{self.seat}号：回退发言。"}


RT_CFG = types.SimpleNamespace(
    runtime=RuntimeConfig(concurrency=1, token_budget=5000, output_reserve=450, max_steps=500)
)


def _runtime_run(db_path: Path, gid: str, seed: int, position: str,
                 target_seat: int | None, initialize: bool) -> dict:
    t_open = time.perf_counter()
    store = StateStore(db_path)
    if initialize:
        store.create_game(gid, {"bench": "recovery_runtime"}, "bench")
        bus = MessageBus(store, gid)
        eng = RuleEngine(store, bus, RuleConfig(sheriff_enabled=False), gid)
        eng.setup(seed)
        eng.st.round = 1
        eng.st.phase = "day_speech"
        eng._save()
    else:
        bus = MessageBus(store, gid)
        eng = RuleEngine(store, bus, RuleConfig(sheriff_enabled=False), gid)
        snap = store.load_state(gid)
        eng.st = GameState.from_snapshot(snap)
        ver_row = store._conn.execute(
            "SELECT version FROM state WHERE game_id=?", (gid,)
        ).fetchone()
        eng.version = int(ver_row["version"]) if ver_row else 0
    ctx = ContextManager(store, bus, gid, mode="b2", memory_cfg=MemoryConfig(),
                         default_budget=5000, output_reserve=450)
    gw = ToolGateway(store, eng, gid, idempotent=True)
    counts = {"idempotent": 0, "executed": 0}
    orig_exec = gw.execute

    def wrapped(seat, action, action_id, phase):
        res = orig_exec(seat, action, action_id, phase)
        if res.get("idempotent"):
            counts["idempotent"] += 1
        elif res.get("ok"):
            counts["executed"] += 1
        return res

    gw.execute = wrapped
    agents = {s: StubAgent(s) for s in range(1, 10)}
    rt = Runtime(store, eng, gw, ctx, agents, RT_CFG)
    if target_seat is not None:
        if position == "F1":
            rt.arm_fault(target_seat, "speech", "before_execute")
        elif position == "F4":
            rt.arm_fault(target_seat, "speech", "after_commit")
        elif position == "F2":
            fired = {"v": False}

            def _hook(info, _f=fired, _t=target_seat):
                if not _f["v"] and info.get("seat") == _t:
                    _f["v"] = True
                    raise InjectedCrash(f"注入故障：after_apply seat={_t}")
            gw.hooks["after_apply"] = _hook
        elif position == "F3":
            fired = {"v": False}
            want_id = _action_id(gid, "day_speech", target_seat, "speech")

            def _pre(info, _f=fired, _wid=want_id):
                if not _f["v"] and info.get("action_id") == _wid:
                    _f["v"] = True
                    raise InjectedCrash(f"注入故障：pre_commit {_wid[:8]}")
            store.pre_commit_hook = _pre
    reopen_ms = (time.perf_counter() - t_open) * 1000.0

    tasks = [Task(task_id=f"sp{s}", seat=s, action_type="speech", phase="day_speech")
             for s in range(1, 10)]
    t_run = time.perf_counter()
    crashed = False
    err = ""
    try:
        asyncio.run(rt.run_batch(tasks, "day_speech", quota=1))
    except InjectedCrash as e:
        crashed = True
        err = str(e)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    wall_ms = (time.perf_counter() - t_run) * 1000.0
    rec = {
        "crashed": crashed, "error": err, "reopen_ms": reopen_ms, "wall_ms": wall_ms,
        "tasks_executed": rt.tasks_executed,
        "idempotent_hits": counts["idempotent"], "executed": counts["executed"],
    }
    store.close()
    return rec


def run_runtime_trial(position: str, sample: int, double: bool) -> dict:
    kind = "double" if double else "single"
    seed = 70000 + POSITIONS.index(position) * 1000 + (500 if double else 0) + sample
    case_id = f"RT-{position}-{kind}-{sample:02d}"
    gid = case_id
    db_path = RECOVERY_DIR / f"{case_id}.db"
    base = {k: "" for k in FIELDS}
    base.update({
        "experiment": "runtime_double" if double else "runtime_auto",
        "case_id": case_id, "action_type": "speech",
        "strategy": "runtime_double_fault" if double else "runtime_idempotent",
        "position": position, "sample": sample, "seed": seed,
        "actor_seat": 1, "target_seat": 2 if double else 1, "phase": "day_speech",
        "fault_window_expected": fault_window_expected(position),
        "lost_action": 0, "duplicate_settlement": 0, "duplicate_effect": 0,
        "success": 0, "strict_success": 0, "follow_up_ok": 0, "error": "",
    })
    store = None
    runs: list[dict] = []
    try:
        if double:
            plan = [(True, 1), (False, 2), (False, None)]
        else:
            plan = [(True, 1), (False, None)]
        for i, (init_flag, target_seat) in enumerate(plan):
            if i > 0:
                # 确保文件句柄已释放
                time.sleep(0.001)
            runs.append(_runtime_run(db_path, gid, seed, position, target_seat, init_flag))
        crashes = sum(1 for r in runs if r["crashed"])
        expected_crashes = 2 if double else 1
        fault_ok = int(crashes == expected_crashes)

        store = StateStore(db_path)
        events = store.all_events(gid)
        speech = [e for e in events if e.kind == "speech"]
        speakers = [e.speaker for e in speech]
        committed = store.committed_actions(gid)
        cp_count = store.checkpoint_count(gid)
        audit_denials = len(store.audit_rows(gid, "deny"))
        final_rows = store._conn.execute(
            "SELECT status, COUNT(*) c FROM action_log WHERE game_id=? GROUP BY status", (gid,)
        ).fetchall()
        total_action_rows = sum(int(r["c"]) for r in final_rows)

        lost = int(len(set(speakers) & set(range(1, 10))) < 9)
        duplicate_effect = int(len(speech) > 9)
        state_correct = int(len(speech) == 9 and len(set(speakers)) == 9
                            and set(speakers) == set(range(1, 10)))
        events_correct = int(len(events) == 19)
        logs_consistent = int(len(committed) == 9)
        cp_consistent = int(cp_count == 9)
        success = int(fault_ok and not lost and not duplicate_effect and state_correct
                      and events_correct and logs_consistent)
        reopen_total = sum(r["reopen_ms"] for r in runs)
        wall_total = sum(r["wall_ms"] for r in runs)
        errs = [r["error"] for r in runs if r["error"]]
        base.update({
            "child_exit_code": "",
            "fault_injected_ok": fault_ok,
            "pre_retry_status": "", "pre_state_changed": "", "pre_event_count": "",
            "pre_checkpoint_count": "", "pre_effect_count": "",
            "fault_window_correct": fault_ok,
            "action_id": "",
            "reopen_ms": round(reopen_total, 4),
            "retry_ms": round(wall_total, 4),
            "total_recovery_ms": round(reopen_total + wall_total, 4),
            "replay_steps": sum(r["idempotent_hits"] + r["executed"] for r in runs),
            "retry_ok": int(success),
            "retry_reason": "",
            "retry_idempotent_hit": int(sum(r["idempotent_hits"] for r in runs) > 0),
            "retry_executed": int(sum(r["executed"] for r in runs) > 0),
            "final_effect_count": len(speech),
            "final_event_count": len(events),
            "expected_event_count": 19,
            "n_committed_actions": len(committed),
            "audit_denials_after": audit_denials,
            "checkpoint_count_final": cp_count,
            "lost_action": lost,
            "duplicate_settlement": 0,
            "duplicate_effect": duplicate_effect,
            "state_correct": state_correct,
            "events_correct": events_correct,
            "logs_consistent": logs_consistent,
            "checkpoint_consistent": cp_consistent,
            "follow_up_ok": int(runs[-1]["error"] == "" and not runs[-1]["crashed"]),
            "success": success,
            "strict_success": success,
            "error": ("; ".join(errs))[:300],
            "runs_to_complete": len(runs),
            "crashes_observed": crashes,
            "tasks_executed_sum": sum(r["tasks_executed"] for r in runs),
            "idempotent_hits_sum": sum(r["idempotent_hits"] for r in runs),
            "executed_actions_sum": sum(r["executed"] for r in runs),
            "total_action_rows": total_action_rows,
        })
    except Exception as e:
        base["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:
                pass
        _cleanup_db(db_path)
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", default="")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="recovery_raw.csv")
    args = ap.parse_args()

    if args.child:
        child_main(args.child)
        return

    RECOVERY_DIR.mkdir(parents=True, exist_ok=True)

    specs = []
    fault_samples = range(2) if args.smoke else range(SAMPLES)
    for action in ACTIONS:
        for pos in POSITIONS:
            for strategy in STRATEGIES:
                for i in fault_samples:
                    specs.append(build_spec(action, strategy, pos, i))
    rt_plan = []
    rt_s = range(2) if args.smoke else range(RT_SAMPLES)
    rt_d = range(1) if args.smoke else range(RT_DOUBLE)
    for pos in POSITIONS:
        for i in rt_s:
            rt_plan.append((pos, i, False))
        for i in rt_d:
            rt_plan.append((pos, i, True))

    print(f"[recovery] fault samples={len(specs)} runtime trials={len(rt_plan)} "
          f"workers={args.workers} out={args.out}", flush=True)
    t0 = time.time()
    rows: list[dict] = []
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for row in ex.map(run_fault_sample, specs):
            rows.append(row)
            done += 1
            if done % 100 == 0 or done == len(specs):
                ok = sum(int(r.get("success", 0)) for r in rows)
                print(f"[recovery] fault {done}/{len(specs)} success={ok} "
                      f"elapsed={time.time() - t0:.1f}s", flush=True)
        for pos, i, double in rt_plan:
            row = run_runtime_trial(pos, i, double)
            rows.append(row)
    rt_rows = [r for r in rows if str(r.get("experiment", "")).startswith("runtime")]
    print(f"[recovery] runtime trials={len(rt_rows)} success={sum(int(r.get('success') or 0) for r in rt_rows)}",
          flush=True)

    extra = ["runs_to_complete", "crashes_observed", "tasks_executed_sum",
             "idempotent_hits_sum", "executed_actions_sum", "total_action_rows"]
    fields = FIELDS + extra
    out_path = RESULTS / args.out
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"[recovery] wrote {len(rows)} rows -> {out_path} in {time.time() - t0:.1f}s",
          flush=True)
    try:
        RECOVERY_DIR.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    main()
