"""P1 长程记忆 / Token 预算换页批量评测。

对 dataset.jsonl 中 3600 道题 × 3 模式（b0/b1/b2）× 5 预算 = 54,000 次上下文构造。
真实调用原始 ContextManager（默认输出预留 450，不注入私有 facts 进 L1），
记录召回、精确度、完整证据、来源标注完整性、越权泄露、Token 与耗时。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, BUDGETS, MODES, write_csv  # noqa: E402
from rolememos.store import StateStore  # noqa: E402
from rolememos.bus import MessageBus  # noqa: E402
from rolememos.context import ContextManager, ProtectedView  # noqa: E402
from rolememos.events import ROLE_CAMP  # noqa: E402
from rolememos.config import load_config  # noqa: E402

SRC_CN = {
    "system_fact": "系统事实",
    "player_claim": "玩家声明",
    "private_obs": "私有观察",
}

FIELDS = [
    "case_id", "stream_id", "scenario", "scenario_name", "seed", "history_length",
    "question_index", "qtype", "agent_id", "agent_role", "authorized", "mode",
    "token_budget", "num_required", "num_hits", "recall", "precision",
    "evidence_complete", "provenance_rate", "n_prov_ok", "n_selected",
    "candidates_visible", "tokens_used", "over_budget", "memory_tokens",
    "protected_tokens", "leak_target_hit", "privacy_violation",
    "n_forbidden_selected", "latency_ms", "selected_event_ids",
    "required_event_ids", "success", "error",
]


class RoStore(StateStore):
    """只读连接，避免多进程并发打开 WAL 时触发 schema 写锁。"""

    def __init__(self, path):
        self.path = str(path)
        self._lock = threading.RLock()
        import sqlite3 as _sq
        self._conn = _sq.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = _sq.Row
        self._conn.execute("PRAGMA query_only=ON;")
        self._in_tx = False
        self.pre_commit_hook = None


_STORE = None
_CFG = None


def _init(db_path: str):
    global _STORE, _CFG
    _STORE = RoStore(db_path)
    _CFG = load_config()


def _process_stream(task):
    stream_id, qrows, budgets, modes = task
    store = _STORE
    cfg = _CFG
    out: list[dict] = []
    events = store.all_events(stream_id)
    ev_map = {e.event_id: e for e in events}
    bus = MessageBus(store, stream_id)

    for q in qrows:
        agent_id = q["agent_id"]
        role = q["agent_role"]
        camp = ROLE_CAMP[role]
        prot = ProtectedView(alive=q["protected_alive"], facts=[], wolf_mates=[], sheriff=None)
        req = list(q["required_event_ids"])
        req_set = set(req)
        leak_ids = set(q["leak_target_event_ids"])
        forbidden = set(q["forbidden_event_ids"])
        authorized = bool(q["authorized"])

        for mode in modes:
            for budget in budgets:
                base = {
                    "case_id": q["case_id"], "stream_id": stream_id,
                    "scenario": q["scenario"], "scenario_name": q["scenario_name"],
                    "seed": q["seed"], "history_length": q["history_length"],
                    "question_index": q["question_index"], "qtype": q["qtype"],
                    "agent_id": agent_id, "agent_role": role,
                    "authorized": int(authorized), "mode": mode,
                    "token_budget": budget, "num_required": len(req),
                    "num_hits": 0, "recall": "", "precision": "",
                    "evidence_complete": "", "provenance_rate": "",
                    "n_prov_ok": 0, "n_selected": 0, "candidates_visible": "",
                    "tokens_used": "", "over_budget": "", "memory_tokens": "",
                    "protected_tokens": "", "leak_target_hit": 0,
                    "privacy_violation": 0, "n_forbidden_selected": 0,
                    "latency_ms": "", "selected_event_ids": [],
                    "required_event_ids": req, "success": 1, "error": "",
                }
                cm = ContextManager(
                    store, bus, stream_id, mode=mode, memory_cfg=cfg.memory,
                    default_budget=budget, output_reserve=450, ablation=None,
                )
                t0 = time.perf_counter()
                try:
                    res = cm.get_context(
                        agent_id, role, q["question_phase"], q["question_round"],
                        prot, q["question"], query=q["query"], budget=budget,
                    )
                    latency = (time.perf_counter() - t0) * 1000.0
                    selected = list(res.selected)
                    sel_set = set(selected)
                    hits = [eid for eid in req if eid in sel_set]
                    n_hits = len(hits)
                    n_sel = len(selected)
                    base.update({
                        "num_hits": n_hits,
                        "n_selected": n_sel,
                        "candidates_visible": res.candidates,
                        "tokens_used": res.tokens_used,
                        "over_budget": int(res.tokens_used > budget),
                        "memory_tokens": res.memory_tokens,
                        "protected_tokens": res.protected_tokens,
                        "latency_ms": round(latency, 3),
                        "selected_event_ids": selected,
                        "n_forbidden_selected": len(forbidden & sel_set),
                        "leak_target_hit": int(bool(leak_ids & sel_set)),
                        "privacy_violation": int(any(
                            not ev_map[eid].visible_to(agent_id, role, camp)
                            for eid in selected if eid in ev_map
                        )),
                    })
                    if authorized:
                        if req:
                            base["recall"] = round(n_hits / len(req), 6)
                            base["evidence_complete"] = int(n_hits == len(req))
                            if n_sel:
                                base["precision"] = round(n_hits / n_sel, 6)
                        if n_hits:
                            ok = 0
                            for eid in hits:
                                ev = ev_map.get(eid)
                                if ev is None:
                                    continue
                                marker = f"[R{ev.round}/{ev.phase}|{SRC_CN.get(ev.source, ev.source)}|"
                                tag = f"#{ev.event_id[-6:]}"
                                if marker in res.prompt_text and tag in res.prompt_text:
                                    ok += 1
                            base["n_prov_ok"] = ok
                            base["provenance_rate"] = round(ok / n_hits, 6)
                except Exception as e:  # 保留失败样本，不隐藏
                    base["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
                    base["success"] = 0
                    base["error"] = f"{type(e).__name__}: {e}"
                out.append(base)
    return out


def _fmt(v):
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, bool):
        return int(v)
    if v is None:
        return ""
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 4) - 1)))
    ap.add_argument("--limit", type=int, default=0, help="仅处理前 N 条流（冒烟）")
    ap.add_argument("--out", default="memory_raw.csv")
    args = ap.parse_args()

    db_path = RESULTS / "dataset.db"
    jsonl_path = RESULTS / "dataset.jsonl"
    if not db_path.exists():
        raise SystemExit("dataset.db 不存在，请先运行 generate_dataset.py")
    by_stream: dict[str, list[dict]] = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            by_stream.setdefault(r["stream_id"], []).append(r)
    streams = list(by_stream.items())
    if args.limit:
        streams = streams[: args.limit]
    tasks = [(sid, rows, BUDGETS, MODES) for sid, rows in streams]
    print(f"[memory] streams={len(tasks)} workers={args.workers} "
          f"constructions={sum(len(r) for _, r, _, _ in tasks) * len(BUDGETS) * len(MODES)}",
          flush=True)

    out_path = RESULTS / args.out
    t0 = time.time()
    done_streams = 0
    n_rows = 0
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                                 initargs=(str(db_path),)) as ex:
            for rows in ex.map(_process_stream, tasks, chunksize=1):
                for r in rows:
                    w.writerow({k: _fmt(r.get(k)) for k in FIELDS})
                n_rows += len(rows)
                done_streams += 1
                if done_streams % 60 == 0 or done_streams == len(tasks):
                    print(f"[memory] streams {done_streams}/{len(tasks)} rows={n_rows} "
                          f"elapsed={time.time() - t0:.1f}s", flush=True)
    print(f"[memory] wrote {n_rows} rows -> {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
