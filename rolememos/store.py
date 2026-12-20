"""State Store: SQLite 持久化 真实状态 / 事件 / 动作日志 / 检查点 / 审计。

设计要点：
- 真实游戏状态与玩家可见事件分离保存；
- 动作以唯一 action_id 幂等提交，完成记录与状态快照在同一事务内落盘；
- 重启后跳过已提交动作，避免重复结算。
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from .events import Event, new_event

SCHEMA = """
CREATE TABLE IF NOT EXISTS games(
  game_id TEXT PRIMARY KEY,
  config TEXT,
  status TEXT,
  mode TEXT,
  winner TEXT,
  created REAL
);
CREATE TABLE IF NOT EXISTS events(
  event_id TEXT PRIMARY KEY,
  game_id TEXT,
  seq INTEGER,
  round INTEGER,
  phase TEXT,
  kind TEXT,
  source TEXT,
  speaker INTEGER,
  content TEXT,
  visibility TEXT,
  raw TEXT,
  importance REAL,
  tags TEXT,
  pinned INTEGER,
  created REAL
);
CREATE INDEX IF NOT EXISTS idx_events_game_seq ON events(game_id, seq);
CREATE TABLE IF NOT EXISTS state(
  game_id TEXT PRIMARY KEY,
  snapshot TEXT,
  version INTEGER,
  updated REAL
);
CREATE TABLE IF NOT EXISTS action_log(
  action_id TEXT PRIMARY KEY,
  game_id TEXT,
  seat INTEGER,
  action_type TEXT,
  payload TEXT,
  status TEXT,
  result TEXT,
  event_ids TEXT,
  created REAL,
  committed REAL
);
CREATE INDEX IF NOT EXISTS idx_action_game ON action_log(game_id, status);
CREATE TABLE IF NOT EXISTS checkpoints(
  cp_id TEXT PRIMARY KEY,
  game_id TEXT,
  seq INTEGER,
  round INTEGER,
  phase TEXT,
  snapshot TEXT,
  created REAL
);
CREATE TABLE IF NOT EXISTS audit(
  audit_id TEXT PRIMARY KEY,
  game_id TEXT,
  ts REAL,
  seat INTEGER,
  type TEXT,
  detail TEXT
);
CREATE TABLE IF NOT EXISTS context_log(
  cl_id TEXT PRIMARY KEY,
  game_id TEXT,
  ts REAL,
  seat INTEGER,
  phase TEXT,
  round INTEGER,
  mode TEXT,
  budget INTEGER,
  used INTEGER,
  candidates INTEGER,
  selected TEXT,
  rationale TEXT,
  prompt TEXT,
  latency REAL
);
"""


class StateStore:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._in_tx = False
        self.pre_commit_hook = None
        with self._lock:
            self._conn.executescript(SCHEMA)
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(context_log)")}
            if "round" not in cols:   # 旧库迁移：补轮次列，用于回放内核对齐
                self._conn.execute("ALTER TABLE context_log ADD COLUMN round INTEGER DEFAULT 0")

    # ---- transactions (used by ToolGateway to make action effects atomic) ----
    def begin_tx(self) -> None:
        with self._lock:
            if self._in_tx:
                raise RuntimeError("transaction already active")
            self._conn.execute("BEGIN IMMEDIATE")
            self._in_tx = True

    def rollback_tx(self) -> None:
        with self._lock:
            if self._in_tx:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                self._in_tx = False

    # ---- game lifecycle ----
    def create_game(self, game_id: str, config: dict, mode: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO games(game_id,config,status,mode,winner,created) VALUES(?,?,?,?,?,?)",
                (game_id, json.dumps(config, ensure_ascii=False), "running", mode, None, time.time()),
            )

    def finish_game(self, game_id: str, winner: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE games SET status=?, winner=? WHERE game_id=?",
                ("finished", winner, game_id),
            )

    def list_games(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM games ORDER BY created DESC").fetchall()
            return [dict(r) for r in rows]

    # ---- state snapshot ----
    def save_state(self, game_id: str, snapshot: dict, version: int = 0) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO state(game_id,snapshot,version,updated) VALUES(?,?,?,?) "
                "ON CONFLICT(game_id) DO UPDATE SET snapshot=excluded.snapshot, version=excluded.version, updated=excluded.updated",
                (game_id, json.dumps(snapshot, ensure_ascii=False), version, time.time()),
            )

    def load_state(self, game_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT snapshot FROM state WHERE game_id=?", (game_id,)).fetchone()
            return json.loads(row["snapshot"]) if row else None

    # ---- events ----
    def _next_seq(self, game_id: str) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(seq),0) AS m FROM events WHERE game_id=?", (game_id,)
        ).fetchone()
        return int(row["m"]) + 1

    def append_event(self, game_id: str, round_: int, phase: str, kind: str, source: str,
                     speaker: int | None, content: str, visibility: dict,
                     raw: dict | None = None, importance: float = 0.5,
                     tags: list[str] | None = None, pinned: bool = False) -> Event:
        with self._lock:
            seq = self._next_seq(game_id)
            ev = new_event(game_id, seq, round_, phase, kind, source, speaker,
                           content, visibility, raw, importance, tags, pinned)
            self._conn.execute(
                "INSERT INTO events(event_id,game_id,seq,round,phase,kind,source,speaker,content,"
                "visibility,raw,importance,tags,pinned,created) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ev.event_id, ev.game_id, ev.seq, ev.round, ev.phase, ev.kind, ev.source,
                 ev.speaker, ev.content, json.dumps(ev.visibility, ensure_ascii=False),
                 json.dumps(ev.raw, ensure_ascii=False), ev.importance,
                 json.dumps(ev.tags, ensure_ascii=False), int(ev.pinned), ev.created),
            )
            return ev

    def all_events(self, game_id: str, since_seq: int = 0) -> list[Event]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM events WHERE game_id=? AND seq>=? ORDER BY seq ASC",
                (game_id, since_seq),
            ).fetchall()
            return [Event.from_row(dict(r)) for r in rows]

    def last_seq(self, game_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(seq),0) AS m FROM events WHERE game_id=?", (game_id,)
            ).fetchone()
            return int(row["m"])

    def visible_events(self, game_id: str, seat: int, role: str, camp: str,
                       since_seq: int = 0) -> list[Event]:
        return [e for e in self.all_events(game_id, since_seq) if e.visible_to(seat, role, camp)]

    # ---- action log / idempotency ----
    def get_action(self, action_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM action_log WHERE action_id=?", (action_id,)).fetchone()
            return dict(row) if row else None

    def begin_action(self, action_id: str, game_id: str, seat: int, action_type: str, payload: dict) -> dict:
        """幂等占位：若已存在则直接返回，否则插入 pending。"""
        with self._lock:
            existing = self.get_action(action_id)
            if existing:
                return existing
            self._conn.execute(
                "INSERT INTO action_log(action_id,game_id,seat,action_type,payload,status,result,event_ids,created,committed) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (action_id, game_id, seat, action_type, json.dumps(payload, ensure_ascii=False),
                 "pending", None, None, time.time(), None),
            )
            return self.get_action(action_id)  # type: ignore[return-value]

    def commit_action(self, action_id: str, result: dict, event_ids: list[str],
                      game_id: str, snapshot: dict, version: int = 0,
                      make_checkpoint: bool = True) -> None:
        """在同一事务内：标记动作完成 + 更新状态 + 写检查点（可在网关开启的外层事务内执行）。"""
        with self._lock:
            outer = self._in_tx
            snap_json = json.dumps(snapshot, ensure_ascii=False)
            try:
                if not outer:
                    self._conn.execute("BEGIN IMMEDIATE")
                    self._in_tx = True
                self._conn.execute(
                    "UPDATE action_log SET status='committed', result=?, event_ids=?, committed=? WHERE action_id=?",
                    (json.dumps(result, ensure_ascii=False), json.dumps(event_ids, ensure_ascii=False),
                     time.time(), action_id),
                )
                self._conn.execute(
                    "INSERT INTO state(game_id,snapshot,version,updated) VALUES(?,?,?,?) "
                    "ON CONFLICT(game_id) DO UPDATE SET snapshot=excluded.snapshot, version=excluded.version, updated=excluded.updated",
                    (game_id, snap_json, version, time.time()),
                )
                if make_checkpoint:
                    self._conn.execute(
                        "INSERT INTO checkpoints(cp_id,game_id,seq,round,phase,snapshot,created) VALUES(?,?,?,?,?,?,?)",
                        (uuid.uuid4().hex, game_id, version, snapshot.get("round", 0),
                         snapshot.get("phase", ""), snap_json, time.time()),
                    )
                if self.pre_commit_hook is not None:
                    self.pre_commit_hook({"action_id": action_id, "game_id": game_id})
                self._conn.execute("COMMIT")
                self._in_tx = False
            except BaseException:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                self._in_tx = False
                raise

    def is_committed(self, action_id: str) -> bool:
        row = self.get_action(action_id)
        return bool(row and row["status"] == "committed")

    def committed_actions(self, game_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM action_log WHERE game_id=? AND status='committed'", (game_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    # ---- checkpoints / recovery ----
    def latest_checkpoint(self, game_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM checkpoints WHERE game_id=? ORDER BY created DESC LIMIT 1", (game_id,)
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["snapshot"] = json.loads(d["snapshot"])
            return d

    def checkpoint_count(self, game_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM checkpoints WHERE game_id=?", (game_id,)
            ).fetchone()
            return int(row["c"])

    # ---- audit / context log ----
    def audit(self, game_id: str, seat: int | None, type_: str, detail: dict) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO audit(audit_id,game_id,ts,seat,type,detail) VALUES(?,?,?,?,?,?)",
                (uuid.uuid4().hex, game_id, time.time(), seat, type_,
                 json.dumps(detail, ensure_ascii=False)),
            )

    def log_context(self, game_id: str, seat: int, phase: str, mode: str, budget: int,
                    used: int, candidates: int, selected: list, rationale: str,
                    prompt: str, latency: float = 0.0, round_: int = 0) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO context_log(cl_id,game_id,ts,seat,phase,round,mode,budget,used,candidates,"
                "selected,rationale,prompt,latency) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (uuid.uuid4().hex, game_id, time.time(), seat, phase, round_, mode, budget, used,
                 candidates, json.dumps(selected, ensure_ascii=False), rationale, prompt, latency),
            )

    def latest_context(self, game_id: str, seat: int | None = None) -> dict | None:
        with self._lock:
            if seat is None:
                row = self._conn.execute(
                    "SELECT * FROM context_log WHERE game_id=? ORDER BY ts DESC LIMIT 1", (game_id,)
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM context_log WHERE game_id=? AND seat=? ORDER BY ts DESC LIMIT 1",
                    (game_id, seat),
                ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["selected"] = json.loads(d["selected"])
            return d

    def context_rows(self, game_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM context_log WHERE game_id=? ORDER BY ts ASC", (game_id,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["selected"] = json.loads(d["selected"] or "[]")
            out.append(d)
        return out

    def context_stats(self, game_id: str) -> dict:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) c, COALESCE(SUM(used),0) sum_used, COALESCE(AVG(used),0) avg_used, "
                "COALESCE(MAX(used),0) max_used, COALESCE(AVG(latency),0) avg_lat FROM context_log WHERE game_id=?",
                (game_id,),
            ).fetchone()
            return dict(row)

    def audit_rows(self, game_id: str, type_: str | None = None) -> list[dict]:
        with self._lock:
            if type_:
                rows = self._conn.execute(
                    "SELECT * FROM audit WHERE game_id=? AND type=? ORDER BY ts ASC", (game_id, type_)
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM audit WHERE game_id=? ORDER BY ts ASC", (game_id,)
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["detail"] = json.loads(d["detail"])
                out.append(d)
            return out

    def close(self) -> None:
        with self._lock:
            self._conn.close()
