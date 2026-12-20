"""P7 完整对局批量评测（真实 DeepSeek API 对局）。

种子 42–71 × 模式 {b0,b1,b2} = 90 局；先跑 42–44 共 9 局试验校准成本与耗时，
配置一致且成功的试验局在后续 90 局运行中直接复用。
每局独立 SQLite 数据库（benchmark_results/game_dbs/）与完整结果 JSON（benchmark_results/games/），
记录胜负、轮次、LLM 调用/失败/回退、越权拦截、Token 总量、每步输入 Token、
每轮 Token、每步 LLM 延迟均值/P95、耗时与数据库大小；失败样本保留不隐藏。
注意：不同长度对局的总耗时只作描述，不能当作内核开销比较。
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, pct  # noqa: E402
from rolememos.config import load_config  # noqa: E402
from rolememos.store import StateStore  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GAMES_DIR = RESULTS / "games"
DB_DIR = RESULTS / "game_dbs"
# 费用估算单价（示例：2 元/百万输入 Token，8 元/百万输出 Token；非实际报价）
PRICE_INPUT_PER_M = 2.0
PRICE_OUTPUT_PER_M = 8.0

GAME_FIELDS = [
    "game_id", "batch", "mode", "seed", "config_hash", "model", "temperature",
    "max_tokens", "winner", "rounds", "elapsed_s", "wall_s", "steps",
    "llm_calls", "llm_errors", "fallbacks", "denied", "prompt_tokens",
    "completion_tokens", "total_tokens", "ctx_calls", "ctx_avg_tokens",
    "ctx_max_tokens", "ctx_avg_llm_latency_ms", "ctx_p95_llm_latency_ms",
    "ctx_max_llm_latency_ms", "per_round_tokens", "events_total",
    "events_public", "events_private", "db_bytes", "status", "success",
    "error", "started_at", "finished_at", "api_cost_est_yuan", "resumed",
]


def _code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted((ROOT / "rolememos").glob("*.py")):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()


def _config_digest(cfg, mode: str, seed: int) -> tuple[str, dict]:
    d = {
        "model": cfg.api.model, "base_url": cfg.api.base_url,
        "temperature": cfg.api.temperature, "max_tokens": cfg.api.max_tokens,
        "timeout": cfg.api.timeout, "max_retries": cfg.api.max_retries,
        "mode": mode, "seed": seed,
        "runtime": dict(cfg.runtime.__dict__),
        "rules": dict(cfg.rules.__dict__),
        "memory": dict(cfg.memory.__dict__),
        "code_hash": _code_hash(),
    }
    s = json.dumps(d, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16], d


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _build_row(mode: str, seed: int, config_hash: str, cfg, result: dict,
               store: StateStore, game_id: str, started_at: str, finished_at: str,
               wall_s: float, bank: str) -> dict:
    ctx_rows = store.context_rows(game_id)
    events = store.all_events(game_id)
    by_round: dict[str, dict] = {}
    lats = []
    useds = []
    for r in ctx_rows:
        rk = str(r.get("round", 0))
        e = by_round.setdefault(rk, {"calls": 0, "tokens": 0})
        e["calls"] += 1
        e["tokens"] += int(r.get("used") or 0)
        useds.append(int(r.get("used") or 0))
        lats.append(float(r.get("latency") or 0.0) * 1000.0)
    db_bytes = 0
    db_path = Path(store.path)
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db_path) + suffix)
        if p.exists():
            db_bytes += p.stat().st_size
    public_n = sum(1 for e in events if e.visibility.get("scope") == "public")
    pt = int(result.get("prompt_tokens", 0))
    ct = int(result.get("completion_tokens", 0))
    cost = pt / 1e6 * PRICE_INPUT_PER_M + ct / 1e6 * PRICE_OUTPUT_PER_M
    row = {
        "game_id": game_id, "batch": bank, "mode": mode, "seed": seed,
        "config_hash": config_hash, "model": cfg.api.model,
        "temperature": cfg.api.temperature, "max_tokens": cfg.api.max_tokens,
        "winner": result.get("winner", ""), "rounds": result.get("rounds", ""),
        "elapsed_s": result.get("elapsed", ""), "wall_s": round(wall_s, 3),
        "steps": result.get("steps", ""),
        "llm_calls": result.get("llm_calls", ""),
        "llm_errors": result.get("llm_errors", ""),
        "fallbacks": result.get("fallbacks", ""),
        "denied": result.get("denied", ""),
        "prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct,
        "ctx_calls": len(ctx_rows),
        "ctx_avg_tokens": round(sum(useds) / len(useds), 2) if useds else "",
        "ctx_max_tokens": max(useds) if useds else "",
        "ctx_avg_llm_latency_ms": round(sum(lats) / len(lats), 2) if lats else "",
        "ctx_p95_llm_latency_ms": round(pct(lats, 95), 2) if lats else "",
        "ctx_max_llm_latency_ms": round(max(lats), 2) if lats else "",
        "per_round_tokens": json.dumps(by_round, ensure_ascii=False),
        "events_total": len(events), "events_public": public_n,
        "events_private": len(events) - public_n,
        "db_bytes": db_bytes,
        "status": "finished", "success": 1, "error": "",
        "started_at": started_at, "finished_at": finished_at,
        "api_cost_est_yuan": round(cost, 4), "resumed": 0,
    }
    return row


def run_game_task(task: tuple) -> dict:
    mode, seed, out_name = task
    cfg = load_config()
    game_id = f"bench-{mode}-{seed}"
    bank = "trial" if seed in (42, 43, 44) else "full"
    config_hash, cfg_full = _config_digest(cfg, mode, seed)
    res_path = GAMES_DIR / f"{game_id}.json"
    if res_path.exists():
        try:
            old = json.loads(res_path.read_text(encoding="utf-8"))
            meta = old.get("__bench__") or {}
            if meta.get("config_hash") == config_hash and meta.get("row", {}).get("success") == 1:
                row = dict(meta["row"])
                row["resumed"] = 1
                return row
        except Exception:
            pass
    db_path = DB_DIR / f"{game_id}.db"
    for suffix in ("", "-wal", "-shm", "-journal"):
        p = Path(str(db_path) + suffix)
        if p.exists():
            p.unlink()
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    t_wall = time.perf_counter()
    from rolememos.game import Game
    store = StateStore(db_path)
    row = None
    result = None
    err = ""
    try:
        game = Game(cfg, mode=mode, seed=seed, store=store, game_id=game_id)
        result = asyncio.run(game.run())
        finished_at = time.strftime("%Y-%m-%d %H:%M:%S")
        wall_s = time.perf_counter() - t_wall
        row = _build_row(mode, seed, config_hash, cfg, result, store,
                         game_id, started_at, finished_at, wall_s, bank)
        payload = dict(result)
        payload["__bench__"] = {
            "config_hash": config_hash, "config": cfg_full,
            "price_input_per_m": PRICE_INPUT_PER_M,
            "price_output_per_m": PRICE_OUTPUT_PER_M,
            "row": row,
        }
        res_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    except Exception as e:
        finished_at = time.strftime("%Y-%m-%d %H:%M:%S")
        err = f"{type(e).__name__}: {e}"
        row = {k: "" for k in GAME_FIELDS}
        row.update({
            "game_id": game_id, "batch": bank, "mode": mode, "seed": seed,
            "config_hash": config_hash, "model": cfg.api.model,
            "temperature": cfg.api.temperature, "max_tokens": cfg.api.max_tokens,
            "status": "failed", "success": 0, "error": err[:300],
            "started_at": started_at, "finished_at": finished_at,
            "wall_s": round(time.perf_counter() - t_wall, 3),
            "api_cost_est_yuan": 0.0, "resumed": 0,
        })
        try:
            res_path.write_text(json.dumps({
                "__bench__": {"config_hash": config_hash, "config": cfg_full,
                              "row": row},
                "traceback": traceback.format_exc()[-2000:],
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    finally:
        try:
            store.close()
        except Exception:
            pass
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42-44")
    ap.add_argument("--modes", default="b0,b1,b2")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--out", default="games_raw.csv")
    args = ap.parse_args()

    GAMES_DIR.mkdir(parents=True, exist_ok=True)
    DB_DIR.mkdir(parents=True, exist_ok=True)
    seeds = parse_seeds(args.seeds)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    tasks = [(m, s, args.out) for m in modes for s in seeds]
    print(f"[games] modes={modes} seeds={seeds[0]}..{seeds[-1]} n={len(tasks)} "
          f"parallel={args.parallel} out={args.out}", flush=True)

    cfg = load_config()
    if not cfg.api.api_key:
        raise SystemExit("缺少 DeepSeek API Key（config.json 或 DEEPSEEK_API_KEY）")

    rows: list[dict] = []
    t0 = time.time()
    done = 0
    if args.parallel <= 1:
        for m, s, _ in tasks:
            r = run_game_task((m, s, args.out))
            rows.append(r)
            done += 1
            print(f"[games] {done}/{len(tasks)} {r['game_id']} winner={r.get('winner')} "
                  f"rounds={r.get('rounds')} calls={r.get('llm_calls')} "
                  f"err={r.get('llm_errors')} fb={r.get('fallbacks')} "
                  f"elapsed={r.get('elapsed_s')}s resumed={r.get('resumed')} "
                  f"wall={time.time() - t0:.0f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.parallel) as ex:
            futs = {ex.submit(run_game_task, t): t for t in tasks}
            for fut in as_completed(futs):
                r = fut.result()
                rows.append(r)
                done += 1
                print(f"[games] {done}/{len(tasks)} {r['game_id']} winner={r.get('winner')} "
                      f"rounds={r.get('rounds')} calls={r.get('llm_calls')} "
                      f"err={r.get('llm_errors')} fb={r.get('fallbacks')} "
                      f"elapsed={r.get('elapsed_s')}s resumed={r.get('resumed')} "
                      f"wall={time.time() - t0:.0f}s", flush=True)

    mode_order = {"b0": 0, "b1": 1, "b2": 2}
    rows.sort(key=lambda r: (mode_order.get(r["mode"], 9), r["seed"]))
    out_path = RESULTS / args.out
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=GAME_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in GAME_FIELDS})

    ok = sum(int(r.get("success") or 0) for r in rows)
    resumed = sum(int(r.get("resumed") or 0) for r in rows)
    fresh = [r for r in rows if not int(r.get("resumed") or 0) and int(r.get("success") or 0)]
    pt = sum(int(r.get("prompt_tokens") or 0) for r in fresh)
    ct = sum(int(r.get("completion_tokens") or 0) for r in fresh)
    cost = sum(float(r.get("api_cost_est_yuan") or 0) for r in fresh)
    print(f"[games] wrote {len(rows)} rows -> {out_path} success={ok}/{len(rows)} "
          f"resumed={resumed} fresh={len(fresh)} fresh_prompt_tokens={pt} "
          f"fresh_completion_tokens={ct} fresh_cost_est_yuan={cost:.4f} "
          f"total_wall={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
