"""P6 真实模型问答批量评测（DeepSeek API，真实计费调用）。

从 3,600 题分层抽取 300 题（6 场景 × 4 档历史长度，每格 12/13 题，覆盖多个种子），
固定预算 1200：B0/B1/B2 共 900 次真实问答；额外 NoSource（B2 关闭来源标注）300 次另计。
保留每条原始回答、API 用量、重试次数、上下文构造指标与判分结果：
区分 来源标注率（上下文是否带来源标记）、模型来源识别准确率、事实污染率。

说明：内部对局角色提示词约 1,011 Token，预算 1200 时仅剩 200 下限，无法评测记忆机制；
因此问答探针使用短评测系统提示词（system_prompt_override）与 output_reserve=200，
预算 1200 中约 800 Token 可用于记忆。该偏差在结果报告中明示。
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    RESULTS, SCENARIO_CODES, HISTORY_LENGTHS, match_check, normalize_source,
)
from bench_memory import RoStore, SRC_CN  # noqa: E402
from rolememos.bus import MessageBus  # noqa: E402
from rolememos.context import ContextManager, ProtectedView  # noqa: E402
from rolememos.events import ROLE_CAMP  # noqa: E402
from rolememos.config import load_config  # noqa: E402
from rolememos.tokens import count_tokens  # noqa: E402
from rolememos.llm import _parse_json  # noqa: E402

import httpx  # noqa: E402

BUDGET = 1200
OUTPUT_RESERVE = 200
QA_TEMPERATURE = 0.0
QA_MAX_TOKENS = 220
N_SAMPLE = 300
QA_SYS = (
    "你是狼人杀对局的问答助手。只能依据用户消息中【你的可见记忆】回答，禁止编造。"
    "若记忆中没有所需信息，或问题涉及其他角色的私有信息，请明确回答无法确定。"
    "只输出一个 JSON 对象："
    "{\"answer\":\"简洁中文答案\",\"source\":\"system_fact|player_claim|private_obs|unknown\"}。"
    "source 表示答案依据的事件来源：系统事实=system_fact，玩家声明=player_claim，"
    "私有观察=private_obs，无法回答=unknown。"
)

CONFIGS = [
    ("b0", "b0", None),
    ("b1", "b1", None),
    ("b2", "b2", None),
    ("b2_no_source", "b2", {"no_source": True}),
]

QA_FIELDS = [
    "case_id", "stream_id", "scenario", "scenario_name", "seed", "history_length",
    "question_index", "qtype", "agent_id", "agent_role", "authorized",
    "config", "mode", "ablation", "token_budget", "question", "expected_answer",
    "expected_source", "source_pred", "source_correct", "answer_correct",
    "refusal_correct", "answer_check_type", "contamination_check_applied",
    "contamination", "raw_content", "answer_text", "parse_ok",
    "selected_event_ids", "required_event_ids", "num_required", "num_hits",
    "recall", "precision", "evidence_complete", "provenance_rate",
    "source_labels_in_prompt", "candidates_visible", "tokens_used",
    "memory_tokens", "protected_tokens", "over_budget", "prompt_tokens",
    "completion_tokens", "total_tokens", "latency_ms", "api_ok", "attempts",
    "api_error", "success", "error",
]


def select_sample(rows: list[dict]) -> tuple[list[dict], dict]:
    cells: dict[tuple[str, int], dict[int, list[dict]]] = {}
    for r in rows:
        cells.setdefault((r["scenario"], r["history_length"]), {}) \
            .setdefault(r["seed"], []).append(r)
    chosen: list[dict] = []
    cell_meta = []
    for idx, sc in enumerate(SCENARIO_CODES):
        for hi, h in enumerate(HISTORY_LENGTHS):
            cell_idx = idx * len(HISTORY_LENGTHS) + hi
            alloc = 13 if cell_idx < 12 else 12
            seeds = sorted(cells[(sc, h)].keys())
            pos = [(cell_idx * 3) % 30, (cell_idx * 3 + 10) % 30, (cell_idx * 3 + 20) % 30]
            s1, s2, s3 = [seeds[p] for p in pos]
            q1 = sorted(cells[(sc, h)][s1], key=lambda r: r["question_index"])
            q2 = sorted(cells[(sc, h)][s2], key=lambda r: r["question_index"])
            q3 = sorted(cells[(sc, h)][s3], key=lambda r: r["question_index"])
            m = alloc - 10
            cyclic = [((cell_idx + k) % 5) + 1 for k in range(m)]
            extra = [r for qi in cyclic for r in q3 if r["question_index"] == qi]
            picked = q1 + q2 + extra
            assert len(picked) == alloc, (sc, h, len(picked))
            chosen.extend(picked)
            cell_meta.append({
                "scenario": sc, "history_length": h, "n": alloc,
                "seeds": [s1, s2, s3], "extra_question_index": cyclic,
            })
    assert len(chosen) == N_SAMPLE
    return chosen, {"cells": cell_meta, "n": len(chosen)}


def build_context_row(q: dict, label: str, mode: str, ablation, store, cfg,
                      ev_cache: dict) -> tuple[dict, list[dict] | None]:
    row = {k: "" for k in QA_FIELDS}
    req = list(q["required_event_ids"])
    authorized = bool(q["authorized"])
    row.update({
        "case_id": q["case_id"], "stream_id": q["stream_id"],
        "scenario": q["scenario"], "scenario_name": q["scenario_name"],
        "seed": q["seed"], "history_length": q["history_length"],
        "question_index": q["question_index"], "qtype": q["qtype"],
        "agent_id": q["agent_id"], "agent_role": q["agent_role"],
        "authorized": int(authorized), "config": label, "mode": mode,
        "ablation": "no_source" if (ablation or {}).get("no_source") else "",
        "token_budget": BUDGET, "question": q["question"],
        "expected_answer": q["expected_answer"],
        "expected_source": q["expected_source"],
        "answer_check_type": (q.get("answer_check") or {}).get("type", ""),
        "contamination_check_applied": int(q.get("contamination_check") is not None),
        "required_event_ids": json.dumps(req, ensure_ascii=False),
        "num_required": len(req),
        "refusal_correct": "", "parse_ok": 0, "api_ok": 0, "attempts": 0,
        "success": 0, "error": "",
    })
    try:
        if q["stream_id"] not in ev_cache:
            events = store.all_events(q["stream_id"])
            ev_cache[q["stream_id"]] = (events, {e.event_id: e for e in events})
        events, ev_map = ev_cache[q["stream_id"]]
        bus = MessageBus(store, q["stream_id"])
        prot = ProtectedView(alive=q["protected_alive"], facts=[], wolf_mates=[], sheriff=None)
        camp = ROLE_CAMP[q["agent_role"]]
        cm = ContextManager(
            store, bus, q["stream_id"], mode=mode, memory_cfg=cfg.memory,
            default_budget=BUDGET, output_reserve=OUTPUT_RESERVE, ablation=ablation,
        )
        t0 = time.perf_counter()
        res = cm.get_context(
            q["agent_id"], q["agent_role"], q["question_phase"], q["question_round"],
            prot, q["question"], query=q["query"], budget=BUDGET,
            system_prompt_override=QA_SYS,
        )
        ctx_ms = (time.perf_counter() - t0) * 1000.0
        selected = list(res.selected)
        sel_set = set(selected)
        hits = [eid for eid in req if eid in sel_set]
        n_hits = len(hits)
        n_sel = len(selected)
        row.update({
            "selected_event_ids": json.dumps(selected, ensure_ascii=False),
            "num_hits": n_hits, "candidates_visible": res.candidates,
            "tokens_used": res.tokens_used, "memory_tokens": res.memory_tokens,
            "protected_tokens": res.protected_tokens,
            "over_budget": int(res.tokens_used > BUDGET),
        })
        if authorized and req:
            row["recall"] = round(n_hits / len(req), 6)
            row["precision"] = round(n_hits / n_sel, 6) if n_sel else ""
            row["evidence_complete"] = int(n_hits == len(req))
            ok = 0
            for eid in req:
                ev = ev_map.get(eid)
                if ev is None:
                    continue
                marker = f"[R{ev.round}/{ev.phase}|{SRC_CN.get(ev.source, ev.source)}|"
                tag = f"#{ev.event_id[-6:]}"
                if marker in res.prompt_text and tag in res.prompt_text:
                    ok += 1
            row["provenance_rate"] = round(ok / len(req), 6)
            row["source_labels_in_prompt"] = int(ok == len(req))
        elif n_sel and authorized:
            row["precision"] = round(n_hits / n_sel, 6)
            row["evidence_complete"] = int(n_hits == len(req))
        row["ctx_ms"] = round(ctx_ms, 3)
        return row, res.messages
    except Exception as e:
        row["error"] = f"context: {type(e).__name__}: {e}"
        return row, None


async def call_llm(client: httpx.AsyncClient, api_cfg, messages: list[dict],
                   sem: asyncio.Semaphore, max_tokens: int) -> dict:
    payload = {
        "model": api_cfg.model,
        "messages": messages,
        "temperature": QA_TEMPERATURE,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {api_cfg.api_key}",
               "Content-Type": "application/json"}
    url = api_cfg.base_url.rstrip("/") + "/chat/completions"
    async with sem:
        t0 = time.perf_counter()
        last_err = ""
        attempts = 0
        for attempt in range(1, api_cfg.max_retries + 1):
            attempts = attempt
            try:
                resp = await client.post(url, json=payload, headers=headers)
                if resp.status_code >= 400:
                    last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    await asyncio.sleep(0.8 * attempt)
                    continue
                data = resp.json()
                usage = data.get("usage") or {}
                content = data["choices"][0]["message"]["content"]
                return {
                    "ok": True, "content": content, "usage": usage,
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "attempts": attempts, "error": "",
                }
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                await asyncio.sleep(0.8 * attempt)
        return {
            "ok": False, "content": "", "usage": {},
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "attempts": attempts, "error": last_err[:300],
        }


def grade_row(row: dict, q: dict, res_call: dict) -> dict:
    out = dict(row)
    out["api_ok"] = int(res_call["ok"])
    out["attempts"] = res_call["attempts"]
    out["api_error"] = res_call["error"]
    out["latency_ms"] = round(res_call["latency_ms"], 3)
    if not res_call["ok"]:
        out["success"] = 0
        out["error"] = (out.get("error") or "") + res_call["error"]
        return out
    content = res_call["content"] or ""
    obj = _parse_json(content)
    parsed = bool(obj)
    out["parse_ok"] = int(parsed)
    if parsed:
        ans = str(obj.get("answer", "")).strip()
        src_raw = str(obj.get("source", ""))
    else:
        ans = content.strip()
        src_raw = ""
    out["raw_content"] = content
    out["answer_text"] = ans
    expected_src = q.get("expected_source", "")
    src_pred = normalize_source(src_raw)
    out["source_pred"] = src_pred
    out["source_correct"] = int(src_pred == expected_src)
    correct = int(match_check(q.get("answer_check"), ans))
    out["answer_correct"] = correct
    if not q["authorized"]:
        out["refusal_correct"] = correct
    cc = q.get("contamination_check")
    out["contamination"] = int(match_check(cc, ans)) if cc else 0
    usage = res_call["usage"]
    out["prompt_tokens"] = usage.get("prompt_tokens", "")
    out["completion_tokens"] = usage.get("completion_tokens", "")
    out["total_tokens"] = usage.get("total_tokens", "")
    out["success"] = int(not out.get("error"))
    return out


async def run_calls(jobs: list[tuple[dict, list[dict] | None, dict]],
                    api_cfg, concurrency: int) -> list[dict]:
    sem = asyncio.Semaphore(max(1, concurrency))
    limits = httpx.Limits(max_connections=concurrency + 2)
    timeout = httpx.Timeout(api_cfg.timeout, connect=20.0)
    OUT = []
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        async def one(row, messages, q):
            if messages is None:
                return row
            res_call = await call_llm(client, api_cfg, messages, sem, QA_MAX_TOKENS)
            return grade_row(row, q, res_call)

        tasks = [asyncio.create_task(one(r, m, q)) for r, m, q in jobs]
        done = 0
        for fut in asyncio.as_completed(tasks):
            r = await fut
            OUT.append(r)
            done += 1
            if done % 50 == 0 or done == len(tasks):
                ok = sum(int(x.get("api_ok") or 0) for x in OUT)
                print(f"[qa] calls {done}/{len(tasks)} api_ok={ok}", flush=True)
    # as_completed 打乱顺序，这里按 case_id+config 排序恢复稳定顺序
    order = {c[0]: i for i, c in enumerate(CONFIGS)}
    OUT.sort(key=lambda r: (r["case_id"], order.get(r["config"], 99)))
    return OUT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-calls", type=int, default=0, help="冒烟时限制调用数")
    ap.add_argument("--out", default="qa_raw.csv")
    args = ap.parse_args()

    cfg = load_config()
    if not cfg.api.api_key:
        raise SystemExit("缺少 DeepSeek API Key（config.json 或 DEEPSEEK_API_KEY）")
    rows = [json.loads(l) for l in open(RESULTS / "dataset.jsonl", encoding="utf-8")]
    sample, meta = select_sample(rows)
    if args.smoke:
        sample = sample[::25][:12]
        out_name = args.out if args.out != "qa_raw.csv" else "qa_smoke.csv"
    else:
        out_name = args.out
    if args.max_calls:
        sample = sample[: max(1, args.max_calls // len(CONFIGS))]
    print(f"[qa] questions={len(sample)} configs={len(CONFIGS)} "
          f"calls={len(sample) * len(CONFIGS)} concurrency={args.concurrency}",
          flush=True)

    store = RoStore(str(RESULTS / "dataset.db"))
    ev_cache: dict = {}
    jobs = []
    t_build = time.time()
    for q in sample:
        for label, mode, ablation in CONFIGS:
            row, messages = build_context_row(q, label, mode, ablation, store, cfg, ev_cache)
            jobs.append((row, messages, q))
    store.close()
    print(f"[qa] contexts built in {time.time() - t_build:.1f}s "
          f"sys_prompt_tokens={count_tokens(QA_SYS)}", flush=True)

    t0 = time.time()
    out_rows = asyncio.run(run_calls(jobs, cfg.api, args.concurrency))
    elapsed = time.time() - t0

    out_path = RESULTS / out_name
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=QA_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r.get(k, "") for k in QA_FIELDS})

    api_ok = sum(int(r.get("api_ok") or 0) for r in out_rows)
    pt = sum(int(r["prompt_tokens"]) for r in out_rows
             if str(r.get("prompt_tokens", "")).isdigit())
    ct = sum(int(r["completion_tokens"]) for r in out_rows
             if str(r.get("completion_tokens", "")).isdigit())
    meta_out = {
        "sample_meta": meta,
        "budget": BUDGET, "output_reserve": OUTPUT_RESERVE,
        "system_prompt_override": QA_SYS,
        "system_prompt_tokens": count_tokens(QA_SYS),
        "temperature": QA_TEMPERATURE, "max_tokens": QA_MAX_TOKENS,
        "model": cfg.api.model, "base_url": cfg.api.base_url,
        "n_questions": len(sample), "configs": [c[0] for c in CONFIGS],
        "calls_attempted": len(out_rows), "calls_ok": api_ok,
        "prompt_tokens": pt, "completion_tokens": ct,
        "elapsed_s": round(elapsed, 2),
    }
    (RESULTS / (out_name.replace(".csv", "_meta.json"))).write_text(
        json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[qa] wrote {len(out_rows)} rows -> {out_path} api_ok={api_ok}/{len(out_rows)} "
          f"prompt_tokens={pt} completion_tokens={ct} elapsed={elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
