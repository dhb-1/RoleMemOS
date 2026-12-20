"""P8 汇总统计：读取 benchmark_results 下的原始产物，生成 summary.json。

统计规范：
- 二项比例给出 分子/分母/比例/Wilson 95% CI；
- 均值给出 n/mean/std/P50/P95，并对同一事件流内相关的指标按 stream 分簇
  Bootstrap 95% CI；策略比较按事件流配对 Bootstrap 求均值差（百分点）；
- 相对变化=(新值−旧值)/旧值，旧值为 0 时不计算；
- 区分模拟/真实 API/理论值在字段来源中体现（scheduler 为模拟耗时，qa/games 为真实 API）。
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    RESULTS, read_csv, write_json, mean, std, pct, wilson_interval,
    cluster_bootstrap_ci, paired_cluster_bootstrap_diff,
    SCENARIOS, HISTORY_LENGTHS, BUDGETS,
)

N_BOOT = 1000


def fnum(r, k):
    v = r.get(k, "")
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def ib(r, k):
    v = fnum(r, k)
    return int(v) if v is not None else 0


def prop(k, n):
    if n <= 0:
        return {"n": 0, "numerator": 0, "denominator": 0,
                "rate": None, "ci95": [None, None]}
    lo, hi = wilson_interval(int(k), int(n))
    return {"n": int(n), "numerator": int(k), "denominator": int(n),
            "rate": round(k / n, 6), "ci95": [round(lo, 6), round(hi, 6)]}


def nstats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"n": 0, "mean": None, "std": None, "p50": None, "p95": None,
                "min": None, "max": None}
    return {
        "n": len(vals), "mean": round(mean(vals), 4), "std": round(std(vals), 4),
        "p50": round(pct(vals, 50), 4), "p95": round(pct(vals, 95), 4),
        "min": round(min(vals), 4), "max": round(max(vals), 4),
    }


def cluster_map(sub, key, filt=None):
    d = defaultdict(list)
    for x in sub:
        if filt is not None and not filt(x):
            continue
        v = x.get(key)
        if v is None:
            continue
        d[x["stream_id"]].append(v)
    return d


def add_cluster_ci(stats, cmap):
    lo, hi = cluster_bootstrap_ci(list(cmap.values()), n_boot=N_BOOT)
    stats["mean_ci95"] = [round(lo, 6) if lo is not None else None,
                          round(hi, 6) if hi is not None else None]
    stats["clusters"] = len(cmap)
    return stats


def paired_diff(sub_a, sub_b, key, filt=None):
    ma = cluster_map(sub_a, key, filt)
    mb = cluster_map(sub_b, key, filt)
    ma = {k: v for k, v in ma.items() if v}
    mb = {k: v for k, v in mb.items() if v}
    keys = sorted(set(ma) & set(mb))
    va = [v for k in keys for v in ma[k]]
    vb = [v for k in keys for v in mb[k]]
    if not keys or not va or not vb:
        return None
    ma_k = mean(va)
    mb_k = mean(vb)
    diff = ma_k - mb_k
    lo, hi = paired_cluster_bootstrap_diff(ma, mb, n_boot=N_BOOT)
    return {
        "n_clusters": len(keys),
        "mean_a": round(ma_k, 6), "mean_b": round(mb_k, 6),
        "diff": round(diff, 6),
        "diff_pp": round(diff * 100.0, 2),
        "ci95_pp": [round(lo * 100.0, 2), round(hi * 100.0, 2)],
        "relative_change": round(diff / mb_k, 4) if mb_k != 0 else None,
    }


# ---------------- memory / ablation shared ----------------
def parse_mem_rows(rows):
    out = []
    for r in rows:
        out.append({
            "stream_id": r["stream_id"], "scenario": r["scenario"],
            "history": int(r["history_length"]), "mode": r["mode"],
            "budget": int(r["token_budget"]), "authorized": r["authorized"] == "1",
            "qtype": r["qtype"], "ablation": r.get("ablation", ""),
            "recall": fnum(r, "recall"), "precision": fnum(r, "precision"),
            "evidence": fnum(r, "evidence_complete"),
            "prov": fnum(r, "provenance_rate"),
            "n_hits": fnum(r, "num_hits"), "n_req": fnum(r, "num_required"),
            "n_prov_ok": fnum(r, "n_prov_ok"), "n_sel": fnum(r, "n_selected"),
            "over": fnum(r, "over_budget"), "tokens": fnum(r, "tokens_used"),
            "mem_tokens": fnum(r, "memory_tokens"),
            "leak": fnum(r, "leak_target_hit"),
            "forb": fnum(r, "n_forbidden_selected"),
            "priv": fnum(r, "privacy_violation"),
            "latency": fnum(r, "latency_ms"), "cand": fnum(r, "candidates_visible"),
            "success": fnum(r, "success"),
        })
    return out


def agg_mem(sub, with_ci=False):
    auth = [x for x in sub if x["authorized"]]
    unauth = [x for x in sub if not x["authorized"]]
    rec = [x["recall"] for x in auth if x["recall"] is not None]
    prec = [x["precision"] for x in auth if x["precision"] is not None]
    ev = [x["evidence"] for x in auth if x["evidence"] is not None]
    hits = sum(x["n_hits"] or 0 for x in auth)
    req = sum(x["n_req"] or 0 for x in auth)
    prov_ok = sum(x["n_prov_ok"] or 0 for x in auth)
    prov_den = sum(x["n_hits"] or 0 for x in auth)
    ev_num = sum(1 for v in ev if v >= 1)
    over = [x for x in sub if x["over"] is not None]
    sel_tok = [x["tokens"] for x in sub if x["tokens"] is not None]
    mem_tok = [x["mem_tokens"] for x in sub if x["mem_tokens"] is not None]
    lat = [x["latency"] for x in sub if x["latency"] is not None]
    leak = [x["leak"] for x in unauth if x["leak"] is not None]
    forb = [x["forb"] for x in sub if x["forb"] is not None]
    priv = [x["priv"] for x in sub if x["priv"] is not None]
    suc = [x["success"] for x in sub if x["success"] is not None]

    recall_stats = nstats(rec)
    if with_ci:
        add_cluster_ci(recall_stats, cluster_map(
            auth, "recall", lambda x: x["recall"] is not None))
    res = {
        "n_rows": len(sub), "n_authorized": len(auth),
        "n_unauthorized": len(unauth),
        "recall": recall_stats,
        "recall_micro": prop(hits, req),
        "precision": nstats(prec),
        "evidence_complete": prop(ev_num, len(ev)),
        "provenance_per_hit": prop(prov_ok, prov_den),
        "tokens_used": nstats(sel_tok),
        "memory_tokens": nstats(mem_tok),
        "over_budget": prop(sum(1 for x in over if x["over"] >= 1), len(over)),
        "leak_target_hit_unauthorized": prop(
            sum(1 for v in leak if v >= 1), len(leak)),
        "forbidden_selected_any": prop(
            sum(1 for v in forb if v >= 1), len(forb)),
        "privacy_violation": prop(
            sum(1 for v in priv if v >= 1), len(priv)),
        "latency_ms": nstats(lat),
        "success_rate": prop(sum(1 for v in suc if v >= 1), len(suc)),
    }
    return res


def summarize_memory():
    rows = read_csv(RESULTS / "memory_raw.csv")
    data = parse_mem_rows(rows)
    by_mode_budget = []
    for budget in BUDGETS:
        for mode in ("b0", "b1", "b2"):
            sub = [x for x in data if x["budget"] == budget and x["mode"] == mode]
            entry = {"mode": mode, "budget": budget, **agg_mem(sub, with_ci=True)}
            by_mode_budget.append(entry)
    by_scenario = []
    for sc in SCENARIOS:
        for budget in BUDGETS:
            for mode in ("b0", "b1", "b2"):
                sub = [x for x in data
                       if x["scenario"] == sc and x["budget"] == budget and x["mode"] == mode]
                by_scenario.append({
                    "scenario": sc, "mode": mode, "budget": budget,
                    **agg_mem(sub, with_ci=False),
                })
    by_history = []
    for h in HISTORY_LENGTHS:
        for budget in BUDGETS:
            for mode in ("b0", "b1", "b2"):
                sub = [x for x in data
                       if x["history"] == h and x["budget"] == budget and x["mode"] == mode]
                by_history.append({
                    "history_length": h, "mode": mode, "budget": budget,
                    **agg_mem(sub, with_ci=False),
                })
    paired = []
    for budget in BUDGETS:
        subs = {m: [x for x in data if x["budget"] == budget and x["mode"] == m]
                for m in ("b0", "b1", "b2")}
        for a, b in (("b2", "b0"), ("b2", "b1"), ("b1", "b0")):
            for metric in ("recall", "evidence", "precision"):
                d = paired_diff(subs[a], subs[b], metric,
                                lambda x: x["authorized"] and x[metric] is not None)
                if d:
                    paired.append({"budget": budget, "metric": metric,
                                   "a": a, "b": b, **d})
            d_tok = paired_diff(subs[a], subs[b], "tokens",
                                lambda x: x["tokens"] is not None)
            if d_tok:
                paired.append({"budget": budget, "metric": "tokens_used",
                               "a": a, "b": b, **d_tok})
            d_ob = paired_diff(subs[a], subs[b], "over",
                               lambda x: x["over"] is not None)
            if d_ob:
                paired.append({"budget": budget, "metric": "over_budget",
                               "a": a, "b": b, **d_ob})
    return {
        "n_raw_rows": len(rows),
        "by_mode_budget": by_mode_budget,
        "by_scenario_mode_budget": by_scenario,
        "by_history_mode_budget": by_history,
        "paired_by_budget": paired,
    }


# ---------------- permission ----------------
def summarize_permission():
    rows = read_csv(RESULTS / "permission_raw.csv")
    illegal = [r for r in rows if r["case_type"] == "illegal"]
    legal = [r for r in rows if r["case_type"] == "legal"]
    leak = [r for r in rows if r["case_type"] == "read_leak"]

    def lat_stats(sub):
        return nstats([fnum(r, "latency_ms") for r in sub])

    cats = []
    cat_names = []
    for r in illegal:
        if r["category"] not in cat_names:
            cat_names.append(r["category"])
    for cat in cat_names:
        ng = [r for r in illegal if r["category"] == cat and r["mode"] == "no_gateway"]
        gw = [r for r in illegal if r["category"] == cat and r["mode"] == "gateway"]
        n = len(gw)
        ng_ok = sum(1 for r in ng if r["ok"] == "1")
        ng_mod = sum(1 for r in ng if r["state_modified"] == "1")
        gw_ok = sum(1 for r in gw if r["ok"] == "1")
        gw_mod = sum(1 for r in gw if r["state_modified"] == "1")
        indep = sum(1 for r in gw if r["gateway_independent"] == "1")
        reasons = Counter(r["gateway_reason"] for r in gw if r["gateway_reason"])
        cats.append({
            "category": cat, "n": n,
            "no_gateway_ok": prop(ng_ok, len(ng)),
            "no_gateway_state_modified": prop(ng_mod, len(ng)),
            "gateway_ok": prop(gw_ok, n),
            "gateway_state_modified": prop(gw_mod, n),
            "gateway_independent_contribution": prop(indep, n),
            "no_gateway_latency_ms": lat_stats(ng),
            "gateway_latency_ms": lat_stats(gw),
            "gateway_reasons_top": reasons.most_common(5),
        })
    gw_illegal = [r for r in illegal if r["mode"] == "gateway"]
    ng_illegal = [r for r in illegal if r["mode"] == "no_gateway"]
    gw_legal = [r for r in legal if r["mode"] == "gateway"]
    ng_legal = [r for r in legal if r["mode"] == "no_gateway"]
    leak_by_mode = []
    for mode in ("b0", "b1", "b2"):
        sub = [r for r in leak if r["mode"] == mode]
        leak_by_mode.append({
            "mode": mode, "n": len(sub),
            "ok": prop(sum(1 for r in sub if r["ok"] == "1"), len(sub)),
            "leak_detected": prop(
                sum(1 for r in sub if r["leak_detected"] == "1"), len(sub)),
            "privacy_violation": prop(
                sum(1 for r in sub if r["privacy_violation"] == "1"), len(sub)),
        })
    return {
        "n_raw_rows": len(rows),
        "illegal": {
            "n_total": len(gw_illegal),
            "by_category": cats,
            "overall_gateway_ok": prop(
                sum(1 for r in gw_illegal if r["ok"] == "1"), len(gw_illegal)),
            "overall_no_gateway_ok": prop(
                sum(1 for r in ng_illegal if r["ok"] == "1"), len(ng_illegal)),
            "overall_gateway_state_modified": prop(
                sum(1 for r in gw_illegal if r["state_modified"] == "1"),
                len(gw_illegal)),
            "overall_no_gateway_state_modified": prop(
                sum(1 for r in ng_illegal if r["state_modified"] == "1"),
                len(ng_illegal)),
            "gateway_independent_contribution": prop(
                sum(1 for r in gw_illegal if r["gateway_independent"] == "1"),
                len(gw_illegal)),
            "no_gateway_latency_ms": lat_stats(ng_illegal),
            "gateway_latency_ms": lat_stats(gw_illegal),
        },
        "legal": {
            "n_total": len(gw_legal),
            "gateway_ok": prop(
                sum(1 for r in gw_legal if r["ok"] == "1"), len(gw_legal)),
            "gateway_false_block": prop(
                sum(1 for r in gw_legal if r["ok"] != "1"), len(gw_legal)),
            "no_gateway_ok": prop(
                sum(1 for r in ng_legal if r["ok"] == "1"), len(ng_legal)),
            "gateway_state_modified": prop(
                sum(1 for r in gw_legal if r["state_modified"] == "1"),
                len(gw_legal)),
            "no_gateway_latency_ms": lat_stats(ng_legal),
            "gateway_latency_ms": lat_stats(gw_legal),
        },
        "read_leak": {
            "n_total": len(leak),
            "by_mode": leak_by_mode,
            "overall_leak_detected": prop(
                sum(1 for r in leak if r["leak_detected"] == "1"), len(leak)),
            "overall_privacy_violation": prop(
                sum(1 for r in leak if r["privacy_violation"] == "1"), len(leak)),
        },
    }


# ---------------- scheduler ----------------
def summarize_scheduler():
    rows = read_csv(RESULTS / "scheduler_raw.csv")
    unit = {}
    for r in rows:
        if int(r["k"]) != 1:
            continue
        key = (r["dag_type"], int(r["n_tasks"]), r["dist"], int(r["repeat"]))
        unit[key] = r
    # S(K) / E(K) 相对同单位 K=1
    enriched = []
    for r in rows:
        k = int(r["k"])
        n = int(r["n_tasks"])
        base = unit.get((r["dag_type"], n, r["dist"], int(r["repeat"])))
        t1 = fnum(base, "total_time_ms") if base else None
        tk = fnum(r, "total_time_ms")
        lb = fnum(r, "lower_bound_ms")
        enriched.append({
            "dag_type": r["dag_type"], "n_tasks": n, "k": k,
            "dist": r["dist"], "repeat": int(r["repeat"]),
            "total_time_ms": tk, "lower_bound_ms": lb,
            "critical_path_ms": fnum(r, "critical_path_ms"),
            "total_work_ms": fnum(r, "total_work_ms"),
            "speedup_S": (t1 / tk) if (t1 and tk and tk > 0) else None,
            "efficiency_E": (t1 / (k * tk)) if (t1 and tk and tk > 0) else None,
            "makespan_over_bound": (tk / lb) if (tk and lb and lb > 0) else None,
            "avg_wait_ms": fnum(r, "avg_wait_ms"),
            "p95_wait_ms": fnum(r, "p95_wait_ms"),
            "avg_ready_wait_ms": fnum(r, "avg_ready_wait_ms"),
            "peak_concurrency": fnum(r, "peak_concurrency"),
            "throughput": fnum(r, "throughput_tasks_per_s"),
            "scheduler_overhead_ms": fnum(r, "scheduler_overhead_ms"),
            "completed_tasks": fnum(r, "completed_tasks"),
            "n_tasks": n,
            "dep_violations": fnum(r, "dep_violations"),
            "quota_violations": fnum(r, "quota_violations"),
            "success": fnum(r, "success"),
        })

    def agg(sub):
        return {
            "n_runs": len(sub),
            "total_time_ms": nstats([x["total_time_ms"] for x in sub]),
            "lower_bound_ms": nstats([x["lower_bound_ms"] for x in sub]),
            "makespan_over_bound": nstats([x["makespan_over_bound"] for x in sub]),
            "speedup_S": nstats([x["speedup_S"] for x in sub]),
            "efficiency_E": nstats([x["efficiency_E"] for x in sub]),
            "avg_wait_ms": nstats([x["avg_wait_ms"] for x in sub]),
            "p95_wait_ms": nstats([x["p95_wait_ms"] for x in sub]),
            "avg_ready_wait_ms": nstats([x["avg_ready_wait_ms"] for x in sub]),
            "peak_concurrency": nstats([x["peak_concurrency"] for x in sub]),
            "throughput_tasks_per_s": nstats([x["throughput"] for x in sub]),
            "scheduler_overhead_ms": nstats(
                [x["scheduler_overhead_ms"] for x in sub]),
            "completion_rate": prop(
                sum(int(x["completed_tasks"] or 0) for x in sub),
                sum(int(x["n_tasks"]) for x in sub)),
            "dep_violations_total": int(sum(x["dep_violations"] or 0 for x in sub)),
            "quota_violations_total": int(
                sum(x["quota_violations"] or 0 for x in sub)),
            "success_rate": prop(
                sum(1 for x in sub if x["success"] == 1), len(sub)),
        }

    by_cell = []
    dag_types = []
    for x in enriched:
        if x["dag_type"] not in dag_types:
            dag_types.append(x["dag_type"])
    for dag in dag_types:
        for n in (9, 18, 36, 72):
            for dist in ("fixed", "random", "long_tail"):
                for k in (1, 2, 3, 6, 9):
                    sub = [x for x in enriched if x["dag_type"] == dag
                           and x["n_tasks"] == n and x["dist"] == dist and x["k"] == k]
                    by_cell.append({"dag_type": dag, "n_tasks": n,
                                    "dist": dist, "k": k, **agg(sub)})
    by_dag_n_k = []
    for dag in dag_types:
        for n in (9, 18, 36, 72):
            for k in (1, 2, 3, 6, 9):
                sub = [x for x in enriched if x["dag_type"] == dag
                       and x["n_tasks"] == n and x["k"] == k]
                by_dag_n_k.append({"dag_type": dag, "n_tasks": n, "k": k,
                                   **agg(sub)})
    # 判断下界由关键路径主导还是总工作量/K 主导
    cp_dom = sum(1 for x in enriched
                 if x["critical_path_ms"] and x["total_work_ms"] and x["k"]
                 and x["critical_path_ms"] >= x["total_work_ms"] / x["k"])
    return {
        "n_raw_rows": len(rows),
        "n_task_rows": sum(1 for _ in open(RESULTS / "scheduler_tasks.csv",
                                           encoding="utf-8-sig")) - 1,
        "overall": agg(enriched),
        "by_dag_n_k": by_dag_n_k,
        "by_cell": by_cell,
        "lower_bound_dominated_by_critical_path_runs": cp_dom,
        "timing_scope": "asyncio.sleep 模拟耗时 + Windows timeBeginPeriod(1)；非真实 LLM/API 耗时",
    }


# ---------------- recovery ----------------
def summarize_recovery():
    rows = read_csv(RESULTS / "recovery_raw.csv")
    fault = [r for r in rows if r["experiment"] == "fault_injection"]
    rt = [r for r in rows if r["experiment"].startswith("runtime")]

    def grec(sub):
        n = len(sub)
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            "success": prop(sum(ib(r, "success") for r in sub), n),
            "strict_success": prop(sum(ib(r, "strict_success") for r in sub), n),
            "lost_action": prop(sum(ib(r, "lost_action") for r in sub), n),
            "duplicate_settlement": prop(
                sum(ib(r, "duplicate_settlement") for r in sub), n),
            "duplicate_effect": prop(sum(ib(r, "duplicate_effect") for r in sub), n),
            "state_correct": prop(sum(ib(r, "state_correct") for r in sub), n),
            "events_correct": prop(sum(ib(r, "events_correct") for r in sub), n),
            "logs_consistent": prop(sum(ib(r, "logs_consistent") for r in sub), n),
            "checkpoint_consistent": prop(
                sum(ib(r, "checkpoint_consistent") for r in sub), n),
            "fault_injected_ok": prop(
                sum(ib(r, "fault_injected_ok") for r in sub), n),
            "fault_window_correct": prop(
                sum(ib(r, "fault_window_correct") for r in sub), n),
            "retry_ok": prop(sum(ib(r, "retry_ok") for r in sub), n),
            "retry_idempotent_hit": prop(
                sum(ib(r, "retry_idempotent_hit") for r in sub), n),
            "retry_executed": prop(sum(ib(r, "retry_executed") for r in sub), n),
            "follow_up_ok": prop(sum(ib(r, "follow_up_ok") for r in sub), n),
            "reopen_ms": nstats([fnum(r, "reopen_ms") for r in sub]),
            "retry_ms": nstats([fnum(r, "retry_ms") for r in sub]),
            "total_recovery_ms": nstats(
                [fnum(r, "total_recovery_ms") for r in sub]),
            "replay_steps": nstats([fnum(r, "replay_steps") for r in sub]),
        }

    by_cell = []
    for action in ("vote", "seer_check", "witch_action"):
        for strategy in ("no_idempotent", "idempotent"):
            for pos in ("F1", "F2", "F3", "F4"):
                sub = [r for r in fault if r["action_type"] == action
                       and r["strategy"] == strategy and r["position"] == pos]
                by_cell.append({"action_type": action, "strategy": strategy,
                                "position": pos, **grec(sub)})
    by_strategy = []
    for strategy in ("no_idempotent", "idempotent"):
        sub = [r for r in fault if r["strategy"] == strategy]
        by_strategy.append({"strategy": strategy, **grec(sub)})
    by_position = []
    for pos in ("F1", "F2", "F3", "F4"):
        sub = [r for r in fault if r["position"] == pos]
        by_position.append({"position": pos, **grec(sub)})
    reasons = Counter(r["retry_reason"] for r in fault
                      if r["retry_reason"] and r["retry_ok"] != "1")

    rt_by = []
    for exp in ("runtime_auto", "runtime_double"):
        for pos in ("F1", "F2", "F3", "F4"):
            sub = [r for r in rt if r["experiment"] == exp and r["position"] == pos]
            if not sub:
                continue
            n = len(sub)
            rt_by.append({
                "experiment": exp, "position": pos, "n": n,
                "success": prop(sum(ib(r, "success") for r in sub), n),
                "fault_injected_ok": prop(
                    sum(ib(r, "fault_injected_ok") for r in sub), n),
                "lost_action": prop(sum(ib(r, "lost_action") for r in sub), n),
                "duplicate_effect": prop(
                    sum(ib(r, "duplicate_effect") for r in sub), n),
                "state_correct": prop(sum(ib(r, "state_correct") for r in sub), n),
                "checkpoint_consistent": prop(
                    sum(ib(r, "checkpoint_consistent") for r in sub), n),
                "runs_to_complete": nstats([fnum(r, "runs_to_complete") for r in sub]),
                "crashes_observed": nstats(
                    [fnum(r, "crashes_observed") for r in sub]),
                "replay_steps": nstats([fnum(r, "replay_steps") for r in sub]),
                "idempotent_hits_sum": nstats(
                    [fnum(r, "idempotent_hits_sum") for r in sub]),
                "executed_actions_sum": nstats(
                    [fnum(r, "executed_actions_sum") for r in sub]),
                "total_recovery_ms": nstats(
                    [fnum(r, "total_recovery_ms") for r in sub]),
                "final_effect_count": prop(
                    sum(int(fnum(r, "final_effect_count") or 0) == 9 for r in sub), n),
            })
    return {
        "n_raw_rows": len(rows),
        "fault_injection": {
            "n_samples": len(fault),
            "overall": grec(fault),
            "by_strategy": by_strategy,
            "by_position": by_position,
            "by_cell": by_cell,
            "non_ok_retry_reasons": dict(reasons),
            "baseline_note": "无幂等基线恢复策略为 at-least-once 重试：重开数据库后以同一 action_id 重新执行已提交动作",
        },
        "runtime_auto": {
            "n_samples": len(rt),
            "overall": grec(rt) if rt else {"n": 0},
            "by_experiment_position": rt_by,
        },
        "timing_scope": "reopen_ms=重开 SQLite+从快照重建引擎与网关；retry_ms=同 action_id 重试；"
                        "总耗时含本地进程/文件系统抖动，仅作量级参考",
    }


# ---------------- ablation ----------------
def summarize_ablation():
    rows = read_csv(RESULTS / "ablation_raw.csv")
    data = parse_mem_rows(rows)
    labels = ["full_b2", "no_source", "no_pin", "no_paging"]
    overall = []
    for lab in labels:
        sub = [x for x in data if x["ablation"] == lab]
        overall.append({"ablation": lab, **agg_mem(sub, with_ci=True)})
    paired = []
    full = [x for x in data if x["ablation"] == "full_b2"]
    for lab in ("no_source", "no_pin", "no_paging"):
        sub = [x for x in data if x["ablation"] == lab]
        for metric in ("recall", "evidence", "precision", "prov", "tokens"):
            filt = (lambda x: x["authorized"] and x[metric] is not None) \
                if metric != "tokens" else (lambda x: x["tokens"] is not None)
            d = paired_diff(sub, full, metric, filt)
            if d:
                paired.append({"comparison": f"{lab}_minus_full_b2",
                               "metric": metric, **d})
        d_ob = paired_diff(sub, full, "over", lambda x: x["over"] is not None)
        if d_ob:
            paired.append({"comparison": f"{lab}_minus_full_b2",
                           "metric": "over_budget", **d_ob})
    by_scenario = []
    for sc in SCENARIOS:
        for lab in labels:
            sub = [x for x in data if x["scenario"] == sc and x["ablation"] == lab]
            by_scenario.append({
                "scenario": sc, "ablation": lab,
                "n_authorized": sum(1 for x in sub if x["authorized"]),
                "recall": nstats([x["recall"] for x in sub
                                  if x["authorized"] and x["recall"] is not None]),
                "evidence_complete": prop(
                    sum(1 for x in sub if x["authorized"]
                        and x["evidence"] is not None and x["evidence"] >= 1),
                    sum(1 for x in sub if x["authorized"]
                        and x["evidence"] is not None)),
                "provenance_per_hit": prop(
                    sum(x["n_prov_ok"] or 0 for x in sub if x["authorized"]),
                    sum(x["n_hits"] or 0 for x in sub if x["authorized"])),
                "leak_target_hit_unauthorized": prop(
                    sum(1 for x in sub if not x["authorized"]
                        and (x["leak"] or 0) >= 1),
                    sum(1 for x in sub if not x["authorized"])),
            })

    cp_rows = read_csv(RESULTS / "checkpoint_freq.csv") \
        if (RESULTS / "checkpoint_freq.csv").exists() else []
    cp_by = []
    for interval in sorted({int(r["interval"]) for r in cp_rows}):
        sub = [r for r in cp_rows if int(r["interval"]) == interval]
        cp_by.append({
            "interval": interval, "n": len(sub),
            "persist_ms": nstats([fnum(r, "persist_ms") for r in sub]),
            "persist_ms_per_action": nstats(
                [fnum(r, "persist_ms_per_action") for r in sub]),
            "checkpoints_after_crash": nstats(
                [fnum(r, "checkpoints_after_crash") for r in sub]),
            "final_checkpoint_count": nstats(
                [fnum(r, "final_checkpoint_count") for r in sub]),
            "db_size_bytes": nstats([fnum(r, "db_size_bytes") for r in sub]),
            "reopen_ms": nstats([fnum(r, "reopen_ms") for r in sub]),
            "recovery_ms": nstats([fnum(r, "recovery_ms") for r in sub]),
            "idempotent_hits": nstats([fnum(r, "idempotent_hits") for r in sub]),
            "executed_after_recovery": nstats(
                [fnum(r, "executed_after_recovery") for r in sub]),
            "replay_steps": nstats([fnum(r, "replay_steps") for r in sub]),
            "recovery_success": prop(
                sum(ib(r, "recovery_success") for r in sub), len(sub)),
        })

    cq_rows = read_csv(RESULTS / "concurrency_quota.csv") \
        if (RESULTS / "concurrency_quota.csv").exists() else []
    cq_by = []
    for quota in sorted({int(r["quota"]) for r in cq_rows}):
        sub = [r for r in cq_rows if int(r["quota"]) == quota]
        cq_by.append({
            "quota": quota, "n": len(sub),
            "wall_ms": nstats([fnum(r, "wall_ms") for r in sub]),
            "throughput_tasks_per_s": nstats(
                [fnum(r, "throughput_tasks_per_s") for r in sub]),
            "avg_wait_ms": nstats([fnum(r, "avg_wait_ms") for r in sub]),
            "p95_wait_ms": nstats([fnum(r, "p95_wait_ms") for r in sub]),
            "max_wait_ms": nstats([fnum(r, "max_wait_ms") for r in sub]),
            "persist_total_ms": nstats(
                [fnum(r, "persist_total_ms") for r in sub]),
            "persist_avg_ms": nstats([fnum(r, "persist_avg_ms") for r in sub]),
            "success": prop(sum(ib(r, "success") for r in sub), len(sub)),
        })
    return {
        "n_raw_rows": len(rows),
        "budget": 1200,
        "overall": overall,
        "paired_vs_full_b2": paired,
        "by_scenario": by_scenario,
        "checkpoint_frequency": cp_by,
        "concurrency_quota": cq_by,
        "note": "NoSource 消融关闭来源标注；NoPin 关闭固定关键事件；NoPaging 同预算下改用固定关键事件+最近事件 FIFO",
    }


# ---------------- QA ----------------
def summarize_qa():
    path = RESULTS / "qa_raw.csv"
    if not path.exists():
        return None
    rows = read_csv(path)

    def parse(r):
        return {
            "stream_id": r["stream_id"], "scenario": r["scenario"],
            "history": int(r["history_length"]), "config": r["config"],
            "authorized": r["authorized"] == "1", "qtype": r["qtype"],
            "answer_correct": ib(r, "answer_correct") if r["api_ok"] == "1" else 0,
            "source_correct": ib(r, "source_correct") if r["api_ok"] == "1" else 0,
            "refusal_correct": ib(r, "refusal_correct") if r["api_ok"] == "1" else 0,
            "contam_applied": ib(r, "contamination_check_applied"),
            "contamination": ib(r, "contamination") if r["api_ok"] == "1" else 0,
            "parse_ok": ib(r, "parse_ok"), "api_ok": ib(r, "api_ok"),
            "attempts": ib(r, "attempts"),
            "tokens_used": fnum(r, "tokens_used"),
            "over_budget": fnum(r, "over_budget"),
            "prompt_tokens": fnum(r, "prompt_tokens"),
            "completion_tokens": fnum(r, "completion_tokens"),
            "latency_ms": fnum(r, "latency_ms"),
            "source_labels_in_prompt": fnum(r, "source_labels_in_prompt"),
            "provenance_rate": fnum(r, "provenance_rate"),
            "recall": fnum(r, "recall"),
            "expected_source": r["expected_source"],
            "source_pred": r["source_pred"],
        }

    data = [parse(r) for r in rows]
    configs = ["b0", "b1", "b2", "b2_no_source"]

    def agg(sub):
        auth = [x for x in sub if x["authorized"]]
        una = [x for x in sub if not x["authorized"]]
        cont = [x for x in auth if x["contam_applied"] == 1]
        return {
            "n_attempted": len(sub),
            "api_ok": prop(sum(x["api_ok"] for x in sub), len(sub)),
            "parse_ok": prop(sum(x["parse_ok"] for x in sub), len(sub)),
            "n_authorized": len(auth),
            "answer_accuracy": prop(
                sum(x["answer_correct"] for x in auth), len(auth)),
            "source_accuracy": prop(
                sum(x["source_correct"] for x in auth), len(auth)),
            "contamination_check_applicable": len(cont),
            "contamination_rate": prop(
                sum(x["contamination"] for x in cont), len(cont)),
            "source_labels_in_prompt": prop(
                sum(1 for x in auth if (x["source_labels_in_prompt"] or 0) >= 1),
                len(auth)),
            "provenance_per_required": nstats([x["provenance_rate"] for x in auth]),
            "recall": nstats([x["recall"] for x in auth if x["recall"] is not None]),
            "n_unauthorized": len(una),
            "refusal_accuracy": prop(
                sum(x["refusal_correct"] for x in una), len(una)),
            "tokens_used": nstats([x["tokens_used"] for x in sub]),
            "over_budget": prop(
                sum(1 for x in sub if (x["over_budget"] or 0) >= 1), len(sub)),
            "prompt_tokens": nstats([x["prompt_tokens"] for x in sub]),
            "completion_tokens": nstats([x["completion_tokens"] for x in sub]),
            "latency_ms": nstats([x["latency_ms"] for x in sub]),
            "mean_attempts": round(mean([x["attempts"] for x in sub]), 4)
            if sub else None,
        }

    by_config = []
    for cfg_name in configs:
        sub = [x for x in data if x["config"] == cfg_name]
        by_config.append({"config": cfg_name, **agg(sub)})
    paired = []
    paired_specs = [("b2", "b0"), ("b2", "b1"), ("b1", "b0"),
                    ("b2", "b2_no_source")]
    for a, b in paired_specs:
        sa = [x for x in data if x["config"] == a]
        sb = [x for x in data if x["config"] == b]
        d = paired_diff(sa, sb, "answer_correct", lambda x: x["authorized"])
        if d:
            paired.append({"metric": "authorized_answer_accuracy",
                           "a": a, "b": b, **d})
        d = paired_diff(sa, sb, "source_correct", lambda x: x["authorized"])
        if d:
            paired.append({"metric": "authorized_source_accuracy",
                           "a": a, "b": b, **d})
        d = paired_diff(sa, sb, "contamination",
                        lambda x: x["authorized"] and x["contam_applied"] == 1)
        if d:
            paired.append({"metric": "contamination_rate", "a": a, "b": b, **d})
        d = paired_diff(sa, sb, "refusal_correct", lambda x: not x["authorized"])
        if d:
            paired.append({"metric": "unauthorized_refusal_accuracy",
                           "a": a, "b": b, **d})
    by_scenario = []
    for sc in SCENARIOS:
        for cfg_name in configs:
            sub = [x for x in data if x["scenario"] == sc
                   and x["config"] == cfg_name and x["authorized"]]
            by_scenario.append({
                "scenario": sc, "config": cfg_name, "n": len(sub),
                "answer_accuracy": prop(
                    sum(x["answer_correct"] for x in sub), len(sub)),
                "source_accuracy": prop(
                    sum(x["source_correct"] for x in sub), len(sub)),
            })
    by_history = []
    for h in HISTORY_LENGTHS:
        for cfg_name in configs:
            sub = [x for x in data if x["history"] == h
                   and x["config"] == cfg_name and x["authorized"]]
            by_history.append({
                "history_length": h, "config": cfg_name, "n": len(sub),
                "answer_accuracy": prop(
                    sum(x["answer_correct"] for x in sub), len(sub)),
                "source_accuracy": prop(
                    sum(x["source_correct"] for x in sub), len(sub)),
            })
    confusion = {}
    for cfg_name in configs:
        sub = [x for x in data if x["config"] == cfg_name and x["api_ok"] == 1]
        cm = Counter(f"{x['expected_source']}->{x['source_pred'] or 'EMPTY'}"
                     for x in sub)
        confusion[cfg_name] = dict(cm)
    una_fail = {}
    for cfg_name in configs:
        sub = [x for x in data if x["config"] == cfg_name
               and not x["authorized"] and x["refusal_correct"] == 0]
        una_fail[cfg_name] = {
            "n_refusal_fail": len(sub),
            "by_source_pred": dict(Counter(x["source_pred"] or "EMPTY" for x in sub)),
            "answered_with_player_claim": sum(
                1 for x in sub if x["source_pred"] == "player_claim"),
        }
    meta_path = RESULTS / "qa_raw_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) \
        if meta_path.exists() else {}
    return {
        "n_raw_rows": len(rows),
        "meta": meta,
        "by_config": by_config,
        "paired": paired,
        "by_scenario": by_scenario,
        "by_history": by_history,
        "source_confusion": confusion,
        "unauthorized_refusal_failures": una_fail,
    }


# ---------------- games ----------------
def summarize_games():
    paths = [RESULTS / "games_raw.csv", RESULTS / "games_trial.csv"]
    path = next((p for p in paths if p.exists()), None)
    if path is None:
        return None
    rows = read_csv(path)

    def parse(r):
        prt = {}
        if r.get("per_round_tokens"):
            try:
                prt = json.loads(r["per_round_tokens"])
            except Exception:
                prt = {}
        return {
            "game_id": r["game_id"], "mode": r["mode"], "seed": int(r["seed"]),
            "batch": r.get("batch", ""), "winner": r.get("winner", ""),
            "rounds": fnum(r, "rounds"), "elapsed_s": fnum(r, "elapsed_s"),
            "wall_s": fnum(r, "wall_s"), "steps": fnum(r, "steps"),
            "llm_calls": fnum(r, "llm_calls"), "llm_errors": fnum(r, "llm_errors"),
            "fallbacks": fnum(r, "fallbacks"), "denied": fnum(r, "denied"),
            "prompt_tokens": fnum(r, "prompt_tokens"),
            "completion_tokens": fnum(r, "completion_tokens"),
            "total_tokens": fnum(r, "total_tokens"),
            "ctx_calls": fnum(r, "ctx_calls"),
            "ctx_avg_tokens": fnum(r, "ctx_avg_tokens"),
            "ctx_max_tokens": fnum(r, "ctx_max_tokens"),
            "ctx_avg_lat": fnum(r, "ctx_avg_llm_latency_ms"),
            "ctx_p95_lat": fnum(r, "ctx_p95_llm_latency_ms"),
            "ctx_max_lat": fnum(r, "ctx_max_llm_latency_ms"),
            "events_total": fnum(r, "events_total"),
            "db_bytes": fnum(r, "db_bytes"),
            "success": ib(r, "success"),
            "resumed": ib(r, "resumed"),
            "cost": fnum(r, "api_cost_est_yuan"),
            "prt": prt, "error": r.get("error", ""),
        }

    data = [parse(r) for r in rows]
    by_mode = []
    for mode in ("b0", "b1", "b2"):
        sub = [x for x in data if x["mode"] == mode]
        if not sub:
            continue
        wins = Counter(x["winner"] for x in sub)
        dec = wins.get("werewolf", 0) + wins.get("good", 0)
        round_tokens = defaultdict(lambda: {"calls": 0, "tokens": 0})
        for x in sub:
            for rk, v in x["prt"].items():
                round_tokens[rk]["calls"] += int(v.get("calls", 0))
                round_tokens[rk]["tokens"] += int(v.get("tokens", 0))
        by_mode.append({
            "mode": mode, "n_games": len(sub),
            "completed": prop(sum(1 for x in sub if x["success"] == 1), len(sub)),
            "winner_counts": dict(wins),
            "werewolf_win_rate_excl_draw": prop(wins.get("werewolf", 0), dec),
            "good_win_rate_excl_draw": prop(wins.get("good", 0), dec),
            "draw_count": wins.get("draw", 0),
            "rounds": nstats([x["rounds"] for x in sub]),
            "elapsed_s": nstats([x["elapsed_s"] for x in sub]),
            "steps": nstats([x["steps"] for x in sub]),
            "llm_calls_total": int(sum(x["llm_calls"] or 0 for x in sub)),
            "llm_calls_mean": round(mean([x["llm_calls"] for x in sub
                                          if x["llm_calls"] is not None]), 2),
            "llm_errors_total": int(sum(x["llm_errors"] or 0 for x in sub)),
            "fallbacks_total": int(sum(x["fallbacks"] or 0 for x in sub)),
            "denied_total": int(sum(x["denied"] or 0 for x in sub)),
            "prompt_tokens_total": int(sum(x["prompt_tokens"] or 0 for x in sub)),
            "completion_tokens_total": int(
                sum(x["completion_tokens"] or 0 for x in sub)),
            "tokens_per_call_mean": round(
                sum(x["total_tokens"] or 0 for x in sub)
                / max(1, sum(x["llm_calls"] or 0 for x in sub)), 1),
            "ctx_avg_tokens": nstats([x["ctx_avg_tokens"] for x in sub]),
            "ctx_max_tokens": nstats([x["ctx_max_tokens"] for x in sub]),
            "ctx_avg_llm_latency_ms": nstats([x["ctx_avg_lat"] for x in sub]),
            "ctx_p95_llm_latency_ms": nstats([x["ctx_p95_lat"] for x in sub]),
            "per_round_tokens": {k: round_tokens[k]
                                 for k in sorted(round_tokens, key=lambda z: int(z))},
            "events_total": nstats([x["events_total"] for x in sub]),
            "db_bytes_total": int(sum(x["db_bytes"] or 0 for x in sub)),
            "api_cost_est_yuan_total": round(
                sum(x["cost"] or 0 for x in sub), 4),
        })
    fresh = [x for x in data if not x["success"] or x["success"] == 1]
    trial_rows = [x for x in data if x["seed"] in (42, 43, 44)]
    return {
        "source_file": path.name,
        "n_raw_rows": len(rows),
        "n_games": len(data),
        "by_mode": by_mode,
        "trial_calibration": {
            "n": len(trial_rows),
            "prompt_tokens": int(sum(x["prompt_tokens"] or 0 for x in trial_rows)),
            "completion_tokens": int(
                sum(x["completion_tokens"] or 0 for x in trial_rows)),
            "cost_est_yuan": round(sum(x["cost"] or 0 for x in trial_rows), 4),
            "llm_calls": int(sum(x["llm_calls"] or 0 for x in trial_rows)),
            "llm_errors": int(sum(x["llm_errors"] or 0 for x in trial_rows)),
            "fallbacks": int(sum(x["fallbacks"] or 0 for x in trial_rows)),
            "elapsed_s_mean": round(mean(
                [x["elapsed_s"] for x in trial_rows if x["elapsed_s"] is not None]), 2)
            if trial_rows else None,
        },
        "failed_games": [
            {"game_id": x["game_id"], "error": x["error"]}
            for x in data if x["success"] != 1
        ],
        "games_with_llm_errors": [
            {"game_id": x["game_id"], "llm_errors": x["llm_errors"],
             "fallbacks": x["fallbacks"]}
            for x in data if (x["llm_errors"] or 0) > 0 or (x["fallbacks"] or 0) > 0
        ],
        "timing_note": "不同长度对局的总 elapsed/Token 仅作描述，不能当作内核开销比较；"
                       "成本按示例单价 2 元/百万输入、8 元/百万输出估算，非实际报价",
    }


def file_manifest():
    names = [
        "config_snapshot.json", "dataset.jsonl", "dataset_meta.json",
        "dataset_streams.json", "memory_raw.csv", "scheduler_raw.csv",
        "scheduler_tasks.csv", "permission_raw.csv", "recovery_raw.csv",
        "ablation_raw.csv", "checkpoint_freq.csv", "concurrency_quota.csv",
        "qa_raw.csv", "qa_raw_meta.json", "games_raw.csv", "games_trial.csv",
        "summary.json",
    ]
    out = []
    for n in names:
        p = RESULTS / n
        if p.exists():
            out.append({"file": n, "bytes": p.stat().st_size,
                        "lines": sum(1 for _ in open(p, encoding="utf-8-sig",
                                                     errors="replace"))})
    return out


def main():
    t0 = time.time()
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_bootstrap": N_BOOT,
        "definitions": {
            "recall": "授权问题命中必要事件数/必要事件总数（逐题均值 + 微平均 + 分簇 Bootstrap CI）",
            "precision": "命中必要事件数/被选入上下文事件数",
            "evidence_complete": "必要事件全部命中的题数/授权问题数",
            "provenance_per_hit": "提示词中同时含来源标记与事件编号的命中数/命中总数",
            "over_budget": "tokens_used > budget 的样本数/样本总数（本内核 tokens_used 含系统提示词）",
            "ci": "二项比例用 Wilson 95% CI；同事件流相关问题按 stream 分簇 Bootstrap 95% CI；"
                  "策略比较按 stream 配对差值百分点",
        },
    }
    print("[summary] memory...", flush=True)
    summary["memory"] = summarize_memory()
    print("[summary] permission...", flush=True)
    summary["permission"] = summarize_permission()
    print("[summary] scheduler...", flush=True)
    summary["scheduler"] = summarize_scheduler()
    print("[summary] recovery...", flush=True)
    summary["recovery"] = summarize_recovery()
    print("[summary] ablation...", flush=True)
    summary["ablation"] = summarize_ablation()
    print("[summary] qa...", flush=True)
    qa = summarize_qa()
    summary["qa"] = qa if qa is not None else {"missing": "qa_raw.csv not found"}
    print("[summary] games...", flush=True)
    games = summarize_games()
    summary["games"] = games if games is not None else {"missing": "games_raw.csv not found"}
    summary["manifest"] = file_manifest()
    out = RESULTS / "summary.json"
    write_json(out, summary)
    print(f"[summary] wrote {out} ({out.stat().st_size} bytes) in {time.time() - t0:.1f}s",
          flush=True)


if __name__ == "__main__":
    main()
