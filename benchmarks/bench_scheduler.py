"""P3 调度压力测试：真实 Scheduler 驱动 3,600 次运行。

6 种 DAG × N∈{9,18,36,72} × K∈{1,2,3,6,9} × 3 种耗时分布 × 10 次重复。
同一依赖图与种子预生成的任务耗时在各 K 档复用；耗时来自 asyncio.sleep 模拟，
不是真实 LLM API 耗时，不能称为真实 API 加速。
"""
from __future__ import annotations

import asyncio
import csv
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, mean, pct, write_csv  # noqa: E402
from rolememos.scheduler import Scheduler, Task  # noqa: E402

DAG_TYPES = ["independent", "serial", "layered", "fanout", "converge", "mixed"]
NS = [9, 18, 36, 72]
KS = [1, 2, 3, 6, 9]
DISTS = ["fixed", "random", "long_tail"]
REPEATS = list(range(10))

RAW_FIELDS = [
    "run_id", "dag_type", "n_tasks", "n_edges", "k", "dist", "repeat", "seed",
    "critical_path_ms", "total_work_ms", "lower_bound_ms", "total_time_ms",
    "avg_wait_ms", "p95_wait_ms", "max_wait_ms", "avg_ready_wait_ms",
    "peak_concurrency", "throughput_tasks_per_s", "completed_tasks",
    "completion_rate", "dep_violations", "quota_violations",
    "scheduler_overhead_ms", "mean_duration_ms", "max_duration_ms",
    "success", "error",
]

TASK_FIELDS = [
    "run_id", "dag_type", "n_tasks", "k", "dist", "repeat", "task_id",
    "deps", "duration_ms", "dep_satisfied_ms", "ready_at_ms", "start_ms",
    "end_ms", "wait_from_deps_ms", "wait_in_queue_ms",
]


def dag_spec(dag_type: str, n: int) -> list[list[int]]:
    deps: list[list[int]] = [[] for _ in range(n)]
    if dag_type == "independent":
        pass
    elif dag_type == "serial":
        for i in range(1, n):
            deps[i] = [i - 1]
    elif dag_type == "layered":
        w = (n + 2) // 3
        for i in range(w, n):
            deps[i] = [i - w]
    elif dag_type == "fanout":
        for i in range(1, n):
            deps[i] = [0]
    elif dag_type == "converge":
        for i in range(n - 1):
            deps[n - 1].append(i)
    elif dag_type == "mixed":
        a = n // 3
        b = n // 3
        gate = a + b
        for i in range(a + 1, gate):
            deps[i] = [i - 1]
        deps[gate] = list(range(a))
        if gate - 1 >= a:
            deps[gate].append(gate - 1)
        for i in range(gate + 1, n):
            deps[i] = [gate]
    else:
        raise ValueError(dag_type)
    return deps


def gen_durations(dist: str, n: int, rng: random.Random) -> list[float]:
    if dist == "fixed":
        return [10.0] * n
    if dist == "random":
        return [round(rng.uniform(5.0, 20.0), 4) for _ in range(n)]
    if dist == "long_tail":
        out = []
        for _ in range(n):
            if rng.random() < 0.2:
                out.append(round(rng.uniform(20.0, 30.0), 4))
            else:
                out.append(round(rng.uniform(5.0, 10.0), 4))
        return out
    raise ValueError(dist)


def critical_path_ms(deps: list[list[int]], durs: list[float]) -> float:
    lp = [0.0] * len(durs)
    for i in range(len(durs)):
        base = max((lp[d] for d in deps[i]), default=0.0)
        lp[i] = base + durs[i]
    return max(lp) if lp else 0.0


def _init_worker():
    try:
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass


async def _sleep_task(dur_ms: float, t0: float, box: dict):
    start = (time.perf_counter() - t0) * 1000.0
    await asyncio.sleep(dur_ms / 1000.0)
    end = (time.perf_counter() - t0) * 1000.0
    box["start"] = start
    box["end"] = end


async def run_once(run_id, dag_type, n, k, dist, repeat, deps, durs):
    sched = Scheduler()
    tasks = [
        Task(task_id=f"t{i:03d}", seat=(i % 9) + 1, action_type="mock",
             phase="sim", deps={f"t{d:03d}" for d in deps[i]}, priority=0)
        for i in range(n)
    ]
    overhead = 0.0
    t0 = time.perf_counter()

    s1 = time.perf_counter()
    sched.add_batch(tasks)
    overhead += time.perf_counter() - s1
    now_ms = (time.perf_counter() - t0) * 1000.0
    ready_at: dict[str, float] = {}
    seen_ready: set[str] = set()
    for t in sched.tasks.values():
        if t.status == "ready":
            ready_at[t.task_id] = now_ms
            seen_ready.add(t.task_id)

    inflight: dict[str, tuple[asyncio.Task, dict]] = {}
    rec: dict[str, dict] = {f"t{i:03d}": {} for i in range(n)}
    error = ""
    try:
        while True:
            for tid in list(inflight):
                fut, box = inflight[tid]
                if fut.done():
                    exc = fut.exception()
                    s1 = time.perf_counter()
                    sched.mark(tid, "failed" if exc else "done")
                    overhead += time.perf_counter() - s1
                    del inflight[tid]
            s1 = time.perf_counter()
            all_done = sched.all_done()
            overhead += time.perf_counter() - s1
            if all_done and not inflight:
                break

            s1 = time.perf_counter()
            sched._refresh()
            overhead += time.perf_counter() - s1
            now_ms = (time.perf_counter() - t0) * 1000.0
            for tid, t in sched.tasks.items():
                if t.status == "ready" and tid not in seen_ready:
                    seen_ready.add(tid)
                    ready_at[tid] = now_ms

            s1 = time.perf_counter()
            ready = sched.ready(len(inflight), k)
            overhead += time.perf_counter() - s1
            for t in ready:
                s1 = time.perf_counter()
                sched.mark(t.task_id, "running")
                overhead += time.perf_counter() - s1
                box: dict = {}
                rec[t.task_id] = box
                idx = int(t.task_id[1:])
                inflight[t.task_id] = (
                    asyncio.create_task(_sleep_task(durs[idx], t0, box)), box
                )
            if not ready and inflight:
                await asyncio.wait([f for f, _ in inflight.values()],
                                   return_when=asyncio.FIRST_COMPLETED)
            elif not ready and not inflight:
                # 异常：仍有 waiting 但无 inflight（依赖死锁/缺依赖），标记跳过
                for t in sched.tasks.values():
                    if t.status in ("waiting", "ready"):
                        sched.mark(t.task_id, "skipped")
                break
    except BaseException as e:
        error = f"{type(e).__name__}: {e}"
    total_time = (time.perf_counter() - t0) * 1000.0

    task_rows = []
    waits_deps = []
    waits_ready = []
    intervals = []
    completed = 0
    dep_violations = 0
    for i in range(n):
        tid = f"t{i:03d}"
        box = rec.get(tid) or {}
        start = box.get("start")
        end = box.get("end")
        dep_ids = [f"t{d:03d}" for d in deps[i]]
        dep_end = 0.0
        ok_dep = True
        for d in deps[i]:
            b = rec.get(f"t{d:03d}") or {}
            if b.get("end") is None:
                ok_dep = False
            else:
                dep_end = max(dep_end, b["end"])
        if start is not None and end is not None:
            completed += 1
            intervals.append((start, end))
            wd = start - dep_end
            wr = start - ready_at.get(tid, 0.0)
            waits_deps.append(wd)
            waits_ready.append(wr)
            if not ok_dep or start < dep_end - 1e-6:
                dep_violations += 1
        else:
            wait_d = None
            wait_r = None
        task_rows.append({
            "run_id": run_id, "dag_type": dag_type, "n_tasks": n, "k": k,
            "dist": dist, "repeat": repeat, "task_id": tid,
            "deps": json.dumps(dep_ids), "duration_ms": round(durs[i], 4),
            "dep_satisfied_ms": round(dep_end, 4),
            "ready_at_ms": round(ready_at.get(tid, 0.0), 4),
            "start_ms": round(start, 4) if start is not None else "",
            "end_ms": round(end, 4) if end is not None else "",
            "wait_from_deps_ms": round(start - dep_end, 4) if start is not None else "",
            "wait_in_queue_ms": round(start - ready_at.get(tid, 0.0), 4) if start is not None else "",
        })

    # 实际并发峰值：区间扫描（同一时刻先结束再开始）
    events = []
    for s, e in intervals:
        events.append((s, 1))
        events.append((e, -1))
    events.sort(key=lambda x: (x[0], x[1]))
    cur = peak = 0
    for _, delta in events:
        cur += delta
        peak = max(peak, cur)
    quota_violations = max(0, peak - k)

    total_work = sum(durs)
    lower = max(critical_path_ms(deps, durs), total_work / k)
    raw = {
        "run_id": run_id, "dag_type": dag_type, "n_tasks": n,
        "n_edges": sum(len(x) for x in deps), "k": k, "dist": dist,
        "repeat": repeat, "seed": "",
        "critical_path_ms": round(critical_path_ms(deps, durs), 4),
        "total_work_ms": round(total_work, 4),
        "lower_bound_ms": round(lower, 4),
        "total_time_ms": round(total_time, 4),
        "avg_wait_ms": round(mean(waits_deps), 4) if waits_deps else "",
        "p95_wait_ms": round(pct(waits_deps, 95), 4) if waits_deps else "",
        "max_wait_ms": round(max(waits_deps), 4) if waits_deps else "",
        "avg_ready_wait_ms": round(mean(waits_ready), 4) if waits_ready else "",
        "peak_concurrency": peak,
        "throughput_tasks_per_s": round(n / (total_time / 1000.0), 3) if total_time > 0 else "",
        "completed_tasks": completed,
        "completion_rate": round(completed / n, 4),
        "dep_violations": dep_violations,
        "quota_violations": quota_violations,
        "scheduler_overhead_ms": round(overhead * 1000.0, 4),
        "mean_duration_ms": round(mean(durs), 4),
        "max_duration_ms": round(max(durs), 4),
        "success": int(not error and completed == n),
        "error": error,
    }
    return raw, task_rows


def run_unit(unit):
    unit_id, dag_type, n, dist, repeat, seed, durations, deps = unit
    deps_sets = [set(x) for x in deps]
    raw_rows = []
    task_rows_all = []
    for k in KS:
        run_id = f"SCH-{dag_type}-N{n}-K{k}-{dist}-rep{repeat:02d}"
        raw, trows = asyncio.run(run_once(run_id, dag_type, n, k, dist, repeat,
                                          deps_sets, durations))
        raw["seed"] = seed
        raw_rows.append(raw)
        task_rows_all.extend(trows)
    return raw_rows, task_rows_all


def main():
    ap_workers = min(8, max(1, (os.cpu_count() or 4) // 2))
    out_raw = RESULTS / "scheduler_raw.csv"
    out_tasks = RESULTS / "scheduler_tasks.csv"

    units = []
    for di, dag_type in enumerate(DAG_TYPES):
        for n in NS:
            deps = dag_spec(dag_type, n)
            for si, dist in enumerate(DISTS):
                for rep in REPEATS:
                    seed = 42000 + di * 10000 + n * 100 + si * 10 + rep
                    rng = random.Random(seed)
                    durations = gen_durations(dist, n, rng)
                    unit_id = f"{dag_type}-N{n}-{dist}-rep{rep}"
                    units.append((unit_id, dag_type, n, dist, rep, seed,
                                  durations, deps))
    print(f"[sched] units={len(units)} runs={len(units) * len(KS)} workers={ap_workers}",
          flush=True)

    t0 = time.time()
    n_raw = 0
    n_task = 0
    with open(out_raw, "w", encoding="utf-8-sig", newline="") as fr, \
            open(out_tasks, "w", encoding="utf-8-sig", newline="") as ft:
        wr = csv.DictWriter(fr, fieldnames=RAW_FIELDS, extrasaction="ignore")
        wt = csv.DictWriter(ft, fieldnames=TASK_FIELDS, extrasaction="ignore")
        wr.writeheader()
        wt.writeheader()
        with ProcessPoolExecutor(max_workers=ap_workers,
                                 initializer=_init_worker) as ex:
            done_units = 0
            for raw_rows, trows in ex.map(run_unit, units, chunksize=1):
                for r in raw_rows:
                    wr.writerow(r)
                for r in trows:
                    wt.writerow(r)
                n_raw += len(raw_rows)
                n_task += len(trows)
                done_units += 1
                if done_units % 60 == 0 or done_units == len(units):
                    print(f"[sched] units {done_units}/{len(units)} runs={n_raw} "
                          f"tasks={n_task} elapsed={time.time() - t0:.1f}s", flush=True)
    print(f"[sched] wrote {n_raw} runs / {n_task} task rows in {time.time() - t0:.1f}s",
          flush=True)


if __name__ == "__main__":
    main()
