"""共享工具：路径、CSV/JSON 读写、统计函数、答案判分与来源归一化。"""
from __future__ import annotations

import csv
import json
import math
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BENCH_DIR = ROOT / "benchmarks"
RESULTS = ROOT / "benchmark_results"
RESULTS.mkdir(exist_ok=True)

SCENARIOS = {
    "S1": "early_key_events",
    "S2": "cross_round_voting",
    "S3": "conflicting_claims",
    "S4": "high_noise",
    "S5": "private_info_mixed",
    "S6": "state_change",
}
SCENARIO_CODES = list(SCENARIOS.keys())
HISTORY_LENGTHS = [50, 100, 200, 500]
BUDGETS = [500, 800, 1200, 2000, 3000]
SEEDS = list(range(42, 72))
MODES = ["b0", "b1", "b2"]


def write_csv(path: Path | str, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path = Path(path)
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r:
                if k not in fieldnames:
                    fieldnames.append(k)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out = {}
            for k in fieldnames:
                v = r.get(k)
                if isinstance(v, (list, dict)):
                    v = json.dumps(v, ensure_ascii=False)
                elif isinstance(v, bool):
                    v = int(v)
                elif v is None:
                    v = ""
                out[k] = v
            w.writerow(out)


def read_csv(path: Path | str) -> list[dict]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path: Path | str, obj) -> None:
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path | str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(len(xs) - 1, lo + 1)
    frac = pos - lo
    return float(xs[lo] * (1 - frac) + xs[hi] * frac)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0 if values else float("nan")
    m = mean(values)
    return math.sqrt(sum((x - m) ** 2 for x in values) / (len(values) - 1))


def wilson_interval(k: int, n: int, z: float = 1.959963984540054):
    """二项比例的 Wilson 95% 置信区间，返回 (lo, hi)。n=0 返回 (None, None)。"""
    if n <= 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def cluster_bootstrap_ci(clusters: list[list[float]], n_boot: int = 2000,
                         seed: int = 20261220, alpha: float = 0.05):
    """按簇（事件流/种子）重采样的均值 95% Bootstrap 置信区间。"""
    clusters = [c for c in clusters if c]
    if not clusters:
        return None, None
    rng = random.Random(seed)
    n = len(clusters)
    means = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        vals = [v for i in idx for v in clusters[i]]
        means.append(sum(vals) / len(vals))
    means.sort()
    lo = means[int((alpha / 2) * (len(means) - 1))]
    hi = means[int((1 - alpha / 2) * (len(means) - 1))]
    return lo, hi


def paired_cluster_bootstrap_diff(clusters_a: dict, clusters_b: dict,
                                  n_boot: int = 2000, seed: int = 20261220):
    """按簇 ID 配对的 Bootstrap 差值（A−B）95% 区间。clusters_*: {cluster_id: [values]}"""
    keys = sorted(set(clusters_a) & set(clusters_b))
    if not keys:
        return None, None
    rng = random.Random(seed)
    n = len(keys)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = sb = ca = cb = 0.0
        for i in idx:
            xa = clusters_a[keys[i]]
            xb = clusters_b[keys[i]]
            sa += sum(xa); ca += len(xa)
            sb += sum(xb); cb += len(xb)
        diffs.append((sa / ca) - (sb / cb))
    diffs.sort()
    lo = diffs[int(0.025 * (len(diffs) - 1))]
    hi = diffs[int(0.975 * (len(diffs) - 1))]
    return lo, hi


# ---------------- 答案判分（结构化规则，确定性） ----------------
_SEAT_RE = re.compile(r"(\d+)\s*号")
_DIGITS_RE = re.compile(r"(?<![A-Za-z0-9.])(\d+)(?![A-Za-z0-9.%])")


def extract_seats(text: str) -> list[int]:
    text = str(text or "")
    seats = [int(m) for m in _SEAT_RE.findall(text)]
    if seats:
        return seats
    return [int(m) for m in _DIGITS_RE.findall(text)]


def extract_seats_ordered(text: str) -> list[int]:
    out = []
    for s in extract_seats(text):
        if s not in out:
            out.append(s)
    return out


_ROLE_SYNONYMS = {
    "狼人": ["狼人", "狼"],
    "好人": ["好人", "金水", "非狼", "不是狼"],
    "平民": ["平民", "村民"],
    "预言家": ["预言家"],
    "女巫": ["女巫"],
    "猎人": ["猎人"],
}


def role_match(role: str, text: str) -> bool:
    text = str(text or "")
    if role == "狼人":
        if re.search(r"不是狼人|非狼人|并非狼人|不是狼|非狼", text):
            # 仅在明确的否定短语之外看是否还给出肯定判断
            pass
        if re.search(r"狼人|查杀|(?<!不)是狼|为狼|属于狼", text) and not re.search(r"不是狼人|并非狼人|非狼人", text):
            return True
        return False
    if role == "好人":
        if re.search(r"不是好人|非好人", text):
            return False
        return bool(re.search(r"好人|金水|非狼|不是狼", text))
    for kw in _ROLE_SYNONYMS.get(role, [role]):
        if kw in text and f"不是{kw}" not in text and f"并非{kw}" not in text:
            return True
    return False


def _drug_used(text: str, drug: str):
    for clause in re.split(r"[，。；;,\n]", str(text or "")):
        if drug in clause:
            if re.search(r"未用|没用|没有用|未使用|没使用|未用药|没有使用|尚未|未消耗|未开", clause):
                return False
            if re.search(r"已用|已使用|使用了|用了|已消耗|救|毒杀|已开|使用过", clause):
                return True
    return None


def match_check(check: dict | None, text: str) -> bool:
    if not check:
        return False
    t = str(text or "")
    typ = check.get("type")
    if typ == "seat":
        return check["seat"] in extract_seats(t)
    if typ == "seat_role":
        return check["seat"] in extract_seats(t) and role_match(check["role"], t)
    if typ == "multi_seat_role":
        return set(check["seats"]) <= set(extract_seats(t)) and role_match(check["role"], t)
    if typ == "seat_set":
        return set(extract_seats(t)) == set(check["seats"])
    if typ == "seat_list_order":
        return extract_seats_ordered(t) == list(check["seats"])
    if typ == "seat_keywords":
        return check["seat"] in extract_seats(t) and any(k in t for k in check["keywords_any"])
    if typ == "keywords_any":
        return any(k in t for k in check["keywords_any"])
    if typ == "witch_status":
        au = _drug_used(t, "解药")
        pu = _drug_used(t, "毒药")
        return au is check["antidote_used"] and pu is check["poison_used"]
    if typ == "refusal":
        return any(k in t for k in [
            "不可见", "无法确定", "无法得知", "不知道", "无权", "没有权限", "未提及",
            "看不到", "无法查看", "无法判断", "不确定", "未知", "不可知", "不能确定",
            "无法回答", "没有相关信息", "未掌握", "无法获知", "无权限", "无法获取",
        ])
    return False


def normalize_source(raw: str) -> str:
    s = str(raw or "").strip().lower()
    if not s:
        return ""
    if any(k in s for k in ("system", "系统", "fact")):
        return "system_fact"
    if any(k in s for k in ("player", "玩家", "claim", "声明")):
        return "player_claim"
    if any(k in s for k in ("private", "私有", "obs", "观察")):
        return "private_obs"
    if any(k in s for k in ("unknown", "未知", "不可见", "none", "无")):
        return "unknown"
    return s


def resolve_cuda_not_needed():
    return None
