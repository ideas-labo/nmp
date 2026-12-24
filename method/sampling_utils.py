"""Shared helpers for numeric-option CPBug testing."""
from __future__ import annotations

import csv
import os
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

BASELINE_CONFIG_ID = 1
MIN_NUMERIC_SAMPLES = 3
BINARY_MAX_SAMPLES = 2

# Measurement / meta columns that must never be treated as tunable options.
NON_OPTION_COLS = {
    "configurationID",
    "cost",
    "time",
    "etime",
    "elapsed",
    "elapsedtime",
    "usertime",
    "systemtime",
    "cpu",
    "frames",
    "fps",
    "kbs",
    "size",
    "size_out",
    "bitrate",
    "psnr",
    "ssim",
}


def option_columns(df: pd.DataFrame, metric_col: Optional[str] = None) -> List[str]:
    skip = set(NON_OPTION_COLS)
    if metric_col:
        skip.add(metric_col)
    return [c for c in df.columns if c not in skip]


def detect_metric_col(df: pd.DataFrame) -> str:
    for cand in ("cost", "time", "etime", "elapsed"):
        if cand in df.columns:
            return cand
    # last numeric column fallback
    for col in reversed(df.columns.tolist()):
        if col == "configurationID":
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            return col
    raise ValueError(f"Cannot detect metric column in {list(df.columns)}")


def list_workload_files(system_dir: str) -> List[str]:
    return sorted(
        f for f in os.listdir(system_dir)
        if f.endswith(".csv") and not f.startswith(".")
    )


def workload_stem(name: str) -> str:
    return name[:-4] if name.endswith(".csv") else name


def load_ndp_predictions(path: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not os.path.exists(path):
        return mapping
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) == 2:
                mapping[parts[0].lower()] = parts[1]
    return mapping


def load_name_list(path: str) -> List[str]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def resolve_cp_type(option: str, predictions: Dict[str, str]) -> str:
    opt = option.lower().replace("-", "_")
    if option.lower() in predictions:
        return predictions[option.lower()]
    if opt in predictions:
        return predictions[opt]
    for k, v in predictions.items():
        if k in opt or opt in k or k.replace("-", "_") == opt:
            return v
    if any(k in opt for k in ("size", "capacity", "cache", "buffer", "memory", "dict", "level", "depth")):
        return "Resource"
    if any(k in opt for k in ("flush", "sync", "tradeoff", "extreme")):
        return "Tradeoff"
    if any(k in opt for k in ("opt", "inline", "lto", "prefetch", "hash", "merge", "adapt")):
        return "Optimization"
    if any(k in opt for k in ("debug", "sanitize", "check", "type", "format", "method")):
        return "Function"
    return "NONE"


def resolve_se_type(
    option: str,
    pre_list: Sequence[str],
    fur_list: Sequence[str],
    option_probs: Dict[str, float] | None = None,
    sample_size: int | None = None,
    active_options: Sequence[str] | None = None,
) -> str:
    """Resolve NDP bound-pair schedule (pre/fur/comp).

    Small OAT curves (n≤4) always use comp so interior pairs like 0↔1 are scanned.
    Probability bucketing only considers *active* experiment options when provided.
    """
    if sample_size is not None and sample_size <= 4:
        return "comp"

    opt = option.lower()
    if any(name.lower() in opt or opt in name.lower() for name in pre_list):
        return "pre"
    if any(name.lower() in opt or opt in name.lower() for name in fur_list):
        return "fur"
    if option_probs:
        if active_options:
            scoped: Dict[str, float] = {}
            for ao in active_options:
                for key in (ao, ao.lower(), ao.lower().replace("-", "_")):
                    if key in option_probs:
                        scoped[ao] = option_probs[key]
                        break
            option_probs = scoped or option_probs
        probs = sorted(option_probs.values(), reverse=True)
        if not probs:
            return "comp"
        p = option_probs.get(option, option_probs.get(opt, 0.0))
        hi = probs[max(0, len(probs) // 3 - 1)]
        mid = probs[max(0, (2 * len(probs) // 3) - 1)]
        if p >= hi:
            return "pre"
        if p >= mid:
            return "fur"
    return "comp"


def coerce_metric(v) -> Optional[float]:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v).strip()
    if not s or s.upper() in {"ERROR", "NAN", "NA", "NONE", "NULL"}:
        return None
    try:
        return float(s)
    except Exception:
        return None


def _rank_encode_values(raw_values: Sequence) -> Dict:
    """Map raw option values to ordered floats (true numeric or categorical ranks)."""
    cleaned = []
    for v in raw_values:
        if v is None or (isinstance(v, float) and pd.isna(v)) or (isinstance(v, str) and v.strip() == ""):
            cleaned.append("__NA__")
        else:
            cleaned.append(v)
    unique = list(dict.fromkeys(cleaned))
    numeric_ok = True
    for v in unique:
        if v == "__NA__":
            continue
        try:
            float(v)
        except Exception:
            numeric_ok = False
            break
    if numeric_ok:
        mapping = {}
        for u in unique:
            mapping[u] = float("nan") if u == "__NA__" else float(u)
        # Prefer finite numeric mapping; drop NA key from encoding use-site.
        return mapping
    ordered = sorted(unique, key=lambda x: str(x))
    return {u: float(i) for i, u in enumerate(ordered)}


def _norm_opt_key(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "__NA__"
    return v


def _rows_from_group(
    g: pd.DataFrame,
    option: str,
    metric_col: str,
) -> List[Tuple[int, float, float]]:
    raw = [_norm_opt_key(r[option]) for _, r in g.iterrows()]
    enc = _rank_encode_values(raw)
    rows: List[Tuple[int, float, float]] = []
    for _, r in g.iterrows():
        metric = coerce_metric(r[metric_col])
        if metric is None:
            continue
        key = _norm_opt_key(r[option])
        val = enc[key]
        if isinstance(val, float) and pd.isna(val):
            continue
        rows.append((int(r["configurationID"]), float(val), metric))
    return rows


def _equal_opt(a, b) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    return a == b


def _slice_by_baseline(
    df: pd.DataFrame,
    option: str,
    option_cols: Sequence[str],
    metric_col: str,
    baseline: pd.Series,
) -> List[Tuple[int, float, float]]:
    mask = pd.Series(True, index=df.index)
    for col in option_cols:
        if col == option:
            continue
        b = baseline[col]
        if pd.isna(b):
            mask &= df[col].isna()
        else:
            mask &= df[col] == b
    return _rows_from_group(df.loc[mask], option, metric_col)


def _slice_largest_group(
    df: pd.DataFrame,
    option: str,
    option_cols: Sequence[str],
    metric_col: str,
) -> List[Tuple[int, float, float]]:
    """Largest ceteris-paribus group varying only `option`."""
    others = [c for c in option_cols if c != option]
    if not others:
        return _rows_from_group(df, option, metric_col)

    # Normalize NA so groupby treats missing consistently.
    key_df = df[others].copy()
    for c in others:
        key_df[c] = key_df[c].map(lambda x: "__NA__" if pd.isna(x) else x).astype(str)
    grouped = df.groupby([key_df[c] for c in others], sort=False)
    best = None
    best_n = 0
    for _, g in grouped:
        valid = g[[option, metric_col]].copy()
        valid["_m"] = valid[metric_col].map(coerce_metric)
        valid = valid[valid["_m"].notna()]
        nuniq = valid[option].nunique(dropna=True)
        if nuniq > best_n:
            best_n = nuniq
            best = g
    if best is None or best_n < MIN_NUMERIC_SAMPLES:
        return []
    return _rows_from_group(best, option, metric_col)


def _hamming_to_baseline(row: pd.Series, baseline: pd.Series, others: Sequence[str]) -> int:
    dist = 0
    for col in others:
        a, b = row[col], baseline[col]
        if pd.isna(a) and pd.isna(b):
            continue
        if a != b:
            dist += 1
    return dist


def _slice_nearest_baseline(
    df: pd.DataFrame,
    option: str,
    option_cols: Sequence[str],
    metric_col: str,
    baseline: pd.Series,
) -> List[Tuple[int, float, float]]:
    """Paper-style discretized numeric curve when full OAT is unavailable.

    For each distinct option value, pick the config closest to baseline on other
    options (Hamming). This approximates NDP's discretized numeric sampling
    (footnote: cache_size = 8M/16M/32M...) on combinatorial design spaces.
    """
    others = [c for c in option_cols if c != option]
    raw_keys = []
    for v in df[option].tolist():
        raw_keys.append(_norm_opt_key(v))
    enc = _rank_encode_values(raw_keys)

    chosen: Dict[float, Tuple[int, float, float, int]] = {}
    for _, row in df.iterrows():
        metric = coerce_metric(row[metric_col])
        if metric is None:
            continue
        key = _norm_opt_key(row[option])
        val = enc.get(key)
        if val is None or (isinstance(val, float) and pd.isna(val)):
            continue
        val_f = float(val)
        dist = _hamming_to_baseline(row, baseline, others)
        cfg_id = int(row["configurationID"])
        prev = chosen.get(val_f)
        if prev is None or dist < prev[3] or (dist == prev[3] and cfg_id < prev[0]):
            chosen[val_f] = (cfg_id, val_f, metric, dist)
    return [(cfg_id, val, metric) for cfg_id, val, metric, _ in chosen.values()]


def extract_option_samples(
    system_dir: str,
    workload_file: str,
    option: str,
    baseline: pd.Series | None = None,
    option_cols: Sequence[str] | None = None,
    metric_col: Optional[str] = None,
) -> List[Tuple[int, float, float]]:
    """Build a paper-style numeric sample curve (true ceteris-paribus only).

    Preference order:
      1) exact baseline OAT slice (DB-style one-at-a-time)
      2) largest ceteris-paribus group (other options fixed)

    Nearest-to-baseline stitching across mixed backgrounds is intentionally
    disabled: it is not NDP numeric testing and causes false CPBug hits.
    """
    df = pd.read_csv(os.path.join(system_dir, workload_file))
    if metric_col is None:
        metric_col = detect_metric_col(df)
    if option_cols is None:
        option_cols = option_columns(df, metric_col)
    if baseline is None:
        if (df["configurationID"] == BASELINE_CONFIG_ID).any():
            baseline = df[df["configurationID"] == BASELINE_CONFIG_ID].iloc[0]
        else:
            baseline = df.iloc[0]

    rows = _slice_by_baseline(df, option, option_cols, metric_col, baseline)
    uniq = {r[1] for r in rows}
    if len(uniq) < MIN_NUMERIC_SAMPLES:
        rows = _slice_largest_group(df, option, option_cols, metric_col)

    # Always sort by option value so NDP pre/fur bound search is meaningful.
    ordered = sorted(rows, key=lambda x: x[1])
    dedup: List[Tuple[int, float, float]] = []
    seen = set()
    for cfg_id, value, perf in ordered:
        if value in seen:
            continue
        seen.add(value)
        dedup.append((cfg_id, value, perf))
    return dedup


def is_paper_numeric_option(df: pd.DataFrame, option: str, metric_col: str) -> bool:
    """NDP-paper numeric proxy: discretized domain with >=3 distinct values.

    The paper distinguishes numeric vs non-numeric by value-domain semantics
    (numeric ranges often discretized), not by whether an OAT curve exists.
    Binary / 2-valued switches are treated as non-numeric (exhaustive path).
    """
    if option not in df.columns:
        return False
    series = df[option]
    # Drop pure-NA
    nuniq = series.nunique(dropna=True)
    if nuniq <= BINARY_MAX_SAMPLES:
        return False
    if nuniq < MIN_NUMERIC_SAMPLES:
        return False
    return True


def discover_numeric_options(
    system_dir: str,
    metric_col: Optional[str] = None,
    candidate_options: Optional[Sequence[str]] = None,
) -> List[str]:
    """Discover numeric options in the NDP-paper sense.

    If candidate_options is given (e.g. ana label options), restrict to that
    set — matching the paper's preliminary selection of studied options.
    Otherwise scan all tunable columns.
    An option is kept only if:
      - domain has >=3 distinct values (discretized numeric / multi-level), and
      - we can build a usable sample curve (>=3 points) under at least one workload.
    """
    workloads = list_workload_files(system_dir)
    if not workloads:
        raise FileNotFoundError(f"No workload CSV files under {system_dir}")

    sample_df = pd.read_csv(os.path.join(system_dir, workloads[0]))
    if metric_col is None:
        metric_col = detect_metric_col(sample_df)
    option_cols = option_columns(sample_df, metric_col)
    if candidate_options is not None:
        option_cols = [o for o in candidate_options if o in option_cols]

    numeric_options: List[str] = []
    for opt in option_cols:
        if not is_paper_numeric_option(sample_df, opt, metric_col):
            continue
        values = extract_option_samples(
            system_dir, workloads[0], opt, option_cols=option_columns(sample_df, metric_col), metric_col=metric_col
        )
        if len(values) < MIN_NUMERIC_SAMPLES:
            continue
        numeric_options.append(opt)
    return numeric_options


def write_ndp_csv(
    output_path: str,
    option_data: Dict[str, Tuple[List[float], List[List[float]]]],
    option_order: Sequence[str],
) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Category", "Data"])
        for option in option_order:
            if option not in option_data:
                continue
            sample_list, perf_list = option_data[option]
            writer.writerow([option, str(sample_list)])
            for perf in perf_list:
                writer.writerow([option, str(perf)])


def read_ndp_csv(filename: str) -> Dict[str, List]:
    csv_data: Dict[str, List] = {}
    with open(filename, mode="r", newline="") as file:
        reader = csv.reader(file)
        next(reader)
        for row in reader:
            cat, data = row[0], eval(row[1])
            csv_data.setdefault(cat, []).append(data)
    return csv_data
