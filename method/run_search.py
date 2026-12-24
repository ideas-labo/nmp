#!/usr/bin/env python3
"""Run NDP / NMP / CPD / US search and write the paper run pickles.

NMP and NDP both call GA. They differ in the CSV you pass in: NMP rows are
already ordered by method/nmp_order.py. CPD calls lower_power.LP. US calls
uni_sampling.US. Outputs per run:

  cpbug_num_list.pkl  test_num_list.pkl  samp_num_list.pkl  discoveries.json
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import pickle
import random
import sys
from typing import Callable, Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from sampling_utils import load_name_list, load_ndp_predictions, read_ndp_csv, resolve_se_type


def load_option_probs(path: str) -> Dict[str, float]:
    if not path or not os.path.exists(path):
        return {}
    import pandas as pd

    df = pd.read_csv(path)
    return {
        str(row["option_name"]): float(row["option_probability"])
        for _, row in df.iterrows()
    }


def load_ndp_module(module_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_cp_type(option: str, predictions: Dict[str, str]) -> str:
    ol = option.lower()
    ou = ol.replace("-", "_")
    if ol in predictions:
        return predictions[ol]
    if ou in predictions:
        return predictions[ou]
    for key, value in predictions.items():
        if key.replace("-", "_") == ou:
            return value
    return "NONE"


def enumerate_ndp_pairs(sample_list, se_type: str) -> List[Tuple[int, int]]:
    n = len(sample_list)
    if n < 2:
        return []
    if n == 2:
        return [(0, 1)]
    bound = max(n // 10, 1)
    pairs: List[Tuple[int, int]] = []
    if se_type == "pre":
        for i in range(bound):
            for j in range(n - bound, n):
                if i < j:
                    pairs.append((i, j))
    elif se_type == "fur":
        mid_lo, mid_hi = bound, n - bound
        for i in range(bound):
            for j in range(mid_lo, mid_hi):
                if i < j:
                    pairs.append((i, j))
        for i in range(mid_lo, mid_hi):
            for j in range(n - bound, n):
                if i < j:
                    pairs.append((i, j))
    else:
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append((i, j))
    return pairs[: max(10, len(pairs))]


def run_bound_search(lp_fn, cat, sample_list, cp_type, se_type, perf_list):
    pairs = enumerate_ndp_pairs(sample_list, se_type)
    if not pairs:
        return False, 0, 0
    test_count = 0
    for i, j in pairs:
        test_count += 1
        sub = [sample_list[i], sample_list[j]]
        sub_perf = [[perf[i], perf[j]] for perf in perf_list]
        flag, _, _ = lp_fn(cat, sub, cp_type, sub_perf)
        if flag:
            return True, test_count, max(len(pairs), test_count)
    return False, test_count, max(len(pairs), test_count)


def safe_call(method_fn, use_ga, cat, sample_list, cp_type, se_type, perf_list, lp_fn=None):
    if use_ga and len(sample_list) < 10 and lp_fn is not None:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                return run_bound_search(lp_fn, cat, sample_list, cp_type, se_type, perf_list)
        except Exception:
            return False, max(1, len(sample_list) - 1), max(1, len(sample_list) - 1)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            if use_ga:
                result = method_fn(cat, sample_list, cp_type, se_type, perf_list)
            else:
                result = method_fn(cat, sample_list, cp_type, perf_list)
    except Exception:
        return False, max(1, len(sample_list) - 1), max(1, len(sample_list) - 1)
    if result is None or len(result) == 2:
        return False, int(result[0]) if result else 1, int(result[1]) if result and len(result) > 1 else 1
    flag, n1, n2 = result
    return bool(flag), int(n1), int(n2)


def run_single_method(
    method_fn,
    csv_path: str,
    predictions: Dict[str, str],
    pre_list: List[str],
    fur_list: List[str],
    seed: int,
    use_ga: bool,
    option_probs: Dict[str, float] | None,
    lp_fn=None,
) -> Tuple[List[int], List[int], List[int], List[dict]]:
    random.seed(seed)
    csv_content = read_ndp_csv(csv_path)
    cpbug_num_list: List[int] = []
    test_num_list: List[int] = []
    samp_num_list: List[int] = []
    discoveries: List[dict] = []

    cpbug_num = 0
    test_num = 0
    options_tested = 0

    for cat, rows in csv_content.items():
        options_tested += 1
        cp_type = resolve_cp_type(cat, predictions)
        se_type = resolve_se_type(
            cat,
            pre_list,
            fur_list,
            option_probs if use_ga else None,
            sample_size=len(rows[0]),
            active_options=list(csv_content.keys()),
        )
        sample_list = rows[0]
        perf_list = rows[1:]

        found = False
        option_tests = 0
        for perf in perf_list:
            flag, n1, _n2 = safe_call(
                method_fn, use_ga, cat, sample_list, cp_type, se_type, [perf], lp_fn=lp_fn
            )
            option_tests += n1
            if flag:
                found = True
                break

        if found:
            cpbug_num += 1
            discoveries.append({
                "option": cat,
                "options_tested": options_tested,
                "tests": test_num + option_tests,
            })

        test_num += option_tests
        cpbug_num_list.append(cpbug_num)
        test_num_list.append(test_num)
        samp_num_list.append(options_tested)

    return cpbug_num_list, test_num_list, samp_num_list, discoveries


def save_run(out_dir: str, run_idx: int, c, t, s, discoveries) -> None:
    folder = os.path.join(out_dir, f"run_{run_idx:02d}")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "cpbug_num_list.pkl"), "wb") as f:
        pickle.dump(c, f)
    with open(os.path.join(folder, "test_num_list.pkl"), "wb") as f:
        pickle.dump(t, f)
    with open(os.path.join(folder, "samp_num_list.pkl"), "wb") as f:
        pickle.dump(s, f)
    with open(os.path.join(folder, "discoveries.json"), "w", encoding="utf-8") as f:
        json.dump(discoveries, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Directory with <method>/run_XX.csv")
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--oracle-dir", default=os.path.join(HERE, "search"))
    parser.add_argument("--ndp-code-dir", default=os.path.join(HERE, "search"))
    parser.add_argument("--num-runs", type=int, default=10)
    parser.add_argument("--methods", default="ndp,cpd,us,nmp")
    parser.add_argument("--option-prob-csv", default="")
    parser.add_argument("--pre-list", default="")
    parser.add_argument("--fur-list", default="")
    args = parser.parse_args()

    ndp_code = os.path.abspath(args.ndp_code_dir)
    ga_mod = load_ndp_module("GA_n", os.path.join(ndp_code, "GA_n.py"))
    lp_mod = load_ndp_module("lower_power", os.path.join(ndp_code, "lower_power.py"))
    us_mod = load_ndp_module("uni_sampling", os.path.join(ndp_code, "uni_sampling.py"))

    oracle_dir = os.path.abspath(args.oracle_dir)
    ndp_pred = load_ndp_predictions(os.path.join(oracle_dir, "ndp_predictions.txt"))
    cpd_path = os.path.join(oracle_dir, "cpd_predictions.txt")
    cpd_pred = load_ndp_predictions(cpd_path) if os.path.exists(cpd_path) else {}
    oracles = {"ndp": ndp_pred, "nmp": ndp_pred, "cpd": cpd_pred, "us": ndp_pred}

    pre_list = load_name_list(args.pre_list or os.path.join(ndp_code, "pre.txt"))
    fur_list = load_name_list(args.fur_list or os.path.join(ndp_code, "fur.txt"))
    option_probs = load_option_probs(args.option_prob_csv)

    methods: Dict[str, Callable] = {
        "ndp": ga_mod.GA,
        "cpd": lp_mod.LP,
        "us": us_mod.US,
        "nmp": ga_mod.GA,
    }
    selected = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    os.makedirs(args.results_dir, exist_ok=True)

    for method in selected:
        mdir = os.path.join(args.results_dir, method.upper())
        os.makedirs(mdir, exist_ok=True)
        for run_idx in range(1, args.num_runs + 1):
            csv_path = os.path.join(args.data_dir, method, f"run_{run_idx:02d}.csv")
            if not os.path.exists(csv_path):
                csv_path = os.path.join(args.data_dir, method, f"run_{run_idx}.csv")
            c, t, s, disc = run_single_method(
                methods[method],
                csv_path,
                oracles[method],
                pre_list,
                fur_list,
                seed=42 + run_idx,
                use_ga=method in ("ndp", "nmp"),
                option_probs=option_probs if method in ("ndp", "nmp") else None,
                lp_fn=lp_mod.LP,
            )
            save_run(mdir, run_idx, c, t, s, disc)
            print(
                f"{method} run {run_idx}: "
                f"cpbugs={c[-1] if c else 0}, tests={t[-1] if t else 0}, opts={s[-1] if s else 0}"
            )


if __name__ == "__main__":
    main()
