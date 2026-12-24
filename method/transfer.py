#!/usr/bin/env python3
"""Train on a source version, rank a target version, and write accumulated cost.

Each version directory is one folder of *_with_labels.csv plus
negative_comparisons.csv and conflicting_comparisons1.csv. Models are trained
on the source, copied onto a target workspace, and scored with
method/accumulated_cost.py. Pass --pairings to keep only the 42 directions in
data/rq4/runs/pairings.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from accumulated_cost import accumulated_cost
from ltr import predict_with_models_for_subfolder, train_and_save_models_for_subfolder
from ranking_cost import (
    aggregate_random_plots,
    build_lookup_table,
    init_worker,
    process_single_ranking,
)


def ensure_filename_column(exp_path: str) -> None:
    for name in os.listdir(exp_path):
        if not name.endswith("_with_labels.csv"):
            continue
        path = os.path.join(exp_path, name)
        df = pd.read_csv(path)
        if "filename" in df.columns:
            continue
        if "workload" not in df.columns:
            raise ValueError(f"{path} has neither filename nor workload")
        df["filename"] = df["workload"].astype(str)
        df.to_csv(path, index=False)


def copy_trained_models(src_exp_path: str, dst_exp_path: str) -> None:
    src = os.path.join(src_exp_path, "trained_models")
    dst = os.path.join(dst_exp_path, "trained_models")
    if not os.path.isdir(src):
        raise FileNotFoundError(src)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


def prepare_workspace(root_dir: str, src_name: str, tgt_name: str) -> str:
    run_path = os.path.join(root_dir, "_transfer_runs", f"{safe_name(src_name)}__to__{safe_name(tgt_name)}")
    target = os.path.join(root_dir, tgt_name)
    if not os.path.isdir(target):
        raise FileNotFoundError(target)
    if os.path.exists(run_path):
        shutil.rmtree(run_path)
    shutil.copytree(target, run_path)
    return run_path


def build_workload_csvs(exp_path: str, max_workers: int) -> None:
    exp_name = os.path.basename(exp_path)
    file_b = file_c = None
    for name in os.listdir(exp_path):
        if name.endswith("negative_comparisons.csv"):
            file_b = os.path.join(exp_path, name)
        elif name.endswith("conflicting_comparisons1.csv"):
            file_c = os.path.join(exp_path, name)
    if not file_b or not file_c:
        raise FileNotFoundError(f"{exp_name} missing comparison CSVs")
    rankings_folder = os.path.join(exp_path, "filename_rankings")
    if not os.path.isdir(rankings_folder):
        raise FileNotFoundError(f"{exp_name} missing filename_rankings")

    b_lookup, perf_lookup = build_lookup_table(pd.read_csv(file_b))
    c_lookup, perf_lookup_2 = build_lookup_table(pd.read_csv(file_c))
    for key, values in perf_lookup_2.items():
        perf_lookup.setdefault(key, []).extend(values)
    del perf_lookup_2
    gc.collect()

    tasks = []
    output_root = os.path.join(exp_path, "plots")
    csv_output_root = os.path.join(exp_path, "workload_csv")
    for option_folder in os.listdir(rankings_folder):
        option_path = os.path.join(rankings_folder, option_folder)
        ranks_file = os.path.join(option_path, "filename_rankings.csv")
        if not os.path.isfile(ranks_file):
            continue
        ranks_df = pd.read_csv(ranks_file)
        for ranking_col in ranks_df.columns:
            tasks.append((
                exp_name, exp_path, option_folder, ranking_col, ranks_df,
                b_lookup, c_lookup, output_root, csv_output_root, perf_lookup,
            ))
    if not tasks:
        raise RuntimeError(f"{exp_name} has no ranking tasks")

    random_by_option: dict[str, list] = {}
    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=init_worker,
        initargs=(b_lookup, c_lookup, perf_lookup),
    ) as executor:
        futures = [executor.submit(process_single_ranking, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            if not result[0]:
                raise RuntimeError(result[4])
            _ok, _exp, option_folder, _col, is_random, workload_perf, workloads = result
            if is_random:
                random_by_option.setdefault(option_folder, []).append((workload_perf, workloads))
    for option_folder, rows in random_by_option.items():
        aggregate_random_plots(exp_path, option_folder, rows)


def load_allowed_pairs(path: str) -> set[tuple[str, str]]:
    meta = json.loads(open(path, encoding="utf-8").read())
    return {(row["source_key"], row["target_key"]) for row in meta["directions"]}


def list_versions(root_dir: str) -> list[str]:
    names = []
    for name in sorted(os.listdir(root_dir)):
        path = os.path.join(root_dir, name)
        if not os.path.isdir(path) or name.startswith("_") or name.startswith("."):
            continue
        names.append(name)
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description="Source-to-target LTR transfer and accumulated cost.")
    parser.add_argument("--root-dir", required=True)
    parser.add_argument("--pairings", default="", help="Optional pairings.json; limits source_key -> target_key")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--report-name", default="transfer_report.csv")
    args = parser.parse_args()

    allowed = load_allowed_pairs(args.pairings) if args.pairings else None
    versions = list_versions(args.root_dir)
    rows = []
    for src in versions:
        targets = [tgt for tgt in versions if tgt != src and (allowed is None or (src, tgt) in allowed)]
        if not targets:
            continue
        src_path = os.path.join(args.root_dir, src)
        ensure_filename_column(src_path)
        train_and_save_models_for_subfolder(src_path, test_size=0.2, random_state=42)
        for tgt in targets:
            run_path = prepare_workspace(args.root_dir, src, tgt)
            ensure_filename_column(run_path)
            copy_trained_models(src_path, run_path)
            predict_with_models_for_subfolder(run_path, random_repeats=10)
            build_workload_csvs(run_path, args.max_workers)
            for model, score in accumulated_cost(run_path).items():
                rows.append({
                    "source": src,
                    "target": tgt,
                    "run_dir": os.path.relpath(run_path, args.root_dir).replace(os.sep, "/"),
                    "model": model,
                    "score_total_accumulated_cost": score,
                })

    report = pd.DataFrame(rows)
    if not report.empty:
        report = report.sort_values(["source", "target", "model"])
    out = os.path.join(args.root_dir, args.report_name)
    report.to_csv(out, index=False)
    print(f"wrote {out} ({len(report)} rows)")


if __name__ == "__main__":
    main()
