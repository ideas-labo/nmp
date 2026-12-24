#!/usr/bin/env python3
"""Accumulated cost used by the RQ4 transfer tables.

For one transferred version directory, each option has ranking CSVs with
columns Workload and AccumulatedPerformance. The score of a model is the sum,
over options, of the accumulated performance at the first workload whose
label is 1. RandomSelection_* repeats are averaged inside that sum the same
way as the published transfer_report.csv (mean of per-option first hits,
then sum across options).
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict


def _base_model(filename: str) -> str:
    name = filename[:-4] if filename.endswith(".csv") else filename
    if "_" in name:
        return name.rsplit("_", 1)[0]
    return name


def accumulated_cost(exp_dir: str) -> dict[str, float]:
    workload_csv = os.path.join(exp_dir, "workload_csv")
    if not os.path.isdir(workload_csv):
        raise FileNotFoundError(f"missing workload_csv under {exp_dir}")

    info_files = [f for f in os.listdir(exp_dir) if f.endswith("_with_labels.csv")]
    per_option_hits: dict[str, dict[str, list[float]]] = {}

    for option_folder in os.listdir(workload_csv):
        option_path = os.path.join(workload_csv, option_folder)
        if not os.path.isdir(option_path):
            continue
        current_option = option_folder.split("_")[0]
        info_file = next(
            (
                os.path.join(exp_dir, f)
                for f in info_files
                if f.startswith(current_option) and f.endswith("_with_labels.csv")
            ),
            None,
        )
        if info_file is None:
            continue
        with open(info_file, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows or "label" not in rows[0]:
            continue
        id_col = "filename" if "filename" in rows[0] else "workload"
        if id_col not in rows[0]:
            continue
        label_map = {row[id_col]: int(float(row["label"])) for row in rows}

        hits: dict[str, list[float]] = defaultdict(list)
        for ranking_file in os.listdir(option_path):
            if not ranking_file.endswith(".csv") or "seeds_info" in ranking_file:
                continue
            path = os.path.join(option_path, ranking_file)
            with open(path, newline="") as f:
                perf_rows = list(csv.DictReader(f))
            if not perf_rows:
                continue
            if "Workload" not in perf_rows[0] or "AccumulatedPerformance" not in perf_rows[0]:
                continue
            acc = 0.0
            first = None
            for row in perf_rows:
                wl = row["Workload"]
                if wl not in label_map:
                    continue
                acc += float(row["AccumulatedPerformance"])
                if label_map[wl] == 1:
                    first = acc
                    break
            if first is not None:
                hits[_base_model(ranking_file)].append(first)
        if hits:
            per_option_hits[current_option] = hits

    totals: dict[str, float] = defaultdict(float)
    for hits in per_option_hits.values():
        for model, values in hits.items():
            totals[model] += sum(values) / len(values)
    return dict(totals)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sum first-hit accumulated cost for one transfer directory.")
    parser.add_argument("--exp-dir", required=True)
    args = parser.parse_args()
    scores = accumulated_cost(args.exp_dir)
    for model, score in sorted(scores.items()):
        print(f"{model}\t{score:.4f}")


if __name__ == "__main__":
    main()
