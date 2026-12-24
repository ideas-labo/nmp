"""Compute per-bug costs from trusted experiment runs."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "rq3" / "runs" / "ablation" / "by_system"
RATES = json.loads((ROOT / "data" / "rq2" / "runs" / "rates.json").read_text())["minutes_per_test"]
def load_run(run: Path):
    bugs = list(map(float, pickle.load(open(run / "cpbug_num_list.pkl", "rb"))))
    tests = list(map(float, pickle.load(open(run / "test_num_list.pkl", "rb"))))
    cost_path = run / "cost_num_list.pkl"
    cost = list(map(float, pickle.load(open(cost_path, "rb")))) if cost_path.exists() else None
    return bugs, tests, cost


def stop_index(bugs):
    final = bugs[-1]
    return next(i for i in range(len(bugs)) if bugs[i] >= final - 1e-9)


def per_bug(system: str, method: str):
    tests_per, minutes_per = [], []
    base = DATA / ("httpd" if system == "apache" else system) / method
    for run in sorted(base.glob("run_*")):
        bugs, tests, cost = load_run(run)
        if not bugs or bugs[-1] <= 0:
            continue
        idx = stop_index(bugs)
        final = bugs[idx]
        tests_per.append(tests[idx] / final)
        if system not in RATES and cost is not None:
            minutes_per.append((cost[idx] / 60.0) / final)
        else:
            minutes_per.append(tests_per[-1] * RATES[system])
    return float(np.mean(tests_per)), float(np.mean(minutes_per))
