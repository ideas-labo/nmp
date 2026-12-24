"""Validate packaged results and export machine-readable summaries."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from curves import per_bug

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(cond, context):
    if not cond:
        raise ValueError(context)


def check_value_replay(metrics):
    from statistics import mean, pstdev

    events = rows(DATA / "rq3/runs/ndp_paired_replay.csv")
    points = rows(DATA / "rq3/results/value_replay_curves.csv")
    rates = load(DATA / "rq2/runs/rates.json")["minutes_per_test"]
    check(len(events) == 360, "Expected 18 instances, 10 runs and two methods")
    checked = 0
    for system, size in (("mysql", 10), ("mariadb", 5), ("apache", 3)):
        key = "httpd" if system == "apache" else system
        expected = None
        for method in ("NDP_GA", "RAND_V_REPLAY"):
            runs = []
            for index in range(1, 11):
                group = [r for r in events if r["system"] == system and
                         r["method"] == method and int(r["run"]) == index]
                ids = [(r["instance"], r["oracle"], r["depth"], r["rows"]) for r in group]
                if expected is None:
                    expected = ids
                check(ids == expected and len(group) == size and
                      len({r["instance"] for r in group}) == size, (system, method, index))
                total = 0
                counts = []
                for r in group:
                    total += int(r["tests"])
                    check(int(r["tests"]) > 0 and total == int(r["cumulative_tests"]), r)
                    counts.append(total)
                runs.append(counts)
            ref = metrics[key][method]
            tests = mean(run[-1] for run in runs) / size
            check(ref["bugs_mean"] == size and ref["n_runs"] == 10 and
                  math.isclose(ref["tests_per_bug"], tests) and
                  math.isclose(ref["min_per_bug"], tests * rates[system]), (system, method))
            curve = [r for r in points if r["system"] == system and r["method"] == method]
            check(len(curve) == max(run[-1] for run in runs) + 1, (system, method))
            for budget, r in enumerate(curve):
                hits = [sum(x <= budget for x in run) for run in runs]
                check(budget == int(r["tests"]) and math.isclose(mean(hits), float(r["mean"]))
                      and math.isclose(pstdev(hits), float(r["population_sd"])), r)
            checked += len(curve)
    check(checked == len(points), "Unexpected value replay series")
    print("RQ3: checked all 360 NDP replay events, costs and curve points.")


def validate_paper_data(metrics, out):
    endpoints = {}
    for rq in ("rq2", "rq3"):
        base = DATA / rq / "results"
        table = rows(base / "comparison.csv")
        check(len(table) == (27 if rq == "rq2" else 50), rq)
        for row in table:
            system = row["system"]
            m = metrics[rq.upper()]["httpd" if system == "apache" else system]
            field = {"tests": "tests_per_bug", "options": "opts_per_bug",
                     "minutes": "min_per_bug"}[row["metric"]]
            if rq == "rq2":
                values = {k: m[k][field] for k in ("NMP", "CPD", "US")}
                baseline = min(values["CPD"], values["US"])
                priority = values["NMP"]
            else:
                v = row["variant"]
                baseline_key, priority_key = v, "FULL"
                if v == "RAND_V":
                    if "NDP_GA" in m:
                        baseline_key, priority_key = "RAND_V_REPLAY", "NDP_GA"
                    else:
                        priority_key = "FULL_V"
                baseline, priority = m[baseline_key][field], m[priority_key][field]
                values = {"random": baseline, "prioritized": priority}
            values["reduction_pct"] = (1 - priority / baseline) * 100
            for key, value in values.items():
                check(abs(float(row[key]) - value) <= 0.050001, (row, key, value))

        groups = defaultdict(list)
        for row in rows(base / "curves.csv"):
            if row["series"] == "mean":
                groups[row["panel"], row["system"], row["method"]].append(
                    (float(row["x"]), float(row["cpbugs"])))
        check(len(groups) == (54 if rq == "rq2" else 50), (rq, len(groups)))
        for key, points in groups.items():
            panel, system, method = key
            check(all(x <= u and y <= v for (x, y), (u, v) in zip(points, points[1:])), key)
            if rq == "rq2":
                check(endpoints.setdefault((system, method), points[-1][1]) == points[-1][1], key)
        if out:
            out.mkdir(parents=True, exist_ok=True)
            for name in ("comparison", "curves"):
                (out / f"{rq}_{name}.csv").write_bytes((base / f"{name}.csv").read_bytes())
    print("RQ2 and RQ3: checked 77 table rows and 104 mean curves.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write CSV results to this directory")
    parser.add_argument("--refresh", action="store_true", help="Update CSV files under each RQ results directory")
    args = parser.parse_args()
    out = args.output

    def export(name, header, records):
        if args.refresh and name != "rq5":
            records = list(records)
            with (DATA / name / "results/summary.csv").open("w", newline="", encoding="utf8") as f:
                csv.writer(f).writerows([header, *records])
        if out:
            out.mkdir(parents=True, exist_ok=True)
            with (out / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(records)

    samples = rows(DATA / "rq1/runs/data_pp/all_560.csv")
    inputs = [json.loads(line) for line in
              (DATA / "rq1/runs/data_pp/all_560.jsonl").read_text(encoding="utf8").splitlines()]
    check(len(inputs) == len(samples) and all(
        x["text"].strip() == y["model_text"].lower().strip() and
        x["gold_type"] == y["gold_type"] and x["option"] == y["option"]
        for x, y in zip(inputs, samples)), "RQ1 model inputs")
    counts = Counter(r["gold_type"] for r in samples)
    types = load(DATA / "rq1/results/metrics.json")["rows"]
    check(len(samples) == 560 and len(types) == 5, "RQ1 sample count")
    for r in types:
        label = {"Functionality": "Function", "Non-influential": "NONE"}.get(r["purpose"], r["purpose"])
        if r["type"] == "Type-5":
            label = "NONE"
        check(counts[label] == r["n"], r["type"])
    export("rq1", ["type","count","method","precision","recall","f1"],
           ((r["type"], r["n"], m, r["p"][m], r["r"][m], r["f1"][m]) for r in types for m in r["p"]))
    for method in ("NMP", "CPD"):
        pred = rows(DATA / f"rq1/runs/{method.lower()}_predictions.csv")
        check(len(pred) == len(samples) and all(
            (x["option"], x["gold_type"]) == (y["option"], y["gold_type"])
            for x, y in zip(pred, samples)), method)
        for r in types:
            label = {"Functionality": "Function"}.get(r["purpose"], r["purpose"])
            if r["type"] == "Type-5":
                label = "NONE"
            tp = sum(x["gold_type"] == x["type_pred"] == label for x in pred)
            positives = sum(x["type_pred"] == label for x in pred)
            for metric, score, tol in (("p", 100 * tp / positives, .05001),
                                       ("r", 100 * tp / counts[label], .05001),
                                       ("f1", 2 * tp / (positives + counts[label]), .00501)):
                check(abs(score - r[metric][method]) <= tol, (method, label, metric, score))
    print("RQ1: 560 inputs and NMP and CPD predictions checked.")

    metrics = {rq: load(DATA / rq.lower() / "results/metrics.json") for rq in ("RQ2", "RQ3")}
    check(set(metrics["RQ2"]) == set(metrics["RQ3"]) and len(metrics["RQ2"]) == 9, "System count")
    check_value_replay(metrics["RQ3"])
    validate_paper_data(metrics, out)
    for key in metrics["RQ2"]:
        system = "apache" if key == "httpd" else key
        for variant in ("RAND_W", "FULL"):
            tests, minutes = per_bug(system, variant)
            ref = metrics["RQ3"][key][variant]
            for got, field in ((tests, "tests_per_bug"), (minutes, "min_per_bug")):
                check(math.isclose(got, ref[field], abs_tol=1e-8), (system, variant, field))
    for rq in ("RQ2","RQ3"):
        fields = ["bugs_mean","opts_per_bug","tests_per_bug","min_per_bug","n_runs"]
        export(rq.lower(),["system","method"]+fields,
               ((("apache" if sys == "httpd" else sys),method,*[v.get(k) for k in fields]) for sys,methods in metrics[rq].items()
                for method,v in methods.items() if v.get("n_runs",1)))
    print("RQ2: checked summary values. RQ3: recomputed FULL and RAND_W costs for nine systems.")

    base = DATA / "rq4"
    scores = {}
    for report in (base / "results/reports").glob("*/transfer_report.csv"):
        for r in rows(report):
            key = (report.parent.name,r["source"],r["target"],r["model"])
            path = r["ranking_dir"]
            check(not path or (ROOT/path).is_dir(), key)
            score = float(r["score_total_accumulated_cost"])
            check(math.isfinite(score) and key not in scores, key)
            scores[key] = (score,path)
    selected = []
    directions = load(base / "runs/pairings.json")["directions"]
    for d in directions:
        for method in ("LambdaRank","LinearRegression","XGBoostRanker","RandomSelection"):
            key = (d["report"],d["source_key"],d["target_key"],method)
            selected.append((*key,*scores[key]))
    check(len(selected)==168 and len({r[:3] for r in selected})==42, "RQ4 directions")
    export("rq4",["domain","source","target","model","cost","ranking_dir"],selected)
    print("RQ4: 168 scores,",len({r[:3] for r in selected if r[-1]}),"directions with rankings.")

    bugs = load(DATA / "rq5/results/cpbugs.json")
    check(len(bugs)==len({b["bug_id"] for b in bugs})==51, "RQ5 IDs")
    groups = defaultdict(list)
    for b in bugs:
        v = b["slowdown"]
        check(math.isfinite(v) and v>1 and b["comparison"] in ("to_over_from","from_over_to"),b["bug_id"])
        groups[b["system"]].append(v)
    export("rq5",["system","count","min_slowdown","max_slowdown"],
           ((k,len(v),min(v),max(v)) for k,v in sorted(groups.items())))
    print("RQ5: 51 selected means across",len(groups),"systems.")


if __name__ == "__main__":
    main()
