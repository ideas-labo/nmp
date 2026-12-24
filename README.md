# NMP paper data

This repository contains the data and experiment records reported in the paper on Neural Multi-level Prioritization (NMP). It is organized by research question so that each table, figure and reported statistic can be traced to its corresponding data.

| Research question | Experiment reported in the paper | Main data |
|---|---|---|
| [RQ1 - CPBug type estimation](data/rq1/) | Type prediction on 560 labeled options across five CPBug types | [Labeled options](data/rq1/runs/data_pp/all_560.csv) - [Prediction scores](data/rq1/results/summary.csv) |
| [RQ2 - Testing effectiveness](data/rq2/) | NMP, CPD and US comparison across nine systems | [Comparison table](data/rq2/results/comparison.csv) - [Discovery curves](data/rq2/results/curves.csv) - [Testing orders](data/rq2/runs/orders/) |
| [RQ3 - Prioritization levels](data/rq3/) | Option, workload and numeric-value ablations | [Ablation table](data/rq3/results/comparison.csv) - [Discovery curves](data/rq3/results/curves.csv) - [Run records](data/rq3/runs/) |
| [RQ4 - Workload transfer](data/rq4/) | Four ranking models across 42 source-to-target directions | [Transfer scores](data/rq4/results/summary.csv) - [Version pairs](data/rq4/runs/pairings.json) |
| [RQ5 - Newly discovered CPBugs](data/rq5/) | 51 CPBug instances across nine systems | [CPBug records](data/rq5/results/cpbugs.json) |

Each RQ directory presents the published results first and the supporting experiment records second. The CSV files in `results/` contain the values used in the paper tables and figures. The files in `runs/` contain the corresponding inputs, orders and run-level records.

## Repository contents

- `data/` contains the paper's research-question data.
- `method/` contains the experiment implementation used by the study.
- `scripts/` contains lightweight checks and exports for the packaged results.
- `requirements.txt` lists the Python packages used by the analysis code.

To check the tables and export CSV files, run `python scripts/reproduce.py --output results` with Python 3.10+ and NumPy.
