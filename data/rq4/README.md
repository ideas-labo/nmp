# RQ4 - Sensitivity Analysis

[Table S1](results/summary.csv) contains 168 costs across [42 version pairs](runs/pairings.json). Cost includes the first workload that reveals a CPBug. Lower is better.

| Model | Directions with lower cost than Random Ranking |
|---|---|
| LambdaRank | 34/42 |
| XGBoost Ranker | 33/42 |
| Linear Regression | 27/42 |

Multiple models can win on the same pair. [Workload orders](runs/rankings/) cover 38 directions. The four score-only directions are Apache 2.2.6 to Lighttpd 1.4.80, 2.2.9 to 1.4.81, 2.4.1 to 1.4.77 and 2.4.4 to 1.4.82. The release includes final costs and available orders. Recomputing costs requires workload labels and measurements.
