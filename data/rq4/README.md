# RQ4 - Sensitivity Analysis

We compare three workload ranking models with Random Ranking across [42 source-target version pairs](runs/pairings.json) in five domains. [Table S1](results/summary.csv) reports cumulative testing cost through the first workload that reveals a CPBug. More than one model can outperform Random Ranking on the same transfer direction.

| Model | Directions with lower testing cost than Random Ranking |
|---|---:|
| LambdaRank | 34/42 |
| XGBoost Ranker | 33/42 |
| Linear Regression | 27/42 |
