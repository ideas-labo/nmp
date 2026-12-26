# RQ3 - Ablation Study

Each variant randomizes one level of prioritization while keeping the other two fixed. We compare cumulative CPBug discoveries and testing effort per CPBug over ten runs. The numeric-value comparison includes a replay of [NDP measurements](https://github.com/ideas-labo/ndp/tree/a3b50048eeef190d393e19ec0fc0e92d5c95b583/rq3) for MySQL, MariaDB and Apache.

| Paper | Comparison | Randomized order | Systems |
|---|---|---|---|
| [Figure 6](results/curves.csv) and [Table IX](results/comparison.csv) | NMP vs. RAND_O | Configuration options | Ten |
| [Figure 7](results/curves.csv) and [Table X](results/comparison.csv) | NMP vs. RAND_W (NDP) | Workloads | Ten |
| [Figure 8](results/curves.csv) and [Table XI](results/comparison.csv) | NMP vs. RAND_V | Numeric configuration pairs | Seven |
