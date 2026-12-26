# RQ3 - Ablation Study

Each comparison changes one aspect of NMP while keeping the other two fixed. The [discovery curves](results/curves.csv) and [comparison tables](results/comparison.csv) report results over ten runs. The [summary](results/summary.csv) retains calculation precision.

| Paper | Comparison | What changes | Systems |
|---|---|---|---|
| Figure 6 and Table IX | NMP vs. RAND_O | Randomize the order of configuration options | Ten |
| Figure 7 and Table X | NMP vs. RAND_W (NDP) | Randomize the workload order | Ten |
| Figure 8 and Table XI | NMP vs. RAND_V | Randomize the order of numeric configuration pairs | Seven |

Table IX reports options tested and minutes per CPBug. Tables X and XI report configuration-pair tests and minutes per CPBug. Each reduction compares NMP with the corresponding randomized variant at the last CPBug discovery.

[Run records](runs/ablation/by_system/), [option orders](runs/orders/) and [workload orders](../rq2/runs/orders/) provide the supporting data.

## Numeric-value comparison

The [paired records](runs/ndp_paired_replay.csv) cover 10 MySQL, 5 MariaDB and 3 Apache instances from [NDP RQ3](https://github.com/ideas-labo/ndp/tree/a3b50048eeef190d393e19ec0fc0e92d5c95b583/rq3). For these three systems, Figure 8 compares the genetic algorithm used by NMP with random configuration-pair ordering (RAND_V). Both methods use the same recorded measurements and oracle. One test evaluates one distinct pair per instance. [Replay statistics](results/value_replay_curves.csv) give means and population standard deviations across ten runs. [Rates](../rq2/runs/rates.json) convert tests to minutes.

## File labels

In the [run directories](runs/ablation/by_system/), `FULL` denotes NMP in Figures 6 and 7, `FULL_V` denotes NMP in Figure 8 and `httpd` denotes Apache. In the [NDP replay records](runs/ndp_paired_replay.csv), `NDP_GA` and `RAND_V_REPLAY` correspond to NMP and RAND_V in Figure 8.
