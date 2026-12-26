# RQ3 - Contribution of each prioritization level

[Comparison](results/comparison.csv) reports cost per discovery and percentage reduction relative to random ordering. [Summary](results/summary.csv) retains calculation precision. [Plot data](results/curves.csv) contain the mean and displayed bounds for each panel.

| Panel | Random ordering | Prioritized ordering | Systems |
|---|---|---|---|
| Option | RAND_O | NMP | Ten |
| Workload | RAND_W | NMP | Ten |
| Value | RAND_V | NMP | Seven |

[Run records](runs/ablation/by_system/) include ten trials per method. The run files use `FULL` for NMP in the option and workload panels and `FULL_V` for NMP in the value panel. The httpd directory corresponds to Apache. RAND_W follows NDP random workload ordering. [Option orders](runs/orders/) and [workload orders](../rq2/runs/orders/) provide the test sequences.

## Numeric instances

The [paired records](runs/ndp_paired_replay.csv) cover 10 MySQL, 5 MariaDB and 3 Apache instances from [NDP RQ3](https://github.com/ideas-labo/ndp/tree/a3b50048eeef190d393e19ec0fc0e92d5c95b583/rq3). For these three systems, Figure 8 compares GA search (`NDP_GA`, labeled NMP) with random configuration-pair ordering (`RAND_V_REPLAY`, labeled RAND_V). Both methods use the same recorded measurements and oracle. One test evaluates one distinct pair per instance. [Replay statistics](results/value_replay_curves.csv) give means and population standard deviations across ten runs. [Rates](../rq2/runs/rates.json) convert tests to minutes.

The optional replay script takes the linked NDP checkout and an output directory as arguments. The supplied records support the data checks independently.
