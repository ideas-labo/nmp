# RQ3 - Contribution of each prioritization level

[Comparison](results/comparison.csv) reports cost per discovery and percentage reduction relative to random ordering. [Summary](results/summary.csv) retains calculation precision. In the plot data, NMP and RAND_V denote the prioritized and random series for the value panel. [Plot data](results/curves.csv) contain the mean and displayed bounds for each panel.

| Panel | Random ordering | Prioritized ordering | Systems |
|---|---|---|---|
| Option | RAND_O | FULL | Nine |
| Workload | RAND_W | FULL | Nine |
| Value | RAND_V | FULL_V | X264, Lighttpd, XZ, Lrzip |
| Value | RAND_V_REPLAY | NDP_GA | MySQL, MariaDB, Apache |

[Run records](runs/ablation/by_system/) include ten trials per method. The httpd directory corresponds to Apache. RAND_W follows NDP random workload ordering. [Option orders](runs/orders/) and [workload orders](../rq2/runs/orders/) provide the test sequences.

## Numeric instances

The [paired records](runs/ndp_paired_replay.csv) cover 10 MySQL, 5 MariaDB and 3 Apache instances from [NDP RQ3](https://github.com/ideas-labo/ndp/tree/a3b50048eeef190d393e19ec0fc0e92d5c95b583/rq3). The NDP_fixed_order series in Figure S1 compares GA (labeled NMP) with shuffled value pairs using the same measurement row order and oracle. One test evaluates one distinct pair per instance. [Replay statistics](results/value_replay_curves.csv) give means and population standard deviations across ten runs. [Rates](../rq2/runs/rates.json) convert tests to minutes.

The optional replay script takes the linked NDP checkout and an output directory as arguments. The supplied records support the data checks independently.
