# RQ2 - Effectiveness

We compare NMP, CP-Detector (CPD) and Uniform Sampling (US) across ten systems. We measure testing effort per CPBug at the last discovery and report the reduction relative to the better baseline for each metric. For MySQL, MariaDB, Apache, GCC and Clang, the CPD and US comparisons use [NDP results](https://github.com/ideas-labo/ndp/tree/a3b50048eeef190d393e19ec0fc0e92d5c95b583/paper). Figure 5 estimates their test counts from testing time and option progress.

| Paper | Measure | Scope |
|---|---|---|
| [Figure 4](results/curves.csv) | Cumulative CPBugs found by number of options tested | Ten systems |
| [Figure 5](results/curves.csv) | Cumulative CPBugs found by number of configuration-pair tests | Ten systems |
| [Table VIII](results/comparison.csv) | Options tested, configuration-pair tests and minutes per CPBug | Ten systems |
