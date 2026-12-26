# RQ2 - Effectiveness

Figures 4 and 5 and Table VIII compare NMP, CP-Detector (CPD) and Uniform Sampling (US) across ten systems.

| Paper | Measure | Data |
|---|---|---|
| Figure 4 | Cumulative CPBugs found by number of options tested | [Discovery curves](results/curves.csv) |
| Figure 5 | Cumulative CPBugs found by number of configuration-pair tests | [Discovery curves](results/curves.csv) |
| Table VIII | Options tested, configuration-pair tests and minutes per CPBug at the last discovery | [Comparison](results/comparison.csv) and [unrounded results](results/summary.csv) |

Table VIII reports the percentage reduction for NMP relative to the better of CPD and US for each metric. Blank cells in the summary indicate unavailable counts.

## Data sources

For MySQL, MariaDB, Apache, GCC and Clang, Figure 4 uses the CPD and US curves from [NDP Figure 4](https://github.com/ideas-labo/ndp/blob/a3b50048eeef190d393e19ec0fc0e92d5c95b583/paper/ICSE_NDP.pdf#page=8). Figure 5 estimates the test counts for these same curves. We divide minutes per CPBug from [NDP Table X](https://github.com/ideas-labo/ndp/blob/a3b50048eeef190d393e19ec0fc0e92d5c95b583/paper/ICSE_NDP.pdf#page=9) by the [minutes per test](runs/rates.json), multiply by the final CPBug count and scale by the fraction of options tested. The cumulative CPBug counts carry over from Figure 4.

The [NMP records](../rq3/runs/ablation/by_system/) also support Figure 6. The [records for all three methods](runs/) cover X264, X265, Lighttpd, XZ and Lrzip. [Testing orders](runs/orders/) are grouped by system and version.

In the curve data, `source` identifies the origin of each series. The `mean` series gives cumulative discoveries, and `band_a` and `band_b` give the plotted bounds.
