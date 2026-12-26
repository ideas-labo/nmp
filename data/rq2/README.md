# RQ2 - Testing effectiveness

[Comparison](results/comparison.csv) gives average options, configuration-pair tests and minutes per CPBug. Reduction is relative to the better of CPD and US. [Summary](results/summary.csv) retains calculation precision. Blank fields indicate unavailable run-level counts. [Testing orders](runs/orders/) group options and workloads by system.

[Figures 4 and 5](results/curves.csv) use the paper's legend labels. The panel identifies the horizontal axis. Each mean series gives cumulative discoveries, with band_a and band_b marking the plotted bounds.

| Figure | Systems | NMP | CPD and US |
|---|---|---|---|
| 4: Tested options | MySQL, MariaDB, Apache, GCC, Clang | FULL runs | NDP option curves |
| 5: Configuration-pair tests | MySQL, MariaDB, Apache, GCC, Clang | FULL runs | Proportional estimates |
| 4 and 5 | X264, X265, Lighttpd, XZ, Lrzip | Method runs | Method runs |

The [FULL runs](../rq3/runs/ablation/by_system/) also supply the NMP series in Figure 6. The other [method runs](runs/) are grouped by system.

For the ten estimated baseline curves in Figure 5, the horizontal coordinate equals the fraction of options tested times the final discovery count times the estimated tests per discovery. Tests per discovery equal [NDP Table X](https://github.com/ideas-labo/ndp/blob/a3b50048eeef190d393e19ec0fc0e92d5c95b583/paper/ICSE_NDP.pdf#page=9) minutes per discovery divided by [minutes per test](runs/rates.json). The source field marks these points as proportional_estimate. The vertical coordinates come from Figure 4.
