# RQ1 - CPBug type estimation

This directory contains the labeled options and prediction records used for the paper's RQ1 evaluation.

[Scores by type](results/summary.csv) report precision and recall in percent and F1 on a 0-1 scale. The [560 options](runs/data_pp/all_560.csv) combine 500 options from the [NDP dataset](https://github.com/ideas-labo/ndp/tree/a3b50048eeef190d393e19ec0fc0e92d5c95b583/rq1) with 60 additional options.

[RoBERTa predictions](runs/nmp_predictions.csv) and [CPD predictions](runs/cpd_predictions.csv) follow dataset order. NMP uses ten-fold evaluation on the [lowercase model inputs](runs/data_pp/all_560.jsonl). CPD uses the published CARs-100 rules with spaCy. KS combines the NDP results for 500 options with [60 predictions](runs/ks_predictions.csv).
