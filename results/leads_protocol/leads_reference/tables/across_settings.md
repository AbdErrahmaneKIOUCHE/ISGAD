Mean ± population standard deviation (ddof = 0, the convention of the LEADS README) over the 12 settings, seed 23; median delay: mean over the settings of the per-setting median (sample std, ddof = 1, in across_settings.json).

| detector | settings | mean AUC along the stream | AUC before 1st complete attack | FPR before 1st complete attack | growing benign graphs flagged | benign graphs ever flagged | attack graphs flagged | median delay (edges) | AUC@5000 | AUC@10000 | AUC@15000 | AUC@20000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 12 | 0.932 ± 0.026 | 0.630 ± 0.020 | 1.000 ± 0.000 | 0.526 ± 0.096 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1 | 0.571 ± 0.140 | 0.262 ± 0.030 | 0.600 ± 0.033 | 1.000 ± 0.000 |
| stagewise | 12 | 0.969 ± 0.010 | 0.797 ± 0.051 | 0.005 ± 0.007 | 0.016 ± 0.006 | 0.204 ± 0.055 | 1.000 ± 0.000 | 6,674 | 0.788 ± 0.125 | 0.733 ± 0.039 | 0.743 ± 0.018 | 0.999 ± 0.002 |
| stagewise_oof | 12 | 0.931 ± 0.076 | 0.799 ± 0.053 | 0.009 ± 0.007 | 0.021 ± 0.008 | 0.218 ± 0.042 | 0.998 ± 0.002 | 4,965 | 0.788 ± 0.125 | 0.751 ± 0.049 | 0.748 ± 0.021 | 0.998 ± 0.002 |
