Stage-wise detection (per-cluster thresholds): mean over the 12 settings for each seed (README layout; median delay: mean of the per-setting medians), then mean ± sample std (ddof = 1) over the seeds.

| seed | mean AUC along the stream | AUC before 1st complete attack | FPR before 1st complete attack | growing benign graphs flagged | benign graphs ever flagged | attack graphs flagged | median delay (edges) | AUC@5000 | AUC@10000 | AUC@15000 | AUC@20000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 23 | 0.969 | 0.797 | 0.005 | 0.016 | 0.204 | 1.000 | 6,674 | 0.788 | 0.733 | 0.743 | 0.999 |
| 24 | 0.967 | 0.779 | 0.012 | 0.017 | 0.199 | 1.000 | 6,164 | 0.795 | 0.748 | 0.744 | 0.997 |
| 25 | 0.968 | 0.786 | 0.013 | 0.017 | 0.205 | 1.000 | 6,203 | 0.791 | 0.735 | 0.746 | 0.998 |
| 26 | 0.966 | 0.770 | 0.021 | 0.018 | 0.218 | 1.000 | 6,241 | 0.797 | 0.743 | 0.745 | 0.998 |
| 27 | 0.970 | 0.774 | 0.010 | 0.019 | 0.203 | 1.000 | 5,867 | 0.794 | 0.734 | 0.743 | 0.996 |
| mean ± std (5 seeds) | 0.968 ± 0.001 | 0.781 ± 0.011 | 0.012 ± 0.006 | 0.017 ± 0.001 | 0.206 ± 0.007 | 1.000 ± 0.000 | 6,230 ± 289 | 0.793 ± 0.004 | 0.739 ± 0.006 | 0.744 ± 0.001 | 0.998 ± 0.001 |
