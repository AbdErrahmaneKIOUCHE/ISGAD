README of /home/kiouche/leads-master vs the seed-23 runs: 208 cells match, 0 differ, 1 not compared (machine-dependent).

| table | row | column | README | these runs |
|---|---|---|---|---|
| table2 | M25 | edges/s (machine-dependent) | 2.57 M | 2.54 M |

Numbers quoted in the prose of the README's stage-wise section, recomputed from these runs:

| claim | README | these runs |
|---|---|---|
| original: FPR before the first complete attack | 99.9-100 % | 99.9-100.0 % |
| original: growing benign graphs flagged | 36-72 % | 36.0-71.7 % |
| original: AUC@9.7k | 0.21-0.30 | 0.207-0.296 |
| first complete attack graph (stream position) | 1.2-1.3 M edges | 1.215-1.296 M |
| stage-wise: mean FPR before the first complete attack | 0-1.8 % | 0.0-1.8 % |
| stage-wise: growing benign graphs flagged | 0.7-2.7 % | 0.7-2.7 % |
| stage-wise: edges of an attack graph at its first alarm (all attacks, 12 settings) | 1,218 to 23,170 | 1,218 to 23,170 (2400 attacks) |
| stage-wise: per-setting median delay | 2,657 to 11,790 | 2657-11790 |
| stage-wise: median over the settings of the median delay fraction | 23 % | 22.9 % |
| stage-wise: benign graphs flagged at least once | 14-32 % | 13.6-32.4 % |
| stage-wise: evaluations per graph (mean) | 57-61 | 56.8-60.9 |
| stage-wise: AUC@9.7k | 0.67-0.81 | 0.672-0.813 |
| stage-wise: attacks ending below the threshold (final FNR), YDC 25/50 and YDG 75 | 41-48 % | YDC_tau25 47.5 %, YDC_tau50 47.0 %, YDG_tau75 41.5 % |
| stage-wise: final FNR, YDC 75 / the 8 other settings | 11.5 % / 0-0.5 % | 11.5 % / 0.0-0.5 % |
| oof: settings with final FNR >= 40 % (ALL 25, ALL 75, YDC 25/50/75), range | 44-50 % | ALL_tau25 44.0 %, ALL_tau75 48.0 %, YDC_tau25 50.0 %, YDC_tau50 50.0 %, YDC_tau75 49.0 % |
| oof: mean AUC along the stream, YDC 25 / 50 | 0.76-0.77 | 0.759 / 0.770 |
| stage-model fitting time per setting (machine-dependent) | 11-37 s (16 cores, 4 settings at a time) | 16-63 s (1 worker per setting, 3 settings at a time, shared machine) |
| streaming throughput, stage-wise vs original (machine-dependent) | 2.2-2.8 M edges/s against 1.7-2.4 M edges/s | 1.74-2.86 M edges/s against 1.66-2.65 M edges/s |
