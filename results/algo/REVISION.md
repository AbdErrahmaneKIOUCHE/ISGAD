# Revision measurements (scripts/bench_revision.py)

Same 14 StreamSpot test graphs (1,748,015 edges) and prototype banks as results/leads_protocol/COST.md. Engine with the support-based row builder (rows built from a branch visit only the edge types present in the branch). One process per graph, 4 graphs at a time; medians of interleaved repetitions (3 for d_B, m = 10 and for m = 5, 20; 2 for d_B+, m = 10 and for the lazy runs). 1-minute load during the engine runs: 1.58-4.52.

## Checks

- engine_same_values_every_edge: True
- engine_certificates_zero: True
- relaxations_le_2dB_every_edge: True
- engine_runs: 896
- same_values_as_previous_engine_every_edge: [28, 28]
- lazy_same_values_and_schedule: True
- checkpoint_same_values: True

## Throughput and latency (pooled over the 14 graphs; per-edge times of the first repetition)

| bound | m | slots | edges/s | mean µs | p50 | p99 | p99.9 | max | max w/o doublings | doubling max | arrays MiB (median) | time / default |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dB | 5 | default | 73,971 | 13.5 | 6.9 | 190.6 | 524.2 | 6.20 ms | 2.39 ms | 6.20 ms | 14.0 | 1.000 |
| dB | 5 | prealloc | 73,765 | 13.7 | 7.0 | 191.8 | 535.3 | 3.27 ms | 3.27 ms | 0.00 ms | 26.9 | 1.007 |
| dB | 10 | default | 36,391 | 27.4 | 14.7 | 389.4 | 842.6 | 23.46 ms | 4.43 ms | 23.46 ms | 27.9 | 1.000 |
| dB | 10 | prealloc | 36,238 | 27.4 | 14.8 | 393.8 | 848.2 | 3.14 ms | 3.14 ms | 0.00 ms | 53.8 | 1.005 |
| dB | 20 | default | 17,564 | 57.3 | 31.6 | 729.7 | 1,555.0 | 46.33 ms | 6.48 ms | 46.33 ms | 54.8 | 1.000 |
| dB | 20 | prealloc | 17,469 | 57.3 | 31.7 | 731.8 | 1,585.7 | 5.95 ms | 5.95 ms | 0.00 ms | 105.6 | 1.009 |
| dBplus | 5 | default | 100,696 | 10.0 | 5.5 | 114.3 | 383.2 | 9.04 ms | 1.71 ms | 9.04 ms | 14.0 | 1.000 |
| dBplus | 5 | prealloc | 100,083 | 10.0 | 5.5 | 116.8 | 381.7 | 1.47 ms | 1.47 ms | 0.00 ms | 26.9 | 1.003 |
| dBplus | 10 | default | 48,418 | 20.6 | 11.5 | 248.9 | 686.1 | 17.65 ms | 3.02 ms | 17.65 ms | 27.9 | 1.000 |
| dBplus | 10 | prealloc | 48,237 | 20.7 | 11.5 | 258.4 | 694.1 | 2.40 ms | 2.40 ms | 0.00 ms | 53.8 | 1.009 |
| dBplus | 20 | default | 23,967 | 41.7 | 23.5 | 498.5 | 1,199.1 | 43.53 ms | 8.76 ms | 43.53 ms | 54.8 | 1.000 |
| dBplus | 20 | prealloc | 23,842 | 42.4 | 23.8 | 516.6 | 1,199.4 | 4.95 ms | 4.95 ms | 0.00 ms | 105.6 | 1.002 |

d_B, m = 10, default: 96.8 % of the edges <= 100 µs, 99.96 % <= 1 ms; slowest 1 % of the edges: 21.4 % of the time; doublings by slots after: {'32': [395.51440833314297, 942.4035879136325], '64': [756.6494388534305, 1340.2834963364996], '128': [1384.3367317504742, 2198.262568195863], '256': [3033.7219713732006, 6656.925882688212], '512': [6056.867545943477, 12033.66917272416], '1024': [18098.335086501032, 23464.33837927026]}.

## Ablation (time with the rule(s) off / default, same process; range over the 14 graphs, pooled)

| bound | variant | min | median | max | pooled |
|---|---|---|---|---|---|
| dB | no_delta_rows | 2.19 | 3.74 | 4.76 | 3.86 |
| dB | no_saturated | 0.94 | 1.00 | 1.20 | 1.05 |
| dB | no_inplace | 0.98 | 1.08 | 1.19 | 1.11 |
| dB | no_early_stop | 4.07 | 7.65 | 15.16 | 6.59 |
| dB | ged_off | 2.28 | 3.96 | 7.53 | 4.72 |
| dB | all_off | 7.66 | 11.46 | 17.53 | 10.45 |
| dBplus | no_delta_rows | 2.86 | 4.35 | 5.41 | 4.41 |
| dBplus | no_saturated | 0.97 | 1.03 | 1.36 | 1.13 |
| dBplus | no_inplace | 1.02 | 1.10 | 1.27 | 1.16 |
| dBplus | no_early_stop | 5.00 | 9.33 | 17.63 | 8.33 |
| dBplus | ged_off | 2.92 | 4.76 | 9.72 | 5.99 |
| dBplus | all_off | 10.20 | 14.64 | 19.62 | 13.45 |

Stage work summed over the 14 graphs (d_B, first repetition): {"no_delta_rows": {"pops": 32337142, "stages": 4339537, "reached_rows": 26056338}, "no_saturated": {"pops": 32337142, "stages": 4339537, "reached_rows": 26056338}, "no_inplace": {"pops": 32337142, "stages": 4339537, "reached_rows": 26056338}, "no_early_stop": {"pops": 605605451, "stages": 4339537, "reached_rows": 224096223}, "ged_off": {"pops": 32337142, "stages": 4339537, "reached_rows": 26056338}, "all_off": {"pops": 605605451, "stages": 4339537, "reached_rows": 224096223}, "default": {"pops": 32337142, "stages": 4339537, "reached_rows": 26056338}}

## Baselines: the 10 values d_B(G_t, P_j) after every edge

| method | total | x engine | per graph | mean µs | p50 | p99 | max |
|---|---|---|---|---|---|---|---|
| (d) engine | 48.0 s | 1.00 | 1.00-1.00 | 27.4 | 14.7 | 389.4 | 23,464 |
| (c') generic + JV early exit | 226.9 s | 4.72 | 2.28-7.53 | 129.3 | 119.9 | 482.2 | 21,623 |
| (c) generic, textbook stage | 501.9 s | 10.45 | 7.66-17.53 | 288.3 | 121.9 | 3,096.8 | 18,029 |
| (a) class level from scratch (extrapolated) | 56.9 h | 4,264 | 751-7,693 | 117,178 | 124,462 | 190,913 | 213,718 |
| (a) POT solves only | 46.7 h | 3,498 | | | | | |
| (b) Riesen-Bunke square matrix, scipy (extrapolated) | 25.9 years | 1.70e+07 | | 467,999,084 | | | |

Factors: {"b_to_a_class_reduction": 3993.93, "a_to_c_reoptimisation": 408.07, "c_to_c1_jv_early_exit": 2.21, "c1_to_d_ged_rules": 4.72, "a_to_c1": 902.92}

## Relaxations along the stream (cost)

- MLB: 0.614 µs/edge pooled (per graph 0.532-0.647); engine / relaxation 44.8 (per graph 31.2-113.2)
- all5: 1.090 µs/edge pooled (per graph 0.847-1.193); engine / relaxation 25.2 (per graph 16.1-71.6)

## MLB along the complete streams (every edge, 10 prototypes)

Pooled: {"mean_ratio": 0.967, "equal_share": 0.0584, "max5_mean_ratio": 0.967, "nearest_same_share": 0.9461, "nearest_same_share_max5": 0.9461}

| graph | mean MLB/2d_B | p10 | min | equal | last edge mean | last edge min | max of 5 / 2d_B | same nearest (MLB) | same nearest (max of 5) |
|---|---|---|---|---|---|---|---|---|---|
| 93 | 0.977 | 0.914 | 0.788 | 0.074 | 0.949 | 0.790 | 0.977 | 0.969 | 0.969 |
| 70 | 0.978 | 0.919 | 0.795 | 0.087 | 0.947 | 0.814 | 0.978 | 0.993 | 0.993 |
| 146 | 0.995 | 0.988 | 0.822 | 0.176 | 0.982 | 0.946 | 0.995 | 1.000 | 1.000 |
| 118 | 0.995 | 0.989 | 0.922 | 0.176 | 0.983 | 0.956 | 0.995 | 1.000 | 1.000 |
| 260 | 0.984 | 0.950 | 0.828 | 0.068 | 0.961 | 0.829 | 0.984 | 0.993 | 0.993 |
| 269 | 0.979 | 0.929 | 0.816 | 0.071 | 0.944 | 0.822 | 0.979 | 0.997 | 0.997 |
| 338 | 0.998 | 0.999 | 0.945 | 0.247 | 0.990 | 0.945 | 0.998 | 1.000 | 1.000 |
| 386 | 0.998 | 0.999 | 0.947 | 0.280 | 0.990 | 0.947 | 0.998 | 1.000 | 1.000 |
| 456 | 0.963 | 0.921 | 0.771 | 0.023 | 0.953 | 0.840 | 0.963 | 0.991 | 0.991 |
| 445 | 0.967 | 0.927 | 0.875 | 0.022 | 0.959 | 0.899 | 0.967 | 0.952 | 0.952 |
| 536 | 0.949 | 0.865 | 0.736 | 0.025 | 0.925 | 0.784 | 0.949 | 0.889 | 0.889 |
| 553 | 0.951 | 0.869 | 0.731 | 0.026 | 0.926 | 0.757 | 0.951 | 0.853 | 0.853 |
| 675 | 0.997 | 0.998 | 0.877 | 0.290 | 0.983 | 0.877 | 0.997 | 1.000 | 1.000 |
| 682 | 0.997 | 0.998 | 0.873 | 0.289 | 0.982 | 0.873 | 0.997 | 1.000 | 1.000 |

- thresholds final: {"cases": 700, "crossings_exact": 366, "crossings_mlb": 358, "cases_same_crossings": 445, "edges": 87400750, "edges_disagree": 1900603, "missed_exact": 363, "edges_disagree_share": 0.0217458431420783}
- thresholds stage: {"cases": 700, "crossings_exact": 11311, "crossings_mlb": 8151, "cases_same_crossings": 108, "edges": 87400750, "edges_disagree": 5667192, "missed_exact": 5570, "edges_disagree_share": 0.06484145731014894}

## Lazy certified recomputation, re-timed in the processes of the engine (lazy / engine, pooled)

| bound | thresholds | q = 0.1 | q = 0.25 | q = 0.5 | q = 0.75 | q = 0.9 |
|---|---|---|---|---|---|---|
| dB | final | 0.17 (14/14) | 0.47 (13/14) | 0.48 (13/14) | 0.34 (14/14) | 0.15 (14/14) |
| dB | stage | 2.69 (0/14) | 2.59 (0/14) | 2.40 (0/14) | 2.20 (0/14) | 1.88 (0/14) |
| dBplus | final | 2.27 (1/14) | 1.76 (5/14) | 0.85 (12/14) | 0.14 (14/14) | 0.07 (14/14) |

(in parentheses: graphs on which lazy is faster / graphs executed)

## Hybrid: lazy + MLB screen (d_B; simulated, cost estimated)

| thresholds | q | lazy solves | hybrid solves | lazy / engine (measured) | hybrid / engine (estimated) | graphs hybrid faster |
|---|---|---|---|---|---|---|
| final | 0.1 | 938 | 766 | 0.17 | 0.17 | 14/14 |
| final | 0.25 | 2,474 | 2,190 | 0.47 | 0.45 | 13/14 |
| final | 0.5 | 2,683 | 2,506 | 0.48 | 0.48 | 13/14 |
| final | 0.75 | 1,840 | 1,747 | 0.34 | 0.35 | 14/14 |
| final | 0.9 | 872 | 868 | 0.15 | 0.17 | 14/14 |
| stage | 0.1 | 53,880 | 53,546 | 2.69 | 2.77 | 0/14 |
| stage | 0.25 | 53,187 | 52,703 | 2.59 | 2.62 | 0/14 |
| stage | 0.5 | 51,549 | 51,097 | 2.40 | 2.43 | 0/14 |
| stage | 0.75 | 50,105 | 49,627 | 2.20 | 2.22 | 0/14 |
| stage | 0.9 | 48,044 | 47,663 | 1.88 | 1.91 | 0/14 |

Estimator check on the executed lazy runs with >= 100 solves: {"runs": 100, "median": 1.0220416172827171, "range": [0.963220870469643, 1.2175740925003058]}

## Checkpoints re-timed (cost / engine): {"dB|grid": 0.36, "dB|every10000": 0.348, "dB|every1000": 2.862, "dB|every100": 27.996, "dBplus|grid": 0.477, "dBplus|every10000": 0.512, "dBplus|every1000": 4.361, "dBplus|every100": 42.851} (load [0.97, 4.32]); break-even of evenly spaced recomputations (d_B): one every 633-5,229 edges per graph

## Stage bound (Proposition stages): {"dB": {"bound_over_updates": 0.918611053108812, "bound_over_updates_per_graph": [0.7667350019757573, 1.0], "stages_over_updates": 0.12412756755519833, "K_in_range": [14310.0, 845326.0], "K_out_range": [38222.0, 890260.0]}, "dBplus": {"bound_over_updates": 0.8771844635200499, "bound_over_updates_per_graph": [0.6909718023972522, 1.0], "stages_over_updates": 0.09817718955500954, "K_in_range": [10085.0, 435582.0], "K_out_range": [19431.0, 448354.0]}}

## Certificate after every edge: {"tasks": 20, "graphs": 10, "edges": 1958836, "checks": 9794180, "max_violation": 0, "by_model": {"dB": {"graphs": 10, "edges": 979418}, "dBplus": {"graphs": 10, "edges": 979418}}}

## Every non-prototype StreamSpot graph (d_B, m = 10, default engine): {"graphs": 690, "edges": 89967321, "seconds": 2565.697527344717, "edges_per_second": 35065.44323371924, "per_graph_edges_per_second": {"min": 13669.886360338816, "median": 30379.594202839053, "max": 79870.52839099332}, "by_activity_edges_per_second": {"cnn": 34070.63453636184, "download": 51816.06681676759, "youtube": 31795.866913976013, "vgame": 30030.01294366201, "gmail": 28298.818331016366, "java": 23991.01626302873, "drive-by-download": 14935.11482073747}, "load": [5.59, 8.22], "certificate_max_violation": 0, "stages_per_update": 0.11704809849789792, "saturated_per_update": 0.20496990401659287, "admissible_per_update": 0.6779819974855092, "pops_per_stage": 7.041319661072058, "reached_rows_per_stage": 5.70926530262842, "updates": 1799346420}

