# Tightness of the branch bounds against exact GED and SED

Produced by `scripts/bench_tightness.py` (python scripts/bench_tightness.py --out results/tightness --per-config 60 --per-activity 30 --graphs-per-activity 10 --workers 4); raw data per pair in `tightness.json`. Exact GED / SED by the MILP of `isgad.exact` (HiGHS via scipy 1.12.0, relative gap 0, time limit 300.0 s per solve), validated against exhaustive enumeration of the vertex maps on graphs of up to 6 vertices (`tests/test_exact.py`). Unit edit costs (vertex and edge insertion, deletion and relabelling); graphs have at most 10 vertices, except in the perturbed and contained families, whose random edits can insert isolated vertices (perturbed: up to 14 vertices, 74 of 540 pairs with a graph above 10; contained: up to 13 vertices, 9 of 540 pairs with a graph above 10).

Columns: d_B = branch lower bound; UB = cost of the edit path induced by the optimal d_B vertex assignment returned by scipy's LSAP; UB* = smallest such cost over that assignment and the optimal assignments returned after 32 random renumberings of the vertices (the optimal assignment is rarely unique, and UB depends on which one is returned); certified = share of pairs with d_B = UB* (the interval alone gives GED); tight = share of pairs where the value equals GED. Ratios are means (min) of per-pair ratios over the pairs with GED > 0; the number of pairs with GED = 0 is given (there d_B = 0 too).

Families: **random**: two independent random multigraphs (4-10 vertices, density 1, 2 or 4 edges per vertex, 1, 2 or 4 vertex types and edge labels, self-loops and parallel edges); **perturbed**: a random multigraph as above and a copy after k random unit edits, 1 <= k <= 8, vertices shuffled (GED <= k; an edit can insert an isolated vertex, so the copy can have more than 10 vertices); **contained**: a random multigraph H (6-10 vertices) and a random subgraph of H after k random unit edits, 0 <= k <= 4 (SED <= k; the edits can insert isolated vertices); **ss-prefix**: longest prefixes with at most 4-10 vertices of two StreamSpot graphs (same activity for half of the pairs); **ss-same**: random connected induced subgraphs (6-10 vertices, edge multiplicities kept) of two StreamSpot graphs of the same activity; **ss-diff**: the same for two StreamSpot graphs of different activities.

## Graphs

Mean numbers of vertices, edges and adjacent (ordered) vertex pairs per graph, largest number of vertices of a graph, and share of the graphs whose underlying simple undirected graph is a star / a tree (stars included).

| family | pairs | mean V | max V | mean E | mean adjacent pairs | stars | trees |
|---|---|---|---|---|---|---|---|
| random | 540 | 7.0 | 10 | 16.3 | 13.5 | 0.01 | 0.06 |
| perturbed | 540 | 7.4 | 14 | 16.1 | 13.3 | 0.00 | 0.03 |
| contained | 540 | 7.1 | 13 | 12.8 | 10.9 | 0.02 | 0.04 |
| ss-prefix | 210 | 6.9 | 10 | 7.9 | 5.9 | 1.00 | 1.00 |
| ss-same | 210 | 8.0 | 10 | 48.3 | 7.0 | 0.96 | 0.98 |
| ss-diff | 210 | 8.1 | 10 | 37.3 | 7.1 | 0.96 | 0.98 |

## d_B against GED

| family | pairs | solved | GED = 0 | mean GED | d_B / GED | min | d_B tight | UB / GED | UB tight | UB* / GED | UB* tight | certified | (UB* - d_B) / GED |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 540 | 540 | 0 | 22.06 | 0.656 | 0.250 | 0.01 | 1.248 | 0.08 | 1.153 | 0.21 | 0.01 | 0.497 |
| perturbed | 540 | 540 | 0 | 3.96 | 0.946 | 0.000 | 0.74 | 1.899 | 0.71 | 1.148 | 0.88 | 0.70 | 0.202 |
| contained | 540 | 540 | 0 | 15.16 | 0.956 | 0.400 | 0.63 | 1.312 | 0.39 | 1.139 | 0.59 | 0.42 | 0.184 |
| ss-prefix | 210 | 210 | 28 | 7.38 | 1.000 | 1.000 | 1.00 | 1.000 | 1.00 | 1.000 | 1.00 | 1.00 | 0.000 |
| ss-same | 210 | 210 | 1 | 86.78 | 0.961 | 0.667 | 0.51 | 1.001 | 0.99 | 1.000 | 0.99 | 0.51 | 0.039 |
| ss-diff | 210 | 210 | 2 | 63.31 | 0.950 | 0.682 | 0.46 | 1.002 | 0.98 | 1.002 | 0.99 | 0.46 | 0.052 |

## Relaxations of d_B against GED

Mean ratio bound / GED (pairs with GED > 0); in brackets, mean ratio bound / d_B.

| family | SIZE | LMF | CPT | DLB | MLB | d_B |
|---|---|---|---|---|---|---|
| random | 0.345 (0.510) | 0.430 (0.637) | 0.284 (0.431) | 0.470 (0.715) | 0.515 (0.784) | 0.656 |
| perturbed | 0.604 (0.632) | 0.772 (0.806) | 0.766 (0.808) | 0.771 (0.813) | 0.858 (0.904) | 0.946 |
| contained | 0.888 (0.925) | 0.917 (0.956) | 0.388 (0.410) | 0.915 (0.955) | 0.929 (0.970) | 0.956 |
| ss-prefix | 1.000 (1.000) | 1.000 (1.000) | 0.500 (0.500) | 1.000 (1.000) | 1.000 (1.000) | 1.000 |
| ss-same | 0.613 (0.633) | 0.919 (0.952) | 0.332 (0.346) | 0.759 (0.789) | 0.953 (0.991) | 0.961 |
| ss-diff | 0.615 (0.640) | 0.896 (0.936) | 0.309 (0.327) | 0.759 (0.796) | 0.940 (0.988) | 0.950 |

Share of the pairs where the bound equals GED (all exactly solved pairs).

| family | SIZE | LMF | CPT | DLB | MLB | d_B |
|---|---|---|---|---|---|---|
| random | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 |
| perturbed | 0.32 | 0.48 | 0.28 | 0.44 | 0.53 | 0.74 |
| contained | 0.48 | 0.56 | 0.01 | 0.55 | 0.56 | 0.63 |
| ss-prefix | 1.00 | 1.00 | 0.13 | 1.00 | 1.00 | 1.00 |
| ss-same | 0.10 | 0.51 | 0.03 | 0.12 | 0.51 | 0.51 |
| ss-diff | 0.11 | 0.46 | 0.01 | 0.12 | 0.46 | 0.46 |

## d_B+ against SED (G into a subgraph of H, edits on G only)

| family | solved | SED = 0 | mean SED | d_B+ / SED | min | d_B+ tight | UB+ / SED | UB+ tight | UB+* / SED | UB+* tight | certified | d_B+ / d_B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 540 | 0 | 12.23 | 0.625 | 0.000 | 0.01 | 1.260 | 0.19 | 1.128 | 0.41 | 0.01 | 0.581 |
| perturbed | 540 | 102 | 1.94 | 0.903 | 0.000 | 0.75 | 1.778 | 0.69 | 1.176 | 0.91 | 0.73 | 0.479 |
| contained | 540 | 243 | 0.96 | 0.627 | 0.000 | 0.65 | 2.134 | 0.42 | 1.295 | 0.79 | 0.56 | 0.083 |
| ss-prefix | 210 | 119 | 3.78 | 1.000 | 1.000 | 1.00 | 1.000 | 1.00 | 1.000 | 1.00 | 1.00 | 0.500 |
| ss-same | 210 | 7 | 16.21 | 0.971 | 0.500 | 0.76 | 1.000 | 0.99 | 1.000 | 1.00 | 0.76 | 0.679 |
| ss-diff | 210 | 14 | 45.11 | 0.957 | 0.375 | 0.67 | 1.000 | 1.00 | 1.000 | 1.00 | 0.67 | 0.628 |

## Synthetic families by size, number of labels and density

Size = number of vertices of the larger graph of the pair (every pair is in one size group; graphs above 10 vertices come from inserted isolated vertices); density = edges per vertex.

| family | group | pairs | mean GED | d_B / GED | d_B tight | UB* / GED | UB* tight | d_B+ / SED | d_B+ tight |
|---|---|---|---|---|---|---|---|---|---|
| random | 4-5 vertices | 46 | 11.78 | 0.648 | 0.04 | 1.117 | 0.41 | 0.660 | 0.04 |
| random | 6-7 vertices | 118 | 18.69 | 0.644 | 0.01 | 1.128 | 0.31 | 0.624 | 0.03 |
| random | 8-10 vertices | 376 | 24.38 | 0.661 | 0.00 | 1.166 | 0.15 | 0.622 | 0.00 |
| random | 1 types, 1 labels | 180 | 18.33 | 0.592 | 0.01 | 1.183 | 0.30 | 0.474 | 0.01 |
| random | 2 types, 2 labels | 180 | 21.94 | 0.656 | 0.01 | 1.155 | 0.20 | 0.638 | 0.01 |
| random | 4 types, 4 labels | 180 | 25.91 | 0.720 | 0.01 | 1.122 | 0.12 | 0.765 | 0.02 |
| random | density 1 | 180 | 11.56 | 0.742 | 0.02 | 1.141 | 0.34 | 0.712 | 0.03 |
| random | density 2 | 180 | 19.72 | 0.660 | 0.00 | 1.174 | 0.14 | 0.622 | 0.00 |
| random | density 4 | 180 | 34.91 | 0.566 | 0.00 | 1.144 | 0.14 | 0.542 | 0.00 |
| perturbed | 4-5 vertices | 97 | 3.20 | 0.927 | 0.68 | 1.048 | 0.91 | 0.879 | 0.69 |
| perturbed | 6-7 vertices | 120 | 3.40 | 0.960 | 0.78 | 1.047 | 0.95 | 0.942 | 0.81 |
| perturbed | 8-10 vertices | 249 | 4.22 | 0.942 | 0.72 | 1.218 | 0.86 | 0.893 | 0.72 |
| perturbed | > 10 vertices | 74 | 5.00 | 0.962 | 0.81 | 1.206 | 0.81 | 0.902 | 0.81 |
| perturbed | 1 types, 1 labels | 180 | 3.77 | 0.926 | 0.74 | 1.344 | 0.81 | 0.837 | 0.74 |
| perturbed | 2 types, 2 labels | 180 | 4.08 | 0.941 | 0.69 | 1.083 | 0.88 | 0.893 | 0.67 |
| perturbed | 4 types, 4 labels | 180 | 4.04 | 0.970 | 0.78 | 1.016 | 0.97 | 0.959 | 0.82 |
| perturbed | density 1 | 180 | 3.88 | 0.940 | 0.72 | 1.166 | 0.79 | 0.881 | 0.71 |
| perturbed | density 2 | 180 | 3.98 | 0.951 | 0.76 | 1.123 | 0.91 | 0.914 | 0.78 |
| perturbed | density 4 | 180 | 4.03 | 0.946 | 0.73 | 1.155 | 0.94 | 0.913 | 0.74 |
| contained | 6-7 vertices | 185 | 11.88 | 0.951 | 0.63 | 1.126 | 0.65 | 0.618 | 0.65 |
| contained | 8-10 vertices | 346 | 17.11 | 0.957 | 0.62 | 1.143 | 0.56 | 0.614 | 0.64 |
| contained | > 10 vertices | 9 | 7.89 | 0.993 | 0.89 | 1.302 | 0.78 | 1.000 | 1.00 |
| contained | 1 types, 1 labels | 180 | 14.65 | 0.942 | 0.72 | 1.285 | 0.35 | 0.319 | 0.72 |
| contained | 2 types, 2 labels | 180 | 15.25 | 0.956 | 0.61 | 1.088 | 0.68 | 0.594 | 0.61 |
| contained | 4 types, 4 labels | 180 | 15.59 | 0.969 | 0.56 | 1.046 | 0.76 | 0.793 | 0.63 |
| contained | density 1 | 180 | 8.03 | 0.942 | 0.66 | 1.123 | 0.70 | 0.699 | 0.68 |
| contained | density 2 | 180 | 13.53 | 0.959 | 0.64 | 1.140 | 0.57 | 0.637 | 0.67 |
| contained | density 4 | 180 | 23.93 | 0.965 | 0.58 | 1.155 | 0.52 | 0.549 | 0.61 |

## Solver

| family | GED not solved | SED not solved | GED time median / max (s) | SED time median / max (s) | bound violations |
|---|---|---|---|---|---|
| random | 0 | 0 | 0.007 / 4.29 | 0.004 / 3.35 | 0 |
| perturbed | 0 | 0 | 0.003 / 0.20 | 0.003 / 0.11 | 0 |
| contained | 0 | 0 | 0.002 / 0.89 | 0.002 / 0.52 | 0 |
| ss-prefix | 0 | 0 | 0.001 / 0.00 | 0.001 / 0.00 | 0 |
| ss-same | 0 | 0 | 0.002 / 0.00 | 0.001 / 0.00 | 0 |
| ss-diff | 0 | 0 | 0.002 / 0.00 | 0.001 / 0.00 | 0 |

Bound violations count every pair where a lower bound exceeded the exact value (or the class-level and vertex-level solvers disagreed); total: 0. Relaxations from isgad.bounds; d_B+ from isgad.branches (onesided=True), checked against the vertex-level LSAP of isgad.exact. Total time 64 s with 4 worker(s).

## Caveats

* Every graph has at most 14 vertices (at most 10 before the random edits): exact GED is out of reach on complete StreamSpot graphs (thousands of vertices), and nothing here measures the tightness of d_B at that scale.
* The synthetic families are uniform random multigraphs, not models of provenance graphs.
* The small connected fragments of StreamSpot graphs sampled here are mostly stars (one centre vertex and its neighbours; ss-same: 96% of the graphs, ss-diff: 96% of the graphs): every edge is incident to the centre. The tightness on these fragments says little about larger fragments with longer paths.
* SIZE (the size difference alone) equals GED on 100% of the ss-prefix pairs.
