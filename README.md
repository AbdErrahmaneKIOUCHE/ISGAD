# ISGAD

Exact, edge-by-edge maintenance of a graph edit distance lower bound between a growing graph and fixed prototype
graphs.

A directed multigraph with vertex and edge types arrives one edge at a time (a provenance graph, a process trace).
For $m$ fixed prototype graphs $`P_1, \dots, P_m`$, ISGAD keeps, after **every** edge, the exact value of the branch
lower bound $`d_B(G_t, P_j)`$ of the graph edit distance (GED), and of a one-sided variant $`d_B^+`$ that also bounds
the subgraph edit distance, together with an optimal primal-dual pair that certifies each value. The name comes from
the project's origin (incremental streaming graph anomaly detection); the contribution that survived evaluation is
the algorithm, not a detector (see [Anomaly detection](#anomaly-detection-an-honest-negative-result)).

[![CI](https://github.com/AbdErrahmaneKIOUCHE/ISGAD/actions/workflows/ci.yml/badge.svg)](https://github.com/AbdErrahmaneKIOUCHE/ISGAD/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**In short.**

* **The bound.** $`d_B`$ is the BRANCH / BRANCH-CONST lower bound of GED (Zheng et al. 2013; Blumenthal & Gamper
  2018) for directed multigraphs with vertex and edge types. $`d_B \le \mathrm{GED}`$, it is a pseudometric, and
  $`|d_B(G', P) - d_B(G, P)| \le \mathrm{GED}(G, G')`$. The one-sided $`d_B^+`$ charges only what $G$ has in excess of
  $P$: $`d_B^+ \le \mathrm{SED}`$ and $`d_B^+ \le d_B`$, it never decreases as $G$ grows, it is 0 exactly when the
  branches of $G$ inject into dominating branches of $P$, and $`|d_B^+(G', P) - d_B^+(G, P)| \le d_B(G, G')`$.
* **The algorithm.** Vertices with equal branches form classes, so $`d_B`$ is a transportation problem whose cost
  rows never change; an edge moves at most two units of mass between classes, and one shortest-augmenting-path stage
  per end vertex and prototype (with the Jonker-Volgenant early exit) restores optimality. The cost row of the new
  branch of a vertex is derived from the old one in $O(B)$ (entries change by $-\tfrac12$, 0 or $+\tfrac12$), and a
  move whose row is *saturated* never needs a stage, which bounds the number of stages by the degrees of $G$. Exact
  for every combination of the engine's optional rules (proofs in [docs/method.md](docs/method.md) and in the
  manuscript, `paper/`).
* **Cost.** On 14 StreamSpot provenance graphs (1.75 M edges), $m = 10$ prototypes, one core: 36,391 edges per
  second for $`d_B`$ (median 14.7 µs per edge, p99 389 µs), 4.7 times faster than generic
  successive-shortest-path re-optimisation with the same early exit, and about 4,300 times faster than solving the
  class problems from scratch after every edge (extrapolated). When values are needed only at sparse checkpoints, or
  only to test a fixed threshold, recomputation or lazy certified recomputation is cheaper (0.15-0.48 times the
  engine): the engine pays off for values at every edge and bounded per-edge latency.
* **Correctness.** All 16 rule combinations agree after every edge on 50 StreamSpot graphs (6.3 M edges; 951 M
  non-trivial comparisons) and with an independent from-scratch solver on 2.0 M sampled values; the optimality
  certificate holds after every edge of 10 test graphs (9,794,180 checks); 4.06 M randomised and exhaustive
  checks of the statements found no violation.
* **Tightness.** $`d_B`$ is 66 % of the exact GED on random pairs and 95-96 % on perturbed, nested and StreamSpot
  pairs (exact GED by MILP, up to 14 vertices). The $O(1)$-per-edge relaxation MLB is 96.7 % of $`2 d_B`$ on
  average along complete StreamSpot streams, at about 1/45 of the cost of the engine.
* **Memory.** 28.3 MiB per graph (median, $m = 10$), dominated by dense cost and flow arrays.
* **Anomaly detection.** Features built from $`d_B`$ do **not** detect StreamSpot attacks better than LEADS, at about
  100 times its CPU per edge. No detection or security claim is made.

---

## Contents

- [Method](#method)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Results](#results)
- [Anomaly detection: an honest negative result](#anomaly-detection-an-honest-negative-result)
- [Reproducing the results](#reproducing-the-results)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [References](#references) · [License](#license)

---

## Method

The full definitions, proofs and complexity are in [docs/method.md](docs/method.md); the manuscript in `paper/`
(`make -C paper`) states and proves the same results with the numbering of the paper.

**Branches and the bound.** The *branch* of a vertex $u$ is $`\beta(u) = (\tau(u), I_u, O_u)`$: its type and the
multisets of the types of its incoming and outgoing edges. With unit edit costs,

```math
c(\beta, \beta') = [\tau \neq \tau'] + \tfrac12\,\Gamma(I, I') + \tfrac12\,\Gamma(O, O'),
\qquad
\Gamma(X, Y) = \max(|X|, |Y|) - \sum_{\lambda} \min\big(X(\lambda), Y(\lambda)\big),
```

and deleting or inserting a branch costs $`1 + (|I| + |O|)/2`$. $`d_B(G, H)`$ is the optimal value of the
Riesen-Bunke assignment problem with these costs. For the one-sided $`d_B^+`$, $`\Gamma`$ is replaced by
$`\Gamma^+(X, Y) = \sum_\lambda (X(\lambda) - Y(\lambda))^+`$ and inserting a vertex of $P$ is free. The code works in
*half units*: `StreamGED.values_half()` returns $`2 d_B`$ (integers).

**Classes.** Vertices with the same branch have identical rows, so the assignment problem is a transportation
problem between *branch classes*. A StreamSpot graph has about 8,200 vertices but 294-588 classes.

**Incremental maintenance.** A class is an immutable branch, so its costs never change, and every event of the
stream only changes supplies and demands: a new vertex adds one unit of supply to its class and one unit of demand
to the deletion column; an edge $`u \to v`$ moves $u$ to the class with one more outgoing edge of that type and $v$ to
the class with one more incoming one. The released unit is repaired by one stage of the Hungarian method (Dijkstra
on reduced costs, dual update, augmentation). On top of these classical steps:

* *delta rows*: the cost row of the new class differs from the old one by $-1$, 0 or $+1$ half units in every
  column, so it is computed in $O(B)$ for a prototype with $B$ classes;
* *saturated rows*: if the row grows by $+1$ everywhere, no stage is needed (and for a vertex alone in its class,
  only a lazy offset changes); hence the number of stages is bounded by the degrees of $G$;
* *in-place rows*: a vertex alone in its class changes the row of its class in place (the row change of the dynamic
  Hungarian algorithm of Mills-Tettey et al.);
* *early stop*: a stage stops as soon as the target column is at the minimum distance (the termination rule of
  Jonker & Volgenant).

`StreamGED(bank, onesided=False, delta_rows=True, saturated=True, inplace=True, early_stop=True)`: the four rules
can be switched off for ablation; every combination gives the same flows, potentials and values.
`StreamGED.check()` verifies the optimality certificate (primal feasibility, dual feasibility, complementary
slackness, value) of every prototype.

**What is not new.** Re-optimising an assignment or transportation problem after a small change is classical, the
dynamic Hungarian algorithm has already been used for branch-match bounds inside A\* (Chang et al., TKDE 2023), and
exact dynamic optimal transport exists (Xu & Ding, AAAI 2024). The engine is a GED-specific instance of exact dynamic
transport; what we did not find in the literature is the exact maintenance of a GED lower bound after every edge of
a growing graph.

## Installation

Requirements: Python ≥ 3.9 (tested with 3.10).

```bash
git clone https://github.com/AbdErrahmaneKIOUCHE/ISGAD.git
cd ISGAD
python -m pip install -e ".[test,plots]"
python -m pytest -q          # 85 tests, about a minute on one core (a few are skipped without HADAPT / LEADS)
```

The detection comparison uses the reference implementations of [HADAPT](https://github.com/AbdErrahmaneKIOUCHE/HADAPT)
and [LEADS](https://github.com/AbdErrahmaneKIOUCHE/LEADS) (`pip install -e` both, and `make` for LEADS's C++
engine); the engine and the algorithmic experiments do not need them.

## Quick start

```python
import numpy as np
from isgad.branches import class_histogram
from isgad.engine import StreamGED, make_bank

# a prototype given as edge arrays (src, src_type, dst, dst_type, edge_type); types are integers in 0..L-1
L = 3
P1 = class_histogram(np.array([0, 0, 1]), np.array([0, 0, 1]), np.array([1, 2, 2]), np.array([1, 2, 2]),
                     np.array([0, 1, 2]), L)
bank = make_bank([P1], L)
dB, dBplus = StreamGED(bank), StreamGED(bank, onesided=True)
for edge in [(10, 0, 11, 1, 0), (10, 0, 12, 2, 1)]:      # edges of a growing graph G
    dB.add_edge(*edge)
    dBplus.add_edge(*edge)
    print(dB.values(), dBplus.values())                    # exact d_B(G_t, P_j) and d_B+(G_t, P_j) after every edge
print(dB.check())                                          # optimality certificate: all zeros
```

`StreamGED.add_edges(src, src_type, dst, dst_type, e_type, record_at=...)` processes many edges in compiled code
and records the values after the requested numbers of edges. Vertex and edge types share one integer vocabulary
`0..L-1`; a vertex keeps the type of its first edge.

## Results

Every number below comes from a result file of `results/`; the manuscript (`paper/`) cites the file of every number
in a LaTeX comment. Timings: one Intel Core i7-13700 under WSL2, one thread per process, shared machine; the
1-minute load is recorded next to every timing.

### Exactness

| check | scale | result | file |
|---|---|---|---|
| statements of the paper (randomised and exhaustive; exact GED / SED by enumeration or MILP, BFS over edit operations) | 4,057,236 checks | 0 violations | `results/theory_checks/checks.json` |
| 16 rule combinations x {d_B, d_B+} against the default engine, after every edge | 50 StreamSpot graphs, 6,338,733 edges, m = 5: 950,809,950 non-trivial comparisons | 0 mismatches | `results/algo/CORRECTNESS.md` |
| engine against an independent from-scratch solver (own histogram, costs from the definition, POT) | 1,000,490 sampled StreamSpot values and 1,011,882 synthetic values (every edge), each against the 16 combinations | 0 mismatches | `results/algo/CORRECTNESS.md` |
| optimality certificate after every edge (default engine, m = 5) | 10 of the 14 test graphs (every activity but CNN), d_B and d_B+: 9,794,180 certificates | 0 violations | `results/algo/REVISION.md` |
| unit tests (`tests/`) | 85 tests | all pass | |

### Cost per edge (`results/algo/REVISION.md`)

14 StreamSpot test graphs (1,748,015 edges), values of all $m$ prototypes after every edge; medians of interleaved
repetitions, 4 graphs at a time (1-minute load 1.6-4.5).

| bound | m | slots | edges/s | mean µs | p50 µs | p99 µs | max | arrays (median) |
|---|---|---|---|---|---|---|---|---|
| d_B | 5 | 16, doubling | 73,971 | 13.5 | 6.9 | 191 | 6.20 ms | 14.0 MiB |
| d_B | 5 | 1,024 | 73,765 | 13.7 | 7.0 | 192 | 3.27 ms | 26.9 MiB |
| d_B | 10 | 16, doubling | 36,391 | 27.4 | 14.7 | 389 | 23.46 ms | 27.9 MiB |
| d_B | 10 | 1,024 | 36,238 | 27.4 | 14.8 | 394 | 3.14 ms | 53.8 MiB |
| d_B | 20 | 16, doubling | 17,564 | 57.3 | 31.6 | 730 | 46.33 ms | 54.8 MiB |
| d_B | 20 | 1,024 | 17,469 | 57.3 | 31.7 | 732 | 5.95 ms | 105.6 MiB |
| d_B+ | 5 | 16, doubling | 100,696 | 10.0 | 5.5 | 114 | 9.04 ms | 14.0 MiB |
| d_B+ | 5 | 1,024 | 100,083 | 10.0 | 5.5 | 117 | 1.47 ms | 26.9 MiB |
| d_B+ | 10 | 16, doubling | 48,418 | 20.6 | 11.5 | 249 | 17.65 ms | 27.9 MiB |
| d_B+ | 10 | 1,024 | 48,237 | 20.7 | 11.5 | 258 | 2.40 ms | 53.8 MiB |
| d_B+ | 20 | 16, doubling | 23,967 | 41.7 | 23.5 | 498 | 43.53 ms | 54.8 MiB |
| d_B+ | 20 | 1,024 | 23,842 | 42.4 | 23.8 | 517 | 4.95 ms | 105.6 MiB |

The slowest edges are those that double the class slots (up to 23.5 ms at 1,024 slots); with 1,024
preallocated slots the largest per-edge time is 3.14 ms, at 53.8 MiB of arrays per graph (median)
instead of 27.9 MiB.

Over all 690 StreamSpot graphs that are not prototypes (90.0 M edges; 8 processes at a time, load 5.6-8.2), the
engine processed 35,065 edges per second and process ($`d_B`$, $m = 10$; 13.7 k to 79.9 k per graph, median 30.4 k).

**Where the speed comes from** ($`d_B`$, $m = 10$; times for all 14 graphs):

| method | total | x engine |
|---|---|---|
| (d) the engine | 48.0 s | 1 |
| (c') generic re-optimisation: the same class problem and stage, Jonker-Volgenant early exit, no GED-specific rule | 226.9 s | 4.7 (2.3-7.5 per graph) |
| (c) generic re-optimisation with the textbook stage | 501.9 s | 10.4 |
| (a) class problems solved from scratch after every edge (POT; extrapolated from 1,757 sampled edges) | 56.9 h | 4,300 |
| (b) Riesen-Bunke square matrix solved from scratch (scipy; extrapolated from 20 positions) | 25.9 years | 1.7e+07 |

The class reduction and re-optimisation are classical; the GED-specific gain is the factor between (c') and (d),
which comes mostly from the delta rows (`results/algo/REVISION.md`, ablation). Recomputing from scratch only
at LEADS's 55-69 stages costs 0.36 times the engine, and lazy certified recomputation against a fixed threshold
0.15-0.48 times (the Lipschitz certificate skips most edges); with thresholds that follow the benign trajectories,
lazy recomputation costs 1.88-2.69 times the engine.

### The cheap relaxation MLB along complete streams

MLB (coordinate projections of the $`\ell_1`$ embedding of the branch cost) is maintained in $O(1)$ per event and
prototype. On the 14 test graphs, after every edge and for the 10 prototypes, it is 96.7 % of $`2 d_B`$ on
average (94.9-99.8 % per graph; 92.5-99.0 % at the last edge), it picks the same nearest prototype on
94.6 % of the edges, and it costs 0.61 µs per edge for the 10 prototypes. What the exact value adds over it
is quantified in the manuscript (threshold predicates, nearest prototype, a lazy strategy screened by MLB).

### Tightness (`results/algo/TIGHTNESS_PAPER.md`)

| family | d_B / GED | d_B tight | d_B+ / SED |
|---|---|---|---|
| random pairs (4-10 vertices) | 0.656 | 0.01 | 0.625 |
| perturbed (1-8 random edits) | 0.946 | 0.74 | 0.903 |
| contained (subgraph + 0-4 edits) | 0.956 | 0.63 | 0.627 |
| StreamSpot subgraphs, same activity | 0.961 | 0.51 | 0.971 |
| StreamSpot subgraphs, different activities | 0.950 | 0.46 | 0.957 |

Exact GED and SED by the binary program of Lerouge et al. (HiGHS, gap 0). On StreamSpot fragments of 25-400
vertices, GED is only bracketed: $`d_B`$ is on average at least 80-84 % of it.

### Scaling and memory (`results/algo/SCALING.md`, `results/algo/MEMORY.md`)

On synthetic typed Chung-Lu streams, the time per edge grows as $`m^{1.02}`$, is almost flat in the size of the
label vocabulary, and grows as $`B^{1.01}`$ to $`B^{1.13}`$ in the size of the prototypes. Against the number $A$ of
live classes there is no single law: with prototypes smaller than $G$ the time per edge *falls* as $G$ grows (stages
become rare), whereas with prototypes of 3,000 classes and diverse branches it grows up to $`A^{2.2}`$ and reaches
16.6 ms per edge at $A = 3{,}200$. Memory: $`12\,A_{\mathrm{cap}} \sum_j (B_j + 1)`$ bytes for the dense cost and flow
arrays, 28.3 MiB per StreamSpot graph (median, $m = 10$; 54.2 MiB at most).

## Anomaly detection: an honest negative result

The project started as a provenance-graph anomaly detector. Under the StreamSpot protocol of LEADS (12 settings:
sub-datasets ALL / GFC / YDC / YDG and training rates 25 / 50 / 75 %, LEADS's own split files, seed 23, LEADS's own
evaluation code; `results/leads_protocol/RESULTS.md`, all tables in `results/leads_protocol/HEAD2HEAD.md`):

* **$`d_B`$ does not beat LEADS as a representation.** With LEADS's stage-wise detector and the same reference
  graphs, $`d_B`$ to $m = 10$ prototypes has a lower stream AUC (0.944 against 0.962; higher in 5 settings, lower in
  7), more false positives before the first complete attack (worse in 10 of 12 settings), a lower mean prefix AUC
  (worse in 9 of 12) and a lower AUC on complete graphs (worse in all 12).
* **$`d_B^+`$ misses attacks**: 152 to 349 drive-by-download instances (summed over the settings, depending on the
  detector) are never flagged, whereas LEADS flags all of them.
* **No earlier detection**: per attack family, no ISGAD cell flags Java or drive-by attacks earlier than LEADS in any
  setting.
* **What carries over is the detector, not the distance**: ISGAD's stage-wise LOF / kNN detectors run on LEADS's
  own vectors flag fewer benign graphs than LEADS's per-cluster thresholds (0.120 against 0.204 benign graphs ever
  alarmed, kNN), still flagging every attack graph.
* **Cost**: the engine costs 107 times LEADS's CPU per edge ($`d_B`$, $m = 10$: 25.9 µs against 241 ns) and 8-16
  times its memory per graph; on LEADS's stage grid it is not faster than recomputing $`d_B`$ at the stages.
* **Mimicry and dilution** (NDSS 2023 evasion graphs): both methods fail the same way; the monotonicity of
  $`d_B^+`$ holds exactly but detects nothing.

**Withdrawn numbers.** Earlier versions of this README reported detection results under the HADAPT protocol (stream
and prefix-matched AUCs, "detection before completion", incremental-LOF drift and unsupervised experiments). They
were computed before two corrections: the 10 prototype graphs were part of the detector's reference states although
their distance to themselves is 0, and several AUCs were decided by scores that differed only by floating-point noise
(they are now computed on scores rounded to 9 significant digits). These numbers are withdrawn; the files in
`results/streamspot/`, `results/simple/`, `results/ilof/` and `results/mimicry/` are kept for traceability only and
support no claim. The head-to-head above was run after both corrections.

The detector code (stage-wise LOF / kNN, incremental LOF of Pokrajac et al., features in `src/isgad/features.py`,
`detectors.py`, `ilof.py`, `online.py`) remains in the repository. Converters for the UNICORN SC-1 / SC-2 and
ProvMirage datasets (`src/isgad/datasets/`) also remain, unused: those experiments were dropped.

## Reproducing the results

Put the data in `data/` (see [data/README.md](data/README.md)). Run every command from the repository root with
`PYTHONPATH=src` (or after `pip install -e .`). Long runs use several processes (`--workers`).

```bash
# unit tests (exactness of every algorithm against references)
python -m pytest -q

# statements of the paper: randomised and exhaustive checks (about 5 min on 4 cores)
python scripts/check_theory.py --workers 4 --scale 4 --out results/theory_checks/checks.json

# engine at scale: 16 rule combinations on 50 StreamSpot graphs and 200 synthetic graphs (about 9 CPU-hours)
python scripts/check_correctness.py --workers 5

# throughput, latency, ablation, generic baselines, lazy recomputation, MLB along the streams, certificate after
# every edge, every StreamSpot graph (uses the graphs and prototype banks of results/leads_protocol/work/cost, written
# by scripts/bench_leads_vs_isgad.py; the banks are archived in results/algo/inputs/, see its README)
python scripts/bench_revision.py --phases timing --workers 4
python scripts/bench_revision.py --phases checkpoints --workers 4
python scripts/bench_revision.py --phases certificate,allgraphs --workers 4
python scripts/bench_revision.py --phases report        # results/algo/REVISION.md, revision.json, figures

# from-scratch baselines (a), (b), vertex-level dynamic Hungarian; threshold-monitoring use case
python scripts/bench_baselines.py --workers 5
python scripts/usecase_monitoring.py --workers 4

# tightness (exact GED / SED by MILP), scaling on synthetic streams, memory
python scripts/bench_tightness.py && python scripts/tightness_paper.py
python scripts/bench_scaling.py
python scripts/bench_engine_memory.py
python scripts/streamspot_stats.py

# the manuscript
make -C paper
```

The detection head-to-head under LEADS's protocol is reproduced by the commands listed at the end of
`results/leads_protocol/RESULTS.md` (`scripts/leads_protocol_*.py`, `scripts/bench_leads_vs_isgad.py`).

Per-task outputs and per-edge arrays go to `results/**/work/` (not versioned).

## Repository layout

```text
src/isgad/
  engine.py       StreamGED: exact d_B / d_B+ against m prototypes along an edge stream (numba jitclass)
  branches.py     branches, branch costs, class transportation problem solved from scratch (POT)
  bounds.py       the relaxations SIZE, LMF, CPT, DLB, MLB, from scratch and along a stream
  exact.py        exact GED and SED (enumeration of vertex maps, binary program of Lerouge et al.)
  assignment.py   vertex-level Hungarian, incremental assignment, dynamic Hungarian (baselines)
  synthetic.py    typed directed Chung-Lu multigraph streams (scaling experiments)
  data.py         edge streams (StreamSpot format), datasets; splits.py: splits and stream layouts
  embed.py, features.py, detectors.py, ilof.py, online.py, evaluation.py, experiment.py, leadsproto.py, vocab.py
                  detection pipeline (prototype selection, features, stage-wise detectors, incremental LOF,
                  metrics, LEADS protocol); see "Anomaly detection"
  datasets/       StreamSpot mimicry graphs; UNICORN and ProvMirage converters (unused)
  baselines/      HADAPT and LEADS adapters, edge count
scripts/          experiments (see above)
tests/            pytest suite
docs/method.md    definitions, proofs, complexity
paper/            manuscript (LaTeX), figures, bibliography
results/          result files: algo/ (algorithmic study), theory_checks/, tightness/, leads_protocol/ (detection
                  head-to-head and cost), bench/; streamspot/, simple/, ilof/, mimicry/ (withdrawn, see above)
```

## Limitations

* $`d_B`$ and $`d_B^+`$ only see branch histograms: a rewiring that preserves every branch is invisible, and on
  random pairs $`d_B`$ is only 66 % of GED.
* The engine handles edge insertions only; deletions (sliding windows) are worked out and checked with a reference
  implementation, not implemented in the engine.
* No amortised bound on the work of a stage: with large, diverse prototypes a stage can scan a sizeable fraction of
  the rows and columns (16.6 ms per edge in the worst synthetic regime). The stage-count bound is weak when the
  prototypes contain hubs.
* The cost and flow arrays are dense; doubling the class slots makes a few edges slow.
* No comparison with the exact dynamic optimal transport of Xu & Ding (2024) or with a warm-started network simplex;
  the generic baselines are our own implementations on the same class problem.
* One real dataset (StreamSpot) and synthetic streams; all timings on one shared machine under WSL2.
* For sparse checkpoints or fixed thresholds, recomputation or lazy certified recomputation is cheaper than the
  engine.

## References

* W. Zheng, L. Zou, X. Lian, D. Wang, D. Zhao. Graph similarity search with edit distance constraint in large graph
  databases. *ACM CIKM*, 2013. [doi:10.1145/2505515.2505723](https://doi.org/10.1145/2505515.2505723)
* D. B. Blumenthal, J. Gamper. Improved lower bounds for graph edit distance. *IEEE TKDE* 30(3):503-516, 2018.
  [doi:10.1109/TKDE.2017.2772243](https://doi.org/10.1109/TKDE.2017.2772243)
* D. B. Blumenthal. *New Techniques for Graph Edit Distance Computation*. PhD thesis, Free University of
  Bozen-Bolzano, 2019. [arXiv:1908.00265](https://arxiv.org/abs/1908.00265)
* K. Riesen, H. Bunke. Approximate graph edit distance computation by means of bipartite graph matching. *Image and
  Vision Computing* 27(7):950-959, 2009. [doi:10.1016/j.imavis.2008.04.004](https://doi.org/10.1016/j.imavis.2008.04.004)
* R. Jonker, A. Volgenant. A shortest augmenting path algorithm for dense and sparse linear assignment problems.
  *Computing* 38(4):325-340, 1987. [doi:10.1007/BF02278710](https://doi.org/10.1007/BF02278710)
* I. H. Toroslu, G. Üçoluk. Incremental assignment problem. *Information Sciences* 177(6):1523-1529, 2007.
  [doi:10.1016/j.ins.2006.05.004](https://doi.org/10.1016/j.ins.2006.05.004)
* G. A. Mills-Tettey, A. Stentz, M. B. Dias. The dynamic Hungarian algorithm for the assignment problem with changing
  costs. Technical report CMU-RI-TR-07-27, Carnegie Mellon University, 2007.
* L. Chang, X. Feng, K. Yao, L. Qin, W. Zhang. Accelerating graph similarity search via efficient GED computation.
  *IEEE TKDE*, 2023. [doi:10.1109/TKDE.2022.3153523](https://doi.org/10.1109/TKDE.2022.3153523)
* X. Xu, H. Ding. A novel skip orthogonal list for dynamic optimal transport problem. *AAAI* 38(18):20838-20846, 2024.
  [doi:10.1609/aaai.v38i18.30073](https://doi.org/10.1609/aaai.v38i18.30073)
* E. A. Manzoor, S. M. Milajerdi, L. Akoglu. Fast memory-efficient anomaly detection in streaming heterogeneous
  graphs (StreamSpot). *ACM KDD*, 2016. [doi:10.1145/2939672.2939783](https://doi.org/10.1145/2939672.2939783)
* A. E. Kiouche, S. Lagraa, K. Amrouche, H. Seba. A simple graph embedding for anomaly detection in a stream of
  heterogeneous labeled graphs (LEADS). *Pattern Recognition* 112:107746, 2021.
  [doi:10.1016/j.patcog.2020.107746](https://doi.org/10.1016/j.patcog.2020.107746)
* D. Pokrajac, A. Lazarevic, L. J. Latecki. Incremental local outlier detection for data streams. *IEEE CIDM*, 2007.
  [doi:10.1109/CIDM.2007.368917](https://doi.org/10.1109/CIDM.2007.368917)

The complete bibliography, with a verification note for every entry, is `paper/refs.bib`.

## License

MIT (see [LICENSE](LICENSE)).
