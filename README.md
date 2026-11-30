# ISGAD

**I**ncremental **S**treaming **G**raph **A**nomaly **D**etection: the incremental Hungarian algorithm keeps an exact
graph edit distance bound between every evolving graph of a stream and a few prototype graphs, edge by edge, and an
incremental Local Outlier Factor flags the graphs whose distances are unusual for their size.

[![CI](https://github.com/AbdErrahmaneKIOUCHE/ISGAD/actions/workflows/ci.yml/badge.svg)](https://github.com/AbdErrahmaneKIOUCHE/ISGAD/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**In short.**

* **Exact incremental GED bound.** On branch classes, the dynamic Hungarian algorithm keeps the optimal assignment
  between a growing graph and a prototype exact after every edge. Against complete StreamSpot prototypes (300-560
  branch classes) an update costs 2-5 µs per edge and prototype (45 µs per edge for the 10 prototypes of the
  experiments, i.e. 22 k edges per second per core over the 92.6 M edges of StreamSpot): about 3,000 times less
  than solving the class problem again, 25,000 times less than the vertex-level dynamic Hungarian and $`10^7`$ times
  less than the vertex-level Hungarian from scratch.
* **Detection while graphs are still growing.** With a stage-conditional (incremental) LOF, ISGAD reaches an AUC of
  0.73-0.76 when all StreamSpot test graphs are truncated to the same ~10,000-14,000 edges, and of 0.74-0.79 before
  the first attack graph is complete, at a false-positive rate of about 1 %. The original HADAPT and LEADS
  detectors, trained on complete graphs, flag 99.7-100 % of the partial benign graphs before completion (69-99.5 %
  for HADAPT retrained on prefixes). The assignment between similar branches matters: without it (branch
  histograms), the same detector drops to 0.49-0.60.
* **Incremental LOF.** Adding verified benign graphs to the references during the stream brings the per-snapshot
  false-positive rate on two activities never seen in training from 0.38 to 0.03, with every attack graph still
  detected; ILOF keeps the LOF exact after each of the ~400 verifications for 3.1 s in total, against 115 s for
  rebuilding the databases after each one.
* **Limits.** On StreamSpot, simple features (sizes, type histograms) are as good once used with the same
  stage-wise detector; the mimicry attacks of NDSS 2023 defeat ISGAD as well; updating the references makes more
  benign graphs alarm at least once; and without training data the detection depends strongly on k relative to
  the size of the (near-duplicate) attack campaigns. See [Limitations](#limitations).

---

## Contents

- [Method](#method)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Experiments](#experiments)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [References](#references) · [License](#license)

---

## Method

```mermaid
flowchart LR
    S((edge u→v of graph G)) --> B["branches of u and v change<br/>(type, in-types, out-types)"]
    B --> H["for every prototype P<sub>j</sub>:<br/>dynamic Hungarian on branch classes<br/>exact d<sub>B</sub>(G, P<sub>j</sub>)"]
    H --> X["x(G) = normalised d<sub>B</sub> and size residuals<br/>to m prototypes"]
    X --> L["incremental LOF against benign states<br/>of the same size (stage)"]
    L -->|"log LOF > stage threshold"| A[anomalous graph]
    L -->|otherwise| N[normal]
```

The full definitions and proofs are in [docs/method.md](docs/method.md).

**1. Branch edit distance.** A graph of the stream is a directed multigraph with typed vertices and edges. The
*branch* of a vertex $u$ is $`\beta(u) = (\tau(u), I_u, O_u)`$: its type and the multisets of the types of its
incoming and outgoing edges. With unit edit costs, substituting $`\beta'`$ for $`\beta`$ costs

```math
c(\beta, \beta') = [\tau \neq \tau'] + \tfrac12\,\Gamma(I, I') + \tfrac12\,\Gamma(O, O'),
\qquad
\Gamma(X, Y) = \max(|X|, |Y|) - \sum_{\lambda} \min\big(X(\lambda), Y(\lambda)\big)
```

and deleting or inserting a branch costs $`1 + (|I| + |O|)/2`$. $`d_B(G, H)`$ is the optimal value of the bipartite
assignment problem of Riesen & Bunke between the vertices of $G$ and $H$ with these costs. It is a lower bound of the
graph edit distance (the BRANCH bound of Blumenthal & Gamper, here for directed multigraphs; proof in
[docs/method.md](docs/method.md), brute-force check in `tests/test_branches.py`).

**2. Branch classes.** Vertices with the same branch have identical rows, so the $`(n+m) \times (n+m)`$ assignment
problem is a transportation problem between the *branch classes* of the two graphs, with the same optimum. A
StreamSpot graph has about 8,000 vertices but only 300-560 distinct branches.

**3. Incremental maintenance.** A class is an immutable branch: its costs never change, and every event of the
stream only changes supplies and demands.

* a new vertex adds one row and one deletion column: the *incremental assignment* step of Toroslu & Üçoluk (2007);
* a new edge $`u \to v`$ of type $`\lambda`$ moves $u$ to the class with one more outgoing $`\lambda`$ edge and $v$ to the
  class with one more incoming one: the row change of the *dynamic Hungarian algorithm* of Mills-Tettey, Stentz &
  Dias (2007) — the unit of flow of the old class is released, the dual of a new class is set to
  $`\min_c(\text{cost} - v_c)`$, and one Hungarian stage (shortest augmenting path on reduced costs, dual update)
  restores optimality.

After every edge, the engine holds an optimal primal-dual pair, hence the exact $`d_B(G_t, P_j)`$ for every
prototype. New cost rows are derived from the old row in $O(B)$ (every entry changes by $`-\tfrac12`$, $0$ or
$`+\tfrac12`$), a vertex alone in its class changes its row in place, saturated hubs are updated in $O(1)$, and the
Hungarian stage settles the target column first on ties and stops as soon as it is reachable at the minimum distance.

**4. Detection.** A graph after $n$ edges is represented, for $m = 10$ prototypes $`P_j`$ (selected among the
complete benign training graphs by class-wise spanning selection, $m$ divided equally among the benign activities),
by the normalised distances and the *size residuals*

```math
\tilde d_j = \frac{d_B(G_n, P_j)}{|V_G| + |E_G| + |V_{P_j}| + |E_{P_j}|},
\qquad
r_j = \frac{d_B(G_n, P_j) - \big||V_G| - |V_{P_j}|\big| - \big||E_G| - |E_{P_j}|\big|}{|V_G| + |E_G|}
```

($`r_j`$ is the part of the distance that the sizes do not explain; it is 0 for instance when every branch of $G$ fits
into a distinct branch of $`P_j`$), i.e. a vector of $2m$ coordinates. A partial graph is far from every complete graph
whatever its structure, so detection is *stage-conditional*: the stages are the numbers of edges
$`\mathrm{round}(2^{i/4})`$; the reference set of a stage holds every benign training graph truncated to that many
edges; a graph with $n$ edges is scored by its state at the largest stage $`\le n`$ — the log of its LOF (k = 5)
against the reference states of that stage — and flagged when the score exceeds the stage threshold (99th
percentile of out-of-fold scores of the training graphs).

The LOF databases are incremental LOF databases (Pokrajac, Lazarevic & Latecki, 2007): an insertion or a deletion
updates k-distances, reachability distances, lrd and LOF of the affected points only, and every value stays equal to
the LOF recomputed from scratch. This is what keeps the detector exact when verified benign graphs are added to the
references during the stream, and in the unsupervised setting where every graph state is inserted when it is reached.

## Installation

Requirements: Python ≥ 3.9 (tested with 3.10 and 3.12).

```bash
git clone https://github.com/AbdErrahmaneKIOUCHE/ISGAD.git
cd ISGAD
python -m pip install -e ".[test]"
python -m pytest -q          # 21 tests, about 30 s (adapter tests need HADAPT / LEADS)
```

The baselines use the reference implementations of [HADAPT](https://github.com/AbdErrahmaneKIOUCHE/HADAPT) and
[LEADS](https://github.com/AbdErrahmaneKIOUCHE/LEADS) (`pip install -e` both, and `make` for LEADS's C++ engine);
ISGAD itself does not need them.

## Quick start

```python
import numpy as np
from isgad.branches import class_histogram
from isgad.engine import StreamGED, make_bank
from isgad.ilof import IncrementalLOF

# prototypes: complete graphs given as edge arrays (src, src_type, dst, dst_type, edge_type), types in 0..L-1
L = 3
P1 = class_histogram(np.array([0, 0, 1]), np.array([0, 0, 1]), np.array([1, 2, 2]), np.array([1, 2, 2]),
                     np.array([0, 1, 2]), L)
engine = StreamGED(make_bank([P1], L))
for edge in [(10, 0, 11, 1, 0), (10, 0, 12, 2, 1)]:   # edges of an evolving graph G
    engine.add_edge(*edge)
    print(engine.values(), engine.normalized())        # exact d_B(G_t, P_j) after every edge

lof = IncrementalLOF(k=5)
lof.build(np.random.default_rng(0).normal(size=(50, 2)))
print(lof.insert("new", np.array([4.0, 4.0])))        # LOF of the new point; every LOF stays exact
```

`StreamGED.add_edges(src, src_type, dst, dst_type, e_type, record_at=...)` processes many edges in compiled code
and records the distances after the requested numbers of edges.

## Experiments

All numbers below were produced by the scripts of this repository on one machine (16 cores); the JSON files of
every run are in `results/`, and `scripts/readme_tables.py` prints every table of this section from them.

### 1. Exactness

`python -m pytest` checks the algorithms against independent references after every operation:

| component | reference | checked |
|---|---|---|
| Hungarian, incremental assignment, dynamic Hungarian (`assignment.py`) | scipy `linear_sum_assignment`, optimality certificate | random matrices, row / column / cell changes, forbidden entries |
| incremental engine (`engine.py`) | POT network simplex on the class problem and scipy on the vertex-level Riesen-Bunke matrix | > 500 (prefix, prototype) pairs, after every edge, plus the primal-dual certificate |
| $`d_B \le`$ GED (Lemma 1) | brute-force GED | 150 pairs of random multigraphs |
| incremental LOF (`ilof.py`, `online.py`) | LOF recomputed from scratch, scikit-learn | 250 random insertions / deletions / moves per case, ties and duplicates |
| splits and stream layouts (`splits.py`) | HADAPT's code | identical training sets and interleavings (skipped without HADAPT) |
| HADAPT / LEADS adapters (`baselines/`) | HADAPT's detector, LEADS's C++ engine | skipped without HADAPT / LEADS; on StreamSpot ALL seed 0, scores within 5e-7 of HADAPT's pipeline and LEADS embeddings within 1e-13 of `leads-core` |

### 2. Cost of the incremental Hungarian

Four exact ways of keeping $`d_B(G_t, P)`$ up to date while a StreamSpot graph (Gmail, graph 150) grows edge by
edge, against a complete prototype (graph 101: 6,732 vertices, 313 branch classes) (`scripts/bench_incremental.py`,
`results/bench/`). All four give the same value at every checkpoint.

| method | time for | G with 1,000 edges | G with 4,000 edges | G with 20,000 edges |
|---|---|---|---|---|
| vertex level, Hungarian from scratch (scipy LSAP) | one solve | 33.16 s | 33.25 s | - |
| vertex level, incremental + dynamic Hungarian | one edge | 35.1 ms | 54.7 ms | - |
| branch classes, from scratch (POT network simplex) | one solve | - | 1.8 ms | 11.5 ms |
| branch classes, ISGAD (this repository) | one edge | 2.4 µs | 2.1 µs | 2.4 µs |

Vertex-level matrices have $`N = |V_G| + |V_P|`$ = 7,290 to 8,889 rows (run up to 4,000 edges of G); the class
problem has 23 to 287 rows for G. The first POT solve, which includes its start-up, is not shown.

![cost per edge](docs/bench_incremental.png)

On the complete StreamSpot stream (700 graphs, 92.6 M edges) against 10 prototypes, ISGAD processes 22,329 edges
per second per core, i.e. one exact update of 10 transportation problems in about 45 µs; 96 % of the
vertex moves are in-place row changes, 24 % of the updates are saturated rows (O(1)), and 12 % need a Hungarian
stage, which settles 7 columns on average ([results/engine_stats.json](results/engine_stats.json)). This answers the
argument of the LEADS paper that an incremental GED costs at least $`O(n^2)`$ per edge: on branch classes, the dynamic
Hungarian update costs $O(B)$ for most edges, with $B$ the number of branch classes of a prototype.

### 3. StreamSpot

**Protocol.** Splits and stream of HADAPT: for each sub-dataset (ALL: 5 benign activities; GFC: Gmail, video game,
CNN; YDC: YouTube, download, CNN; YDG: YouTube, download, Gmail), 25 % of the benign graphs of each activity for
training; the other benign graphs and the 200 attack graphs (drive-by download, Java) for testing; all test graphs
evolve simultaneously (one stream, edges interleaved at random), snapshot every 10,000 edges. Splits 0-4 for ALL,
0-2 for the other sub-datasets. Three views of the results:

* *static*: complete test graphs (the setting of most papers; saturated on StreamSpot);
* *prefix-matched* (columns AUC@q): AUC when every test graph is truncated to the same q edges, so that size cannot
  separate the classes (q are stages of the grid; the shortest attack graph has 24,018 edges);
* *streaming*: the HADAPT replay; besides the mean AUC over snapshots, the AUC and FPR **before the first attack
  graph is complete** (afterwards the attacks, which end first, are mostly smaller than the benign graphs: the
  *edge count* detector, which only counts edges and learns nothing, reaches a mean stream AUC of 0.84-0.90), the
  fraction of attacks detected, the delay (per-split median number of edges of an attack graph seen before its
  first alarm, mean over splits), and the fraction of benign graphs that raise an alarm at least once.

**Methods.** ISGAD (normalised $`d_B`$ and residuals to 10 prototypes, stage-wise LOF, k = 5), the same detector on
other representations — branch-class histogram distance to the same prototypes *without assignment*, the LEADS
embedding (prototypes from LEADS's engine), trivial features (sizes, distinct-edge ratio, type histograms), sizes
plus number of branch classes — and the original HADAPT (with and without training prefixes) and LEADS detectors,
run from their reference implementations on the same graph states. Mean ± standard deviation over the splits.

*streamspot ALL — static*

| method | seeds | static AUC | static FPR | static FNR | AUC@4.9k | AUC@9.7k | AUC@13.8k | AUC@19.5k |
|---|---|---|---|---|---|---|---|---|
| **ISGAD** | 5 | 1.000 ± 0.000 | 0.008 ± 0.007 | 0.000 ± 0.000 | 0.748 ± 0.003 | 0.752 ± 0.016 | 0.740 ± 0.016 | 0.999 ± 0.001 |
| no assignment (same prototypes) | 5 | 0.998 ± 0.001 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.627 ± 0.051 | 0.567 ± 0.038 | 0.599 ± 0.016 | 0.997 ± 0.004 |
| LEADS embedding | 5 | 1.000 ± 0.000 | 0.006 ± 0.003 | 0.000 ± 0.000 | 0.608 ± 0.155 | 0.732 ± 0.045 | 0.730 ± 0.025 | 1.000 ± 0.001 |
| trivial features | 5 | 0.999 ± 0.001 | 0.009 ± 0.006 | 0.017 ± 0.032 | 0.697 ± 0.002 | 0.742 ± 0.010 | 0.725 ± 0.009 | 0.996 ± 0.002 |
| sizes + #branch classes | 5 | 0.996 ± 0.002 | 0.006 ± 0.005 | 0.127 ± 0.088 | 0.762 ± 0.003 | 0.623 ± 0.022 | 0.721 ± 0.013 | 0.866 ± 0.026 |
| HADAPT (original) | 5 | 1.000 ± 0.000 | 0.001 ± 0.001 | 0.000 ± 0.000 | 0.488 ± 0.192 | 0.576 ± 0.088 | 0.567 ± 0.079 | 0.962 ± 0.015 |
| HADAPT + training prefixes | 5 | 1.000 ± 0.000 | 0.001 ± 0.001 | 0.130 ± 0.105 | 0.624 ± 0.118 | 0.720 ± 0.028 | 0.730 ± 0.031 | 0.984 ± 0.006 |
| LEADS (original) | 5 | 0.995 ± 0.006 | 0.006 ± 0.007 | 0.017 ± 0.034 | 0.627 ± 0.089 | 0.275 ± 0.009 | 0.593 ± 0.007 | 1.000 ± 0.000 |

*streamspot ALL — stream*

| method | seeds | stream AUC | pre-completion AUC | pre-completion FPR | attacks detected | delay (edges) | benign ever alarmed |
|---|---|---|---|---|---|---|---|
| **ISGAD** | 5 | 0.942 ± 0.005 | 0.737 ± 0.005 | 0.007 ± 0.005 | 1.000 ± 0.000 | 9,688 | 0.140 ± 0.027 |
| no assignment (same prototypes) | 5 | 0.810 ± 0.036 | 0.663 ± 0.012 | 0.001 ± 0.001 | 0.730 ± 0.159 | 10,599 | 0.017 ± 0.011 |
| LEADS embedding | 5 | 0.948 ± 0.002 | 0.739 ± 0.007 | 0.010 ± 0.005 | 1.000 ± 0.000 | 6,947 | 0.131 ± 0.038 |
| trivial features | 5 | 0.928 ± 0.006 | 0.716 ± 0.011 | 0.009 ± 0.002 | 1.000 ± 0.000 | 8,952 | 0.128 ± 0.027 |
| sizes + #branch classes | 5 | 0.915 ± 0.009 | 0.703 ± 0.007 | 0.007 ± 0.003 | 0.997 ± 0.006 | 9,944 | 0.133 ± 0.049 |
| HADAPT (original) | 5 | 0.925 ± 0.003 | 0.642 ± 0.016 | 0.999 ± 0.001 | 1.000 ± 0.000 | 17 | 1.000 ± 0.000 |
| HADAPT + training prefixes | 5 | 0.947 ± 0.003 | 0.742 ± 0.016 | 0.903 ± 0.045 | 1.000 ± 0.000 | 17 | 1.000 ± 0.000 |
| LEADS (original) | 5 | 0.910 ± 0.004 | 0.626 ± 0.008 | 1.000 ± 0.000 | 1.000 ± 0.000 | 17 | 1.000 ± 0.000 |
| edge count | 5 | 0.883 ± 0.006 | 0.496 ± 0.023 | 0.000 ± 0.000 | 0.000 ± 0.000 | - | 0.000 ± 0.000 |

*streamspot GFC — static*

| method | seeds | static AUC | static FPR | static FNR | AUC@4.9k | AUC@9.7k | AUC@13.8k | AUC@19.5k |
|---|---|---|---|---|---|---|---|---|
| **ISGAD** | 3 | 0.998 ± 0.002 | 0.028 ± 0.015 | 0.000 ± 0.000 | 0.750 ± 0.000 | 0.726 ± 0.006 | 0.752 ± 0.013 | 0.998 ± 0.000 |
| no assignment (same prototypes) | 3 | 0.994 ± 0.002 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.557 ± 0.080 | 0.518 ± 0.044 | 0.598 ± 0.025 | 0.995 ± 0.001 |
| LEADS embedding | 3 | 0.999 ± 0.001 | 0.027 ± 0.019 | 0.028 ± 0.040 | 0.917 ± 0.118 | 0.907 ± 0.007 | 0.781 ± 0.014 | 0.997 ± 0.002 |
| trivial features | 3 | 0.994 ± 0.006 | 0.046 ± 0.011 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.808 ± 0.004 | 0.746 ± 0.001 | 0.988 ± 0.007 |
| sizes + #branch classes | 3 | 0.987 ± 0.004 | 0.043 ± 0.016 | 0.080 ± 0.071 | 0.800 ± 0.000 | 0.635 ± 0.018 | 0.729 ± 0.013 | 0.997 ± 0.003 |
| HADAPT (original) | 3 | 1.000 ± 0.000 | 0.003 ± 0.002 | 0.000 ± 0.000 | 0.559 ± 0.077 | 0.583 ± 0.015 | 0.529 ± 0.071 | 0.958 ± 0.025 |
| HADAPT + training prefixes | 3 | 0.999 ± 0.001 | 0.000 ± 0.000 | 0.778 ± 0.159 | 0.681 ± 0.202 | 0.689 ± 0.053 | 0.752 ± 0.021 | 0.993 ± 0.007 |
| LEADS (original) | 3 | 0.999 ± 0.001 | 0.024 ± 0.014 | 0.038 ± 0.054 | 0.833 ± 0.004 | 0.228 ± 0.002 | 0.538 ± 0.004 | 1.000 ± 0.000 |

*streamspot GFC — stream*

| method | seeds | stream AUC | pre-completion AUC | pre-completion FPR | attacks detected | delay (edges) | benign ever alarmed |
|---|---|---|---|---|---|---|---|
| **ISGAD** | 3 | 0.784 ± 0.109 | 0.785 ± 0.005 | 0.010 ± 0.002 | 1.000 ± 0.000 | 2,670 | 0.154 ± 0.026 |
| no assignment (same prototypes) | 3 | 0.872 ± 0.024 | 0.673 ± 0.005 | 0.002 ± 0.001 | 0.992 ± 0.012 | 3,604 | 0.013 ± 0.007 |
| LEADS embedding | 3 | 0.966 ± 0.002 | 0.870 ± 0.008 | 0.018 ± 0.005 | 1.000 ± 0.000 | 2,670 | 0.204 ± 0.035 |
| trivial features | 3 | 0.890 ± 0.025 | 0.836 ± 0.001 | 0.014 ± 0.001 | 1.000 ± 0.000 | 2,670 | 0.172 ± 0.012 |
| sizes + #branch classes | 3 | 0.921 ± 0.009 | 0.771 ± 0.009 | 0.010 ± 0.003 | 1.000 ± 0.000 | 2,670 | 0.139 ± 0.037 |
| HADAPT (original) | 3 | 0.895 ± 0.010 | 0.620 ± 0.048 | 0.997 ± 0.003 | 1.000 ± 0.000 | 23 | 1.000 ± 0.000 |
| HADAPT + training prefixes | 3 | 0.935 ± 0.007 | 0.769 ± 0.026 | 0.686 ± 0.009 | 1.000 ± 0.000 | 23 | 1.000 ± 0.000 |
| LEADS (original) | 3 | 0.890 ± 0.003 | 0.629 ± 0.006 | 1.000 ± 0.000 | 1.000 ± 0.000 | 23 | 1.000 ± 0.000 |
| edge count | 3 | 0.841 ± 0.007 | 0.490 ± 0.017 | 0.000 ± 0.000 | 0.000 ± 0.000 | - | 0.000 ± 0.000 |

*streamspot YDC — static*

| method | seeds | static AUC | static FPR | static FNR | AUC@4.9k | AUC@9.7k | AUC@13.8k | AUC@19.5k |
|---|---|---|---|---|---|---|---|---|
| **ISGAD** | 3 | 1.000 ± 0.000 | 0.004 ± 0.004 | 0.000 ± 0.000 | 0.750 ± 0.000 | 0.757 ± 0.013 | 0.753 ± 0.007 | 0.932 ± 0.008 |
| no assignment (same prototypes) | 3 | 0.965 ± 0.029 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.395 ± 0.147 | 0.493 ± 0.020 | 0.586 ± 0.033 | 0.989 ± 0.007 |
| LEADS embedding | 3 | 1.000 ± 0.000 | 0.003 ± 0.004 | 0.000 ± 0.000 | 0.720 ± 0.034 | 0.708 ± 0.010 | 0.736 ± 0.004 | 1.000 ± 0.000 |
| trivial features | 3 | 1.000 ± 0.000 | 0.015 ± 0.013 | 0.000 ± 0.000 | 0.724 ± 0.002 | 0.719 ± 0.012 | 0.712 ± 0.002 | 0.999 ± 0.001 |
| sizes + #branch classes | 3 | 1.000 ± 0.000 | 0.004 ± 0.004 | 0.000 ± 0.000 | 0.737 ± 0.002 | 0.577 ± 0.037 | 0.695 ± 0.030 | 0.869 ± 0.031 |
| HADAPT (original) | 3 | 1.000 ± 0.000 | 0.015 ± 0.004 | 0.000 ± 0.000 | 0.559 ± 0.063 | 0.505 ± 0.068 | 0.430 ± 0.092 | 0.768 ± 0.087 |
| HADAPT + training prefixes | 3 | 1.000 ± 0.000 | 0.001 ± 0.002 | 0.000 ± 0.000 | 0.685 ± 0.100 | 0.661 ± 0.017 | 0.717 ± 0.005 | 0.984 ± 0.004 |
| LEADS (original) | 3 | 1.000 ± 0.000 | 0.003 ± 0.002 | 0.000 ± 0.000 | 0.469 ± 0.071 | 0.250 ± 0.010 | 0.638 ± 0.017 | 1.000 ± 0.000 |

*streamspot YDC — stream*

| method | seeds | stream AUC | pre-completion AUC | pre-completion FPR | attacks detected | delay (edges) | benign ever alarmed |
|---|---|---|---|---|---|---|---|
| **ISGAD** | 3 | 0.942 ± 0.004 | 0.736 ± 0.004 | 0.013 ± 0.003 | 0.828 ± 0.214 | 4,118 | 0.173 ± 0.022 |
| no assignment (same prototypes) | 3 | 0.822 ± 0.057 | 0.617 ± 0.010 | 0.001 ± 0.002 | 0.585 ± 0.103 | 4,111 | 0.025 ± 0.009 |
| LEADS embedding | 3 | 0.952 ± 0.002 | 0.731 ± 0.016 | 0.014 ± 0.002 | 1.000 ± 0.000 | 7,614 | 0.210 ± 0.008 |
| trivial features | 3 | 0.927 ± 0.008 | 0.723 ± 0.001 | 0.013 ± 0.003 | 1.000 ± 0.000 | 7,612 | 0.187 ± 0.029 |
| sizes + #branch classes | 3 | 0.932 ± 0.009 | 0.692 ± 0.009 | 0.010 ± 0.003 | 0.995 ± 0.007 | 13,250 | 0.175 ± 0.070 |
| HADAPT (original) | 3 | 0.918 ± 0.006 | 0.552 ± 0.029 | 1.000 ± 0.000 | 1.000 ± 0.000 | 23 | 1.000 ± 0.000 |
| HADAPT + training prefixes | 3 | 0.951 ± 0.003 | 0.723 ± 0.012 | 0.995 ± 0.006 | 1.000 ± 0.000 | 23 | 1.000 ± 0.000 |
| LEADS (original) | 3 | 0.919 ± 0.002 | 0.616 ± 0.005 | 1.000 ± 0.000 | 1.000 ± 0.000 | 23 | 1.000 ± 0.000 |
| edge count | 3 | 0.903 ± 0.003 | 0.509 ± 0.013 | 0.000 ± 0.000 | 0.000 ± 0.000 | - | 0.000 ± 0.000 |

*streamspot YDG — static*

| method | seeds | static AUC | static FPR | static FNR | AUC@4.9k | AUC@9.7k | AUC@13.8k | AUC@19.5k |
|---|---|---|---|---|---|---|---|---|
| **ISGAD** | 3 | 1.000 ± 0.000 | 0.022 ± 0.022 | 0.000 ± 0.000 | 0.753 ± 0.002 | 0.756 ± 0.015 | 0.741 ± 0.006 | 0.998 ± 0.000 |
| no assignment (same prototypes) | 3 | 0.995 ± 0.003 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.477 ± 0.013 | 0.486 ± 0.076 | 0.604 ± 0.005 | 0.991 ± 0.006 |
| LEADS embedding | 3 | 0.999 ± 0.001 | 0.018 ± 0.025 | 0.047 ± 0.044 | 0.758 ± 0.084 | 0.721 ± 0.009 | 0.728 ± 0.005 | 0.998 ± 0.000 |
| trivial features | 3 | 1.000 ± 0.001 | 0.037 ± 0.027 | 0.000 ± 0.000 | 0.716 ± 0.001 | 0.712 ± 0.003 | 0.714 ± 0.001 | 0.996 ± 0.000 |
| sizes + #branch classes | 3 | 0.995 ± 0.004 | 0.033 ± 0.027 | 0.112 ± 0.052 | 0.737 ± 0.002 | 0.593 ± 0.020 | 0.698 ± 0.026 | 0.883 ± 0.032 |
| HADAPT (original) | 3 | 1.000 ± 0.000 | 0.006 ± 0.002 | 0.000 ± 0.000 | 0.398 ± 0.049 | 0.515 ± 0.041 | 0.536 ± 0.024 | 0.887 ± 0.026 |
| HADAPT + training prefixes | 3 | 0.998 ± 0.001 | 0.000 ± 0.000 | 0.685 ± 0.214 | 0.576 ± 0.117 | 0.713 ± 0.015 | 0.712 ± 0.030 | 0.986 ± 0.013 |
| LEADS (original) | 3 | 0.994 ± 0.007 | 0.064 ± 0.024 | 0.000 ± 0.000 | 0.463 ± 0.059 | 0.264 ± 0.005 | 0.604 ± 0.003 | 0.999 ± 0.001 |

*streamspot YDG — stream*

| method | seeds | stream AUC | pre-completion AUC | pre-completion FPR | attacks detected | delay (edges) | benign ever alarmed |
|---|---|---|---|---|---|---|---|
| **ISGAD** | 3 | 0.935 ± 0.000 | 0.748 ± 0.000 | 0.011 ± 0.002 | 1.000 ± 0.000 | 7,553 | 0.178 ± 0.020 |
| no assignment (same prototypes) | 3 | 0.816 ± 0.027 | 0.629 ± 0.023 | 0.002 ± 0.000 | 0.673 ± 0.123 | 9,240 | 0.019 ± 0.004 |
| LEADS embedding | 3 | 0.930 ± 0.003 | 0.742 ± 0.005 | 0.019 ± 0.011 | 1.000 ± 0.000 | 8,281 | 0.210 ± 0.080 |
| trivial features | 3 | 0.929 ± 0.002 | 0.726 ± 0.008 | 0.014 ± 0.006 | 1.000 ± 0.000 | 7,608 | 0.178 ± 0.044 |
| sizes + #branch classes | 3 | 0.904 ± 0.005 | 0.687 ± 0.004 | 0.014 ± 0.003 | 1.000 ± 0.000 | 9,204 | 0.184 ± 0.033 |
| HADAPT (original) | 3 | 0.888 ± 0.009 | 0.584 ± 0.031 | 1.000 ± 0.000 | 1.000 ± 0.000 | 23 | 1.000 ± 0.000 |
| HADAPT + training prefixes | 3 | 0.933 ± 0.009 | 0.739 ± 0.033 | 0.695 ± 0.004 | 1.000 ± 0.000 | 23 | 1.000 ± 0.000 |
| LEADS (original) | 3 | 0.877 ± 0.002 | 0.612 ± 0.004 | 1.000 ± 0.000 | 1.000 ± 0.000 | 23 | 1.000 ± 0.000 |
| edge count | 3 | 0.846 ± 0.005 | 0.490 ± 0.017 | 0.000 ± 0.000 | 0.000 ± 0.000 | - | 0.000 ± 0.000 |

![prefix-matched AUC](docs/prefix_auc_ALL.png)

**Findings.**

* **Static evaluation is saturated**: every method reaches a static AUC of 0.97-1.00 on complete graphs (the
  branch histogram without assignment 0.965 on YDC), and so does the edge count alone (0.99-1.00).
* **On equal-size prefixes** of 9,742 and 13,777 edges, ISGAD reaches 0.73-0.76 on every sub-dataset, above sizes +
  branch classes (0.58-0.73), the branch histogram without assignment (0.49-0.60) and the original HADAPT
  (0.43-0.58) and LEADS (0.23-0.64) detectors, and on par with HADAPT trained on prefixes (0.66-0.75), trivial
  features (0.71-0.81) and the LEADS embedding (0.71-0.91) used with the same detector. The curve is not monotone:
  between ~5,800 and ~6,900 edges ISGAD drops to 0.59-0.67 on ALL, YDC and YDG, below sizes + branch classes
  (0.65-0.85). The first ~900 edges of all StreamSpot graphs are identical, and up to ~3,500 edges each attack
  campaign's prefixes coincide with those of some benign activity, so every method is at or below 0.5 there (figure
  above).
* **Before the first attack graph is complete**, ISGAD has an AUC of 0.74-0.79 at a false-positive rate of
  0.7-1.3 %, detects every attack graph of ALL, GFC and YDG (83 % on YDC, where one split misses a whole campaign:
  52 %) after a mean per-split median of 2,700-9,700 of their edges, and 14-18 % of the benign graphs raise an alarm
  at some point of the stream. The original HADAPT and LEADS detectors, trained on complete graphs, flag 99.7-100 %
  of the partial benign graphs before completion (HADAPT retrained on prefixes: 69-99.5 %): their high
  stream-averaged AUC comes from the end of the stream.
* **The stage-conditional detector does most of the work**: with it, trivial features and the LEADS embedding are
  as good as ISGAD on StreamSpot (better on GFC). The GED representation brings a clear gain over the branch
  histogram without assignment.

**Ablations (ALL, 5 splits).** Normalised distances (`norm`), size residuals (`resid`) or both, and four detectors
on the same stage-wise protocol. The residuals carry most of the prefix-matched signal; the 1-NN distance is as good
as or better than LOF (k = 5) on prefixes and before completion, with a slightly lower static AUC (LOF is kept
because its incremental version stays exact under updates); Isolation Forest misses attack graphs at the 1 %
threshold.

| method | seeds | static AUC | AUC@4.9k | AUC@9.7k | AUC@13.8k | AUC@19.5k | pre-completion AUC | pre-completion FPR | attacks detected | benign ever alarmed |
|---|---|---|---|---|---|---|---|---|---|---|
| norm / lof_k5 | 5 | 1.000 ± 0.000 | 0.458 ± 0.083 | 0.614 ± 0.037 | 0.733 ± 0.012 | 0.999 ± 0.001 | 0.668 ± 0.014 | 0.006 ± 0.004 | 1.000 ± 0.000 | 0.134 ± 0.023 |
| norm / lof_k10 | 5 | 0.991 ± 0.010 | 0.458 ± 0.083 | 0.645 ± 0.032 | 0.723 ± 0.016 | 0.999 ± 0.001 | 0.667 ± 0.006 | 0.008 ± 0.004 | 1.000 ± 0.000 | 0.146 ± 0.020 |
| norm / knn_k1 | 5 | 0.991 ± 0.002 | 0.750 ± 0.000 | 0.727 ± 0.009 | 0.749 ± 0.014 | 0.999 ± 0.001 | 0.751 ± 0.001 | 0.008 ± 0.004 | 0.997 ± 0.004 | 0.113 ± 0.023 |
| norm / iforest | 5 | 0.973 ± 0.018 | 0.546 ± 0.103 | 0.720 ± 0.011 | 0.731 ± 0.007 | 0.960 ± 0.020 | 0.762 ± 0.004 | 0.008 ± 0.003 | 0.736 ± 0.269 | 0.098 ± 0.032 |
| resid / lof_k5 | 5 | 0.997 ± 0.003 | 0.750 ± 0.000 | 0.761 ± 0.021 | 0.746 ± 0.013 | 0.999 ± 0.001 | 0.740 ± 0.003 | 0.007 ± 0.005 | 0.999 ± 0.002 | 0.140 ± 0.026 |
| resid / lof_k10 | 5 | 0.993 ± 0.007 | 0.750 ± 0.000 | 0.745 ± 0.015 | 0.761 ± 0.011 | 0.999 ± 0.001 | 0.751 ± 0.003 | 0.008 ± 0.004 | 1.000 ± 0.000 | 0.147 ± 0.016 |
| resid / knn_k1 | 5 | 0.992 ± 0.005 | 0.750 ± 0.000 | 0.773 ± 0.007 | 0.774 ± 0.014 | 0.999 ± 0.001 | 0.762 ± 0.002 | 0.008 ± 0.006 | 0.999 ± 0.002 | 0.096 ± 0.036 |
| resid / iforest | 5 | 0.958 ± 0.019 | 0.413 ± 0.008 | 0.820 ± 0.011 | 0.793 ± 0.010 | 0.952 ± 0.028 | 0.716 ± 0.008 | 0.005 ± 0.005 | 0.615 ± 0.181 | 0.068 ± 0.025 |
| both / lof_k5 | 5 | 1.000 ± 0.000 | 0.748 ± 0.003 | 0.752 ± 0.016 | 0.740 ± 0.016 | 0.999 ± 0.001 | 0.737 ± 0.005 | 0.007 ± 0.005 | 1.000 ± 0.000 | 0.140 ± 0.027 |
| both / lof_k10 | 5 | 0.991 ± 0.012 | 0.748 ± 0.003 | 0.751 ± 0.010 | 0.757 ± 0.013 | 0.999 ± 0.001 | 0.746 ± 0.002 | 0.008 ± 0.005 | 1.000 ± 0.000 | 0.155 ± 0.024 |
| both / knn_k1 | 5 | 0.991 ± 0.003 | 0.752 ± 0.078 | 0.764 ± 0.011 | 0.766 ± 0.011 | 0.999 ± 0.001 | 0.764 ± 0.003 | 0.008 ± 0.006 | 0.999 ± 0.002 | 0.106 ± 0.037 |
| both / iforest | 5 | 0.991 ± 0.009 | 0.646 ± 0.068 | 0.784 ± 0.010 | 0.761 ± 0.008 | 0.989 ± 0.012 | 0.772 ± 0.007 | 0.009 ± 0.004 | 0.759 ± 0.140 | 0.114 ± 0.040 |
| no assignment / lof_k5 | 5 | 0.998 ± 0.001 | 0.627 ± 0.051 | 0.567 ± 0.038 | 0.599 ± 0.016 | 0.997 ± 0.004 | 0.663 ± 0.012 | 0.001 ± 0.001 | 0.730 ± 0.159 | 0.017 ± 0.011 |
| no assignment / lof_k10 | 5 | 0.997 ± 0.002 | 0.627 ± 0.051 | 0.597 ± 0.031 | 0.621 ± 0.029 | 0.995 ± 0.005 | 0.652 ± 0.013 | 0.001 ± 0.001 | 0.710 ± 0.128 | 0.028 ± 0.021 |
| no assignment / knn_k1 | 5 | 1.000 ± 0.001 | 0.749 ± 0.001 | 0.567 ± 0.037 | 0.599 ± 0.031 | 0.999 ± 0.001 | 0.670 ± 0.014 | 0.002 ± 0.002 | 0.817 ± 0.145 | 0.018 ± 0.017 |

**Simple graphs (ALL, 3 splits).** The same experiment after collapsing parallel edges with the same type
(`run_streamspot.py --simple`; the LEADS embedding and the original detectors were not run in this setting): the
attack graphs no longer differ by their ratio of repeated edges. ISGAD keeps a static AUC of 0.98 where trivial
features and sizes drop to 0.75-0.78, but misses 74 % of the complete attack graphs at the 1 % threshold, and in the
stream it is on par with trivial features (pre-completion AUC 0.737 vs 0.739).

| method | seeds | static AUC | static FNR | AUC@4.9k | stream AUC | pre-completion AUC | pre-completion FPR | attacks detected | benign ever alarmed |
|---|---|---|---|---|---|---|---|---|---|
| **ISGAD** | 3 | 0.983 ± 0.016 | 0.743 ± 0.283 | 0.755 ± 0.015 | 0.800 ± 0.009 | 0.737 ± 0.004 | 0.005 ± 0.002 | 1.000 ± 0.000 | 0.048 ± 0.020 |
| no assignment | 3 | 0.893 ± 0.014 | 1.000 ± 0.000 | 0.452 ± 0.038 | 0.772 ± 0.003 | 0.710 ± 0.001 | 0.002 ± 0.001 | 0.510 ± 0.000 | 0.013 ± 0.004 |
| trivial features | 3 | 0.779 ± 0.151 | 0.508 ± 0.012 | 0.712 ± 0.042 | 0.805 ± 0.003 | 0.739 ± 0.002 | 0.003 ± 0.001 | 1.000 ± 0.000 | 0.032 ± 0.008 |
| sizes + #branch classes | 3 | 0.754 ± 0.167 | 0.530 ± 0.042 | 0.505 ± 0.004 | 0.769 ± 0.006 | 0.698 ± 0.003 | 0.005 ± 0.000 | 0.995 ± 0.007 | 0.035 ± 0.008 |

### 4. Mimicry attacks

The evasion graphs of Goyal et al. (NDSS 2023) hide each drive-by-download attack inside the largest benign CNN
graph of the training set (graph 574): every evasion graph is graph 574 for its first 716,176 edges, followed by the
~28,000 edges of one drive-by graph, so detection is only possible at the very end of the stream. Fixed split of
the paper: training on CNN graphs 500-574, testing on CNN graphs 575-599 and the 100 evasion graphs (or, for
comparison, the 100 original drive-by graphs). On complete graphs (scores against the complete training graphs,
flags at the 1 % threshold), ISGAD and the feature baselines rank all evasion graphs above the 25 benign test graphs
(AUC 1.000; HADAPT and LEADS 0.88), but this ranking is driven by size: the evasion graphs are larger than every
benign graph. At the threshold, only the size-driven baselines flag them; ISGAD, the LEADS embedding and the
original HADAPT and LEADS detectors flag none, while they flag all the original drive-by graphs. The mimicry attack
defeats ISGAD as well: the attack is about 4 % of the edges of a graph that is otherwise a benign training graph.

| method | AUC (evasion vs benign) | evasion graphs flagged | AUC (drive-by vs benign) | drive-by graphs flagged | benign test graphs flagged |
|---|---|---|---|---|---|
| **ISGAD** | 1.000 | 0.00 | 1.000 | 1.00 | 0.00 |
| no assignment (same prototypes) | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| LEADS embedding | 1.000 | 0.00 | 1.000 | 1.00 | 0.00 |
| trivial features | 1.000 | 0.95 | 1.000 | 1.00 | 0.00 |
| sizes + #branch classes | 1.000 | 1.00 | 1.000 | 1.00 | 0.00 |
| HADAPT (original) | 0.880 | 0.00 | 1.000 | 1.00 | 0.04 |
| HADAPT + training prefixes | 0.880 | 0.00 | 1.000 | 1.00 | 0.04 |
| LEADS (original) | 0.880 | 0.00 | 1.000 | 1.00 | 0.00 |

### 5. Incremental LOF

**Benign drift with verified updates** (`scripts/run_ilof.py drift`). Training on GFC only (ISGAD representation,
k = 5); the test stream also contains every YouTube and download graph, activities never seen in training, plus the
200 attacks; graphs arrive in groups of 50 (LEADS protocol). *frozen*: training references only; *ILOF*: every
benign test graph is verified when it ends and its states are inserted into the stage databases; *batch rebuild*:
the same verified graphs, databases rebuilt from scratch every 200 snapshots (2 M edges). The stage thresholds are
the out-of-fold quantiles of the training states and stay fixed. Metrics on the graphs that are still growing
(complete benign graphs are verified and no longer scored), mean over snapshots; splits 0-2.

| references | splits | FPR known activities | FPR new activities | FPR new, last third | FNR | AUC | attacks detected | new-activity graphs ever alarmed | update time (s) |
|---|---|---|---|---|---|---|---|---|---|
| frozen (training only) | 3 | 0.014 ± 0.002 | 0.379 ± 0.178 | 0.380 ± 0.191 | 0.549 ± 0.066 | 0.723 ± 0.005 | 1.000 ± 0.000 | 1.000 ± 0.000 | - |
| ILOF (verified graphs inserted) | 3 | 0.021 ± 0.003 | 0.031 ± 0.008 | 0.005 ± 0.000 | 0.547 ± 0.048 | 0.786 ± 0.007 | 1.000 ± 0.000 | 0.475 ± 0.023 | 3.1 ± 0.2 |
| batch rebuild every 200 snapshots | 3 | 0.021 ± 0.003 | 0.036 ± 0.013 | 0.005 ± 0.000 | 0.546 ± 0.047 | 0.786 ± 0.007 | 1.000 ± 0.000 | 0.487 ± 0.029 | 11.4 ± 0.4 |

Rebuilding the databases from scratch (batch) after every verification event instead of the ILOF insertions: 114.6 ± 3.5 s for 399 ± 3 events.

The verified references bring the false-positive rate on the new activities from 0.38 to
0.031 (0.005 in the last third of the stream) and the AUC from
0.72 to 0.79, at the price of a slightly higher false-positive rate on the
known activities (0.014 to 0.021), with the same per-snapshot miss
rate, and every attack graph is still detected before it ends. ILOF keeps the LOF of every database exact after each
of the ~400 verifications for 3.1 s in total; rebuilding the databases in batch after
each verification costs 115 s, and a batch rebuild every 200 snapshots
11 s with references that lag behind. Updating the references with fixed
thresholds has a cost: the scores of the growing graphs move whenever the databases change, and
84% of the known-activity graphs raise an alarm at
least once (15% with frozen references, while
48% of the new-activity graphs do, against 100 %);
recalibrating the thresholds after updates is left to future work.

**Unsupervised streams** (`scripts/run_ilof.py unsup`). No training graphs: benign graphs of the 5 activities with a
fraction of attack graphs (both campaigns, in equal numbers), arriving in groups of 50; every graph state is
inserted into the database of its stage when it is reached and scored by its own LOF, kept exact by ILOF while the
stream goes on. The only use of labels is the choice of the 10 GED prototypes among benign graphs. *At completion*:
the score of each graph when its last edge arrives (online); *at the end*: its score at the end of the stream, once
all later states are known (retrospective).

| attacks | representation | k | splits | AUC at completion (online) | AP at completion | AUC at the end (retrospective) | ILOF time (s) |
|---|---|---|---|---|---|---|---|
| 2% | ISGAD | 10 | 3 | 0.967 ± 0.019 | 0.605 ± 0.108 | 0.956 ± 0.057 | 2.5 ± 0.3 |
| 2% | ISGAD | 20 | 3 | 0.958 ± 0.019 | 0.614 ± 0.118 | 0.989 ± 0.010 | 4.4 ± 0.4 |
| 2% | ISGAD | 50 | 3 | 0.854 ± 0.030 | 0.286 ± 0.119 | 0.993 ± 0.006 | 10.8 ± 1.1 |
| 2% | sizes + #branch classes | 10 | 3 | 0.933 ± 0.018 | 0.460 ± 0.048 | 0.943 ± 0.022 | 1.5 ± 0.1 |
| 2% | sizes + #branch classes | 20 | 3 | 0.921 ± 0.041 | 0.451 ± 0.161 | 0.964 ± 0.017 | 2.7 ± 0.3 |
| 2% | sizes + #branch classes | 50 | 3 | 0.808 ± 0.025 | 0.145 ± 0.050 | 0.952 ± 0.013 | 6.8 ± 0.7 |
| 2% | trivial features | 10 | 3 | 0.956 ± 0.033 | 0.580 ± 0.212 | 0.979 ± 0.007 | 2.7 ± 0.3 |
| 2% | trivial features | 20 | 3 | 0.948 ± 0.018 | 0.501 ± 0.182 | 0.956 ± 0.020 | 4.8 ± 0.5 |
| 2% | trivial features | 50 | 3 | 0.868 ± 0.053 | 0.107 ± 0.010 | 0.967 ± 0.015 | 11.1 ± 1.0 |
| 5% | ISGAD | 10 | 3 | 0.739 ± 0.077 | 0.268 ± 0.050 | 0.387 ± 0.004 | 2.5 ± 0.2 |
| 5% | ISGAD | 20 | 3 | 0.888 ± 0.047 | 0.376 ± 0.033 | 0.930 ± 0.050 | 4.5 ± 0.4 |
| 5% | ISGAD | 50 | 3 | 0.791 ± 0.046 | 0.251 ± 0.124 | 0.989 ± 0.007 | 11.0 ± 1.0 |
| 5% | sizes + #branch classes | 10 | 3 | 0.794 ± 0.033 | 0.252 ± 0.022 | 0.414 ± 0.027 | 1.5 ± 0.1 |
| 5% | sizes + #branch classes | 20 | 3 | 0.896 ± 0.009 | 0.364 ± 0.027 | 0.944 ± 0.010 | 2.7 ± 0.2 |
| 5% | sizes + #branch classes | 50 | 3 | 0.818 ± 0.016 | 0.209 ± 0.049 | 0.959 ± 0.001 | 7.4 ± 0.8 |
| 5% | trivial features | 10 | 3 | 0.763 ± 0.010 | 0.399 ± 0.074 | 0.423 ± 0.033 | 3.1 ± 0.4 |
| 5% | trivial features | 20 | 3 | 0.903 ± 0.012 | 0.480 ± 0.125 | 0.925 ± 0.013 | 5.3 ± 0.6 |
| 5% | trivial features | 50 | 3 | 0.832 ± 0.027 | 0.200 ± 0.011 | 0.958 ± 0.009 | 12.5 ± 1.6 |
| 10% | ISGAD | 10 | 3 | 0.608 ± 0.006 | 0.198 ± 0.018 | 0.484 ± 0.010 | 2.8 ± 0.3 |
| 10% | ISGAD | 20 | 3 | 0.718 ± 0.029 | 0.288 ± 0.025 | 0.443 ± 0.005 | 5.0 ± 0.7 |
| 10% | ISGAD | 50 | 3 | 0.781 ± 0.026 | 0.329 ± 0.020 | 0.956 ± 0.002 | 12.3 ± 1.5 |
| 10% | sizes + #branch classes | 10 | 3 | 0.589 ± 0.018 | 0.189 ± 0.034 | 0.492 ± 0.011 | 1.7 ± 0.2 |
| 10% | sizes + #branch classes | 20 | 3 | 0.744 ± 0.037 | 0.304 ± 0.053 | 0.424 ± 0.004 | 3.1 ± 0.4 |
| 10% | sizes + #branch classes | 50 | 3 | 0.825 ± 0.026 | 0.300 ± 0.036 | 0.940 ± 0.006 | 7.5 ± 0.8 |
| 10% | trivial features | 10 | 3 | 0.630 ± 0.033 | 0.300 ± 0.057 | 0.488 ± 0.004 | 3.1 ± 0.3 |
| 10% | trivial features | 20 | 3 | 0.747 ± 0.022 | 0.399 ± 0.075 | 0.475 ± 0.012 | 5.3 ± 0.6 |
| 10% | trivial features | 50 | 3 | 0.827 ± 0.050 | 0.321 ± 0.044 | 0.918 ± 0.009 | 12.3 ± 1.5 |

Scored when they end (online), the graphs are ranked with an AUC of 0.93-0.97 at 2 % of attacks with k = 10-20
(ISGAD 0.967 with k = 10, the best value of the table), 0.89-0.90 at 5 % with k = 20, and at most 0.78-0.83 at
10 % with k = 50, with a low average precision (0.2-0.6). The two attack campaigns are near-duplicate graphs (5, 13
and 28 graphs per campaign at 2, 5 and 10 % of attacks): at the end of the stream (retrospective scores), a campaign
is still an outlier only while it has fewer members than k (AUC 0.92-0.99), and it is masked otherwise (AUC
0.39-0.49). ISGAD is on par with sizes and trivial features in this setting. ILOF maintains the exact LOF of every
stored state through the 32,000-35,000 insertions of a stream in 2-13 s; recomputing the LOF of a stage database
from scratch takes 10-30 ms, i.e. several minutes if done after every insertion.

## Reproducing the experiments

Put the data in `data/` (see [data/README.md](data/README.md)); every script writes JSON files into `results/`.

```bash
# exactness and unit tests
python -m pytest -q
# cost of the four exact ways of maintaining d_B (vertex/scratch, vertex/dynamic, class/scratch, ISGAD)
python scripts/bench_incremental.py --graph 150 --prototype 101 --max-edges 20000 --max-vertex-n 9000 \
       --out results/bench/bench_incremental.json
# StreamSpot: ISGAD and the baselines (about 40 min per split of ALL on 16 cores)
python scripts/run_streamspot.py --subsets ALL --seeds 0 1 2 3 4 --out results/streamspot
python scripts/run_streamspot.py --subsets GFC YDC YDG --seeds 0 1 2 --out results/streamspot
python scripts/run_streamspot.py --subsets ALL GFC YDC YDG --seeds 0 1 2 3 4 --methods edgecount --out results/streamspot
# parallel edges collapsed (ablation)
python scripts/run_streamspot.py --subsets ALL --seeds 0 1 2 --simple --methods size trivial ged hist --out results/simple
# mimicry (evasion) attacks
python scripts/run_streamspot.py --dataset mimicry --attack evasion --out results/mimicry
python scripts/run_streamspot.py --dataset mimicry --attack drive-by-download --out results/mimicry
# incremental LOF: benign drift with verified updates, unsupervised streams
python scripts/run_ilof.py drift --seeds 0 1 2 --out results/ilof
python scripts/run_ilof.py unsup --rates 0.02 0.05 0.1 --ks 10 20 50 --seeds 0 1 2 --out results/ilof
# tables (every method and detector), README tables, engine statistics, figures
python scripts/make_tables.py results/streamspot --out results/streamspot/RESULTS.md
python scripts/readme_tables.py streamspot      # also: bench ablation simple mimicry drift unsup engine
python scripts/plot_results.py --bench results/bench/bench_incremental.json --streamspot results/streamspot --out docs
```

The result files keep every metric reported here and the score of every complete test graph; the per-snapshot
curves of the streaming replay are not versioned (re-run a split to get them).

## Repository layout

```text
src/isgad/
  assignment.py   Hungarian algorithm with duals, incremental assignment (Toroslu & Üçoluk),
                  dynamic Hungarian (Mills-Tettey et al.) - vertex level, numba
  branches.py     branches, branch costs, class transportation problem solved from scratch (POT)
  engine.py       incremental d_B on branch classes along an edge stream (numba jitclass)
  embed.py        prototype selection (class-wise spanning selection) and parallel trajectories
  ilof.py         incremental LOF (insertion, deletion, query), static LOF reference
  detectors.py    stage grid, stage-wise LOF / kNN / Isolation Forest with out-of-fold thresholds
  online.py       stage-wise incremental LOF databases that change along the stream
  features.py     ISGAD features and the size / trivial / no-assignment baselines
  evaluation.py   metrics: static, prefix-matched, streaming (HADAPT protocol + delay, pre-completion metrics)
  experiment.py   one split x one representation x detectors, three protocols
  data.py         edge streams (StreamSpot format), datasets; splits.py: HADAPT-compatible splits and layouts
  datasets/mimicry.py          NDSS 2023 evasion graphs
  baselines/hadapt_adapter.py  HADAPT (reference implementation) on the same graph states
  baselines/leads_adapter.py   LEADS (reference C++ engine for prototypes) on the same graph states
  baselines/edgecount.py       number of edges seen (learns nothing)
scripts/          bench_incremental.py, run_streamspot.py, run_ilof.py, make_tables.py, readme_tables.py,
                  plot_results.py
tests/            pytest suite (exactness of every algorithm against references)
docs/method.md    definitions, proofs, complexity
results/          JSON results and tables of the experiments above
```

## Limitations

* $`d_B`$ is a lower bound of the graph edit distance: it ignores how branches are wired together, so a rewiring
  that preserves every branch is invisible to it.
* StreamSpot is saturated for complete graphs (even the edge count reaches a static AUC of 0.99-1.00). The
  informative comparisons are the prefix-matched and pre-completion results, where all graphs have the same number
  of edges. The first ~900 edges of all StreamSpot graphs are identical, and up to ~3,500 edges attack prefixes
  coincide with benign ones. The 200 attack graphs are near-duplicates of two campaigns.
* On StreamSpot, the GED representation is not better than simple features used with the same stage-wise detector,
  and the NDSS 2023 mimicry graphs (an attack appended to a copy of a benign training graph) evade it.
* The incremental LOF gives the same values as recomputing LOF after every change; its benefit is the cost of
  exact updates. With fixed thresholds, updating the references makes more benign graphs alarm at least once.
* ISGAD maintains m = 10 exact transportation problems per graph: about 22,000 edges/s per core, against about 2
  million for HADAPT's hashing. The engine keeps dense flow and cost matrices (classes x prototype classes) per
  prototype, a few tens of MB per graph.
* The hyper-parameters (m = 10 prototypes, k = 5, 4 stages per doubling, alpha = 1 %) were fixed before the
  experiments and not tuned on attack labels; every detector that was run is reported.
* The original StreamSpot detector, UNICORN and the GNN-based provenance detectors were not run; HADAPT and LEADS
  are run from their reference implementations on the same graph states.

## References

* I. H. Toroslu, G. Üçoluk. Incremental assignment problem. *Information Sciences* 177(6):1523-1529, 2007.
  [doi:10.1016/j.ins.2006.05.004](https://doi.org/10.1016/j.ins.2006.05.004)
* G. A. Mills-Tettey, A. Stentz, M. B. Dias. The dynamic Hungarian algorithm for the assignment problem with changing
  costs. Technical report CMU-RI-TR-07-27, Carnegie Mellon University, 2007.
* D. Pokrajac, A. Lazarevic, L. J. Latecki. Incremental local outlier detection for data streams. *IEEE CIDM*, 2007.
  [doi:10.1109/CIDM.2007.368917](https://doi.org/10.1109/CIDM.2007.368917)
* K. Riesen, H. Bunke. Approximate graph edit distance computation by means of bipartite graph matching. *Image and
  Vision Computing* 27(7):950-959, 2009. [doi:10.1016/j.imavis.2008.04.004](https://doi.org/10.1016/j.imavis.2008.04.004)
* D. B. Blumenthal, J. Gamper. Improved lower bounds for graph edit distance. *IEEE TKDE* 30(3):503-516, 2018.
  [doi:10.1109/TKDE.2017.2772243](https://doi.org/10.1109/TKDE.2017.2772243)
* M. M. Breunig, H.-P. Kriegel, R. T. Ng, J. Sander. LOF: identifying density-based local outliers. *ACM SIGMOD*, 2000.
* E. A. Manzoor, S. M. Milajerdi, L. Akoglu. Fast memory-efficient anomaly detection in streaming heterogeneous
  graphs (StreamSpot). *ACM KDD*, 2016, pp. 1035-1044. [doi:10.1145/2939672.2939783](https://doi.org/10.1145/2939672.2939783)
* A. Goyal, X. Han, G. Wang, A. Bates. Sometimes, you aren't what you do: mimicry attacks against provenance graph
  host intrusion detection systems. *NDSS*, 2023.
* A. E. Kiouche, S. Lagraa, K. Amrouche, H. Seba. A simple graph embedding for anomaly detection in a stream of
  heterogeneous labeled graphs (LEADS). *Pattern Recognition* 112:107746, 2021.
  [doi:10.1016/j.patcog.2020.107746](https://doi.org/10.1016/j.patcog.2020.107746)
* W. Megherbi, A. E. Kiouche, M. Haddad, H. Seba. Detection of advanced persistent threats using hashing and
  graph-based learning on streaming data (HADAPT). *Applied Intelligence* 54:5879-5890, 2024.
  [doi:10.1007/s10489-024-05475-1](https://doi.org/10.1007/s10489-024-05475-1)

## License

MIT, see [LICENSE](LICENSE).
