# ISGAD: method, proofs and complexity

This note gives the definitions, the correctness arguments and the complexity of the incremental algorithm. The
README summarises it.

## 1. Graphs, branches and the branch distance

A graph of the stream is a directed multigraph whose vertices have a type $`\tau(u)`$ and whose edges have a type
$`\lambda(e)`$ (StreamSpot: 35 symbols shared by vertices and edges). Edit operations have unit costs: inserting or
deleting a vertex or an edge costs 1, substituting a vertex (edge) type by another costs 1.

The *branch* of a vertex $u$ is $`\beta(u) = (\tau(u), I_u, O_u)`$ where $`I_u`$ and $`O_u`$ are the multisets of
the types of its incoming and outgoing edges (a self-loop contributes to both). For two multisets of types,

```math
\Gamma(X, Y) = \max(|X|, |Y|) - \sum_{\lambda} \min\big(X(\lambda), Y(\lambda)\big)
```

is their edit distance (keep the common types, substitute $`\min(|X|,|Y|) - |X \cap Y|`$ types, insert or delete the
others). The cost of substituting branch $`\beta'`$ for $`\beta`$ and of deleting / inserting a branch are

```math
c(\beta, \beta') = [\tau \neq \tau'] + \tfrac12\,\Gamma(I, I') + \tfrac12\,\Gamma(O, O'),
\qquad
c(\beta, \varepsilon) = c(\varepsilon, \beta) = 1 + \tfrac12\,\big(|I| + |O|\big).
```

$`d_B(G, H)`$ is the optimal value of the bipartite assignment problem of Riesen & Bunke (2009) with these costs:
the $`(n+m) \times (n+m)`$ matrix whose rows are the $n$ vertices of $G$ followed by $m$ insertion rows and whose
columns are the $m$ vertices of $H$ followed by $n$ deletion columns (vertex $i$ of $G$ can only be deleted in
deletion column $i$, vertex $j$ of $H$ only inserted from insertion row $j$, insertion rows go to deletion columns
for free).

**Lemma 1 (lower bound).** $`d_B(G, H) \le \mathrm{GED}(G, H)`$.

*Proof.* Take an optimal edit path and the vertex mapping $`\pi`$ it induces (substitution, deletion or insertion of
every vertex). Its vertex operations cost exactly $`\sum_u [\tau(u) \ne \tau(\pi(u))]`$ plus one per deleted or
inserted vertex. For the edges, group the edges of $G$ by ordered pair of end vertices $(u, w)$ and those of $H$ by
$`(\pi(u), \pi(w))`$ (with $`\varepsilon`$ for deleted / inserted end vertices): the edit path transforms the multiset
of edge types $`X_{uw}`$ into $`Y_{uw}`$ at cost at least $`\Gamma(X_{uw}, Y_{uw})`$, and every edge belongs to exactly
one pair. Charge half of this cost to the source side and half to the target side. For a vertex $u$, the
out-going half-costs add up to $`\tfrac12 \sum_w \Gamma(X_{uw}, Y_{uw}) \ge \tfrac12 \Gamma(O_u, O_{\pi(u)})`$,
because $`\Gamma`$ is subadditive: $`\Gamma(X_1 + X_2, Y_1 + Y_2) \le \Gamma(X_1, Y_1) + \Gamma(X_2, Y_2)`$ (the maximum
is subadditive and the sum of minima superadditive). The same holds for the incoming side, and for deleted /
inserted vertices ($`\Gamma(X, \emptyset) = |X|`$). Summing, the cost of the edit path is at least
$`\sum_u c(\beta(u), \beta(\pi(u)))`$, the cost of one assignment, hence at least $`d_B`$. $`\square`$

$`d_B`$ is the BRANCH bound of Blumenthal & Gamper (TKDE 2018) extended to directed multigraphs (Zheng et al., CIKM
2013, use the same branch structures for undirected graphs). It is a *lower bound*: it does not see a rewiring that
preserves every branch. `tests/test_branches.py` checks Lemma 1 against brute-force GED on random tiny multigraphs.
The branch cost is, up to the factor 1/2 on the edge terms, the label-structure distance of LEADS.

The normalised distance divides by the cost of deleting $G$ and inserting $H$:
$`\tilde d_B(G, H) = d_B(G, H) / (|V_G| + |E_G| + |V_H| + |E_H|) \in [0, 1]`$. Since every vertex and edge count
difference must be paid, $`d_B \ge \big||V_G| - |V_H|\big| + \big||E_G| - |E_H|\big|`$; the *residual*
$`(d_B - \Delta_{size}) / (|V_G| + |E_G|)`$ is 0 for instance when every branch of $G$ fits into a distinct branch of $H$ (a sufficient condition).

## 2. Branch classes: a transportation problem

Vertices with the same branch have identical rows. Let $`n_a`$ be the number of vertices of $G$ in class $a$ and
$`m_b`$ the number of vertices of $H$ in class $b$. The assignment problem is equivalent to the transportation problem

```math
\min_{f \ge 0} \sum_{a,b} c_{ab} f_{ab} + \sum_a c_{a\varepsilon} f_{a\varepsilon} + \sum_b c_{\varepsilon b} f_{\varepsilon b}
\quad\text{s.t.}\quad
\sum_b f_{ab} + f_{a\varepsilon} = n_a,\;
\sum_a f_{ab} + f_{\varepsilon b} = m_b
```

with an insertion row $`\varepsilon_G`$ of supply $`|V_H|`$ and a deletion column $`\varepsilon_H`$ of demand $`|V_G|`$
($`f_{\varepsilon\varepsilon}`$ balances the totals, at cost 0).

**Lemma 2.** Both problems have the same optimal value; class duals $`(u_a, v_b)`$ give vertex duals
$`\alpha_i = u_{class(i)}`$, $`\beta_j = v_{class(j)}`$ that are feasible and complementary.

*Proof.* An assignment gives an integral flow by counting the vertices of class $a$ assigned to class $b$, with the
same cost; conversely an integral flow is realised by any matching inside the classes. The transportation polytope
is integral, so the LP optimum is attained by an integral flow. Dual feasibility and complementary slackness only
involve costs, which depend on the classes only. $`\square`$

On StreamSpot a graph has 8,000 vertices on average but only 300-560 distinct branches: the problem has about
$`500 \times 500`$ entries instead of $`17{,}000 \times 17{,}000`$ (`tests/test_engine.py` checks Lemma 2 against
scipy's assignment solver on the expanded matrices).

## 3. Incremental maintenance along the edge stream

A class is an immutable branch, so its costs never change: every event of the stream only changes supplies and
demands. The engine (`src/isgad/engine.py`) keeps, for every prototype $`P_j`$, integral flows, duals with
$`u_r + v_c \le M_{rc}`$ (costs in half units, $M = 2c$) and complementary slackness (positive flow only on arcs with
reduced cost $`M_{rc} - u_r - v_c = 0`$).

* **Initial state** ($G$ empty): every vertex of $`P_j`$ is inserted, $`f_{\varepsilon b} = m_b`$,
  $`v_b = c(\varepsilon, b)`$, $`u_\varepsilon = v_\varepsilon = 0`$; no solve is needed.
* **New vertex** (incremental assignment step of Toroslu & Üçoluk): one unit of supply in its class and one unit of
  demand in $`\varepsilon_H`$ — a new row and a new column. The vertex enters directly with the branch it has after
  its first edge.
* **New edge** $`u \to v`$ of type $`\lambda`$ (row change of the dynamic Hungarian algorithm of Mills-Tettey, Stentz &
  Dias): $u$ moves to the class with one more outgoing $`\lambda`$ edge, $v$ to the class with one more incoming one.
  One unit of flow of the old class is released, the dual of a new class is set to $`u = \min_c (M_{rc} - v_c)`$
  (which restores feasibility), and one Hungarian stage routes the unit again.
* **Stage**: Dijkstra on reduced costs from the row with one unit of excess to the column with one unit of deficit,
  over forward arcs $`r \to c`$ and backward arcs $`c \to r`$ (positive flow, reduced cost 0); then
  $`u_r \mathrel{+}= D - d_r`$ for every reached row and $`v_c \mathrel{-}= D - d_c`$ for every settled column ($D$ is
  the length of the augmenting path), which keeps every reduced cost non-negative and the path admissible; the unit
  is augmented along the path.

By the theorem of Mills-Tettey et al. (an optimal primal-dual pair after re-initialising the changed duals and
running one stage per released unit), $`d_B(G_t, P_j)`$ is exact after every edge. The implementation adds rules that
do not change the result:

* *delta rows*: the cost row of the class reached by one more $`\lambda`$ edge differs from the old row by
  $`\delta_c = [|X| \ge |Y_c|] - [X(\lambda) < Y_c(\lambda)] \in \{-1, 0, 1\}`$ per column (and $+1$ for
  $`\varepsilon_H`$), computed in $O(B)$;
* *in-place row change*: a vertex alone in its class changes the row of its class in place; one fused pass computes
  the new costs, the new dual and the reduced cost of the unit's arc, and a stage runs only if that arc is no longer
  admissible;
* *saturated rows*: if the out (in) degree of the class and its number of $`\lambda`$ edges are at least those of
  every class of $`P_j`$, every cost of the row grows by exactly one half: the dual grows by the same amount and the
  flow does not move ($`O(1)`$);
* *released unit*: when the old class has several flow arcs, the released one is an arc admissible for the new
  class if there is one;
* *stage*: on ties the target column is settled first, and the search stops as soon as the target is at the current
  minimum distance (rows reached afterwards would get a zero dual change).

Per edge and prototype the cost is $O(B)$ for the row pass plus, when needed, one stage whose cost is
$`O(\text{settled columns} \times (A + B))`$. On the 92.6 M edges of StreamSpot against 10 prototypes
(`results/engine_stats.json`): 96 % of the 179 M branch moves are in-place row changes; of the (move or insertion,
prototype) updates, 24 % are saturated rows ($`O(1)`$), 64 % keep their unit on an admissible arc (one $O(B)$ pass)
and 12 % need a stage, which settles 7 columns and reaches 6 rows on average. Leaving the dynamics aside, recomputing $`d_B`$ from scratch costs a
full transportation solve (tens of milliseconds) per edge, and the vertex-level dynamic Hungarian an $`O(N^2)`$ stage
with $`N = |V_G| + |V_H|`$ (milliseconds at a few thousand vertices); see the benchmark in the README.

## 4. Detection with (incremental) LOF

A graph after $n$ edges is represented by the normalised distances $`\tilde d_B(G_n, P_j)`$ and the residuals
$`(d_B(G_n, P_j) - \Delta_{size}) / (|V_G| + |E_G|)`$ to $m$ prototypes ($2m$ coordinates; section 1), the
prototypes being selected among the complete benign training graphs by class-wise spanning selection (median of
every activity, then farthest graph; as in LEADS; $m$ divided equally among the activities).

Detection is stage-conditional (`src/isgad/detectors.py`): the stages are $`q = \mathrm{round}(2^{i/4})`$; the
reference set of stage $q$ contains every training graph after $`\min(q, |E|)`$ edges; a test graph with $n$ edges is
scored by its state at the largest stage $`q \le n`$ against that reference set, so that states are always compared
with states of the same size. The score is the logarithm of the LOF of Breunig et al. (k neighbours, identical
states merged); the threshold of a stage is the $`1 - \alpha`$ quantile of out-of-fold scores of its reference states
(folds of whole training graphs).

The LOF of a database is maintained with the incremental LOF of Pokrajac, Lazarevic & Latecki (2007)
(`src/isgad/ilof.py`): an insertion or a deletion recomputes k-distances, reachability distances, lrd and LOF only
on the affected points (reverse neighbours and their neighbours), and every value equals the LOF recomputed from
scratch after the operation (`tests/test_ilof.py`). It is used when the reference databases change during the
stream: benign graphs verified by an analyst are added (and old ones can be removed), and in the unsupervised
setting every graph state is inserted when it is reached and scored by its own, continuously updated, LOF
(`src/isgad/online.py`, `scripts/run_ilof.py`).
