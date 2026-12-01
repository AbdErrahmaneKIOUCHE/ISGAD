# ISGAD: method, proofs and complexity

This note is the method section of ISGAD with complete proofs. It defines the branch distance $`d_B`$ and its
one-sided variant $`d_B^+`$, proves that they bound the (subgraph) edit distance, shows how they are computed on
branch classes and kept exact along an edge stream, gives the cost of an update, and describes the detector. Costs
are written in edit operations. The code stores them in *half units*, i.e. integers equal to twice the cost:
$`M = 2c`$, and `StreamGED.values_half()` returns $`2 d_B`$ (or $`2 d_B^+`$ with `onesided=True`).

**What is known and what is not.** Every result below is proved here. The table states its origin; "routine" means a
direct adaptation of a known result, and claims of novelty only mean that our (non-exhaustive) literature search did
not find the statement.

| Result | Status |
|---|---|
| $`d_B`$ and Lemma 1 for undirected graphs | Known: branch bound of Zheng et al. [Z13, Z15]; BRANCH-CONST in [Bl19] and `BranchUniform` in GEDLIB; equal to BRANCH and BRANCH-FAST [BG18] for constant costs ([Bl19], Prop. 6.2) |
| $`d_B`$ for directed typed multigraphs, Lemma 1 | Routine generalisation (separate in/out multisets, loops, parallel edges), as anticipated in [Bl19], Sec. 2.1; the directed typed branch and its cost (without the factor 1/2 on the edge terms) are the label structures of LEADS [KLAS21] |
| Lemma 2 (branch classes = transportation problem) | Classical reduction [Hi41, Mu57]; collapsing the $`\varepsilon`$ rows is the LSAPE of [BGB17] |
| Prop. 1 ($`\ell_1`$ embedding, $`d_B = W_1`$, pseudometric, certificate) | Elementary; the pseudometric property is known for BRANCH-CONST ([Bl19], Cor. 6.1), and the certificate (v) is its reverse triangle inequality, already exploited by metric indexing for graph similarity search [BBSK21]; unnormalised OT between multisets of local structures padded with dummy points has close relatives (TMD [CJ22]; cf. WWL [TGL+19]); we did not find the $`\ell_1`$ embedding of the branch cost stated |
| Prop. 2 (cost is not a tree metric) | Stated in [BSK22]; explicit four-point counterexample here |
| Prop. 3 (relaxations and their order) | All five are known bounds: LMF is the simple label filter (SLF of [BSK22], see also [ZXL+12]); CPT is twice BRANCH-COMPACT [Z15] for directed branches; DLB is EmbAssi's degree bound [BSK22] for directed graphs; MLB is the projection lower bound of the earth mover's distance [CG97] on the coordinates of the $`\ell_1`$ embedding. The orderings, the counterexamples and the common certificate (iv) are proved here |
| Lemma 3 (exact incremental maintenance) | Classical re-optimisation primitives [AMO93, ST72, TU07, Vo08, MSD07]; the early stop is the termination rule of Jonker and Volgenant [JV87] and the in-place row change is the row change of [MSD07]; the GED-specific parts (delta rows, saturation criterion, stage-free saturated events, Proposition 4b) are proved here |
| Prop. 5 ($`d_B^+`$, one-sided containment) | The exact quantity (branch level, directed typed multigraphs, free insertions, $`\Gamma^+`$) and its exact streaming maintenance were not found; its ingredients are known: one-sided feature-miss filters [YYH05, TP08], a half-charged rectangular assignment with free target vertices [TMY+20], one-sided OT [VFC+22]; monotonicity under additions is the monotone-classifier argument [ITAW18]. The proofs for this bound are given here |

## 1. Graphs, branches and edit distance

**Graphs.** A graph $`G = (V_G, E_G, \tau_G)`$ has a finite vertex set $`V_G`$ with types
$`\tau_G : V_G \to T`$ and a finite *multiset* $`E_G`$ of typed directed edges $`(u, w, \lambda) \in V_G \times V_G
\times \Lambda`$: parallel edges and self-loops are allowed. In StreamSpot, $T$ and $\Lambda$ are subsets of one
vocabulary of 35 symbols; in the code both are integers in $`0..L-1`$. Multisets of edge types are vectors
$`X \in \mathbb{N}^\Lambda`$ with $`|X| = \sum_\lambda X(\lambda)`$. For $`u, w \in V_G`$, $`X^G_{uw}`$ is the multiset
of the types of the edges from $u$ to $w$, and

```math
I_u = \sum_{w} X^G_{wu}, \qquad O_u = \sum_{w} X^G_{uw}
```

are the in- and out-multisets of $u$ (a self-loop belongs to both). $G$ and $H$ are isomorphic if a bijection
$`\iota : V_G \to V_H`$ preserves types and $`X^H_{\iota(u)\iota(w)} = X^G_{uw}`$ for all $u, w$.

**Branches.** The branch of $u$ is $`\beta(u) = (\tau(u), I_u, O_u) \in \mathcal{B} = T \times \mathbb{N}^\Lambda
\times \mathbb{N}^\Lambda`$; $`\varepsilon`$ denotes the dummy branch. For multisets,

```math
\Gamma(X, Y) = \max(|X|, |Y|) - \sum_{\lambda} \min\big(X(\lambda), Y(\lambda)\big),
```

and the branch costs are

```math
c(\beta, \beta') = [\tau \neq \tau'] + \tfrac12\,\Gamma(I, I') + \tfrac12\,\Gamma(O, O'),
\qquad
c(\beta, \varepsilon) = c(\varepsilon, \beta) = 1 + \tfrac12\big(|I| + |O|\big),
\qquad
c(\varepsilon, \varepsilon) = 0 .
```

**Edit distance.** The edit operations, each of cost 1, are: insert an isolated vertex of any type; delete a vertex
without incident edges; change the type of a vertex; insert an edge $`(u, w, \lambda)`$ between existing vertices
($`u = w`$ allowed); delete an edge; change the type of an edge. An edge keeps its end vertices. $`\mathrm{GED}(G, H)`$
is the minimum number of operations that transform $G$ into a graph isomorphic to $H$ (deleting a vertex together
with its edges therefore costs one plus the number of its edges).

**Branch distance.** $`d_B(G, H)`$ is the optimal value of the assignment problem of Riesen & Bunke [RB09] with the
branch costs: the $`(n + m) \times (n + m)`$ matrix whose rows are the $`n = |V_G|`$ vertices of $G$ followed by $m$
insertion rows, and whose columns are the $`m = |V_H|`$ vertices of $H$ followed by $n$ deletion columns; vertex $i$ of
$G$ can only be deleted in deletion column $i$ (cost $`c(\beta_i, \varepsilon)`$), vertex $x$ of $H$ can only be
inserted from insertion row $x$ (cost $`c(\varepsilon, \beta_x)`$), every other cell of these two blocks is forbidden,
and insertion rows meet deletion columns at cost 0. A finite-cost permutation is determined, up to the free
$`\varepsilon`$–$`\varepsilon`$ block, by a partial injection $`\pi : V_G \rightharpoonup V_H`$ (the substitutions), so

```math
d_B(G, H) = \min_{\pi} C_B(\pi), \qquad
C_B(\pi) = \sum_{u \in \operatorname{dom}\pi} c\big(\beta(u), \beta(\pi(u))\big)
         + \sum_{u \in V_G \setminus \operatorname{dom}\pi} c\big(\beta(u), \varepsilon\big)
         + \sum_{x \in V_H \setminus \operatorname{im}\pi} c\big(\varepsilon, \beta(x)\big).
```

For undirected graphs (one multiset of incident edge types per vertex) this is exactly the branch bound of Zheng et
al. [Z13, Z15], whose branch distance is $`T(l_1, l_2) + \Gamma(\cdot,\cdot)/2`$ with the same $`\Gamma`$; Blumenthal
[Bl19] calls it BRANCH-CONST (GEDLIB: `BranchUniform`), and for constant edit costs it has the value of BRANCH and
BRANCH-FAST [BG18]. It follows the star-based bound of Zeng et al. [ZTW+09]. The version above, with separate in- and
out-multisets weighted $`\tfrac12`$ each, is its routine generalisation to directed typed multigraphs. Up to the
factor $`\tfrac12`$ on the edge terms, $`c`$ is the label-structure distance of LEADS [KLAS21].

**Lemma 1 (lower bound).** $`d_B(G, H) \le \mathrm{GED}(G, H)`$.

*Proof.* We use two properties of $`\Gamma`$, proved in Proposition 1(i) below without using this lemma:
$`\Gamma(X, Y) = \tfrac12 \lVert X - Y \rVert_1 + \tfrac12 \big||X| - |Y|\big|`$, hence $`\Gamma`$ satisfies the
triangle inequality and is subadditive, $`\Gamma(X_1 + X_2, Y_1 + Y_2) \le \Gamma(X_1, Y_1) + \Gamma(X_2, Y_2)`$; and
$`\Gamma(X, \emptyset) = \Gamma(\emptyset, X) = |X|`$.

*From an edit sequence to a vertex map.* Let $`\sigma`$ be a shortest edit sequence from $G$ to a graph $`G_\sigma`$
and $`\iota : G_\sigma \to H`$ an isomorphism. A vertex handled by $`\sigma`$ is *original* if it belongs to $`V_G`$
and *final* if it belongs to $`G_\sigma`$. Let $`\pi = \iota`$ restricted to the original final vertices, a partial
injection $`V_G \rightharpoonup V_H`$; the final vertices that are not original are mapped by $`\iota`$ onto
$`V_H \setminus \operatorname{im}\pi`$. Count the operations of $`\sigma`$:

* every $`u \in V_G \setminus \operatorname{dom}\pi`$ is deleted (at least one operation), every
  $`x \in V_H \setminus \operatorname{im}\pi`$ is inserted (at least one), and every $`u \in \operatorname{dom}\pi`$
  ends with type $`\tau_H(\pi(u))`$ (at least $`[\tau_G(u) \ne \tau_H(\pi(u))]`$ type changes);
* for an ordered pair $(p, q)$ of vertices handled by $`\sigma`$, the operations on the edges from $p$ to $q$
  transform the multiset of their types from $`A_{pq}`$ ($`= X^G_{pq}`$ if $p$ and $q$ are original, $`\emptyset`$
  otherwise) into $`B_{pq}`$ ($`= X^H_{\iota(p)\iota(q)}`$ if both are final, $`\emptyset`$ otherwise). Each such
  operation inserts, deletes or substitutes one element, which moves the multiset by $`\Gamma`$-distance at most 1;
  by the triangle inequality there are at least $`\Gamma(A_{pq}, B_{pq})`$ of them.

These sets of operations are disjoint, and vertices created and later deleted only add operations. Call *slots* the
elements of $`S = V_G \sqcup (V_H \setminus \operatorname{im}\pi)`$, a slot $`u \in \operatorname{dom}\pi`$
standing for both $u$ and $`\pi(u)`$; every pair with $`\Gamma(A_{pq}, B_{pq}) > 0`$ is a pair of slots. Hence

```math
|\sigma| \;\ge\; \sum_{u \in \operatorname{dom}\pi} [\tau(u) \ne \tau(\pi(u))] + |V_G \setminus \operatorname{dom}\pi|
 + |V_H \setminus \operatorname{im}\pi| + \sum_{p, q \in S} \Gamma(A_{pq}, B_{pq}).
```

*Charging to branches.* For a slot $p$ let $`O^G_p = \sum_q A_{pq}`$ and $`O^H_p = \sum_q B_{pq}`$, and $`I^G_p`$,
$`I^H_p`$ likewise with $`A_{qp}`$, $`B_{qp}`$. Then $`O^G_p = O_p`$ if $`p \in V_G`$ and $`\emptyset`$ otherwise, and
$`O^H_p`$ is the out-multiset of $`\pi(p)`$, of $p$ (inserted slot) or $`\emptyset`$ (deleted slot), because the
images of the slots cover $`V_H`$ exactly once. Writing every pair term half as an out-term of $p$ and half as an
in-term of $q$ and using subadditivity,

```math
\sum_{p,q} \Gamma(A_{pq}, B_{pq})
 = \tfrac12 \sum_p \sum_q \Gamma(A_{pq}, B_{pq}) + \tfrac12 \sum_q \sum_p \Gamma(A_{pq}, B_{pq})
 \ge \sum_{p \in S} \Big(\tfrac12\,\Gamma(O^G_p, O^H_p) + \tfrac12\,\Gamma(I^G_p, I^H_p)\Big).
```

A self-loop term $(p, p)$ is an out-term and an in-term of the same slot, consistently with loops belonging to both
$I$ and $O$; an edge between two deleted (or two inserted) vertices is charged half to each end. Adding the vertex
terms and using $`\Gamma(X, \emptyset) = |X|`$ for deleted and inserted slots gives $`|\sigma| \ge C_B(\pi) \ge
d_B(G, H)`$. $`\square`$

**Lemma 1' (edit paths and vertex maps).** Write $`C_E(\pi)`$ for the right-hand side of the bound on $`|\sigma|`$
above. Then $`\mathrm{GED}(G, H) = \min_\pi C_E(\pi)`$: the proof above shows $`|\sigma| \ge C_E(\pi)`$ for the
map $`\pi`$ of any edit sequence, and conversely, for every $`\pi`$, deleting the edges at the vertices outside
$`\operatorname{dom}\pi`$ and these vertices, changing the types where needed, inserting the vertices of
$`V_H \setminus \operatorname{im}\pi`$ and transforming every pair multiset $`A_{pq}`$ into $`B_{pq}`$ with
$`\Gamma(A_{pq}, B_{pq})`$ edge operations ($`\Gamma`$ is the minimum number of single-element insertions, deletions
and substitutions between two multisets) is an edit path of length exactly $`C_E(\pi)`$. The same argument gives
$`\mathrm{SED}(G, P) = \min_\psi C_S(\psi)`$ with
$`C_S(\psi) = \sum_{u \in \operatorname{dom}\psi}[\tau(u) \ne \tau(\psi(u))] + |V_G \setminus \operatorname{dom}\psi|
+ \sum_{u, w} \Gamma^+(X^G_{uw}, Y^\psi_{uw})`$ ($`Y^\psi_{uw} = X^P_{\psi(u)\psi(w)}`$ if both ends are kept, $`\emptyset`$
otherwise; Section 8). This is what justifies the exact solvers used for checking (enumeration of the vertex maps and
the binary program of Lerouge et al., `src/isgad/exact.py`), which minimise $`C_E`$ and $`C_S`$; an independent
breadth-first search over edit operations agreed with them on 1,600 tiny pairs (`scripts/check_theory.py`). The proof
of Lemma 1 also shows $`C_B(\pi) \le C_E(\pi)`$ for every $`\pi`$, hence $`\mathrm{GED} \le C_E(\pi^\star)`$ for
an optimal map $`\pi^\star`$ of $`d_B`$ (the upper bound UB of the tightness experiments). $`d_B`$ only sees branches: a rewiring that
preserves every branch is invisible to it. `tests/test_branches.py` checks Lemma 1 against brute-force GED on random
tiny multigraphs.

## 2. Branch classes: a transportation problem

Vertices with the same branch have identical rows. Let $`\mathcal{A}`$ be the distinct branches (*classes*) of $G$,
$`n_a`$ the number of vertices of class $a$, and $`\mathcal{C}`$, $`m_b`$ the same for $H$. More generally,
$`\mathcal{A}`$ may be any grouping: groups of vertices with equal branches, a class possibly split into several
groups, and groups of size 0 allowed (the engine holds such slots inside an event). Lemma 2 holds for every grouping,
with the same proof: a group of size 0 is a row without flow. The class problem
$`\mathcal{T}(G, H)`$ has rows $`r \in R = \mathcal{A} \cup \{\varepsilon\}`$ with supplies $`n_a`$ and
$`n_\varepsilon = |V_H|`$, columns $`k \in K = \mathcal{C} \cup \{\varepsilon\}`$ with demands $`m_b`$ and
$`m_\varepsilon = |V_G|`$, and costs $`c_{rk} = c(\beta_r, \beta_k)`$ (with $`\beta_\varepsilon = \varepsilon`$, so
$`c_{\varepsilon\varepsilon} = 0`$):

```math
\min_{f \ge 0} \sum_{r \in R} \sum_{k \in K} c_{rk} f_{rk}
\quad \text{s.t.} \quad \sum_{k} f_{rk} = n_r \;(r \in R), \qquad \sum_{r} f_{rk} = m_k \;(k \in K).
```

Both sides total $`|V_G| + |V_H|`$. The arc $`(\varepsilon, \varepsilon)`$ balances the two dummy classes: the balance
equations give $`f_{\varepsilon\varepsilon} = |V_H| - \sum_b f_{\varepsilon b} = \sum_{a,b} f_{ab}`$, the number of
substitutions, mirroring the zero block of the Riesen–Bunke matrix where the insertion rows of the substituted
vertices of $H$ meet the deletion columns of the substituted vertices of $G$.

**Lemma 2.** (i) The optimal value of $`\mathcal{T}(G, H)`$ is $`d_B(G, H)`$ and is attained by an integral flow.
(ii) Let $(u, v)$ be optimal duals of $`\mathcal{T}(G, H)`$ and $f$ an optimal integral flow. Give the row of every
vertex $i$ of $G$ the dual $`u_{a(i)}`$ of its class, every insertion row $`u_\varepsilon`$, the column of every vertex
$x$ of $H$ the dual $`v_{b(x)}`$, and every deletion column $`v_\varepsilon`$. These vertex duals are feasible for the
Riesen–Bunke problem, complementary to the permutation built from $f$ in the proof, and their objective is
$`d_B(G, H)`$.

*Proof.* (i) A finite-cost permutation gives a flow by counting: $`f_{ab}`$ vertices of class $a$ substituted by
vertices of class $b$, $`f_{a\varepsilon}`$ deleted, $`f_{\varepsilon b}`$ inserted, $`f_{\varepsilon\varepsilon}`$
insertion rows on deletion columns; every row and column of the matrix is used once, which gives the balance
equations, and the costs are equal. Conversely, given an integral feasible $f$: in every class $b$ of $H$ insert
$`f_{\varepsilon b}`$ vertices (each from its own insertion row) and substitute the other $`m_b - f_{\varepsilon b} =
\sum_a f_{ab}`$, $`f_{ab}`$ of them by vertices of class $a$; in every class $a$ of $G$ delete the remaining
$`f_{a\varepsilon}`$ vertices (each in its own deletion column); finally match the $`\sum_{ab} f_{ab}`$ unused
insertion rows with the $`\sum_{ab} f_{ab}`$ unused deletion columns at cost 0. This permutation costs
$`\sum c_{rk} f_{rk}`$. The constraint matrix of a transportation problem is totally unimodular, so the linear program
has an integral optimal solution [Hi41, AMO93]; the two optima coincide.
(ii) Every finite cell of the vertex matrix has the cost $`c_{rk}`$ of a class arc and receives the dual sum
$`u_r + v_k \le c_{rk}`$; forbidden cells impose nothing. The permutation of (i) only uses cells whose class arc has
$`f_{rk} > 0`$, where $`u_r + v_k = c_{rk}`$ by complementary slackness. A feasible dual complementary to a feasible
permutation proves both optimal; the dual objective is $`\sum_r n_r u_r + \sum_k m_k v_k = d_B`$. $`\square`$

The same argument shows that splitting a class into two rows with the same costs (which the engine may do after a
hash collision) does not change the optimum. On StreamSpot a graph has 8,193 vertices on average but only 294 to 588
branch classes (median 375.5, over the 700 complete graphs): a class problem has about $`400 \times 400`$ entries
instead of about $`16{,}400 \times 16{,}400`$ for the Riesen–Bunke matrix of two graphs of average size.
`tests/test_engine.py` checks Lemma 2 against scipy's assignment solver on the expanded matrices.

## 3. The branch distance is a Wasserstein distance

Let $`e_t`$ ($`t \in T \cup \{\varepsilon\}`$) be the unit vectors of $`\mathbb{R}^{T \cup \{\varepsilon\}}`$ and

```math
\varphi(\beta) = \Big(\tfrac12 e_\tau,\; \tfrac14 I,\; \tfrac14 |I|,\; \tfrac14 O,\; \tfrac14 |O|\Big),
\qquad
\varphi(\varepsilon) = \Big(\tfrac12 e_\varepsilon,\; 0,\; 0,\; 0,\; 0\Big)
\;\in\; \mathbb{R}^{T \cup \{\varepsilon\}} \times \mathbb{R}^{\Lambda} \times \mathbb{R} \times \mathbb{R}^{\Lambda}
\times \mathbb{R}.
```

For a graph $G$ let $`\mu_G = \sum_{u \in V_G} \delta_{\beta(u)} = \sum_a n_a \delta_{\beta_a}`$ (its branch histogram),
and for finite measures $`\mu, \nu`$ of equal mass let $`W_c(\mu, \nu)`$ be the minimum of
$`\sum_{x,y} c(x, y)\,\gamma(x, y)`$ over couplings $`\gamma \ge 0`$ with marginals $`\mu`$ and $`\nu`$.

**Proposition 1.**
(i) $`\Gamma(X, Y) = \tfrac12 \lVert X - Y \rVert_1 + \tfrac12 \big||X| - |Y|\big|`$.
(ii) $`c(x, y) = \lVert \varphi(x) - \varphi(y) \rVert_1`$ for all $`x, y \in \mathcal{B} \cup \{\varepsilon\}`$; since
$`\varphi`$ is injective, $c$ is a metric on $`\mathcal{B} \cup \{\varepsilon\}`$.
(iii) $`d_B(G, H) = W_c\big(\mu_G + |V_H|\,\delta_\varepsilon,\; \mu_H + |V_G|\,\delta_\varepsilon\big)`$.
(iv) $`d_B`$ is a pseudometric on graphs, and $`d_B(G, H) = 0`$ if and only if $`\mu_G = \mu_H`$.
(v) For all graphs $`G, G', P`$: $`\big|d_B(G', P) - d_B(G, P)\big| \le d_B(G, G') \le \mathrm{GED}(G, G')`$.

*Proof.* (i) With $`\max(s, t) = \tfrac12(s + t + |s - t|)`$ and $`\min(s, t) = \tfrac12(s + t - |s - t|)`$,
$`\Gamma = \tfrac12\big(|X| + |Y| + \big||X| - |Y|\big|\big) - \tfrac12\big(|X| + |Y| - \lVert X - Y \rVert_1\big)`$.
(ii) $`\lVert \tfrac12 e_\tau - \tfrac12 e_{\tau'} \rVert_1 = [\tau \ne \tau']`$, and by (i) the in-blocks give
$`\tfrac14 \lVert I - I' \rVert_1 + \tfrac14 \big||I| - |I'|\big| = \tfrac12 \Gamma(I, I')`$, the out-blocks likewise.
Against $`\varepsilon`$: $`1 + \tfrac14|I| + \tfrac14|I| + \tfrac14|O| + \tfrac14|O| = c(\beta, \varepsilon)`$.
$`\varphi(\beta)`$ determines $`(\tau, I, O)`$, and $`\varphi(\varepsilon)`$ is the only image with a non-zero
$`e_\varepsilon`$ coordinate.
(iii) $`\mathcal{T}(G, H)`$ is the transport problem between these two measures (a flow is a coupling); apply Lemma 2.
(iv) On a finite metric space, Kantorovich–Rubinstein duality [Vi09] gives
$`W_c(\mu, \nu) = \max_f \sum_x f(x)\,(\mu - \nu)(x)`$ over the functions with $`f(x) - f(y) \le c(x, y)`$; the value
only depends on $`\mu - \nu`$. Take the finite space formed by the branches of the graphs involved and
$`\varepsilon`$. Since $`(\mu_G + |V_H|\delta_\varepsilon) - (\mu_H + |V_G|\delta_\varepsilon) = (\mu_G -
|V_G|\delta_\varepsilon) - (\mu_H - |V_H|\delta_\varepsilon)`$,

```math
d_B(G, H) = \max_f \big(F_G(f) - F_H(f)\big), \qquad F_G(f) = \sum_{u \in V_G} \big(f(\beta(u)) - f(\varepsilon)\big).
```

Symmetry follows from $`f \mapsto -f`$, $`d_B(G, G) = 0`$ is clear, and $`\max(F_G - F_K) \le \max(F_G - F_H) +
\max(F_H - F_K)`$ is the triangle inequality. If $`d_B(G, H) = 0`$, the signed measure
$`\mu_G - \mu_H - (|V_G| - |V_H|)\delta_\varepsilon`$ integrates every feasible $f$ and $-f$ to at most 0, hence every
feasible $f$ to 0; the function equal to $`\min_{y \ne x} c(x, y) > 0`$ at a single point $x$ and to 0 elsewhere is
feasible, so the signed measure is 0 and $`\mu_G = \mu_H`$ (they have no mass at $`\varepsilon`$).
(v) Triangle inequality, symmetry and Lemma 1. $`\square`$

(iv) is the pseudometric property of BRANCH-CONST ([Bl19], Cor. 6.1) in the directed typed setting, and (v) is its
immediate consequence; the reverse triangle inequality of the branch bound is what metric indexing for graph
similarity search exploits [BBSK21]. It matters here because it certifies values between two exact computations.

Optimal transport between multisets of local structures is not new. The Tree Mover's Distance [CJ22] is an
unnormalised OT between the multisets of computation trees of two graphs, the smaller multiset padded with blank
trees, and is a close relative of (iii) at depth 1; Wasserstein Weisfeiler–Lehman kernels [TGL+19] compare graphs by
the Wasserstein distance between their WL node embeddings. Neither is stated as a GED bound. What (ii) adds is the
explicit $`\ell_1`$ embedding $`\varphi`$ of the branch cost, which gives the metric property used in (iv) and the
relaxations of Section 5.

Consequences. $`\mathrm{GED}(G, G + e) = 1 + \nu`$ for an edge $e$ with $`\nu`$ new end vertices: inserting them
and the edge is an edit path of length $`1 + \nu`$, and every edit operation changes $`|V| + |E|`$ by at most one.
Adding one edge to $G$ therefore changes $`d_B(G, P)`$ by at most 1, 2 or 3 depending on whether the edge has
0, 1 or 2 new end vertices (the two branch changes cost $`\tfrac12`$ each, a new vertex with one edge
$`\tfrac32`$, a new vertex with a self-loop 2), for every prototype at once. This certificate concerns the
unnormalised value $`d_B`$ only. It does not transfer to the normalised features of Section 10, whose denominators
change with $G$, nor to LOF scores, which depend on the reference states and are not Lipschitz in the features in
general. The embedding does not make $`W_c`$ easy: an optimal transport with an $`\ell_1`$ ground cost in dimension
2 or more does not split into one-dimensional problems; splitting it only gives a lower bound (MLB, Section 5).

## 4. The branch cost is not a tree metric

**Proposition 2.** The restriction of $c$ to the four branches with one vertex type, no incoming edge and outgoing
multisets $`x_1 = \emptyset`$, $`x_2 = \{\mathsf b, \mathsf b\}`$, $`x_3 = \{\mathsf b\}`$, $`x_4 = \{\mathsf a,
\mathsf a\}`$ violates the four-point condition, so $c$ is not a tree metric.

*Proof.* Here $`c = \tfrac12 \Gamma(O, O')`$: $`c_{12} = 1`$, $`c_{13} = \tfrac12`$, $`c_{14} = 1`$,
$`c_{23} = \tfrac12`$, $`c_{24} = 1`$, $`c_{34} = 1`$. The three pair sums are $`c_{12} + c_{34} = 2`$ and
$`c_{13} + c_{24} = c_{14} + c_{23} = \tfrac32`$. A metric is a tree metric (realisable as path lengths in a tree with
non-negative edge weights) if and only if, for every four points, the two largest of these sums are equal [Bu74].
$`\square`$

The linear-time optimal assignment of Kriege et al. [KGBW19] requires a tree metric, and EmbAssi [BSK22], which notes
that the branch cost "in general is not a tree metric", builds linear-time bounds from tree metrics. By Proposition 2
these algorithms cannot be run on $c$ itself: they compute $`W_{d_T}`$ for a tree metric $`d_T \ne c`$, for instance
the ultrametric of CPT in Section 5, which gives a different value in general (examples E2 and E4 there). We know of no
algorithm that computes $`d_B`$ exactly without solving the transportation problem; we have not proved that none
exists.

## 5. Relaxations

All quantities of this section are in half units, as in `isgad.bounds.relaxations` (keys `SIZE`, `LMF`, `CPT`,
`DLB`, `MLB`). Let $`\hat\mu_G = \mu_G + |V_H|\delta_\varepsilon`$ and $`\hat\mu_H = \mu_H + |V_G|\delta_\varepsilon`$
(mass $`N = |V_G| + |V_H|`$ each), with $`\tau(\varepsilon) = \varepsilon`$ and $`I(\varepsilon) = O(\varepsilon) =
\emptyset`$. For a map $g$ from branches to integers, $`g_\#\hat\mu`$ is the image measure on $`\mathbb{Z}`$; for two
integer measures of equal mass, $`W_1(\alpha, \alpha') = \sum_{k \in \mathbb{Z}} \big|\alpha((-\infty, k]) -
\alpha'((-\infty, k])\big|`$ is the one-dimensional transport distance with cost $`|k - k'|`$ (classical, see
[Vi09]). Let $`n^G_t`$ be the number of vertices of type $t$, $`\hat n^G_t = n^G_t`$ for $`t \in T`$ and
$`\hat n^G_\varepsilon = |V_H|`$, $`\hat n^H_\varepsilon = |V_G|`$, and $`E_G(\lambda)`$ the number of edges of
type $`\lambda`$. With $`\Delta V = |V_G| - |V_H|`$ and $`\Delta E = |E_G| - |E_H|`$:

```math
\begin{aligned}
\mathrm{SIZE} &= 2|\Delta V| + 2|\Delta E|,\\
\mathrm{LMF}  &= 2\,\Gamma(n^G, n^H) + 2\,\Gamma(E_G, E_H)
  \quad\text{(vertex-type and edge-type histograms)},\\
\mathrm{CPT}  &= \tfrac12 \sum_{\beta \in \mathcal{B}} \big|\mu_G(\beta) - \mu_H(\beta)\big|
  + \tfrac12 \sum_{t \in T} \big|n^G_t - n^H_t\big| + |\Delta V|,\\
\mathrm{DLB}  &= \sum_{t \in T \cup \{\varepsilon\}} \big|\hat n^G_t - \hat n^H_t\big|
  + W_1\big(|I|_\#\hat\mu_G, |I|_\#\hat\mu_H\big) + W_1\big(|O|_\#\hat\mu_G, |O|_\#\hat\mu_H\big),\\
\mathrm{MLB}  &= \sum_{t \in T \cup \{\varepsilon\}} \big|\hat n^G_t - \hat n^H_t\big|
  + \tfrac12 \sum_{\lambda \in \Lambda} \Big(W_1\big(I(\lambda)_\#\hat\mu_G, I(\lambda)_\#\hat\mu_H\big)
  + W_1\big(O(\lambda)_\#\hat\mu_G, O(\lambda)_\#\hat\mu_H\big)\Big)\\
  &\quad + \tfrac12 \Big(W_1\big(|I|_\#\hat\mu_G, |I|_\#\hat\mu_H\big) + W_1\big(|O|_\#\hat\mu_G, |O|_\#\hat\mu_H\big)\Big).
\end{aligned}
```

All five are known bounds. LMF is the simple label filter of graph similarity search, stated as SLF in [BSK22]
(Section 4.3.1, with the edge count in place of the edge-type histogram) and widely used in GED filtering, e.g.
[ZXL+12]. CPT is twice BRANCH-COMPACT [Z15] for directed branches: with $`D_1 = \sum_\beta \min(\mu_G(\beta),
\mu_H(\beta))`$ pairs of identical branches and $`D = \sum_t \min(n^G_t, n^H_t)`$ pairs of the same type,
BRANCH-COMPACT with unit costs is $`\max(|V_G|, |V_H|) - D_1 - \tfrac12(D - D_1)`$ ([Bl19], Sec. 6.1.7), and
expanding the absolute values gives $`\mathrm{CPT} = 2\max(|V_G|, |V_H|) - D_1 - D`$. DLB is the directed analogue of
EmbAssi's type-plus-degree bound [BSK22]. MLB is the projection lower bound of the earth mover's distance [CG97] taken
on the coordinate axes of the $`\ell_1`$ embedding of Proposition 1; it is exact coordinate by coordinate because the
ground cost is separable. All five are integers in half units: for CPT both sums have the parity of
$`|V_G| + |V_H|`$; for MLB, $`W_1(\alpha, \alpha')`$ has the parity of the difference of the first moments, and these
differences add up to $`4\Delta E`$ over the $`2|\Lambda| + 2`$ edge coordinates.

**Proposition 3.** (i) Each of SIZE, LMF, CPT, DLB and MLB is at most $`2 d_B(G, H)`$.
(ii) $`\mathrm{SIZE} \le \mathrm{LMF} \le \mathrm{MLB}`$ and $`\mathrm{SIZE} \le \mathrm{DLB}`$.
(iii) No other inequality between two of them holds for all pairs of graphs; in particular DLB and MLB are
incomparable, and so are CPT and each of the four others.
(iv) Each of the five, written $R$, is a pseudometric on graphs, so
$`|R(G', P) - R(G, P)| \le R(G, G') \le 2 d_B(G, G') \le 2\,\mathrm{GED}(G, G')`$: the relaxations have the
certificate of Proposition 1(v).

*Proof.* Two facts on transport: (F1) if $`c' \le c`$ pointwise, then $`W_{c'} \le W_c`$ (same couplings); (F2) if
$`c'(x, y) = \sum_k h_k(g_k(x), g_k(y))`$, then $`W_{c'}(\mu, \nu) \ge \sum_k W_{h_k}(g_{k\#}\mu, g_{k\#}\nu)`$,
because the image of a coupling of $`(\mu, \nu)`$ under $`(g_k, g_k)`$ is a coupling of the images. For the cost
$`2[t \ne t']`$, the transport between two type histograms of equal mass $N$ costs
$`2(N - \sum_t \min(p_t, q_t)) = \sum_t |p_t - q_t|`$. For a tree metric $`d_T`$ with edge weights $`w_e`$,
$`W_{d_T}(\mu, \nu) = \sum_e w_e |\mu(L_e) - \nu(L_e)|`$, where $`L_e`$ is the set of points below $e$ [EM12, KGW16].
By Proposition 1(iii), $`2 d_B = W_{2c}(\hat\mu_G, \hat\mu_H)`$.

(i) *MLB.* By Proposition 1(ii),

```math
2c(x, y) = 2[\tau(x) \ne \tau(y)] + \tfrac12 \sum_\lambda \big|I(\lambda)(x) - I(\lambda)(y)\big|
 + \tfrac12 \big||I|(x) - |I|(y)\big| + (\text{the same for } O);
```

apply (F2). *DLB.* By Proposition 1(i), $`\Gamma(X, Y) \ge \big||X| - |Y|\big|`$ with equality if $`Y = \emptyset`$,
so $`2c(x, y) \ge 2[\tau(x) \ne \tau(y)] + \big||I|(x) - |I|(y)\big| + \big||O|(x) - |O|(y)\big|`$, also when $x$ or
$y$ is $`\varepsilon`$; apply (F1) and (F2). *CPT.* Take the tree with a root, one node per type below the root
(weight $`\tfrac12`$), every branch below its type (weight $`\tfrac12`$), and $`\varepsilon`$ below the root (weight
1). Its distance $`d_T`$ is 0 for equal points, 1 for distinct branches of the same type, 2 for different types and 2
between $`\varepsilon`$ and a branch; $`d_T \le 2c`$ because $`\Gamma`$ is an integer that is positive when its
arguments differ, and $`2c(\beta, \varepsilon) \ge 2`$. The tree formula with leaf masses
$`\mu_G(\beta), \mu_H(\beta)`$, type masses $`n^G_t, n^H_t`$ and $`\varepsilon`$ masses $`|V_H|, |V_G|`$ gives CPT;
apply (F1). *LMF.* Fix $`\pi`$ with $k$ substitutions, $`k'`$ of which preserve the type:
$`k' \le \sum_t \min(n^G_t, n^H_t)`$, and the vertex terms of $`C_B(\pi)`$ are at least
$`(k - k') + (|V_G| - k) + (|V_H| - k) \ge \max(|V_G|, |V_H|) - \sum_t \min(n^G_t, n^H_t) = \Gamma(n^G, n^H)`$. With
the slots of Lemma 1, subadditivity gives $`\sum_p \tfrac12 \Gamma(O^G_p, O^H_p) \ge \tfrac12 \Gamma(E_G, E_H)`$,
since every edge is counted once as an out-edge of its source (as histograms of edge types, $`\sum_p O^G_p = E_G`$ and
$`\sum_p O^H_p = E_H`$), and the same for the in-side. Hence $`C_B(\pi) \ge \Gamma(n^G, n^H) + \Gamma(E_G, E_H)`$ for
every $`\pi`$. *SIZE* follows from (ii).

(ii) By Proposition 1(i), $`\mathrm{LMF} = \sum_t |n^G_t - n^H_t| + |\Delta V| + \sum_\lambda |E_G(\lambda) -
E_H(\lambda)| + |\Delta E|`$, which is at least SIZE because $`\lVert p - q \rVert_1 \ge \big||p| - |q|\big|`$. The type
term of DLB and MLB is $`\sum_{t \in T} |n^G_t - n^H_t| + |\Delta V|`$ (the $`\varepsilon`$ coordinate contributes
$`\big||V_H| - |V_G|\big|`$), which is at least $`2|\Delta V|`$. For integer measures of equal mass, $`W_1(\alpha,
\alpha')`$ is at least the difference of their first moments ($`k \mapsto k`$ is 1-Lipschitz); the first moment of
$`O(\lambda)_\#\hat\mu_G`$ is $`E_G(\lambda)`$ and that of $`|O|_\#\hat\mu_G`$ is $`|E_G|`$ ($`\varepsilon`$ contributes
0), and the same on the in-side. Hence $`\mathrm{MLB} \ge \text{type term} + \sum_\lambda |E_G(\lambda) -
E_H(\lambda)| + |\Delta E| = \mathrm{LMF}`$ and $`\mathrm{DLB} \ge \text{type term} + 2|\Delta E| \ge
\mathrm{SIZE}`$.

(iii) Examples, all vertices of one type, edge types $`\mathsf a, \mathsf b`$ (values in half units, computed by
hand and checked numerically):

| | $G$ | $H$ | SIZE | LMF | CPT | DLB | MLB | $`2d_B`$ |
|---|---|---|---|---|---|---|---|---|
| E1 | $`u \xrightarrow{\mathsf a} w`$ | $`u \xrightarrow{\mathsf b} w`$ | 0 | 2 | 2 | 0 | 2 | 2 |
| E2 | $`u \xrightarrow{\mathsf a} u`$ | $`u \xrightarrow{\mathsf a} w`$ | 2 | 2 | 3 | 2 | 2 | 4 |
| E3 | $`u \xrightarrow{\mathsf a} w,\ w \xrightarrow{\mathsf b} u`$ | $`u \xrightarrow{\mathsf b} w,\ w \xrightarrow{\mathsf a} w`$ | 0 | 0 | 2 | 2 | 1 | 2 |
| E4 | $`u \xrightarrow{\mathsf a} w,\ w \xrightarrow{\mathsf a} x`$ | $`u \xrightarrow{\mathsf a} w`$ | 4 | 4 | 2 | 4 | 4 | 4 |

E1 refutes LMF <= SIZE, MLB <= SIZE, LMF <= DLB and MLB <= DLB; E3 refutes DLB <= SIZE, MLB <= LMF, DLB <= LMF and
DLB <= MLB; E2 (CPT above the four others) refutes CPT <= X for each of them, and E4 (CPT below SIZE, the smallest of
the four others by (ii)) refutes X <= CPT. These are the 16 ordered pairs not covered by (ii).

(iv) Every relaxation is a sum of terms $`|\phi(G) - \phi(H)|`$ for numbers that depend on one graph only (sizes,
type counts, branch multiplicities, and the counts $`S_G(x)`$ of vertices whose coordinate exceeds $x$, since
$`W_1(g_\#\hat\mu_G, g_\#\hat\mu_H) = \sum_{x \ge 0} |S_G(x) - S_H(x)|`$ with the $`\varepsilon`$ points at 0), or of
$`2\Gamma`$ between histograms of one graph each (LMF; $`\Gamma`$ is a metric by Proposition 1(i)). A sum of such
terms is a pseudometric; conclude with (i) for the pair $`(G, G')`$ and Lemma 1. $`\square`$

`tests/test_bounds.py` checks (i) and (ii) on random multigraphs.

Every relaxation is a sum of absolute differences of counts, or of cumulative counts at integer points, and one
event of the stream (a branch moving by one edge, or a new vertex together with one more $`\varepsilon`$ point at 0
in $`\hat\mu_H`$) changes $O(1)$ of these terms, so all five can be maintained in $O(1)$ per edge and prototype,
i.e. $O(m)$ per edge (plus memory for the counts); Proposition 4 counts the costs of $`d_B`$ in the same way, per
event and prototype. Only CPT needs to identify the branch classes of $G$; the streaming implementation
(`isgad.bounds.prefix_relaxations`) interns them with an additive 64-bit hash without checking the stored branch, so
its streaming CPT is exact only up to hash collisions (the engine of Section 6 checks every hash hit). The maximum of
the five bounds is also a lower bound of $`2 d_B`$, strictly larger than each of them on some of the examples; we do
not use it.

## 6. Exact maintenance along an edge stream

Fix a prototype $P$ (the engine does the following for every $`P_j`$ independently).

**Events.** An edge $`(x, y, \lambda)`$ of the stream is processed as two *events*, first for $x$, then for $y$: if
the end vertex is already in $G$, it *moves* to the branch with one more outgoing (for $x$) or incoming (for $y$)
edge of type $`\lambda`$; otherwise a new vertex is *inserted* with the branch it has after this edge. A self-loop on
an existing vertex is an outgoing move followed by an incoming move; on a new vertex, one insertion. Each event
changes the branch histogram by one unit. Between the two events of an edge the histogram is not that of a graph,
but $`\mathcal{T}(\cdot, P)`$ is defined for any histogram, and values are only read after the second event.

**State and invariant.** Rows are the live class slots of $G$ and the dummy row $`\varepsilon`$; columns are the
classes of $P$ and $`\varepsilon`$. A class is an immutable branch, so the cost row $`M_{r\cdot} = 2c(\beta_r, \cdot)`$
of a slot never changes while the slot holds that branch; the code stores it as a base row plus a lazy offset,
$`M_{rk} = C_{rk} + o_r`$. The engine keeps an integral flow $f$, integer potentials $`u_r, v_k`$ and a value $V$
such that, with reduced costs $`\rho_{rk} = M_{rk} - u_r - v_k`$:

* (I1) $f \ge 0$ is feasible for the supplies $`n_a`$, $`n_\varepsilon = |V_P|`$ and demands $`m_b`$,
  $`m_\varepsilon = |V_G|`$;
* (I2) $`\rho_{rk} \ge 0`$ for all $r, k$;
* (I3) $`f_{rk} > 0 \Rightarrow \rho_{rk} = 0`$;
* (I4) $`V = \sum_{rk} M_{rk} f_{rk}`$.

(I) implies $`V = 2 d_B(G, P)`$: for every feasible $g$, $`\sum M g = \sum \rho\, g + \sum_r n_r u_r + \sum_k m_k v_k
\ge \sum_r n_r u_r + \sum_k m_k v_k = \sum M f`$, with equality for $f$ by (I3); then Lemma 2. Initially ($G$ empty)
there is no class row, $`f_{\varepsilon b} = m_b`$, $`u_\varepsilon = 0`$, $`v_b = M_{\varepsilon b}`$,
$`v_\varepsilon = 0`$, which satisfies (I) without any solve. `StreamGED.check()` verifies (I) on demand.

A *defect state* $`(r_0, k_0)`$ satisfies (I2)–(I4), and (I1) except that row $`r_0`$ sends one unit less than its
supply and column $`k_0`$ receives one unit less than its demand.

**Lemma 3a (one stage; classical).** From a defect state $`(r_0, k_0)`$ the following stage restores (I). Run Dijkstra
from $`r_0`$ on the residual graph with lengths $`\rho`$: forward arcs $`r \to k`$ for all pairs (length
$`\rho_{rk} \ge 0`$) and backward arcs $`k \to r`$ for $`f_{rk} > 0`$ (length 0 by (I3)). A popped column $k$ gets its
distance $`d_k`$, the rows with flow into it are reached at $`d_r = d_k`$ and relax all their arcs. Ties go to $`k_0`$;
the search stops when $`k_0`$ is popped at distance $D$; while the rows of a column popped at distance $D$ are being
reached, it stops reaching them as soon as the tentative distance of $`k_0`$ is at most $D$ (*early stop*; this is the
termination rule of the shortest augmenting path method of Jonker and Volgenant [JV87], independent of GED). Then set
$`u_r \mathrel{+}= D - d_r`$ for every reached row, $`v_k \mathrel{-}= D - d_k`$ for every popped column, and augment
one unit along the tree path from $`r_0`$ to $`k_0`$ (forward arcs $+1$, backward arcs $-1$). With
`early_stop=False` the engine runs the textbook stage instead (ties broken by column index, every row with flow into
a popped column is reached); the proof covers both.

*Proof.* The forward arc $`r_0 \to k_0`$ exists, so $`D \le \rho_{r_0 k_0} < \infty`$. Columns are popped in
non-decreasing order of distance; reached rows have $`d_r \le D`$; popped columns $`d_k \le D`$ with $`d_{k_0} = D`$.
An unpopped column $k$ has tentative distance $`\delta_k \ge D`$ ($`k_0`$ is popped with the smallest tentative
distance) and $`\delta_k \le d_r + \rho_{rk}`$ for every reached row $r$. Apart from $`r_0`$, rows are only reached at
the pop of a column. Besides $`k_0`$, only the last column popped before $`k_0`$, call it $`k_\ell`$, can keep
unreached rows with flow into it, and $`d_{k_\ell} = D`$ (the early stop only happens at distance $D$). Let $`\rho'`$
be the new reduced costs.

* Reached $r$, popped $k$: $`\rho' = \rho + d_r - d_k \ge 0`$, since $`d_k \le d_r + \rho`$ (either $k$ was popped
  before $r$ was reached, $`d_k \le d_r`$, or after the relaxation of the arc).
* Reached $r$, unpopped $k$: $`\rho' = \rho - (D - d_r) \ge 0`$, since $`d_r + \rho \ge \delta_k \ge D`$.
* Unreached $r$: $`\rho' = \rho + (D - d_k)[k \text{ popped}] \ge \rho \ge 0`$.

Complementary slackness: let $`f_{rk} > 0`$, so $`\rho = 0`$. If $r$ is reached and $k$ popped, $r$ was reached no
later than at the pop of $k$ (no row is reached after the pop of $`k_\ell`$), so $`d_r \le d_k \le d_r + 0`$ and
$`\rho' = 0`$. If $r$ is reached and $k$ unpopped, $`D \le \delta_k \le d_r \le D`$ and $`\rho' = 0`$. If $r$ is not
reached, either $k$ is unpopped ($`\rho' = \rho`$) or $k$ is $`k_\ell`$ or $`k_0`$, both at distance $D$
($`\rho' = \rho`$); any other popped column had all its flow rows reached. So (I2) and (I3) hold after the dual
update. The path ends with the forward arc from the predecessor row $`r'`$ of $`k_0`$, with
$`D = d_{r'} + \rho_{r' k_0}`$, hence $`\rho' = 0`$; every row on the path was reached through a backward arc
(positive flow, $`\rho' = 0`$) from a popped column whose predecessor arc is tight for the same reason. Augmenting
adds a unit on tight arcs and removes one from arcs that carry at least one, so $f$ stays non-negative and (I3) holds;
the defects of $`r_0`$ and $`k_0`$ are repaired and every other balance is unchanged; $V$ is updated with the costs of
the path arcs (I4). $`\square`$

This is one stage of the Hungarian method, i.e. one successive-shortest-path step with the usual potential update
[AMO93, Ch. 9]. The early stop and the tie rule only skip rows and columns whose potential change would be zero, and
the stage returns the same flow and potentials with and without them: before the first pop at distance $D$ the two
runs coincide (the tie rule only acts when $`k_0`$ is at the minimum, which is then $D$, and the early stop only breaks
when $`\delta_{k_0} \le d_k`$, which forces $`d_k = D`$); afterwards every reached row has $`d_r = D`$ and cannot
strictly lower $`\delta_{k_0} \ge D`$, so the predecessor of $`k_0`$ is set in both runs by the first row, in the
common order, that gives $`\delta_{k_0} = D`$, and its predecessor chain was fixed before; rows and columns handled
only by the textbook run have zero potential change. Checked on 37,524 random states (`scripts/check_stages.py`; all
switch combinations of the other rules): identical flows, potentials and values.

**Lemma 3b (delta rows and saturated rows).** Let $`\beta = (\tau, I, O)`$ gain one outgoing edge of type
$`\lambda`$, $`\beta' = (\tau, I, O + e_\lambda)`$. For every class $b$ of $P$, in half units,

```math
M(\beta', b) - M(\beta, b) = \big[\,|O| \ge |O_b|\,\big] - \big[\,O(\lambda) < O_b(\lambda)\,\big] \in \{-1, 0, 1\},
\qquad
M(\beta', \varepsilon) - M(\beta, \varepsilon) = 1,
```

and symmetrically with $I$ for an incoming edge. All entries of the row grow by exactly 1 (the row is *saturated*)
if and only if $`|O| \ge \max_b |O_b|`$ and $`O(\lambda) \ge \max_b O_b(\lambda)`$.

*Proof.* $`\max(|O| + 1, y) - \max(|O|, y) = [|O| \ge y]`$ and $`\min(O(\lambda) + 1, z) - \min(O(\lambda), z) =
[O(\lambda) < z]`$; the other types and the vertex type do not change. The row grows by 1 everywhere iff the first
bracket is 1 and the second is 0 for every $b$. $`\square`$

The row of the new branch is therefore obtained from the old row in $O(B)$, with entries changed by $`-\tfrac12`$,
0 or $`+\tfrac12`$ edit operations; building it from the branch costs $`O(L + (B + 1)s)`$, where $s$ is the number of
edge types present in the branch (the engine collects this support once, then visits only its entries in every
column).

**Lemma 3 (incremental correctness).** Each operation below maps a state satisfying (I) for the histogram before an
event to a state satisfying (I) for the histogram after it. Hence $`V_j = 2 d_B(G_t, P_j)`$ exactly after every edge
and for every prototype, whatever combination of the optional rules is used (`StreamGED(delta_rows, saturated,
inplace, early_stop)`; the defaults use all of them).

1. *Insertion* (the incremental assignment step [TU07]: a new row and a new column). The class $s$ of the new branch
   gains one unit of supply and $`\varepsilon`$ one unit of demand. If $s$ is not live, its row is created with
   $`u_s = \min_k (M_{sk} - v_k)`$, which satisfies (I2) and carries no flow. This is a defect state
   $`(s, \varepsilon)`$: if $`\rho_{s\varepsilon} = 0`$ the unit is put on $`(s, \varepsilon)`$, which keeps (I3);
   otherwise a stage runs (Lemma 3a).
2. *Move* of a vertex from class $a$ to class $`s \ne a`$ (live, or new with its row from Lemma 3b and
   $`u_s = \min_k (M_{sk} - v_k)`$). One unit is removed from an arc $`(a, k^*)`$ with $`f_{ak^*} > 0`$ (it exists
   since $`n_a \ge 1`$); removing flow keeps (I2) and (I3). This is a defect state $`(s, k^*)`$, repaired as in 1. If
   $a$ becomes empty, its row carries no flow and is deleted. Any $`k^*`$ is correct; the engine picks one with
   $`\rho_{sk^*} = 0`$ when there is one, so that no stage is needed (*released unit*).
3. *Saturated move to a new class.* By Lemma 3b, $`M_{s\cdot} = M_{a\cdot} + 1`$. Setting $`u_s = u_a + 1`$ gives
   $`\rho_{s\cdot} = \rho_{a\cdot}`$, so every flow column of $a$ is tight for $s$ and the unit moves from
   $`(a, k^*)`$ to $`(s, k^*)`$ without a stage (row $s$ is stored as the base row of $a$ with offset $`o_a + 1`$).
4. *In-place row change.* If $a$ has one vertex and the hash lookup finds no live slot holding $`\beta'`$, slot $a$
   takes the branch (and is re-registered under the hash of $`\beta'`$). The lookup can miss a slot that holds
   $`\beta'`$ (after a removal inside a probe chain, or after 64 probes); the in-place change is valid for any singleton
   slot whatever the lookup says, and the second slot with the same branch only splits a class (Section 2). Formally:
   slot $a$ takes the branch
   $`\beta'`$: its costs become $`M'_{a\cdot} = M_{a\cdot} + \delta`$ (Lemma 3b) and $`u'_a = \min_k(M'_{ak} - v_k) =
   u_a + \min_k(\rho_{ak} + \delta_k)`$, which restores (I2). This is the row change of the dynamic Hungarian
   algorithm [MSD07] for a row of unit supply. The single unit of $a$ is on an arc $`(a, k^*)`$ with
   $`\rho_{ak^*} = 0`$, so $`\rho'_{ak^*} = \delta_{k^*} - \min_k(\rho_{ak} + \delta_k)`$. If it is 0, (I3) holds and
   $V$ grows by $`\delta_{k^*}`$ (one fused $O(B)$ pass, no stage); otherwise the unit is removed (defect state
   $`(a, k^*)`$) and a stage runs. With `inplace=False` this case is a move (item 2) to a new slot.
5. *Saturated in-place change.* If $`\delta \equiv 1`$, then $`o_a \mathrel{+}= 1`$, $`u_a \mathrel{+}= 1`$,
   $`V \mathrel{+}= 1`$ leave every reduced cost and every flow unchanged: $O(1)$.

*Proof.* Given in each item: (I1) holds by construction of the supplies and demands, (I2) and (I3) by the choice of
the new potentials, the fact that removing flow never breaks complementary slackness, and Lemma 3a; (I4) because $V$
is updated with every flow change. A slot holding the same branch as another live slot (after a hash collision or a
missed lookup) only splits a class, which does not change the optimum (Section 2); the saturated move of item 3 is
likewise valid whenever the target slot is new. $`\square`$

*Assumption on the stream.* A vertex keeps the type it has at its first edge; the engine ignores the type given with
its later edges. `branches.vertex_branches` and `branches.class_histogram` keep the last type seen instead, so the
two agree only when the types of every vertex are consistent along its graph, which holds on StreamSpot (0 conflicts
among 5,735,015 vertices, `results/algo/streamspot_stats.json`). The implementation numbers vertex and edge types in
one joint vocabulary of size $`L \ge \max(|T|, |\Lambda|)`$ (35 on StreamSpot: 9 vertex and 26 edge types).

**Proposition 4b (stage-free saturated events; number of stages).** For every combination of the switches:
(i) a move whose row is saturated (Lemma 3b) runs no stage, whether it changes a singleton slot in place, creates a
slot or joins an existing slot; (ii) for a prototype $P$, the number of stages over a stream that builds $G$ is at most

```math
N_P(G) = \sum_{u \in V_G} \Big(1 + \sum_{\sigma \in \{\mathrm{in}, \mathrm{out}\}} \min\big(\nu_\sigma(u),\,
K_\sigma\big)\Big), \qquad K_\sigma = h^{\max}_\sigma + \sum_\lambda \ell^{\max}_\sigma(\lambda),
```

where $`\nu_\sigma(u)`$ is the number of $`\sigma`$-moves of $u$, $`h^{\max}_\sigma = \max_b |X^\sigma_b|`$ and
$`\ell^{\max}_\sigma(\lambda) = \max_b X^\sigma_b(\lambda)`$ over the classes $b$ of $P$ ($`h^{\max}_\sigma = 0`$ for
$`d_B^+`$); (iii) with delta rows on, a stream of $`|E|`$ edges costs
$`O\big(|E|(L + \sum_j (B_j + 1)) + \sum_j N_{P_j}(G)(B_j + 1)(A^* + B_j + 2)\big)`$, amortised over the doublings
and in expectation over the hash table, where $`A^*`$ is the largest number of live slots.

*Proof.* (i) A live row $a$ carries flow, so by (I2)-(I3) $`u_a = \min_k(M_{ak} - v_k)`$. The new row is
$`M_{a\cdot} + 1`$. In place with the saturated rule: item 5; without it, the fused pass of item 4 gets $`\delta
\equiv 1`$, so no reduced cost changes. A new slot $s$: item 3, or, without the saturated rule, $`u_s = \min_k(M_{sk}
- v_k) = u_a + 1`$. An existing live slot $s$: costs depend on branches only, so $`M_{s\cdot} = M_{a\cdot} + 1`$ and
$`u_s = u_a + 1`$ because $s$ is live. In the last two cases $`\rho_{s\cdot} = \rho_{a\cdot}`$, every flow column
of $a$ is admissible for $s$, the released unit is taken on one of them, and no stage runs. (ii) Stages run only at
insertions (one per vertex) and at non-saturated moves, at most one per event and prototype. A $`\sigma`$-move from a
multiset of size $h$ with $`\ell`$ elements of type $`\lambda`$ is not saturated iff $`h < h^{\max}_\sigma`$ or
$`\ell < \ell^{\max}_\sigma(\lambda)`$; $h$ grows by one at every $`\sigma`$-move of $u$ and $`\ell`$ at every one of
type $`\lambda`$. (iii) With delta rows, a row is built from a branch only when an insertion creates a slot, for a
branch with at most two edge types: $`O(L + B)`$; every other operation outside a stage is $`O(B + 1)`$ per prototype
(Proposition 4). $`\square`$

The bound is output-sensitive in the degrees of $G$, not in the change of the optimum, and it is weak when the
prototypes contain hubs ($`K_\sigma`$ then exceeds the degree of almost every vertex of $G$; see
`results/algo/REVISION.md` for the StreamSpot values). Checked on 3,000 random streams with all 16 switch
combinations, $`d_B`$ and $`d_B^+`$ (`scripts/check_stages.py`, `results/theory_checks/stages.json`): 120,530
saturated moves, none ran a stage, no event ran more than one stage, and the bound always held (24,005 stages in
total against a summed bound of 79,093).

`tests/test_engine.py` checks (I) with `StreamGED.check()` and the value against from-scratch solves after every
edge, for every combination of the four switches and for both $`d_B`$ and $`d_B^+`$ (Section 8).

**What is classical and what is specific.** One successive-shortest-path stage after a unit change of supply and
demand is standard re-optimisation of min-cost flow [AMO93]; adding a row and a column to a solved assignment problem
is the incremental assignment step of Toroslu & Üçoluk [TU07], which Volgenant [Vo08] notes was already in the
literature; re-optimising after a changed row is the dynamic Hungarian algorithm of Mills-Tettey, Stentz & Dias
[MSD07] (G. A. Mills-Tettey is also published as G. A. Korsah). Lemma 3a is written out because [MSD07] is a technical
report and because we use that the early stop leaves the result unchanged. Supply and demand changes and row cost
changes are the rim and cost operators of the parametric transportation problem [ST72]; the early stop is the
termination rule of Jonker and Volgenant [JV87]; the in-place row change is the row change of [MSD07] on a row of
supply 1. The parts specific to the GED setting are: the class costs (an edge only moves supply between immutable
cost rows, costs never change); the $O(B)$ delta rows with entries in $`\{-\tfrac12, 0, +\tfrac12\}`$ (Lemma 3b); the
saturation criterion and the stage-free saturated events (Proposition 4b); and the dummy classes, an $`\varepsilon`$ row of supply $`|V_P|`$ and an $`\varepsilon`$ column whose demand $`|V_G|`$ grows
with $G$, balanced by the free arc $`(\varepsilon, \varepsilon)`$. The two closest works use the same principle in
other settings. Chang et al. [CFY+22] apply the dynamic Hungarian algorithm [MSD07] inside A\* to compute branch-match
lower bounds of sibling search nodes ($`O(n^2)`$ per bound after an $`O(n^3)`$ solve); their graphs are fixed and the
change is a forbidden cell per child (the class formulation avoids, in the streaming setting, the cost changes that
they identify as the obstacle for their stronger bound; inside their search the obstacle remains). Xu & Ding [XD24] maintain an exact optimal transport under mass moves between
points, insertion and deletion of points of zero mass, and point moves; a branch move is a unit mass move to a
possibly new point. ISGAD differs in the setting (one edge-streamed graph against $m$ fixed prototypes, exactness of
a GED bound after every edge) and in the GED-specific rules, not in the re-optimisation principle.

## 7. Complexity

**Proposition 4.** Let $A$ be the number of live slots of $G$ (it can exceed the number of distinct classes after a
missed lookup) and $B$ the number of classes of the prototype. Per event and prototype the engine spends $O(1)$ on a
saturated in-place change; $O(B + 1)$ on a delta row, an in-place change, a saturated move, the dual minimum and the
choice of the released unit; $`O(L + (B + 1)s) \subseteq O((B + 1)L)`$ to build a row from a branch with $s$ edge types
(a new single-edge class at an insertion, $`s \le 2`$, or any new or changed row when delta rows are switched off);
and, when a stage runs,

```math
O\big(S\,(A + B + 2) + R\,(B + 1)\big) \;\subseteq\; O\big((B + 1)(A + B + 2)\big),
```

where $S \le B + 1$ is the number of popped columns and $R \le A + 1$ the number of reached rows (the $+1$ and $+2$
terms keep the bound right for an empty prototype, $B = 0$; the previous version of this note wrote
$`O(S(A + B) + RB) \subseteq O(B(A + B))`$, which is wrong for $B = 0$). Branch bookkeeping costs $O(L)$ per event,
shared by the $m$ prototypes (an additive 64-bit hash updated in $O(1)$, copies of the label counts, at most 64 probes
with an $O(L)$ comparison on a hit) plus expected $O(1)$ hash-table operations; doubling the slot arrays costs
amortised $`O(\sum_j (B_j + 1))`$ per created slot.

*Proof.* Each pop scans the $B + 1$ tentative distances (no heap) and the $A + 1$ rows for backward arcs (flows are
stored densely); each reached row relaxes $B + 1$ columns; the dual update and the augmentation are $O(A + B)$.
$`\square`$

$A \le |V_G|$ is not bounded by any function of the prototype: inputs can make the number of classes grow with the
graph (a vertex sending $i$ edges to vertex $`w_i`$ for $`i = 1, \dots, k`$ creates $k$ distinct in-degrees with
$`k(k+1)/2`$ edges), so the worst case per event, $`O((B + 1)(A + B + 2))`$, grows with $G$. Beyond the stage count of
Proposition 4b we prove no amortised bound on the work of the stages. The
engine keeps dense cost, flow and transposed-flow arrays of $`3\,A_{\mathrm{cap}} \sum_j (B_j + 1)`$ 32-bit
integers (one $`A_{\mathrm{cap}} \times (B_j + 1)`$ block per prototype, no padding), where the number of class
slots $`A_{\mathrm{cap}}`$ starts at 16 and doubles when every slot is live, so that $`A_{\mathrm{cap}} = 16`$ if the
peak number $`A_{\mathrm{peak}}`$ of live classes is at most 16 and $`A_{\mathrm{cap}} < 2 A_{\mathrm{peak}}`$
otherwise; slots are handed out in the same order whatever the capacity, so growth changes no flow, dual or value
(`results/algo/MEMORY.md`).

*Measurements* (`results/engine_stats.json`; measured averages, not bounds). One pass over the 92,555,343 StreamSpot
edges against the 10 prototypes of split ALL, seed 0 (graphs 563, 528, 427, 465, 191, 100, 246, 289, 94 and 82, with
306 to 554 branch classes): 5.7 M insertions and 179.4 M moves, 95.8 % of the moves in place. Of the
$`1.85 \times 10^9`$ (event, prototype) updates, 23.6 % are saturated in-place changes ($O(1)$), 64.1 % end with the
unit on an admissible arc after the $O(B)$ pass, and 12.3 % run a stage, which pops 7.2 columns and reaches 5.9 rows
on average (both counts include the target column and the source row). The engine
processed 22,300 edges per second per core (4,145 s summed over workers, an older engine run with many workers in
parallel on a loaded machine; the throughput of the current engine is in `results/algo/REVISION.md`). The
distribution of stage sizes, and hence the worst case met in practice, was not recorded.

## 8. One-sided containment $`d_B^+`$

**Definition.** $`d_B^+(G, P)`$ is the optimal value of the same assignment problem (the Riesen–Bunke matrix of
Section 1, or the class problem of Section 2, whose proof does not depend on the costs) with

```math
c^+(\beta, \beta') = [\tau \ne \tau'] + \tfrac12\,\Gamma^+(I, I') + \tfrac12\,\Gamma^+(O, O'),
\qquad
\Gamma^+(X, Y) = \sum_\lambda \max\big(X(\lambda) - Y(\lambda), 0\big) = |X| - \sum_\lambda \min\big(X(\lambda), Y(\lambda)\big),
```

$`c^+(\beta, \varepsilon) = 1 + \tfrac12(|I| + |O|)`$ (deleting a vertex of $G$ is unchanged), $`c^+(\varepsilon,
\beta') = 0`$ (inserting a vertex of $P$ is free) and $`c^+(\varepsilon, \varepsilon) = 0`$. Only what $G$ has in
excess of $P$ is charged; $`d_B^+`$ is not symmetric.

**Precedents.** We did not find this exact quantity (a branch assignment between directed typed multigraphs with
free insertion of the vertices of $P$ and one-sided multiset costs $`\Gamma^+`$), nor its exact maintenance along an
edge stream, in the literature we searched. Its ingredients are known. Grafil [YYH05] filters substructure
similarity queries with a summed one-sided feature-miss count, i.e. $`\Gamma^+`$ over feature frequencies, and TALE
[TP08] matches a query vertex only to data vertices whose neighbourhood contains its own up to a bounded number of
misses. Tu et al. [TMY+20] bound inexact subgraph matching by a rectangular assignment in which every template vertex
carries half of the costs of its incident edges and unused target vertices are free; with free edge additions it is
one-sided. Their edge term is a per-neighbour minimum rather than a multiset $`\Gamma^+`$, and template vertices
cannot be deleted. Semi-relaxed Gromov–Wasserstein [VFC+22] is a one-sided OT comparison of graphs that relaxes the
marginal of the target. $`d_B^+`$ is the branch-level combination of these ingredients; what this note adds for it
is Proposition 5 and the exact streaming maintenance.

**Subgraph edit distance.** $G \subseteq G'$ means $`V_G \subseteq V_{G'}`$ with the same types and
$`X^G_{uw} \le X^{G'}_{uw}`$ for all $u, w$ (not necessarily induced); $G$ embeds in $P$ if it is isomorphic to a
subgraph of $P$, i.e. there is an injection $`\psi : V_G \to V_P`$ preserving types with $`X^G_{uw} \le
X^P_{\psi(u)\psi(w)}`$. $`\mathrm{SED}(G, P)`$ is the minimum number of unit operations among vertex deletion (of a
vertex without edges), edge deletion, vertex type change and edge type change, applied to $G$ only, after which $G$
embeds in $P$ (always finite: delete everything). SED is asymmetric and is used as such in graph similarity learning
[RGM+22]. Equivalently, $`\mathrm{SED}(G, P) = \min_S \mathrm{GED}(G, S)`$ over the subgraphs $S$ of $P$: dropping
from an edit path every inserted vertex and edge together with all operations on it leaves a valid path, not longer,
from $G$ to the subgraph of $S$ without the inserted elements.

**Proposition 5.**
(i) $`d_B^+(G, P) \le \mathrm{SED}(G, P)`$.
(ii) $`d_B^+(G, P) \le d_B(G, P)`$.
(iii) Monotonicity: $`G \subseteq G' \Rightarrow d_B^+(G, P) \le d_B^+(G', P)`$.
(iv) $`d_B^+(G, P) = 0`$ if and only if there is a type-preserving injection $`\psi : V_G \to V_P`$ with
$`I_u \le I^P_{\psi(u)}`$ and $`O_u \le O^P_{\psi(u)}`$ for every $u$. In particular, if $G$ embeds in $P$ (for
instance if $G$ is a prefix of the edge stream of $P$), then $`d_B^+(G, P) = 0`$.
(v) Lipschitz certificate: for all graphs $`G, G'`$, $`|d_B^+(G', P) - d_B^+(G, P)| \le d_B(G, G') \le
\mathrm{GED}(G, G')`$.
(vi) For one more edge $e$: $`0 \le d_B^+(G + e, P) - d_B^+(G, P) \le \mathrm{GED}(G, G + e)`$, i.e. at most 1, 2 or 3.
(vii) $`d_B^+(G, P) \ge \max(0, |V_G| - |V_P|)`$: every vertex map deletes at least $`|V_G| - |V_P|`$ vertices of $G$,
each at cost at least 1.

*Proof.* Properties of $`\Gamma^+`$: (a) subadditive, $`\Gamma^+(X_1 + X_2, Y_1 + Y_2) \le \Gamma^+(X_1, Y_1) +
\Gamma^+(X_2, Y_2)`$, from $`(x_1 + x_2 - y_1 - y_2)^+ \le (x_1 - y_1)^+ + (x_2 - y_2)^+`$; (b) non-increasing in $Y$
and non-decreasing in $X$; (c) $`\Gamma^+ \le \Gamma`$, since $`|X| \le \max(|X|, |Y|)`$; (d)
$`\Gamma^+(X + e_\lambda, Y) - \Gamma^+(X, Y) = [X(\lambda) \ge Y(\lambda)]`$.

(i) Let $`\sigma`$ be an optimal sequence and $`\psi`$ an embedding of its result in $P$. No vertex is created, so every
vertex $u$ of $G$ is either deleted (one operation, after all its edges are deleted) or kept with final type
$`\tau_P(\psi(u))`$ (at least $`[\tau(u) \ne \tau(\psi(u))]`$ operations). For kept $u, w$, the edges from $u$ to $w$
that are neither deleted nor retyped form a sub-multiset $U$ of $`X_{uw}`$ whose types are final, and the final
multiset embeds in $`X^P_{\psi(u)\psi(w)}`$, so $`U \le \min(X_{uw}, X^P_{\psi(u)\psi(w)})`$ and these edges take at
least $`|X_{uw}| - |U| \ge \Gamma^+(X_{uw}, X^P_{\psi(u)\psi(w)})`$ operations; if $u$ or $w$ is deleted they take
$`|X_{uw}|`$. Charge every pair half to its source (out) and half to its target (in), as in Lemma 1. For a kept $u$,
by (a) and (b), the out-terms add up to at least $`\Gamma^+(O_u, \sum_{w \text{ kept}} X^P_{\psi(u)\psi(w)}) \ge
\Gamma^+(O_u, O^P_{\psi(u)})`$ (deleted targets contribute pairs $`(X_{uw}, \emptyset)`$), and the same for the
in-terms; for a deleted $u$ they add up to $`|O_u|`$ and $`|I_u|`$. Summing, $`|\sigma|`$ is at least the cost of the
assignment "$u \mapsto \psi(u)$ for kept $u$, deletion otherwise, insertion (free) of the other vertices of $P$",
hence at least $`d_B^+`$.
(ii) $`c^+ \le c`$ entrywise by (c) and $`c^+(\varepsilon, \cdot) = 0`$, on the same feasible set.
(iii) Let $`\pi'`$ be optimal for $`(G', P)`$ and $`\pi`$ its restriction to $`V_G`$. For $`u \in V_G`$,
$`I^G_u \le I^{G'}_u`$ and $`O^G_u \le O^{G'}_u`$ with the same type, so by (b) the substitution and deletion costs of
$u$ do not increase. The terms of the vertices of $`V_{G'} \setminus V_G`$ (all $`\ge 0`$) disappear, and the
vertices of $P$ they were substituted with are inserted at cost 0. Hence $`d_B^+(G, P) \le C^+(\pi) \le C^+(\pi') =
d_B^+(G', P)`$.
(iv) $`c^+(x, y) = 0`$ for two branches iff the types agree, $`I \le I'`$ and $`O \le O'`$ (property (b) and
$`\Gamma^+(X, Y) = 0 \iff X \le Y`$), and $`c^+(x, \varepsilon) \ge 1`$; so the cost of an assignment is 0 iff it
deletes nothing and every substitution has cost 0. If $`\psi`$ embeds $G$ in $P$, $`I_u = \sum_w X_{wu} \le
\sum_w X^P_{\psi(w)\psi(u)} \le I^P_{\psi(u)}`$ by injectivity, and likewise for $O$.
(v) *Mixed triangle inequality:* $`c^+(x, z) \le c(x, y) + c^+(y, z)`$ for all $`x, y, z \in \mathcal{B} \cup
\{\varepsilon\}`$ (case analysis on which of them is $`\varepsilon`$; for three branches,
$`\Gamma^+(X, Z) \le \Gamma^+(X, Y) + \Gamma^+(Y, Z) \le \Gamma(X, Y) + \Gamma^+(Y, Z)`$). *Padding:* adding the
same mass $k$ at $`\varepsilon`$ to both padded histograms does not change the optimum of any cost with
$`c(\varepsilon, \varepsilon) = 0`$. *Gluing:* pad $`\mu_{G'}`$, $`\mu_G`$ and $`\mu_P`$ to the common mass
$`|V_{G'}| + |V_G| + |V_P|`$, glue an optimal coupling of $`(G', G)`$ for $c$ with an optimal coupling of $`(G, P)`$ for
$`c^+`$ along the common marginal, and apply the mixed triangle inequality: $`d_B^+(G', P) \le d_B(G', G) +
d_B^+(G, P)`$. Exchange $G$ and $G'$, and use Lemma 1. (The previous version of this note stated only the one-edge
case (vi), and used $`\mathrm{GED}(G, G + e) = 1 + \nu`$ without proof; see Section 3.)
(vi) The lower bound is (iii), the upper bound (v) with $`G' = G + e`$ and Section 3.
(vii) As stated. $`\square`$

`tests/test_onesided.py` checks (i), (iii) and (iv) against brute-force SED on tiny multigraphs.

**Maintenance.** Lemmas 2, 3 and 3a never use the form of the costs; only Lemma 3b changes. In half units, for one
more outgoing edge of type $`\lambda`$, by (d),

```math
M^+(\beta', b) - M^+(\beta, b) = \big[\,O(\lambda) \ge O_b(\lambda)\,\big] \in \{0, 1\},
\qquad M^+(\beta', \varepsilon) - M^+(\beta, \varepsilon) = 1,
```

i.e. entries change by 0 or $`+\tfrac12`$ edit operations, and the row is saturated iff $`O(\lambda) \ge \max_b
O_b(\lambda)`$ (no degree condition, so every row saturated for $`d_B`$ is saturated for $`d_B^+`$). The insertion row
costs 0: initially $`V = 0`$, $`v_b = 0`$, $`f_{\varepsilon b} = m_b`$. `StreamGED(bank, onesided=True)` maintains
$`d_B^+`$ this way, and the from-scratch functions of `isgad.branches` take `onesided=True`;
`tests/test_onesided.py` checks the engine against them after every edge.

**What it gives.** By (iii), $`d_B^+`$ never decreases along the stream, and adding vertices and edges to a graph
cannot lower it; by (v) it has the same Lipschitz certificate as $`d_B`$. These are statements about the raw value
only: features divided by the graph size can decrease when the graph grows, and no statement is made here about any
detector built on them (an earlier version of this note discussed evasion; that discussion was dropped).

**What it does not capture.** Missing behaviour is free, so (1) $`d_B^+(G, P) = 0`$ whenever the branches of $G$ can
be injected into dominating branches of $P$ of the same type, in particular whenever $G$ embeds in $P$: an attack
built only from benign branches, within the capacity of one prototype, scores 0 against it (and, since it only
depends on the branch histograms, $`d_B^+`$ is blind to rewiring, like $`d_B`$: with one vertex type and one edge
type, a directed 3-cycle has $`d_B^+ = 0`$ against a directed 4-cycle although $`\mathrm{SED} = 1`$); (2) a graph
that performs a different benign-looking activity (activity substitution), or a different mix of benign branches, is
not penalised as long as it fits under some prototype. The symmetric $`d_B`$ with the stage-conditional detector
covers (2) and $`d_B^+`$ the "extra behaviour" case: they are complementary. Since every branch beyond the capacity
of the prototype is charged, $`d_B^+`$ also grows with the size of benign graphs: a fixed threshold, which keeps the
guarantee above, flags more benign graphs as they grow, and thresholds that depend on the size or the stage give the
guarantee up.

## 9. Remark: edge deletions and sliding windows

Not implemented in the engine. Deleting an edge $`(x, y, \lambda)`$ moves $x$ to the branch with one fewer outgoing
$`\lambda`$-edge and $y$ to the branch with one fewer incoming one: the moves of Lemma 3 in the reverse direction,
with rows from Lemma 3b with the roles of $`\beta`$ and $`\beta'`$ exchanged. With $h$ and $`\ell`$ the size and the
$`\lambda`$-count of the multiset before the deletion, in half units,
$`\Delta_b = -[h > h_b] + [\ell \le \ell_b(\lambda)] \in \{-1, 0, 1\}`$ for $`d_B`$,
$`\Delta_b = -[\ell > \ell_b(\lambda)] \in \{-1, 0\}`$ for $`d_B^+`$, and $`\Delta_\varepsilon = -1`$ (checked
exhaustively on $`\{0..3\}^2`$ by `scripts/check_theory.py`). A vertex that loses its last edge leaves $G$: remove one unit from an arc $`(a, k_1)`$ of its class and,
unless $`k_1 = \varepsilon`$, one unit from an arc $`(r_2, \varepsilon)`$ with positive flow (it exists because the
$`\varepsilon`$ column had a demand of at least 1); this is a defect state $`(r_2, k_1)`$ repaired by one stage
(Lemma 3a). Correctness follows from Lemma 3. The engine has no code for it; `scripts/check_theory.py` checks the
extension with a pure-Python reference implementation of the class problem (41,930 states after 14,008 edge
deletions and 5,222 vertex removals). $`d_B^+`$ is then no longer monotone along the window.

## 10. Detection with (incremental) LOF

A graph after $n$ edges is represented by its distances to $m$ prototypes: the normalised distances
$`\tilde d_B(G_n, P_j) = d_B(G_n, P_j) / (|V_G| + |E_G| + |V_{P_j}| + |E_{P_j}|) \in [0, 1]`$ (the denominator is the
cost of deleting $G$ and inserting $`P_j`$, i.e. $`C_B`$ of the empty map) and the residuals
$`(d_B(G_n, P_j) - \Delta_{size}) / (|V_G| + |E_G|) \ge 0`$, with $`\Delta_{size} = \big||V_G| - |V_{P_j}|\big| +
\big||E_G| - |E_{P_j}|\big| = \mathrm{SIZE}/2`$ (Proposition 3). The residual is 0 for instance when every branch of $G$
is dominated by a distinct branch of $`P_j`$ of the same type (assign them: the cost is $`|\Delta V| + |\Delta E|`$).
The prototypes are selected among the complete benign training graphs by class-wise spanning selection (median of
every activity, then the farthest graph, as in LEADS [KLAS21]; $m$ divided equally among the activities). Graph
streams were embedded by bipartite GED to prototypes before, with GED recomputed for every graph of a stream of
whole graphs [ZAL18]; here the graphs themselves grow and the distances are updated after every edge. The same
pipeline accepts $`d_B^+`$ and the relaxations of Section 5 in place of $`d_B`$ (see `src/isgad/features.py` for the
exact feature layouts).

Detection is stage-conditional (`src/isgad/detectors.py`): the stages are $`q = \mathrm{round}(2^{i/4})`$; the
reference set of stage $q$ contains every training graph after $`\min(q, |E|)`$ edges; a test graph with $n$ edges is
scored by its state at the largest stage $`q \le n`$ against that reference set, so that states are always compared
with states of the same size. Conditioning the reference on the progress of a growing object is not new: UNICORN
[HPB+20] models each training provenance graph as an ordered sequence of meta-states (clusters of its temporally
ordered sketches), predictive process monitoring trains one model per prefix length [LCD+15, TDLM19], and in the
terms of conditional anomaly detection [SWJR07] the number of edges is a context attribute. Only the combination
with exact prototype distances of training states of the same number of edges is specific to ISGAD. The score is
the logarithm of the LOF of Breunig et al. [BKNS00] ($k$ neighbours, identical states merged); the threshold of a
stage is the $`1 - \alpha`$ quantile of out-of-fold scores of its reference states (folds of whole training graphs).

The LOF of a database is maintained with the incremental LOF of Pokrajac, Lazarevic & Latecki [PLL07]
(`src/isgad/ilof.py`): an insertion or a deletion recomputes k-distances, reachability distances, lrd and LOF only on
the affected points (reverse neighbours and their neighbours), and every value equals the LOF recomputed from
scratch after the operation (`tests/test_ilof.py`). It is used when the reference databases change during the
stream: benign graphs verified by an analyst are added (and old ones can be removed), and in the unsupervised setting
every graph state is inserted when it is reached and scored by its own, continuously updated, LOF
(`src/isgad/online.py`, `scripts/run_ilof.py`).

## References

* [AMO93] R. K. Ahuja, T. L. Magnanti, J. B. Orlin. *Network Flows: Theory, Algorithms, and Applications*. Prentice
  Hall, 1993.
* [BG18] D. B. Blumenthal, J. Gamper. Improved lower bounds for graph edit distance. *IEEE TKDE* 30(3):503-516, 2018.
  [doi:10.1109/TKDE.2017.2772243](https://doi.org/10.1109/TKDE.2017.2772243)
* [BGB17] S. Bougleux, B. Gaüzère, L. Brun. A Hungarian algorithm for error-correcting graph matching. *GbRPR*, LNCS
  10310, pp. 118-127, 2017. [doi:10.1007/978-3-319-58961-9_11](https://doi.org/10.1007/978-3-319-58961-9_11)
* [BKNS00] M. M. Breunig, H.-P. Kriegel, R. T. Ng, J. Sander. LOF: identifying density-based local outliers. *ACM
  SIGMOD*, 2000.
* [Bl19] D. B. Blumenthal. *New Techniques for Graph Edit Distance Computation*. PhD thesis, Free University of
  Bozen-Bolzano, 2019. [arXiv:1908.00265](https://arxiv.org/abs/1908.00265). GEDLIB:
  [ged::BranchUniform](https://dbblumenthal.github.io/gedlib/classged_1_1BranchUniform.html).
* [BSK22] F. Bause, E. Schubert, N. M. Kriege. EmbAssi: embedding assignment costs for similarity search in large
  graph databases. *Data Mining and Knowledge Discovery* 36(5):1728-1755, 2022.
  [doi:10.1007/s10618-022-00850-3](https://doi.org/10.1007/s10618-022-00850-3)
* [BBSK21] F. Bause, D. B. Blumenthal, E. Schubert, N. M. Kriege. Metric indexing for graph similarity search.
  *SISAP*, LNCS, pp. 323-336, 2021. [doi:10.1007/978-3-030-89657-7_24](https://doi.org/10.1007/978-3-030-89657-7_24)
* [Bu74] P. Buneman. A note on the metric properties of trees. *Journal of Combinatorial Theory, Series B*
  17(1):48-50, 1974.
* [CFY+22] L. Chang, X. Feng, K. Yao, L. Qin, W. Zhang. Accelerating graph similarity search via efficient GED
  computation. *IEEE TKDE*, 2022. [doi:10.1109/TKDE.2022.3153523](https://doi.org/10.1109/TKDE.2022.3153523)
* [CG97] S. Cohen, L. Guibas. The earth mover's distance: lower bounds and invariance under translation. Technical
  report, Department of Computer Science, Stanford University, 1997.
  [doi:10.21236/ada358270](https://doi.org/10.21236/ada358270)
* [CJ22] C.-Y. Chuang, S. Jegelka. Tree Mover's Distance: bridging graph metrics and stability of graph neural
  networks. *NeurIPS*, 2022. [arXiv:2210.01906](https://arxiv.org/abs/2210.01906)
* [EM12] S. N. Evans, F. A. Matsen. The phylogenetic Kantorovich-Rubinstein metric for environmental sequence
  samples. *Journal of the Royal Statistical Society, Series B* 74(3):569-592, 2012.
* [GHWB23] A. Goyal, X. Han, G. Wang, A. Bates. Sometimes, you aren't what you do: mimicry attacks against
  provenance graph host intrusion detection systems. *NDSS*, 2023.
* [Hi41] F. L. Hitchcock. The distribution of a product from several sources to numerous localities. *Journal of
  Mathematics and Physics* 20:224-230, 1941.
* [HPB+20] X. Han, T. Pasquier, A. Bates, J. Mickens, M. Seltzer. UNICORN: runtime provenance-based detector for
  advanced persistent threats. *NDSS*, 2020. [doi:10.14722/ndss.2020.24046](https://doi.org/10.14722/ndss.2020.24046)
* [ITAW18] I. Incer, M. Theodorides, S. Afroz, D. Wagner. Adversarially robust malware detection using monotonic
  classification. *ACM IWSPA*, 2018. [doi:10.1145/3180445.3180449](https://doi.org/10.1145/3180445.3180449)
* [JV87] R. Jonker, A. Volgenant. A shortest augmenting path algorithm for dense and sparse linear assignment
  problems. *Computing* 38(4):325-340, 1987. [doi:10.1007/BF02278710](https://doi.org/10.1007/BF02278710)
* [KGBW19] N. M. Kriege, P.-L. Giscard, F. Bause, R. C. Wilson. Computing optimal assignments in linear time for
  approximate graph matching. *IEEE ICDM*, pp. 349-358, 2019.
  [doi:10.1109/ICDM.2019.00045](https://doi.org/10.1109/ICDM.2019.00045)
* [KGW16] N. M. Kriege, P.-L. Giscard, R. C. Wilson. On valid optimal assignment kernels and applications to graph
  classification. *NeurIPS*, 2016. [arXiv:1606.01141](https://arxiv.org/abs/1606.01141)
* [KLAS21] A. E. Kiouche, S. Lagraa, K. Amrouche, H. Seba. A simple graph embedding for anomaly detection in a
  stream of heterogeneous labeled graphs (LEADS). *Pattern Recognition* 112:107746, 2021.
  [doi:10.1016/j.patcog.2020.107746](https://doi.org/10.1016/j.patcog.2020.107746)
* [LCD+15] A. Leontjeva, R. Conforti, C. Di Francescomarino, M. Dumas, F. M. Maggi. Complex symbolic sequence
  encodings for predictive monitoring of business processes. *BPM*, LNCS, pp. 297-313, 2015.
  [doi:10.1007/978-3-319-23063-4_21](https://doi.org/10.1007/978-3-319-23063-4_21)
* [MSD07] G. A. Mills-Tettey (also published as G. A. Korsah), A. Stentz, M. B. Dias. The dynamic Hungarian algorithm
  for the assignment problem with changing costs. Technical report CMU-RI-TR-07-27, Carnegie Mellon University, 2007.
* [Mu57] J. Munkres. Algorithms for the assignment and transportation problems. *SIAM Journal on Applied
  Mathematics* 5(1):32-38, 1957. [doi:10.1137/0105003](https://doi.org/10.1137/0105003)
* [MWW+23] K. Mukherjee, J. Wiedemeier, T. Wang, J. Wei, F. Chen, M. Kim, M. Kantarcioglu, K. Jee. Evading
  provenance-based ML detectors with adversarial system actions. *USENIX Security*, 2023.
* [PLL07] D. Pokrajac, A. Lazarevic, L. J. Latecki. Incremental local outlier detection for data streams. *IEEE
  CIDM*, 2007. [doi:10.1109/CIDM.2007.368917](https://doi.org/10.1109/CIDM.2007.368917)
* [RB09] K. Riesen, H. Bunke. Approximate graph edit distance computation by means of bipartite graph matching.
  *Image and Vision Computing* 27(7):950-959, 2009.
  [doi:10.1016/j.imavis.2008.04.004](https://doi.org/10.1016/j.imavis.2008.04.004)
* [RGM+22] R. Ranjan, S. Grover, S. Medya, V. Chakaravarthy, Y. Sabharwal, S. Ranu. GREED: a neural framework for
  learning graph distance functions. *NeurIPS*, 2022. [arXiv:2112.13143](https://arxiv.org/abs/2112.13143)
* [ST72] V. Srinivasan, G. L. Thompson. An operator theory of parametric programming for the transportation
  problem I and II. *Naval Research Logistics Quarterly* 19(2):205-225 and 227-252, 1972.
  [doi:10.1002/nav.3800190202](https://doi.org/10.1002/nav.3800190202)
* [SWJR07] X. Song, M. Wu, C. Jermaine, S. Ranka. Conditional anomaly detection. *IEEE TKDE* 19(5):631-645, 2007.
  [doi:10.1109/TKDE.2007.1009](https://doi.org/10.1109/TKDE.2007.1009)
* [TDLM19] I. Teinemaa, M. Dumas, M. La Rosa, F. M. Maggi. Outcome-oriented predictive process monitoring: review
  and benchmark. *ACM TKDD* 13(2):17, 2019. [doi:10.1145/3301300](https://doi.org/10.1145/3301300)
* [TGL+19] M. Togninalli, E. Ghisu, F. Llinares-López, B. Rieck, K. Borgwardt. Wasserstein Weisfeiler-Lehman graph
  kernels. *NeurIPS*, 2019. [arXiv:1906.01277](https://arxiv.org/abs/1906.01277)
* [TMY+20] T. K. Tu, J. D. Moorman, D. Yang, Q. Chen, A. L. Bertozzi. Inexact attributed subgraph matching. *IEEE
  BigData*, pp. 2575-2582, 2020. [doi:10.1109/BigData50022.2020.9377872](https://doi.org/10.1109/BigData50022.2020.9377872)
* [TP08] Y. Tian, J. M. Patel. TALE: a tool for approximate large graph matching. *IEEE ICDE*, pp. 963-972, 2008.
  [doi:10.1109/ICDE.2008.4497505](https://doi.org/10.1109/ICDE.2008.4497505)
* [TU07] I. H. Toroslu, G. Üçoluk. Incremental assignment problem. *Information Sciences* 177(6):1523-1529, 2007.
  [doi:10.1016/j.ins.2006.05.004](https://doi.org/10.1016/j.ins.2006.05.004)
* [VFC+22] C. Vincent-Cuaz, R. Flamary, M. Corneli, T. Vayer, N. Courty. Semi-relaxed Gromov-Wasserstein divergence
  with applications on graphs. *ICLR*, 2022. [arXiv:2110.02753](https://arxiv.org/abs/2110.02753)
* [Vi09] C. Villani. *Optimal Transport: Old and New*. Springer, 2009.
* [Vo08] A. Volgenant. An addendum on the incremental assignment problem. *Information Sciences* 178(23):4583, 2008.
  [doi:10.1016/j.ins.2008.07.020](https://doi.org/10.1016/j.ins.2008.07.020)
* [vZBH+19] S. J. van Zelst, A. Bolt, M. Hassani, B. F. van Dongen, W. M. P. van der Aalst. Online conformance
  checking: relating event streams to process models using prefix-alignments. *International Journal of Data Science
  and Analytics* 8(3):269-284, 2019. [doi:10.1007/s41060-017-0078-6](https://doi.org/10.1007/s41060-017-0078-6)
* [WPS06] K. Wang, J. J. Parekh, S. J. Stolfo. Anagram: a content anomaly detector resistant to mimicry attack.
  *RAID*, LNCS 4219, pp. 226-248, 2006. [doi:10.1007/11856214_12](https://doi.org/10.1007/11856214_12)
* [XD24] X. Xu, H. Ding. A novel skip orthogonal list for dynamic optimal transport problem. *AAAI*
  38(18):20838-20846, 2024. [doi:10.1609/aaai.v38i18.30073](https://doi.org/10.1609/aaai.v38i18.30073)
* [YYH05] X. Yan, P. S. Yu, J. Han. Substructure similarity search in graph databases. *ACM SIGMOD*, pp. 766-777,
  2005. [doi:10.1145/1066157.1066244](https://doi.org/10.1145/1066157.1066244)
* [Z13] W. Zheng, L. Zou, X. Lian, D. Wang, D. Zhao. Graph similarity search with edit distance constraint in large
  graph databases. *ACM CIKM*, pp. 1595-1600, 2013. [doi:10.1145/2505515.2505723](https://doi.org/10.1145/2505515.2505723)
* [Z15] W. Zheng, L. Zou, X. Lian, D. Wang, D. Zhao. Efficient graph similarity search over large graph databases.
  *IEEE TKDE* 27(4):964-978, 2015. [doi:10.1109/TKDE.2014.2349924](https://doi.org/10.1109/TKDE.2014.2349924)
* [ZAL18] D. Zambon, C. Alippi, L. Livi. Concept drift and anomaly detection in graph streams. *IEEE TNNLS*
  29(11):5592-5605, 2018. [doi:10.1109/TNNLS.2018.2804443](https://doi.org/10.1109/TNNLS.2018.2804443)
* [ZTW+09] Z. Zeng, A. K. H. Tung, J. Wang, J. Feng, L. Zhou. Comparing stars: on approximating graph edit distance.
  *PVLDB* 2(1):25-36, 2009. [doi:10.14778/1687627.1687631](https://doi.org/10.14778/1687627.1687631)
* [ZXL+12] X. Zhao, C. Xiao, X. Lin, W. Wang. Efficient graph similarity joins with edit distance constraints. *IEEE
  ICDE*, 2012. [doi:10.1109/ICDE.2012.91](https://doi.org/10.1109/ICDE.2012.91)
