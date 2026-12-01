# Related work: positioning notes for the ISGAD algorithm paper

Working notes for writing the related-work section and the novelty claims. Citation keys refer to
`paper/refs.bib`. Searches and checks were done on 2026-11-30.

* `refs.bib` has **87 entries. All 87 were checked** on a primary or authoritative source: Crossref
  DOI records, publisher pages (JMLR, NeurIPS proceedings, CVF, DROPS, CMU RI), OpenReview, the arXiv
  API, the DOI resolver, and one Library of Congress record through Open Library. No entry is
  unverified. A few fields are left out because no accessible source confirmed them (see Section 5).
* The search for prior art used web search, the arXiv API (title and abstract queries), and Crossref
  and OpenAlex bibliographic queries. dblp and SpringerLink blocked automated access, and Google
  Scholar was not queried. "Not found" below means not found by these searches. It does not mean the
  work does not exist.

---

## 0. Novelty threats (read first)

**Main finding.** We found no prior work that keeps an *exact* GED lower bound (branch-based or other)
up to date after every edge of a growing graph. We also found none that does this against a fixed set
of prototypes, or that maintains a one-sided (containment) branch bound along a stream. **Nothing we
found refutes the core claim.**

Several findings do limit what the paper may claim. The paper has to state them itself, before a
reviewer does.

1. **Re-optimising an assignment after a small change is classical.**
   * One successive-shortest-path / Hungarian stage after a unit change of supply and demand is
     textbook min-cost-flow re-optimisation (`ahuja1993network`, `tomizawa1971some`,
     `edmonds1972theoretical`).
   * Adding a row and a column to a solved assignment is `toroslu2007incremental`, and
     `volgenant2008addendum` notes this was already known.
   * Repairing an assignment after a row of costs changes is the dynamic Hungarian algorithm
     (`millstettey2007dynamic`).
   * A July 2026 preprint by Toroslu (`toroslu2026incremental`) again computes an exact assignment
     incrementally. It adds one row and column at a time, keeps the dual potentials optimal, and needs
     one augmenting path per step. It is concurrent work with the same mechanism, applied to crowd
     tracking.
   * **Consequence:** never claim "an incremental/dynamic Hungarian algorithm" as a contribution.

2. **Dynamic Hungarian is already used for branch-match GED lower bounds.** `chang2023accelerating`
   (TKDE, early access 2022, vol. 35, 2023) computes its relaxed anchor-aware branch-match bound
   (lbBMao) for all children of an A\* node with the dynamic Hungarian algorithm. They cite Korsah,
   Stentz and Dias, CMU-RI-TR-07-27, the same report as `millstettey2007dynamic`. The cost is
   O((|V(q)|+|V(g)|)^3) for the first child and O((|V(q)|+|V(g)|)^2) for each later child. We checked
   this in the author copy.
   * **Consequence:** "first incremental computation of a branch lower bound" is **false**.
   * Our setting differs. In theirs, both graphs are fixed and the partial mapping changes between
     sibling nodes. In ours, one graph receives edits, the bound is exact after every edit, and the
     problem is solved on branch classes, not vertices.
   * Their paper also says the stronger bound lbBMa *cannot* be sped up this way, "because the branch
     structures for different children are different, and thus the edge weights in the bipartite graph
     ... may be completely different". This is exactly the obstacle that ISGAD's class formulation
     removes. An edge moves at most two units of supply between cost rows that never change. Quote
     this sentence (paraphrased) when explaining why the class view matters.

3. **Exact dynamic optimal transport exists.** `xu2024novel` (AAAI 2024) keeps an exact OT plan when
   the weights or locations of points change. It runs network-simplex pivots, finding each pivot in
   expected O(1) time with a 2D skip orthogonal list and completing it in expected O(|V|) time.
   * ISGAD's class-level problem is an OT problem whose updates are unit mass moves, so their method
     applies in principle.
   * **Consequence:** the paper must present ISGAD as a *GED-specific* instance of exact dynamic OT.
     Its contributions are the reduction (immutable class cost rows, ε classes with growing demand),
     the O(B) delta rows with entries in {-1/2, 0, +1/2}, the O(1) saturated rule, in-place singleton
     rows and the early stop. It is not a new dynamic-OT algorithm.
   * **Missing comparison a reviewer may ask for:** we have no comparison against Xu and Ding, and none
     against a warm-started network simplex. The development version of POT documents a
     `potentials_init` warm start for `ot.emd`, but the installed POT 0.9.4 has no such argument. Either
     add the comparison, or say that it is missing and why.
   * The existing baselines in `results/bench/` cover the other direction: vertex-level dynamic
     Hungarian at 52.6 ms/edge against ISGAD's 2.40 µs/edge (m = 1, first 20,000 edges,
     `bench_incremental.json`). They support the class-level argument against `millstettey2007dynamic`
     and `chang2023accelerating`.

4. **Streaming filters against fixed query graphs exist (for isomorphism).** `wang2009continuous`
   (ICDE 2009) and `chen2010continuous` (TKDE 2010) answer continuous subgraph-pattern queries over
   graph streams. They keep a light filter (node-neighbour-tree features projected into a vector
   space, plus dominance checks) that never misses a true answer while the target graphs change.
   * This is the closest *streaming filter* precedent.
   * Differences: their predicate is subgraph isomorphism (query ⊆ stream graph), not an edit
     distance; the filter is a yes/no candidate test, not the exact value of a GED bound; and the
     direction is the reverse of d_B+, which is 0 when the stream graph embeds in the prototype.
   * The continuous subgraph matching line (`kim2018turboflux`, `sun2022indepth`, `fan2013incremental`)
     maintains exact *matches* under updates (incremental view maintenance). It does not maintain
     distances.

5. **GED lower bounds on streams of whole graphs.** `kostakis2014classy` clusters a stream of call
   graphs with GED approximations and a lower bound to prune clusters. Each graph arrives complete, and
   nothing is maintained inside a graph.

6. **Distances to prototypes as features are not new.** Dissimilarity-space embedding
   (`pekalska2005dissimilarity`, `riesen2009classification`) and its use on graph streams with GED to
   prototypes (`zambon2018concept`) predate ISGAD. Only the exact per-edge maintenance of a
   bound-valued embedding is ours.

7. **Per-edge streaming of StreamSpot-like graphs is not new.** StreamSpot (`manzoor2016fast`) and LEADS
   (`kiouche2021simple`, same first author) update a sketch or embedding in O(1) per edge. LEADS is
   **107× faster** than ISGAD (d_B, m = 10) on one core: 4.14 M against 38.7 k edges/s
   (`results/leads_protocol/COST.md`). ISGAD's selling point is certified GED bounds, not speed.

8. **GED on time series of graphs** (`bunke2006computer`, `dickinson2004matching`) assumes unique node
   labels. The vertex correspondence is then fixed and GED is cheap (the aggregators we could read say
   O(n²)). Updating it per edge is trivial there. Our graphs have no correspondence.

9. **Terminology collisions to avoid or explain.**
   * Inves (`kim2019inves`) is "incremental partitioning-based verification".
   * `kim2022efficient` proposes "incremental GED computation algorithms that compute desired GED
     lower and upper bounds". This means refining bounds inside a static search.
   * `wang2021combinatorial` uses "dynamic embedding": embeddings reused inside A\*.
   * "Dynamic optimal transport" mostly means the Benamou–Brenier time-continuous formulation in the
     arXiv literature, which is unrelated.
   * None of these maintains a bound as a graph changes. Use "edge-by-edge maintenance along a stream"
     in the title and abstract, and define it.

10. **d_B itself and most of its properties are known.**
    * For undirected graphs, d_B is the branch bound of `zheng2013graph` and `zheng2015efficient`. It is
      BRANCH-CONST of `blumenthal2019new`, which equals BRANCH and BRANCH-FAST of
      `blumenthal2018improved` for constant costs.
    * Its pseudometric property is known for BRANCH-CONST (`blumenthal2019new`).
    * That the branch cost is not a tree metric is stated in `bause2022embassi` (EmbAssi).
    * The label filter is in `zhao2012efficient` and `bause2022embassi`. The tree-metric closed form of
      W1 is in `evans2012phylogenetic`, `kriege2016valid`, `le2019tree` and `kriege2019computing`.
    * New or "routine" parts only: the directed typed multigraph version, the explicit ℓ1/W1 statement,
      the MLB orders, and the counterexamples (DLB ≤ MLB and LMF ≤ DLB are false; CPT is incomparable).

11. **d_B+ precedents.**
    * One-sided feature-miss filters: Grafil (`yan2005substructure`) and TALE (`tian2008tale`).
    * A half-charged rectangular assignment with free target vertices: `tu2020inexact` (IEEE BigData
      2020).
    * One-sided OT for graphs: `vincentcuaz2022semirelaxed`. Partial OT: `chapel2020partial`.
    * The claim must be "the exact quantity (branch level, directed typed multigraphs, free insertions,
      Γ+) and its exact streaming maintenance", nothing broader.

12. **Theory.** `chen2024almost` (STOC 2024) gives almost-linear total time for min-cost flow on
    incremental graphs. That result decides when the min-cost flow first reaches a threshold under arc
    insertions. It is not a practical per-update exact value. A theory reviewer may still ask for a
    worst-case bound per update.
    * ISGAD's per-edge bound is O(1) for a saturated in-place change, O(B) for a delta row and the dual
      minimum, plus the cost of a Hungarian stage when one runs. It has no amortised guarantee.
    * `ramalingam1996computational` gives the vocabulary for bounded incremental computation (cost
      measured in the size of the change).

13. **Is incremental maintenance worth it?** Recomputing from scratch only at LEADS's 56–69 stages costs
    0.91–1.81× the incremental run over all edges (`COST.md`). Incremental maintenance therefore only
    pays off when values are needed after every edge, or on a much finer grid: per-edge recomputation is
    2,120–18,304× the incremental cost (extrapolated).
    * The paper must motivate the per-edge regime (anytime values, per-edge certificates and thresholds)
      as an algorithmic question.
    * It must not motivate it by detection quality, because ISGAD does not beat LEADS for detection
      (`results/leads_protocol/RESULTS.md`; mention this only as a limitation).

---

## 1. What the related-work section must say, group by group

**GED foundations.**
* GED was introduced for attributed relational graphs (`sanfeliu1983distance`, `bunke1983inexact`) and
  is surveyed in `gao2010survey`.
* Exact GED is NP-hard (`zeng2009comparing`). Exact solvers are A\*-type (`hart1968formal`,
  `abuaisheh2015exact`, `chang2020speeding`, `chang2023accelerating`) or (M)ILP formulations
  (`justice2006binary`, `lerouge2017new`; overview in `blumenthal2020exact`). We use a MILP only as
  ground truth on small instances (`src/isgad/exact.py`).
* The standard approximations reduce GED to a linear sum assignment problem with ε-padding
  (`riesen2009approximate`, `riesen2015structural`, `bougleux2017hungarian`) or to a QAP
  (`bougleux2017graph`). `blumenthal2020comparing` and GEDLIB (`blumenthal2019gedlib`) compare them.
* ISGAD does not compute GED. It maintains a lower bound, so this group is background only.

**Lower bounds and filters.**
* Filter-and-verify similarity search relies on cheap lower bounds: label/size filters
  (`zhao2012efficient`), star/branch structures (`zeng2009comparing`, `zheng2013graph`,
  `zheng2015efficient`), and LSAP-based bounds (`riesen2014computing`, `blumenthal2018improved`,
  Hausdorff `fischer2015approximation`).
* Also: anchor-aware and partition bounds inside A\* (`chang2020speeding`, `chang2023accelerating`,
  `kim2019inves`, `kim2022efficient`), embedding-based bounds (`bause2022embassi`,
  `kriege2019computing`), and recent comparisons and refinements of the branch bound
  (`chen2019efficient`, `chen2025efficient`: BED ≥ HED ≥ LED and BED+) and ILP-relaxation bounds
  (`dascenzo2025accelerating`, preprint).
* State that d_B is the branch / BRANCH-CONST bound extended to directed typed multigraphs, with the
  same Γ term and ½-charged edges, and that all these works compute bounds for *static* pairs.
* Report the tightness we measured: d_B / GED = 0.656 random, 0.946 perturbed, 0.956 contained,
  0.95–1.0 on StreamSpot fragments (`results/tightness/TIGHTNESS.md`).

**Learned and OT-based estimators.**
* GNN estimators (`bai2019simgnn`, `ranjan2022greed`, `piao2023computing`, `wang2021combinatorial`) and
  recent OT and heuristic estimators (`cheng2025computing`, `xu2025graph`) predict GED but give no
  lower-bound guarantee.
* One sentence is enough: ISGAD's values are certified bounds and exact for the bound.

**Assignment, transportation and their re-optimisation.**
* Branch classes turn the vertex assignment into a Hitchcock transportation problem
  (`hitchcock1941distribution`, `munkres1957algorithms`), solved by Hungarian / successive-shortest-path
  methods (`kuhn1955hungarian`, `tomizawa1971some`, `edmonds1972theoretical`, `jonker1987shortest`,
  `dijkstra1959note`; books `ahuja1993network`, `burkard2009assignment`).
* Re-optimisation after small changes: `toroslu2007incremental`, `volgenant2008addendum`,
  `millstettey2007dynamic`, `toroslu2026incremental` (preprint).
* Use inside GED search: `chang2023accelerating`. Exact dynamic OT: `xu2024novel`. Theory:
  `chen2024almost`.
* Say plainly: the re-optimisation principle is classical. ISGAD's contribution is the class reduction
  in which costs never change, plus the GED-specific rules and their measured effect. Disabling all four
  rules makes the engine 13.7–24.7× slower; the early stop alone accounts for 4.5–18.9× and delta rows
  for 3.9–10.2×.

**Optimal transport and assignment-based graph comparison.**
* d_B is an unnormalised W1 between branch multisets padded with ε points (`villani2009optimal`,
  `peyre2019computational`, `rubner2000earth`; solver `flamary2021pot`).
* Related OT/assignment graph comparisons: WWL (`togninalli2019wasserstein`), TMD (`chuang2022tree`),
  optimal assignment kernels (`kriege2016valid`). Tree-metric closed forms: `evans2012phylogenetic`,
  `le2019tree`, `kriege2019computing`.
* Explain why ISGAD cannot use them: the branch cost is not a tree metric (four-point condition,
  `buneman1974note`; stated in `bause2022embassi`). Hence the general transportation solver and
  relaxations (SIZE, LMF, CPT, DLB, MLB) that are each ≤ 2 d_B.

**One-sided containment (d_B+).**
* Grafil (`yan2005substructure`), TALE (`tian2008tale`), `tu2020inexact`, srGW
  (`vincentcuaz2022semirelaxed`) and partial OT (`chapel2020partial`).
* Say what is new: the exact branch-level quantity with free insertion of prototype vertices and Γ+.
  It is ≤ SED and ≤ d_B, monotone under supergraphs, and 0 on subgraphs of P. Its exact edge-by-edge
  maintenance is the same engine with a different Lemma 3b.

**Graph streams and dynamic graphs.**
* The per-edge model of graph streams (`mcgregor2014graph`).
* Streaming detectors on provenance-like heterogeneous graphs (`manzoor2016fast`, `kiouche2021simple`,
  `han2020unicorn`). The StreamSpot data come from `manzoor2016fast`.
* Change detection on graph streams with prototype dissimilarities (`zambon2018concept`), GED on time
  series of graphs with unique labels (`bunke2006computer`, `dickinson2004matching`), and clustering
  streams of call graphs with GED bounds (`kostakis2014classy`).
* Continuous subgraph search and matching (`wang2009continuous`, `chen2010continuous`,
  `kim2018turboflux`, `sun2022indepth`, `fan2013incremental`); anomaly-detection survey
  `akoglu2015graph`.
* Optional, if the provenance setting is described: online graph alignment for threat hunting
  (`milajerdi2019poirot`). Use it without any security claim.
* ISGAD is the first (to our search) to keep an exact GED bound per edge.

**Detection (limitations section only).** If the limitations section describes the LOF-based detector,
cite `breunig2000lof` and `pokrajac2007incremental`. State the negative head-to-head result against
LEADS with its numbers.

---

## 2. Closest prior art and how ISGAD differs

Axes: **(E)** exactness of the maintained value; **(P)** per-edge maintenance of a changing graph;
**(D)** directed, vertex- and edge-typed multigraphs; **(C)** class-level transportation; **(R)**
GED-specific rules (delta rows, saturated rule, in-place singleton rows, early stop).

| Prior work | What it does | Where ISGAD differs |
|---|---|---|
| `chang2023accelerating` (TKDE 2023) | Dynamic Hungarian for branch-match lower bounds of the sibling children of an A\* node. O(n²) per child after one O(n³) solve, on vertices of two fixed graphs. | (P) the graph changes, not the partial mapping. (C) classes, so costs never change and an edge is a supply move. (R). Their stronger bound lbBMa cannot be updated this way because branch structures change; this is the case ISGAD handles. |
| `millstettey2007dynamic` (CMU TR 2007) | Repairs an optimal assignment after cost changes. | (C) costs never change in ISGAD; balances do. Rows change only for in-place singleton classes. (R) O(B) delta rows and O(1) saturation, and the early-stopped stage. Measured vertex-level dynamic Hungarian: 52.6 ms/edge against 2.40 µs/edge (m = 1, `results/bench/bench_incremental.json`). |
| `toroslu2007incremental`, `volgenant2008addendum`, `toroslu2026incremental` | Exact incremental assignment (add a row and column; one augmenting path from optimal duals). | Same re-optimisation principle. ISGAD adds the GED reduction, ε classes with growing demand, (C) and (R), and m prototypes per stream. |
| `xu2024novel` (AAAI 2024) | Exact dynamic OT under weight/location changes; network-simplex pivots with a skip orthogonal list. | Generic method that applies in principle. ISGAD is specialised to unit moves between immutable class rows, with (R). **No experimental comparison yet.** |
| `zheng2013graph`, `zheng2015efficient`, `blumenthal2018improved`, `blumenthal2019new` | Branch lower bound (BRANCH-CONST) for static, undirected graph pairs. | (D) in/out label multisets, loops, parallel edges. (P) exact maintenance per edge. W1/ℓ1 statement, Lipschitz certificate, relaxation orders, d_B+. |
| `wang2009continuous`, `chen2010continuous` | Continuous subgraph-isomorphism filter over changing graphs; no false negatives. | Edit-distance bound with an exact value (E), not a yes/no candidate filter. The containment direction is reversed for d_B+. |
| `kostakis2014classy` | GED lower bounds to prune clusters for a stream of complete call graphs. | (P) within-graph, per-edge maintenance. (E) of a defined bound. |
| `zambon2018concept`, `riesen2009classification` | Graph → vector of (approximate) GED to prototypes; change detection on graph streams. | Exact bound-valued embedding, maintained per edge; no recomputation per graph. |
| `manzoor2016fast`, `kiouche2021simple` | O(1) per-edge sketch / embedding updates on StreamSpot. | Certified GED bound against prototypes rather than a heuristic similarity. 107× slower than LEADS (d_B, m = 10) and does not beat it in detection. |
| `yan2005substructure`, `tian2008tale`, `tu2020inexact`, `vincentcuaz2022semirelaxed`, `chapel2020partial` | One-sided / containment filters and relaxations. | d_B+ is the exact branch-level combination (Γ+, free prototype insertions, directed typed multigraphs) with exact streaming maintenance. |
| `kim2019inves`, `kim2022efficient`, `wang2021combinatorial` | "Incremental" or "dynamic" GED computation within one static search. | Name collision only. No changing graph. |
| `chen2024almost` (STOC 2024) | Almost-linear total time for min-cost flow on incremental graphs (threshold-crossing time). | Theory with arc insertions. ISGAD has supply moves on a fixed bipartite structure, exact values after every update, and practical constants. No amortised worst-case guarantee is claimed. |

---

## 3. Recent work found (2023–2026) and what to do with it

* `chang2023accelerating` (TKDE 35, 2023): cite as the closest GED-specific use of dynamic Hungarian
  (see above).
* `xu2024novel` (AAAI 2024): closest exact dynamic OT; needs discussion and ideally a comparison.
* `chen2024almost` (STOC 2024): theoretical incremental min-cost flow; one sentence.
* `cheng2025computing` (PACMMOD 3(1), 2025): GED estimation via OT, no bound.
* `xu2025graph` (PACMMOD 3(3), 2025): new GED heuristic and evaluation of learned methods.
* `chen2025efficient` (OASIcs 132, 2025): proves BED ≥ HED and BED ≥ LED for undirected graphs and
  proposes BED+. **Check whether BED / BED+ coincides with d_B on undirected graphs before writing the
  tightness section**, and cite it there.
* `dascenzo2025accelerating` (arXiv, Nov 2025): ILP-relaxation lower bound FORI-LP for GED similarity
  search, reported to dominate the branch-match bound. Cite it as a stronger but much more expensive
  static bound.
* `toroslu2026incremental` (arXiv, July 2026): exact incremental assignment; concurrent.
* `piao2023computing` (PVLDB 2023), `ranjan2022greed` (NeurIPS 2022): learned GED/SED.
* `sun2022indepth` (PVLDB 2022): continuous subgraph matching as incremental view maintenance.
* Searched without a relevant hit: "streaming / incremental / dynamic / online graph edit distance",
  "continuous graph similarity search edit distance", "dynamic earth mover's distance", "GED lower
  bound edge stream", "incremental bipartite GED". The hits were string or tree edit distance
  (e.g. dynamic tree edit distance hardness, arXiv 2511.09842) and node-similarity monitoring in edge
  streams. They are not GED and need not be cited.

---

## 4. References in `docs/method.md` that were not carried over

Left out because they fall outside the scope set for this paper (no security, mimicry or process-mining
claims):

* `[ITAW18]` (monotonic malware classifiers). Monotonicity of d_B+ under supergraphs is proved directly
  and needs no citation.
* `[GHWB23]`, `[MWW+23]` (mimicry attacks), `[WPS06]` (Anagram).
* `[LCD+15]`, `[TDLM19]`, `[vZBH+19]` (process mining) and `[SWJR07]` (conditional anomaly detection).

Re-add any of them only if the paper's scope changes. All other method.md references are in `refs.bib`,
with these mappings:

| method.md | refs.bib |
|---|---|
| [Z13] | `zheng2013graph` |
| [Z15] | `zheng2015efficient` |
| [BG18] | `blumenthal2018improved` |
| [Bl19] | `blumenthal2019new` |
| [BGB17] | `bougleux2017hungarian` |
| [BSK22] | `bause2022embassi` |
| [Bu74] | `buneman1974note` |
| [CFY+22] | `chang2023accelerating` |
| [CJ22] | `chuang2022tree` |
| [EM12] | `evans2012phylogenetic` |
| [Hi41] | `hitchcock1941distribution` |
| [HPB+20] | `han2020unicorn` |
| [KGBW19] | `kriege2019computing` |
| [KGW16] | `kriege2016valid` |
| [KLAS21] | `kiouche2021simple` |
| [MSD07] | `millstettey2007dynamic` |
| [Mu57] | `munkres1957algorithms` |
| [RB09] | `riesen2009approximate` |
| [RGM+22] | `ranjan2022greed` |
| [TGL+19] | `togninalli2019wasserstein` |
| [TMY+20] | `tu2020inexact` |
| [TP08] | `tian2008tale` |
| [TU07] | `toroslu2007incremental` |
| [VFC+22] | `vincentcuaz2022semirelaxed` |
| [Vi09] | `villani2009optimal` |
| [Vo08] | `volgenant2008addendum` |
| [XD24] | `xu2024novel` |
| [YYH05] | `yan2005substructure` |
| [ZAL18] | `zambon2018concept` |
| [ZTW+09] | `zeng2009comparing` |
| [ZXL+12] | `zhao2012efficient` |
| [AMO93] | `ahuja1993network` |
| [BKNS00] | `breunig2000lof` |
| [PLL07] | `pokrajac2007incremental` |

Two corrections to the citations in method.md:

* **[CFY+22] is now TKDE vol. 35, pp. 4485–4498, 2023** (early access 2022). Cite it as 2023.
* **[MSD07]**: the CMU RI page now lists the first author as G. Ayorkor Korsah, while the report's title
  page prints G. Ayorkor Mills-Tettey. The bib entry uses the printed name with a note.

---

## 5. Unverified fields and other caveats

All entries are verified. The following *fields* were deliberately left out, or rest on a secondary
source:

* **Chang et al. 2023:** volume 35 and pages 4485–4498 come from the Semantic Scholar record (DBLP key
  `journals/tkde/ChangFYQZ23`). The Crossref record is still the 2022 early-access version ("pp. 1-1").
  The issue number is not confirmed and is omitted.
* **LNCS volume numbers** are omitted for GEDLIB (GbRPR 2019), Riesen et al. (ANNPR 2014) and Bunke
  et al. (Industrial Conference on Data Mining 2006). Neither Crossref nor OpenAlex records them, and
  SpringerLink blocked automated access. GbRPR 2017 = LNCS 10310 is confirmed by OpenAlex.
* **Riesen, Fischer and Bunke 2014:** Crossref's chapter record carries a wrong container title
  ("Advanced Information Systems Engineering") and wrong ISBNs. The book title and editors were taken
  from the book's own DOI record (Artificial Neural Networks in Pattern Recognition, 2014).
* **Series volume numbers** are omitted for Villani (Grundlehren) and Pękalska & Duin (World Scientific
  series), which are not in the Crossref records.
* **Article numbers:** PACMMOD article numbers (`cheng2025computing`, `xu2025graph`) are not in the
  Crossref records and are omitted; the pages are given as 1–26 and 1–24.
* **Pages:**
  * NeurIPS 2016 and 2019 entries (`kriege2016valid`, `le2019tree`, `togninalli2019wasserstein`) have
    no page range in the official proceedings BibTeX; none is given.
  * NDSS 2020 (`han2020unicorn`) has no pages in Crossref.
  * CVPR 2021 (`wang2021combinatorial`): CVF gives pp. 5241–5250, IEEE Xplore/Crossref pp. 5237–5246.
    The IEEE pages are used with the IEEE DOI.
* **Titles:**
  * The NeurIPS 2020 proceedings title of `chapel2020partial` has the typo "Tranport"; the bib uses
    "Transport".
  * The srGW title follows OpenReview ("... and Applications on Graphs"); the arXiv title has "with".
* **Dickinson et al. 2004** has two Crossref DOIs (10.1007/s10044-004-0222-5 and 10.1007/BF02683991);
  the first is used.
* **Content statements:**
  * The descriptions of Grafil, TALE and Tu et al. above repeat `docs/method.md`; they were not
    re-checked against the papers here.
  * The O(n²) unique-label GED complexity of Dickinson et al. comes from aggregator abstracts, not the
    publisher page.
  * The description of Classy (GED lower bound to prune clusters) comes from its abstract fragments
    and from StreamSpot's related work.
* **Zheng et al. 2015** is in **IEEE TKDE**, not the VLDB Journal as the task text said. The VLDB
  Journal paper of the group is Blumenthal et al. 2020 ("Comparing heuristics").
* **`chen2025efficient` (BED+):** not read beyond its abstract. Whether its BED equals d_B on undirected
  graphs must be checked before claiming anything about it.
