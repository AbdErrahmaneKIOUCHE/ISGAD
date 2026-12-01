# PRL version: plan, page budget, labels and inventories

> Status after the review round: this plan describes the first version. The current structure (no Algorithm 1 in
> the letter, merged Table 2, Section 4.6 condensed into the introduction, `make submission` with frozen labels,
> which closes risk j.2) is summarised in `README.md`, section "Changes after the review round".

Short version of the ISGAD manuscript for **Pattern Recognition Letters** (PRL). The long manuscript in `../paper/`
(50 pages) is the source of truth for every statement, proof and number, together with the result files in
`../results/`; nothing outside `paper_prl/` is modified. This file is the contract for the agents that write the
sections: page budget (a), outline of the main text (b) and of the Supplementary Material (c), labels (d), every
number planned for the main text with its source (e), every limitation with its placement and neutral wording (f),
the references (g), the tone (h), highlight candidates (i), risks (j) and writing conventions (k).

## 0. Format decision and calibration

**Which "12 pages"?** Elsevier's 2023 PRL instructions (`template/patrec-authorship-and-formatting-2023.pdf`, p. 2,
"Entering text") limit a paper to **7 pages in the final two-column PRL layout** (`elsarticle` with
`[times,twocolumn,final,authoryear]` and the PRL package), **including everything** (text, figures, tables,
references, declarations), plus one page only after revision. Twelve pages is not a PRL format. Calibration (below):
the same content takes 21 pages in `elsarticle [preprint,12pt]` single column and 7 pages in the final PRL layout,
and body text is 2.6 times denser in the final layout (about 1,100 against 420 rendered words per page). So:

* 7 final PRL pages correspond to about **18 pages** of the single-column 12 pt preprint layout;
* "about 12 pages" of preprint would be about 4.6 final pages (well under the limit);
* 12 pages of the final two-column layout would exceed the limit by 5 pages.

The binding target is therefore **`main.pdf` <= 7 pages in the final two-column layout**, last page reasonably
filled (target 6.7 to 7.0 pages), with proofs and secondary material in a separate `supplementary.pdf`.

**Template.** `elsarticle.cls` v3.5 (CTAN), `prletters.sty` (Elsevier 2013, v0.1; the 2023 instructions call it
`prletter.sty`, same layout), `elsarticle-harv.bst` (author-year), `elsevier-logo.pdf` (neutral placeholder). Text
block 522 x 693 pt, two columns of 252 pt, 18 pt gutter, 10 pt Times (txfonts) on 12 pt; captions `\footnotesize`
bold; bibliography `\footnotesize`. The PRL layout does **not print the keywords** (enter them in the submission
system) and prints "(c) <year> Elsevier Ltd. All rights reserved." under the abstract (style behaviour, as in
Elsevier's template).

**Calibration** (throw-away documents in
`/tmp/claude-1000/-home-kiouche-leads-master/ad3bee55-2c64-4a03-ae0a-03e92e2e398d/scratchpad/prl_work/calib`;
measured with `pdftotext -bbox` and `\setbox` heights):

| item | measured | in columns (693 pt) |
|---|---|---|
| prose with author-year citations (long intro + related + discussion + conclusion, 3,523 detex words) | 3.89 pages | about **450 detex words per column**, 906 per page (1,050-1,170 rendered words per full page) |
| title block (2-line title, 2 author/affiliation lines, 195-word abstract) | body starts 66 % down page 1 | **1.32** (both columns of page 1 to 0.66) |
| references, `elsarticle-harv`, DOIs printed: 25 / 30 / 35 entries (+ heading) | 1.07 / 1.39 / 1.61 columns | about 18.5 entries per column |
| the 35 entries of `refs.bib` in the skeleton | 1.52 columns | 32 cited: about **1.45** |
| table, 5-6 rows, `\footnotesize` (+ 20 pt float separation) | 105 pt (+20) | **0.18** |
| table, 7 rows with p-columns (regimes) | 134 pt (+20) | **0.22** |
| Algorithm box, 13 lines (`algorithm2e`, footnotesize) | about 230 pt with separation | **0.33** |
| theorem statement of 85 words (e.g. exact maintenance) | 109 pt | 0.16 |
| one-line display equation | 36 pt | 0.05 |
| declarations (5 run-in paragraphs with TODO texts) + acknowledgments | about 480 pt | **0.5** (budgeted) |
| `figure*` of `revision_baselines.pdf` at text width + caption | 225 pt in both columns | 0.7 (optional) |
| single-column `revision_lazy.pdf` + caption | 161 pt | 0.26 (fonts would be about 6 pt: avoid) |

Display equations of the long manuscript are **too wide for a 252 pt column** (the three of the skeleton overflowed
by 28 to 117 pt): break them with `gathered`/`split`/`multline`, as in `sections/prelim.tex`.

## a. Page budget

Total: 7 pages = 14 columns. Word targets are `detex sections/<file>.tex | wc -w`.

| part | columns | pages | target words |
|---|---|---|---|
| title, authors (TODO), abstract (<= 200 words), corresponding-author footnote | 1.35 | 0.68 | abstract <= 200 |
| 1 Introduction | 1.30 | 0.65 | 580 |
| 2 Related work and building blocks | 0.80 | 0.40 | 350 |
| 3 The branch bound and its class formulation (3 displays, 6 statements) | 1.60 | 0.80 | 600 |
| 4 Exact maintenance along an edge stream (5 statements, 1 display) | 2.10 | 1.05 | 760 |
| Algorithm 1 (in Section 4) | 0.33 | 0.17 | - |
| 5 Experiments, text | 2.40 | 1.20 | 1,050 |
| Tables 1-3 (in Section 5) | 0.60 | 0.30 | - |
| 6 Operating regimes, scope and limitations | 0.75 | 0.38 | 330 |
| 7 Conclusion | 0.27 | 0.14 | 120 |
| Declarations + Acknowledgments (author TODOs) | 0.50 | 0.25 | - |
| References (about 32 cited) | 1.45 | 0.73 | - |
| slack (float placement, headings, widows) | 0.55 | 0.27 | - |
| **total** | **14.0** | **7.0** | **body 3,790** |

If the draft overflows, cut in this order: (1) Section 2 to 0.6 column (move details to S1); (2) tightness
(Section 5.5) to two sentences; (3) the ablation panel of Table 2 into the text; (4) Table 1 to $m = 10$ only
(three rows, the rest in Table S2); (5) Section 4.6 into one sentence; (6) only as a last resort, Algorithm 1 to the
Supplement (it carries the algorithmic contribution). If it underflows by at least 0.7 column, the optional
`figure*` (`revision_baselines.pdf`, label `m:fig-baselines`) may be added at the top of page 5 or 6.

## b. Outline of the main text

Statements share one counter (Definition 1, Theorem 2, ...). **Statements only**; every proof is in S2. Copy each
statement from the long manuscript (file:line given) and keep its meaning exactly; shorten only by dropping items
that move to the Supplement, and say so ("items ... in Proposition S..").

**Abstract** (`sections/abstract.tex`, <= 200 words, one paragraph, no citation, no section reference). Problem
(GED lower bounds are computed for static pairs; here: exact values after every edge of a growing typed directed
multigraph against m fixed prototypes); approach (branch classes with immutable cost rows, at most two unit moves
per edge, at most one shortest augmenting-path stage per end vertex and prototype, O(B) cost-row updates,
stage-free saturated events); one-sided variant d_B+ (bounds SED, monotone); exactness (950,809,950 comparisons and
9,794,180 certificates, no error, plus 2.0 million from-scratch values); 36.4 thousand edges per second with ten
prototypes on one core, 4.7 times generic re-optimisation with the Jonker-Volgenant early exit, 28.3 MiB per graph;
operating regimes (sparse checkpoints, fixed thresholds: recomputation or lazy certified recomputation; O(1)
relaxation within 3.3 %).

**1 Introduction** (`m:sec-intro`, 580 words). (1) Motivation: growing graphs (provenance, traces, communication)
compared with a few prototypes; GED (Sanfeliu & Fu; Bunke & Allermann; Gao et al.), NP-hard (Zeng et al.),
assignment approximations cubic (Riesen & Bunke 2009a); lower bounds filter static pairs. (2) Problem statement
(long `introduction.tex:15-26`): exact value of a lower bound after every edge; what exactness at every edge provides
(anytime values, bounded per-edge latency, crossings seen at the edge where they happen, exact comparisons between
prototypes); recomputation from scratch costs 117 ms per edge for 10 prototypes (extrapolated). (3) Approach: branch
bound (Zheng et al.; BRANCH-CONST of Blumenthal et al.) extended to directed typed multigraphs; classes with immutable
cost rows; one stage per end vertex and prototype; the Jonker-Volgenant early exit; the GED-specific delta rows and
stage-free saturated events. (4) Contributions, four items: bound and structure (+ d_B+); exact incremental
algorithm with its guarantees; experimental study with the headline numbers; characterisation of the operating
regimes. Building blocks are credited here in one sentence and in Section 2. (5) Scope: algorithmic contribution,
detection out of scope (Section 6); proofs and extended experiments in the Supplementary Material.

**2 Related work and building blocks** (`m:sec-related`, 350 words; long `related.tex`). Static GED bounds and
filters; pseudometric property and metric indexing (Bause et al. 2021); branch-match bounds updated by the dynamic
Hungarian algorithm inside A* (Chang et al. 2023) and why the class formulation avoids the cost changes they identify
(long `related.tex:44-49`); building blocks: transportation (Hitchcock), successive shortest paths with potentials
(Tomizawa; Edmonds & Karp; Ahuja et al.), Jonker-Volgenant early exit, incremental and dynamic assignment (Toroslu &
Ucoluk; Mills-Tettey et al.), transportation operators (Srinivasan & Thompson), exact dynamic transport (Xu & Ding);
one-sided ingredients (Grafil, TALE, Tu et al.); streams (graph-stream model, continuous subgraph search, StreamSpot,
LEADS). Positioning: "to our knowledge, within the searches of the long version, no prior work maintains the exact
value of a GED lower bound after every edge of a growing graph" (long `related.tex:95-99`).

**3 The branch bound and its class formulation** (`m:sec-prelim`, 600 words + displays; long `theory.tex`,
`onesided.tex`).
* 3.1 `m:sec-graphs`: graph model (Def. graph, `theory.tex:59-71`, as prose), edit operations, GED and SED (prose,
  `theory.tex:73-86`); display `m:eq-gamma` (Gamma, Gamma+; `theory.tex:88-93`).
* 3.2 `m:sec-branch`: **Definition 1** `m:def-branch` (branches, costs `m:eq-cost`, d_B; `theory.tex:149-169`);
  **Theorem 2** `m:thm-lower` (`theory.tex:183-186`), credited (Zheng et al.; Blumenthal et al.: routine
  generalisation).
* 3.3 `m:sec-classes`: **Lemma 3** `m:lem-classes` with display `m:eq-transport` (`theory.tex:203-223`; classical:
  Hitchcock); class problem size (294 to 588 classes, median 375.5, against 8,193 vertices on average: about 400 x 400
  instead of about 16,400 x 16,400). **Proposition 4** `m:prop-w1` (`theory.tex:250-260`: l1 embedding, W1 form,
  pseudometric credited to Blumenthal et al., Lipschitz certificate (iv) credited as the reverse triangle inequality
  used for metric indexing), with the one-more-edge corollary in one sentence (Corollary S.., `s:cor-oneedge`). One
  sentence: the branch cost is not a tree metric (Proposition S.., `s:prop-tree`), so linear-time tree-metric
  transport does not compute d_B.
* 3.4 `m:sec-onesided`: **Definition 5** `m:def-dbp` (`onesided.tex:15-28`); **Proposition 6** `m:prop-onesided`
  (`onesided.tex:42-57`, items (i)-(vi)); one sentence on the blind spot (only branch histograms; Remark S..,
  `s:rem-blind`); relaxations in two or three sentences: five known bounds of 2 d_B, MLB (projection bound of Cohen &
  Guibas on the l1 embedding) maintained in O(1) per event and prototype, same certificate (Section S3).

**4 Exact maintenance along an edge stream** (`m:sec-algo`, 760 words + Algorithm 1; long `algorithm.tex`).
* 4.1 `m:sec-state`: events (two per edge: insertion or move), slots, rows and columns (eps row of supply |V_P|, eps
  column of demand |V_G|), half units, invariant (I1)-(I4) (`algorithm.tex:38-66`); **Lemma 7** `m:lem-certificate`
  (`algorithm.tex:68-71`); initial state without a solve.
* 4.2 `m:sec-stage`: one Hungarian / successive-shortest-path stage (classical) with the Jonker-Volgenant early exit;
  **Lemma 8** `m:lem-stage` (`algorithm.tex:130-133` and item (e) of the proof: same flow and potentials with and
  without the early exit).
* 4.3 `m:sec-delta`: **Lemma 9** `m:lem-delta` with display `m:eq-delta` (`algorithm.tex:150-165`): the new row in
  O(B) instead of O(L + (B+1)s); a saturated row is the old row plus one, absorbed by the potential (cost operator).
  This is the GED-specific core: present it as such.
* 4.4 `m:sec-events`: event handling in prose + **Algorithm 1** `m:alg-move` (a move, one prototype, <= 13 lines:
  in-place change of a singleton slot, saturated shortcut, release of the unit on an admissible column, Place with at
  most one stage; insertion in one sentence); switches delta_rows, saturated, inplace, early_stop; **Theorem 10**
  `m:thm-correct` (`algorithm.tex:302-308`: exact for every switch combination, at most one stage per event and
  prototype, hence at most two per edge). Full pseudo-code: Algorithms S1-S3.
* 4.5 `m:sec-cost`: **Proposition 11** `m:prop-cost` = per-event costs and the stage cost of `prop:complexity`
  (`algorithm.tex:329-344`) + items (i)-(ii) of `prop:stages` (`algorithm.tex:349-367`: saturated moves need no
  stage; stages <= N_P(G)); full versions: Propositions S.. (`s:prop-complexity`, `s:prop-stages`). Neutral reading of
  the bound (inventory f, L14) and the measured counters (12.4 % of updates run a stage; 7.0 columns popped and 5.7
  rows reached per stage on average). Memory 12 A_cap sum_j (B_j + 1) bytes, slots on demand.
* 4.6 `m:sec-specific` (2-4 sentences): classical building blocks against GED-specific parts
  (`algorithm.tex:419-437`), deletions in one sentence (Section S4.2).

**5 Experiments** (`m:sec-exp`, 1,050 words + Tables 1-3; long `experiments.tex`).
* 5.1 `m:sec-setup` (about 170 words): implementation, baselines' solvers, machine and protocol in one sentence each
  (details S6.1); StreamSpot (700 graphs, LEADS file), 14 test graphs, prototypes, synthetic generator.
* 5.2 `m:sec-exactness` (about 160 words): 950,809,950 comparisons, 1,000,490 + 1,011,882 from-scratch values,
  9,794,180 certificates, 4,057,236 checks of the statements; what was compared with what (inventory f, L24).
* 5.3 `m:sec-throughput` (about 170 words) + **Table 1** `m:tab-cost` (columns: bound, m, edges/s, p50, p99, max,
  MiB live state; rows d_B and d_B+ for m = 5, 10, 20, default slots): 36.4k edges/s, latency tail and the slot
  doublings, preallocation, all 690 graphs, memory 71.9 -> 28.3 MiB.
* 5.4 `m:sec-baselines` (about 260 words) + **Table 2** `m:tab-baselines` (methods (d), (c'), (c), (a), (b): mean,
  p50, p99, total, x(d); second panel: ablation, pooled ratios for d_B and d_B+): the four multiplying factors, the
  4.7 of the GED-specific rules and the 3.86 of the delta rows alone; what (c), (c'), (a), (b) are (own
  implementations; (a), (b) sampled and extrapolated).
* 5.5 `m:sec-tightness` (about 90 words): small pairs and larger fragments (two or three sentences).
* 5.6 `m:sec-regimes` (about 300 words) + **Table 3** `m:tab-regimes` (strategy, cost relative to per-edge
  maintenance, answers): threshold monitoring task; lazy certified recomputation; checkpoints; MLB as proxy or as
  certificate; nearest prototype; large prototypes (B = 3,000: 16.6 ms per edge, still 494 times faster than
  recomputation).
* Figure: none by default (optional `m:fig-baselines`, see a).

**6 Operating regimes, scope and limitations** (`m:sec-disc`, 330 words; long `discussion.tex`). When continuous
exact maintenance is the right tool and when periodic recomputation, lazy certified recomputation or the O(1)
relaxation suffices (inventory f, L33, L40, L44); detection scope in two sentences (L52); a compact list of the
limitations marked "main" in f; pointer to Section S8 for the full list.

**7 Conclusion** (`m:sec-concl`, 120 words; long `conclusion.tex`). Contribution, validated numbers, open questions
(amortised stage bound, deletions in the engine, sparse flow store, batched catch-up for a hybrid, other real
streams, comparison with exact dynamic transport and warm-started network simplex).

**Declarations** (`sections/declarations.tex`, run-in headings): data and code availability (real text + TODO for
release tag/DOI), CRediT (TODO), competing interest (TODO), generative-AI declaration (TODO), funding (TODO).
**Acknowledgments** unnumbered (TODO), before the references.

## c. Outline of the Supplementary Material (`supplementary.tex`, single column, `supp_sections/`)

Numbering S1, S2, ...; statements Lemma S1, Proposition S2, ...; Tables S1.., Figs. S1.., Algorithms S1..; equations
(S1)... Every item is copied from the long manuscript (source given) with labels renamed (d) and `% src:` comments
kept. No page limit; target 25 to 35 pages.

| section | label | content | source in the long manuscript |
|---|---|---|---|
| S1 Overview | `s:sec-overview` | map main text -> supplement; **Table S1** origin of the results (known / routine / shown here) | `theory.tex:15-49` (tab:origin) |
| S2 Deferred proofs | `s:sec-proofs` | Lemma S (multiset distances) `s:lem-gamma` + proof `s:proof-gamma`; Lemma S (edit paths) `s:lem-paths` + `s:proof-paths`; proofs of Thm 2 `s:proof-lower`, Lemma 3 `s:proof-classes`, Prop 4 `s:proof-w1` with Corollary `s:cor-oneedge`; Proposition not a tree metric `s:prop-tree` + `s:proof-tree`; proof of Prop 6 `s:proof-onesided` + Remark `s:rem-blind`; proofs of Lemma 7 `s:proof-certificate`, Lemma 8 `s:proof-stage`, Lemma 9 `s:proof-delta`; Lemma S (event operations) `s:lem-events` + `s:proof-events`; proof of Thm 10 `s:proof-correct`; Propositions S (complexity, stages) `s:prop-complexity`, `s:prop-stages` + `s:proof-cost` | `theory.tex:95-136, 250-309`, `onesided.tex:62-71`, `algorithm.tex:68-82, 150-176, 282-325, 329-392`, `appendix.tex:4-398` |
| S3 Relaxations | `s:sec-relax` | definitions of SIZE, LMF, CPT, DLB, MLB; Proposition `s:prop-relax` + **Table S** examples E1-E4 `s:tab-examples` + proof `s:proof-relax`; streaming Proposition `s:prop-relaxstream` + proof `s:proof-relaxstream`; CPT hash caveat | `onesided.tex:73-134`, `algorithm.tex:394-407`, `appendix.tex:180-262, 383-398` |
| S4 Algorithm details | `s:sec-algo-details` | events, state, slots, hashing in full `s:sec-events-full`; **Algorithms S1-S3** `s:alg-stage`, `s:alg-events`, `s:alg-rows`; deletions `s:sec-deletions`; classical vs specific `s:sec-specific` | `algorithm.tex:20-140, 178-280, 409-437`, `appendix.tex:400-411` |
| S5 Verification | `s:sec-checks` | statements checks; **Table** end-to-end correctness `s:tab-correct`; **Table** checks of the statements `s:tab-checks` | `experiments.tex:61-116`, `appendix.tex:413-461` |
| S6 Extended experiments | `s:sec-exp` | S6.1 setup and timing conditions `s:sec-setup` (machine, loads, pinning, memory measurement, data, generator); S6.2 throughput, both slot configurations `s:sec-throughput`, **Table** `s:tab-throughput`, latency tail, doublings, all 690 graphs; S6.3 baselines `s:sec-baselines`, **Table** `s:tab-baselines` (with p99, max), **Fig.** `s:fig-baselines`, factors, vertex-level dynamic Hungarian; S6.4 ablation `s:sec-ablation`, **Table** `s:tab-ablation`; S6.5 MLB along complete streams `s:sec-mlb`; S6.6 scaling `s:sec-scaling`, **Figs.** `s:fig-scalingBmL`, `s:fig-scalingA`, `s:fig-costmodel`, cost model; S6.7 memory `s:sec-memory`, **Table** `s:tab-memory`; S6.8 tightness `s:sec-tightness`, **Table** `s:tab-tight`, **Fig.** `s:fig-tightgap`; S6.9 threshold monitoring `s:sec-usecase`: task, strategies, certificate tightness, **Fig.** `s:fig-usecase`, **Table** `s:tab-lazy`, **Table** `s:tab-checkpoints`, **Fig.** `s:fig-delay`, nearest prototype | `experiments.tex:11-597`, `appendix.tex:463-491` |
| S7 Detection | `s:sec-detection` | head-to-head under LEADS's protocol (12 settings), cost and memory against LEADS, scope statement | `discussion.tex:26-38`, `results/leads_protocol/RESULTS.md` ("In short"), `results/leads_protocol/COST.md` |
| S8 Limitations | `s:sec-limitations` | every item of inventory f, grouped (method, algorithm, experiments, scope) | `discussion.tex`, `README.md` Limitations, f |
| S9 Reproducibility | `s:sec-repro` | **Table** `s:tab-repro`; data file SHA-256; code URL (+ TODO release) | `appendix.tex:493-538`, `declarations.tex:3-9` |

Figures available in `figures/` (copied from `../paper/figures/`): `revision_baselines`, `revision_lazy`,
`usecase_trajectory`, `usecase_delay`, `scaling_BmL`, `scaling_A`, `prop4_model`, `tightness_gap`.

## d. Labels and cross-document references

* Main labels start with `m:`, supplement labels with `s:`; kinds: `sec-`, `eq-`, `def-`, `thm-`, `lem-`, `prop-`,
  `cor-`, `rem-`, `alg-`, `tab-`, `fig-`, `proof-`.
* `main.tex` loads `xr-hyper` before `hyperref` and calls `\externaldocument[S-]{supplementary}[supplementary.pdf]`
  at the end of the preamble (after the macros: imported titles use them); `supplementary.tex` calls
  `\externaldocument[M-]{main}[main.pdf]`. Cross-document references: `\cref{S-s:proof-lower}` prints "Section
  S2.3"; `\cref{M-m:thm-lower}` prints "Theorem 2" (write "of the main text" in the supplement at least once per
  section). Main-text statements repeated in the supplement use the `restatement` environment.
* The Makefile builds main, supplementary, bibtex both, main, supplementary, main, supplementary, then reruns until
  no label changes.

**Main labels** (defined in the skeleton): sections `m:sec-intro`, `m:sec-related`, `m:sec-prelim`
(`m:sec-graphs`, `m:sec-branch`, `m:sec-classes`, `m:sec-onesided`), `m:sec-algo` (`m:sec-state`, `m:sec-stage`,
`m:sec-delta`, `m:sec-events`, `m:sec-cost`, `m:sec-specific`), `m:sec-exp` (`m:sec-setup`, `m:sec-exactness`,
`m:sec-throughput`, `m:sec-baselines`, `m:sec-tightness`, `m:sec-regimes`), `m:sec-disc`, `m:sec-concl`; equations
`m:eq-gamma`, `m:eq-cost`, `m:eq-transport`, `m:eq-delta`; statements `m:def-branch`, `m:thm-lower`,
`m:lem-classes`, `m:prop-w1`, `m:def-dbp`, `m:prop-onesided`, `m:lem-certificate`, `m:lem-stage`, `m:lem-delta`,
`m:thm-correct`, `m:prop-cost`; `m:alg-move`; tables `m:tab-cost`, `m:tab-baselines`, `m:tab-regimes`; optional
`m:fig-baselines`.

**Supplement labels** (defined in the skeleton): `s:sec-overview`, `s:tab-origin`; `s:sec-proofs`,
`s:proof-gamma`, `s:lem-gamma`, `s:proof-paths`, `s:lem-paths`, `s:proof-lower`, `s:proof-classes`, `s:proof-w1`,
`s:cor-oneedge`, `s:proof-tree`, `s:prop-tree`, `s:proof-onesided`, `s:rem-blind`, `s:proof-certificate`,
`s:proof-stage`, `s:proof-delta`, `s:proof-correct`, `s:lem-events`, `s:proof-events`, `s:proof-cost`,
`s:prop-complexity`, `s:prop-stages`; `s:sec-relax`, `s:prop-relax`, `s:tab-examples`, `s:proof-relax`,
`s:prop-relaxstream`, `s:proof-relaxstream`; `s:sec-algo-details`, `s:sec-events-full`, `s:alg-stage`,
`s:alg-events`, `s:alg-rows`, `s:sec-deletions`, `s:sec-specific`; `s:sec-checks`, `s:tab-correct`, `s:tab-checks`;
`s:sec-exp`, `s:sec-setup`, `s:sec-throughput`, `s:tab-throughput`, `s:sec-baselines`, `s:tab-baselines`,
`s:fig-baselines`, `s:sec-ablation`, `s:tab-ablation`, `s:sec-mlb`, `s:sec-scaling`, `s:fig-scalingBmL`,
`s:fig-scalingA`, `s:fig-costmodel`, `s:sec-memory`, `s:tab-memory`, `s:sec-tightness`, `s:tab-tight`,
`s:fig-tightgap`, `s:sec-usecase`, `s:fig-usecase`, `s:tab-lazy`, `s:tab-checkpoints`, `s:fig-delay`;
`s:sec-detection`; `s:sec-limitations`; `s:sec-repro`, `s:tab-repro`.

**Needed by the main text from the supplement** (`S-` prefix): `s:sec-overview`, `s:lem-paths`, `s:proof-lower`,
`s:proof-classes`, `s:proof-w1`, `s:cor-oneedge`, `s:prop-tree`, `s:proof-onesided`, `s:rem-blind`, `s:sec-relax`,
`s:prop-relax`, `s:proof-certificate`, `s:proof-stage`, `s:proof-delta`, `s:proof-correct`, `s:proof-cost`,
`s:prop-complexity`, `s:prop-stages`, `s:alg-events`, `s:sec-deletions`, `s:sec-specific`, `s:sec-setup`,
`s:sec-checks`, `s:tab-correct`, `s:tab-checks`, `s:tab-throughput`, `s:tab-memory`, `s:tab-baselines`,
`s:tab-ablation`, `s:sec-tightness`, `s:tab-tight`, `s:sec-usecase`, `s:tab-lazy`, `s:tab-checkpoints`, `s:sec-mlb`,
`s:sec-scaling`, `s:sec-detection`, `s:sec-limitations`, `s:sec-repro`.

**Needed by the supplement from the main text** (`M-` prefix): `m:sec-prelim`, `m:sec-algo`, `m:sec-exp`,
`m:sec-regimes`, `m:sec-disc`, `m:eq-gamma`, `m:eq-cost`, `m:eq-transport`, `m:eq-delta`, `m:def-branch`,
`m:thm-lower`, `m:lem-classes`, `m:prop-w1`, `m:def-dbp`, `m:prop-onesided`, `m:lem-certificate`, `m:lem-stage`,
`m:lem-delta`, `m:alg-move`, `m:thm-correct`, `m:prop-cost`, `m:tab-cost`, `m:tab-baselines`, `m:tab-regimes`.

## e. Fact inventory (numbers planned for the main text)

Sources: `E` = `../paper/sections/experiments.tex`, `A` = `algorithm.tex`, `T` = `theory.tex`, `D` =
`discussion.tex`, `I` = `introduction.tex`, `AB` = `abstract.tex`, `C` = `conclusion.tex`, `AP` = `appendix.tex`;
result files under `../results/`. "Where": M = main text, S = supplement only, M+S = both. Copy the value exactly as
in the "text form" column; every use carries `% src:` with the long-paper line and the result file. Rounded forms
are allowed only where listed.

### Headline numbers (must appear in the main text)

| id | text form | exact value | where | long paper | result file |
|---|---|---|---|---|---|
| F01 | 36.4 thousand edges per second (d_B, m = 10, one core) | 36,391 | M | E:187, E:207, AB:18, C:13 | algo/REVISION.md:21 |
| F02 | median 14.7 us per edge | 14.7 | M | E:188, E:207 | REVISION.md:21 |
| F03 | p99 389.4 us (or 389 us in prose) | 389.4 | M | E:207 | REVISION.md:21 |
| F04 | 4.7 times (c') generic re-optimisation with the JV early exit; 2.3 to 7.5 per graph | 4.72 pooled; 2.28-7.53 | M | E:276, E:295, E:344 | REVISION.md:42, :58 |
| F05 | delta rows alone: 3.86 (pooled); median 3.74 per graph [2.19, 4.76] | 3.86 | M | E:340 | REVISION.md:38 |
| F06 | live state per graph 71.9 MiB -> 28.3 MiB (median, m = 10); 2.54 times less | 71.9; 28.3; 2.54 | M | E:441-442, E:462 | algo/MEMORY.md:7, :35 |
| F07 | 950,809,950 comparisons (15 non-default rule combinations against the default engine after every edge), 0 mismatches | 950,809,950 | M | E:75-77, E:107 | algo/CORRECTNESS.md:43 (1,014,197,280 incl. the default; x15/16) |
| F08 | 9,794,180 optimality certificates after every edge, largest violation 0 | 9,794,180 | M | E:85-88, E:112 | REVISION.md:126 |

### Exactness (M unless stated)

| id | text form | where | long paper | result file |
|---|---|---|---|---|
| F09 | 50 StreamSpot graphs (7 per activity, one more Java graph), 6,338,733 edges (6.3 million), m = 5 prototypes (305 to 570 classes) | M | E:74-75, E:104-105, AB:16 | CORRECTNESS.md:5-7 |
| F10 | 16 combinations of the four rules, d_B and d_B+ | M | E:75-76 | CORRECTNESS.md |
| F11 | independent reference (own histogram, costs from the definition, POT) at 100,049 sampled edge counts (1.58 % of the edges): 1,000,490 distinct values, each compared with the 16 combinations | M | E:77-79 | CORRECTNESS.md:7 |
| F12 | 200 synthetic graphs (168,647 edges), reference after every edge: 1,011,882 values; vertex-level Riesen-Bunke 102,792 values | M | E:80-81 | CORRECTNESS.md:56, :98 |
| F13 | "2.0 million" from-scratch values (1,000,490 + 1,011,882) | M (abstract) | AB:17 | - |
| F14 | certificate after every edge: 10 of the 14 test graphs (CNN left out for time), m = 5, d_B and d_B+, 979,418 edges | M | E:85-88 | REVISION.md:126 |
| F15 | 4,057,236 randomised and exhaustive checks of the statements, none failed | M | E:70, AP:421 | theory_checks/checks.json |
| F16 | rules exercised: 7.78 million stages, 15.2 million saturated updates, 11.7 million in-place row changes (d_B, StreamSpot) | M (optional) | E:83-84 | CORRECTNESS.md:46 |
| F17 | 1,600 pairs against a search over edit operations; 15,906 + 613 exact pairs | S | E:66-69 | checks.json |

### Setup and data

| id | text form | where | long paper | result file |
|---|---|---|---|---|
| F18 | Python 3.10, numba 0.60.0; 32-bit integers in half units; POT 0.9.4 network simplex, scipy 1.12.0 | M | E:14-19 | algo/BASELINES.md |
| F19 | Intel Core i7-13700 (16 logical CPUs), WSL2, one process and one thread per measurement; medians of interleaved repetitions; 1-minute load 1.6 to 4.5; pinning changed the time by at most a factor 1.04 | M (one sentence) + S | E:24-32 | REVISION.md:3, algo/pinning.json |
| F20 | StreamSpot: 700 graphs (7 activities x 100; 5 benign, 2 attacks), 92,555,343 edges, 5,735,015 vertices, 9 vertex types and 26 edge types; 294 to 588 classes (median 375.5) | M | E:37-41 | algo/streamspot_stats.json |
| F21 | 14 test graphs (2 per activity), 1,748,015 edges (26,829 to 296,089 per graph) | M | E:43-46 | leads_protocol/COST.md |
| F22 | m in {5, 10, 20} benign training graphs by class-wise spanning prototype selection as in LEADS; m = 10: 6,726 to 9,129 vertices, 305 to 588 classes | M | E:46-49 | BASELINES.md |
| F23 | class problem about 400 x 400 instead of about 16,400 x 16,400 (8,193 vertices on average) | M | T:229-232 | streamspot_stats.json |
| F24 | L = 35 (9 vertex types + 26 edge types) | M (optional) | A:31-32 | - |
| F25 | no type conflict among the 5,735,015 vertices | S | A:25 | streamspot_stats.json |

### Throughput, latency, memory (Table 1 and Section 5.3)

| id | text form | where | long paper | result file |
|---|---|---|---|---|
| F26 | Table 1 rows (default slots): d_B m=5: 74.0k, p50 6.9 us, p99 190.6 us, max 6.20 ms; m=10: 36.4k, 14.7, 389.4, 23.46 ms; m=20: 17.6k, 31.6, 729.7, 46.33 ms; d_B+ m=5: 100.7k, 5.5, 114.3, 9.04 ms; m=10: 48.4k, 11.5, 248.9, 17.65 ms; m=20: 24.0k, 23.5, 498.5, 43.53 ms | M | E:205, 207, 209, 212, 214, 216 | REVISION.md:19-30 |
| F27 | live state MiB (median, after): m = 5: 14.3; 10: 28.3; 20: 55.1 (d_B+ the same); before: 35.3, 71.9, 143.0 | M | E:461-463 | MEMORY.md:34-39 |
| F28 | mean 27.4 us per edge (d_B, m = 10) | M | E:207 | REVISION.md:21 |
| F29 | d_B+ m = 10: 48.4 thousand edges per second, median 11.5 us | M | E:187-188 | REVISION.md:27 |
| F30 | cost linear in m: time per edge as m^1.02 (95 % CI [0.98, 1.06]) | M | E:188, E:390 | algo/SCALING.md |
| F31 | 96.8 % of the edges within 100 us, 99.96 % within 1 ms; slowest 1 % of edges take 21 % of the time | M (optional) | E:222-223 | REVISION.md:32 |
| F32 | slowest edges are slot doublings to 512 / 1,024 slots: 6.1 to 12.0 ms and 18.1 to 23.5 ms; without them max 4.43 ms | M | E:224-226 | REVISION.md:21, :32 |
| F33 | 1,024 preallocated slots: max 3.14 ms, arrays 53.8 instead of 27.9 MiB, same throughput within 1 % | M | E:208, E:226-228 | REVISION.md:22 |
| F34 | all 690 non-prototype graphs (89,967,321 edges; "90.0 million"): 35.1 thousand edges per second and process, every final certificate held | M | E:229-232, A:385 | REVISION.md:128 |
| F35 | 122,361,050 values compared between the two memory layouts, no difference; same speed | M | E:439-441 | MEMORY.md:11 |
| F36 | arrays are 91 % of the live bytes; 0.28 % of the flow entries of live rows non-zero | M | E:445 | MEMORY.md:60 |
| F37 | 54.2 MiB for the 4 download and CNN graphs (534 to 570 live classes, 1,024 slots) | M | E:442 | MEMORY.md:35, :53-56 |
| F38 | memory formula 12 A_cap sum_j (B_j + 1) bytes; slots start at 16 and double | M | A:382-385, E:438 | MEMORY.md:5 |

### Baselines and ablation (Table 2 and Section 5.4)

| id | text form | where | long paper | result file |
|---|---|---|---|---|
| F39 | Table 2: (d) 27.4 us / 14.7 us / 389.4 us / 48.0 s / 1; (c') 129.3 / 119.9 / 482.2 us / 226.9 s / 4.7; (c) 288.3 / 121.9 / 3,096.8 us / 501.9 s / 10.4; (a) 117.2 / 124.5 / 190.9 ms / 56.9 h / 4,264; (b) 468.0 s / 364.9 s / - / 25.9 years / 1.7 x 10^7 | M | E:275-279 | REVISION.md:57-62 |
| F40 | factors: class reduction 3,994; re-optimisation 408; JV early exit 2.2; GED-specific rules 4.7 | M | E:293-295 | REVISION.md:64 |
| F41 | gain over (a) 751 to 7,693 per graph; POT solves alone 3,498 | M (optional) | E:297-299 | REVISION.md:60-61 |
| F42 | (a) at every 1,000th edge and the last edge (1,757 positions); (b) at 20 positions; totals extrapolated, measured in an earlier run | M | E:256-260 | BASELINES.md |
| F43 | recomputation from scratch: 117 ms per edge for 10 prototypes (extrapolated) | M | I:24 | BASELINES.md |
| F44 | "about 4,300 times" faster than recomputation after every edge (from 4,264) | M | AB:19, C:15 | REVISION.md:60 |
| F45 | ablation pooled (d_B / d_B+): delta rows 3.86 / 4.41; saturated 1.05 / 1.13; in-place 1.11 / 1.16; early stop 6.59 / 8.33; three GED-specific rules 4.72 / 5.99; all four 10.45 / 13.45 | M | E:340-345 | REVISION.md:38-49 |
| F46 | saturated and in-place alone change the median time by 0 to 10 % (at most 36 % on one graph) | M | E:323 | REVISION.md:39-40 |
| F47 | without the early stop: 6.06 x 10^8 column pops instead of 3.23 x 10^7 for the same 4.34 x 10^6 stages | S (M optional) | E:321-322 | REVISION.md:51 |
| F48 | vertex-level dynamic Hungarian: 60.6 to 105.4 ms per edge after 2,000 edges, more than one class-level solve (at most 34.8 ms) | S | E:300-303 | BASELINES.md |

### Stage counters and complexity (Section 4.5)

| id | text form | where | long paper | result file |
|---|---|---|---|---|
| F49 | 1.80 x 10^9 event-prototype updates on the 690 graphs: 20.5 % saturated in-place, 67.8 % placed on an admissible arc after the O(B) pass, 11.7 % ran a stage (7.0 columns popped, 5.7 rows reached on average) | M | A:384-389 | REVISION.md:128 |
| F50 | 14 test graphs: K_in from 14,310 to 845,326; N_P(G) is 77 to 100 % of the events; 12.4 % of the updates run a stage | M | A:374-376 | REVISION.md:124 |
| F51 | largest measured share of the rows and columns scanned by a stage: about one sixth | M | A:377, D:44-45 | SCALING.md:144 |

### Tightness (Section 5.5)

| id | text form | where | long paper | result file |
|---|---|---|---|---|
| F52 | d_B/GED: 66 % on random pairs; 95 to 96 % on perturbed, contained and StreamSpot pairs (0.946, 0.956, 0.961, 0.950), often exact | M | E:148-153, E:158-160 | algo/TIGHTNESS_PAPER.md:5-12 |
| F53 | d_B+ = 0 on all 485 pairs with SED = 0; 90 to 100 % of SED on perturbed and StreamSpot families, 63 % on random and contained | M (short) | E:163-166 | TIGHTNESS_PAPER.md:14 |
| F54 | larger fragments (25 to 400 vertices): relative interval width 9 to 16 % (windows), 10 to 20 % (induced); d_B at least 84 % / 80 % of GED on average | M | E:170-174 | TIGHTNESS_PAPER.md:20-31 |

### Operating regimes (Table 3, Sections 5.6 and 6)

| id | text form | where | long paper | result file |
|---|---|---|---|---|
| F55 | thresholds: quantiles q in {0.1, 0.25, 0.5, 0.75, 0.9} of the distances of the 365 benign training graphs; fixed or trajectory | M | E:471-476 | algo/USECASE.md |
| F56 | lazy certified recomputation, d_B, fixed thresholds: 0.15 to 0.48 times the engine, faster on 13 to 14 of the 14 graphs | M | E:535, E:547-548 | REVISION.md:99 |
| F57 | lazy, d_B, trajectory thresholds: 1.88 to 2.69 times (slower on all 14 graphs) | M | E:536, E:556 | REVISION.md:100 |
| F58 | lazy, d_B+, fixed: 0.07 to 2.27 (cheaper at high quantiles, dearer at low ones) | M | E:537, E:548-550 | REVISION.md:101 |
| F59 | lazy, d_B+, trajectory: 49 to 84 times (estimated, earlier run) | M | E:538, E:557-558 | USECASE.md:49-53 |
| F60 | lazy recomputation reported the same crossings as the engine in every executed run (exact at every edge) | M | E:485-486 | REVISION.md:12 |
| F61 | MLB screen removes 0.5 to 18 % of the solves; 0.17 to 0.48 (fixed) and 1.91 to 2.77 (trajectory), estimated | M (one clause) + S | E:551-553, E:557 | REVISION.md:105-118 |
| F62 | 16 crossings per graph, prototype and quantile on average (d_B, trajectory) | M (optional) | E:555 | USECASE.md:136 |
| F63 | certificate tight: d_B changes by exactly the bound on 81.9 % of the (edge, prototype) pairs; d_B+ on 34.3 % (unchanged on 56.6 %) | S (M optional) | E:499-500 | USECASE.md |
| F64 | checkpoints at the stage grid (55 to 69 stages): 0.36 times the engine for d_B, 0.48 for d_B+ | M | E:308-310, E:578 | REVISION.md:122 |
| F65 | stage grid misses 23 % of the 366 fixed-threshold crossings of d_B and reports the others 4,013 edges late (median); d_B+: none missed, 2,986 edges late | M | E:578, E:588-590 | USECASE.md:137 |
| F66 | trajectory thresholds: the grid misses 73 % of the 11,311 crossings, wrong on 27 % of the edges | M | E:590-591 | USECASE.md:98 |
| F67 | every 1,000 edges: 2.86 (d_B), 4.36 (d_B+), 20 % missed, 432 edges late; every 10,000: 0.35; every 100: 28 | M (Table 3 row) + S | E:579-581 | REVISION.md:122 |
| F68 | break-even of evenly spaced recomputation: one every 633 to 5,229 edges per graph | M | E:310-311, D:7-8 | REVISION.md:122 |
| F69 | checkpoints denser than about one every 2,900 edges cost more than the engine | M | E:593, D:11 | REVISION.md:122 (2.862 x at 1,000) |
| F70 | slowest engine edge 3.14 ms (preallocated slots) against 72 to 178 ms for one recomputation of the 10 values at the last edge | M | D:12-13 | REVISION.md:22, BASELINES.md |
| F71 | nearest prototype changes 0 to 6 times per graph, last change at 62 to 79 % of the edges; stage grid stale on up to 20 % of the edges | M (one sentence) | E:594-596 | USECASE.md:138 |
| F72 | MLB: 0.61 us per edge (all five relaxations 1.09 us), 45 times less than the engine (31 to 113 per graph) | M | E:355-356 | REVISION.md:68-69 |
| F73 | MLB = 96.7 % of 2 d_B on average (94.9 to 99.8 % per graph; at least 86.5 % on 90 % of the edges; equal on 6 %); 92.5 to 99.0 % at the last edge; "within 3.3 %" | M | E:356-358, AB:20 | REVISION.md:73 |
| F74 | MLB picks the nearest prototype of d_B on 94.6 % of the edges (85.3 to 100.0 % per graph) | M | E:359-360 | REVISION.md:73 |
| F75 | MLB as proxy: wrong side of a fixed threshold on 2.17 % of the cases, exact crossings reproduced in 64 % of the cases; trajectory: 6.48 % and 15 % | M | E:361-363 | REVISION.md:92-93 |
| F76 | B = 3,000 (diverse stream, A = 3,200): 16.6 ms per edge, a stage pops 514 of 3,001 columns and reaches 543 of 3,201 rows, 4.1 stages per edge for the 5 prototypes; from scratch 8.2 s, 494 times one incremental edge (hub stream: 40,908 times) | M | E:414-419, D:44-45 | SCALING.md:55, :144 |
| F77 | B = 500: the time per edge decreases as A grows (slopes -0.26 to -1.32) | M (optional) + S | E:410-411 | SCALING.md |

### Scope: detection (Section 6; full in S7)

| id | text form | where | long paper | result file |
|---|---|---|---|---|
| F78 | under LEADS's StreamSpot protocol (12 settings: four subsets of the activities x three training rates), features of d_B to m = 10 prototypes in LEADS's own stage-wise detector: stream AUC 0.944 against 0.962 for the LEADS embedding (higher in 5 settings, lower in 7); lower AUC on complete graphs in all 12 | M | D:26-31 | leads_protocol/RESULTS.md:12-17 |
| F79 | d_B+: 152 to 349 drive-by attack instances (summed over the settings) never flagged; LEADS flagged all | S (M optional) | D:31-32 | RESULTS.md:18-19 |
| F80 | engine 107 times the CPU time of LEADS's update per edge (d_B, m = 10; 25.9 us against 241 ns); 8.4 to 16.1 times its memory per graph | S (M optional) | D:32-34, E:443 | leads_protocol/COST.md:34-38, :170; MEMORY.md:7 |

### Scaling (S only unless needed)

F81 m^1.05 for d_B+; 6.9 us (m = 1) to 298 us (m = 40) at A = B = 500 (E:390-392); F82 L^0.03 (31.9 to 38.7 us
from L = 8 to 1,024), generated labels L^0.31 (E:392-395); F83 B^1.01 (hub), B^1.13 (diverse) (E:395-397); F84
cost model R^2 0.864 to 0.997 (B = 500), 0.998 to 0.999 (B = 3,000), c_2 = 0.70 to 1.02 ns per unit of stage work,
stages 51 to 84 % / 84 to 100 % of the fitted time (E:425-431). Source: algo/SCALING.md.

**Superseded numbers in older result files: do not use.** `results/algo/USECASE.md` (lazy trajectory 2.5-3.5 x,
grid 0.43 / 0.58 x, break-even "one every 3,613 edges") and `results/algo/BASELINES.md` (engine 29.6 us, (c) 16 x)
predate the re-timing of `results/algo/REVISION.md`; the long manuscript uses the re-timed values (1.88-2.69, 0.36 /
0.48, about 2,900, 27.4 us, 10.45 x), and so does the PRL version. `results/leads_protocol/COST.md` (38.7 k edges/s,
25.9 us) is the configuration of the LEADS cost comparison (107 x) and is quoted only for that comparison.

## f. Limitation inventory

Every limitation, negative result, extrapolation or caveat of the long manuscript, where it goes, and the neutral
wording to use (adapt the sentence, keep the facts and numbers). M = main text (section), S = supplement (section).

| id | limitation (source) | where | neutral, precise wording |
|---|---|---|---|
| L1 | Re-optimisation is classical; the engine is a GED-specific instance of exact dynamic transport, not a new dynamic transport algorithm (I:43-51, A:419-437) | M2, M4.6, S4.3 | "The engine builds on classical re-optimisation of transportation problems ...; its contribution is the GED-specific structure: immutable class rows, O(B) delta rows, stage-free saturated events, and exact GED bounds against m prototypes after every edge." |
| L2 | Two rules (in-place change of a singleton slot, constant-time saturated shortcut) are classical and bring little on StreamSpot (I:40-42; E:323) | M5.4 | "On their own, the saturated and in-place rules change the median time by 0 to 10 % (at most 36 % on one graph); the delta rows carry most of the GED-specific factor." |
| L3 | Novelty claims are bounded by non-exhaustive searches (T:17-18 caption; related.tex:95) | M2, S1 (Table S1 caption) | "to our knowledge (within the searches described in the Supplementary Material)". Never "first" without this qualifier. |
| L4 | Lipschitz certificate concerns unnormalised values; does not transfer to size-normalised quantities (T:281) | S2 (M optional clause) | "The certificate applies to the unnormalised value." |
| L5 | No algorithm known that computes d_B exactly without solving the transportation problem; none proved impossible (T:308-309) | S2 | as in the long text |
| L6 | Not a tree metric: linear-time tree-metric transport algorithms compute other quantities (T:291-309) | M3 (one sentence), S2 | "Since the branch cost is not a tree metric (Proposition S..), linear-time tree-metric transport does not apply; the transportation problem is solved exactly." |
| L7 | Bounds see only branch histograms; rewirings invisible; 3-cycle vs 4-cycle; missing behaviour free for d_B+; d_B+ grows linearly once G outgrows P (onesided.tex:62-71; D:69-73) | M3.4 (one sentence), M6, S2 | "Both bounds depend on the graphs only through their branch histograms, so rewirings that preserve every branch are not seen (Remark S..); on random pairs d_B is 66 % of GED on average." |
| L8 | d_B+ reaches only 63 % of SED on random and contained families (E:163-166) | M5.5 (short), S6.8 | "d_B+ reaches 90 to 100 % of SED on perturbed and StreamSpot pairs and 63 % on random and nested pairs, where wiring matters." |
| L9 | Relaxations: what is new is limited to the orders, counterexamples and certificate (onesided.tex:126-128) | S3 | as in the long text |
| L10 | Stage-count bound N_P(G) is loose for hub prototypes: on the 14 test graphs N_P(G) is 77 to 100 % of the events while 12.4 % of the updates run a stage (A:372-377; D:40-48) | M4.5 | "The bound is output-sensitive in the degrees of G; with hub-dominated prototypes such as StreamSpot's, K_sigma exceeds most degrees and the bound approaches the number of events (77 to 100 %), whereas 12.4 % of the updates actually run a stage." |
| L11 | No bound on the work of a single stage below the worst case; whether a stage can scan a constant fraction is open; largest measured about one sixth; amortised analysis open (A:376-379; D:40-48; related.tex:53-55) | M4.5 (one clause), M6, S8 | "We prove no bound on the work of a stage below O((B+1)(A+B+2)); an amortised analysis in the sense of bounded incremental computation is open." |
| L12 | A is not bounded by any function of the prototype; worst case per event grows with G (A:380-382) | M4.5 (clause), S2 | as in the long text |
| L13 | Dense cost/flow arrays; 0.28 % of flow entries non-zero; sparse store not implemented (E:444-447; D:64-67) | M5.3, M6, S6.7 | "The arrays are dense (91 % of the live bytes, 0.28 % of flow entries non-zero); a sparse flow store is a natural next step." |
| L14 | Latency tail: slot doublings make a few edges slow (18.1 to 23.5 ms); preallocation removes them at a memory cost (E:222-228; D:64-67) | M5.3 | "The largest per-edge times are the slot doublings (18.1 to 23.5 ms at 1,024 slots); preallocating the slots bounds the slowest edge at 3.14 ms for 53.8 instead of 27.9 MiB of arrays." |
| L15 | CPT streaming exact up to hash collisions (A:405-407) | S3 | as in the long text |
| L16 | Engine handles insertions only; deletions derived and checked with a separate reference implementation, not the engine; d_B+ not monotone under deletions (A:409-417; D:59-63) | M4.6 (one sentence), M6, S4.2 | "The engine processes insertions; deletions reduce to the same operations in reverse (Section S4.2) and were checked with a reference implementation, not yet with the engine." |
| L17 | A vertex keeps the type of its first edge; consistent on StreamSpot, not guaranteed elsewhere (A:23-25; D:61-63) | S4.1, S8 | as in the long text |
| L18 | Find may miss a slot (probe chain, 64 probes) and create a second slot with the same branch: harmless (A:183-188) | S4.1 | as in the long text |
| L19 | The stage lemma is proved in full because Mills-Tettey et al. is a technical report (A:428-430) | S4.3 | as in the long text |
| L20 | Statement checks on small random graphs; complexity bounds not checked (E:63-71) | S5 | as in the long text |
| L21 | Between sampled edge counts the 16 combinations are compared with each other, not with an independent solver; closed by the certificate after every edge on 10 of the 14 test graphs (CNN left out for time) (E:84-88; CORRECTNESS.md caveats) | M5.2 | "Between the sampled edge counts the combinations are compared with each other; the optimality certificate, which needs no solver, was checked after every edge on 10 of the 14 test graphs (the two CNN graphs were left out for time)." |
| L22 | Exact GED out of reach on complete StreamSpot graphs; tightness measured on small graphs (mostly stars on StreamSpot, 96 %) and bracketed on fragments of up to 400 vertices; ss-prefix trivial; rough estimates with 20 pairs per size (E:120-182; D:69-73) | M5.5 (one sentence), S6.8 | "Exact GED is out of reach on complete StreamSpot graphs; on fragments of 25 to 400 vertices, d_B is at least 80 to 84 % of GED on average (through an upper bound)." |
| L23 | Short attack graphs are the most expensive per edge (E:228-229) | S6.2 | as in the long text |
| L24 | An earlier pass over the whole file (22.3 k edges/s) used an older engine inside the detection pipeline (E:232-235) | S6.2 | as in the long text |
| L25 | Generic baselines (c), (c') are our implementations of the principle of the dynamic Hungarian algorithm on the class problem, not the code of Mills-Tettey et al. or Chang et al.; two choices favour them slightly (E:252-256; D:50-53) | M5.4, S6.3 | "(c) and (c') implement the principle of the dynamic Hungarian algorithm on the same class problem (not the original code), with two choices that favour them slightly." |
| L26 | Baselines (a) and (b) are sampled and extrapolated, measured in an earlier run whose ratios are divided by the re-timed engine (E:256-260) | M5.4 (Table 2 note), S6.3 | "(a) and (b) are too slow to run after every edge: they were measured at 1,757 and 20 sampled positions and their totals extrapolated." |
| L27 | Only the last factor (4.7) is specific to this paper; the others are classical (E:295-296) | M5.4 | "Three of the four factors come from classical building blocks that the engine combines (class reduction 3,994, re-optimisation 408, early exit 2.2); the GED-specific rules add the factor 4.7, mostly through the delta rows (3.86 alone)." |
| L28 | Vertex-level incrementality does not replace the class reduction (E:299-303) | S6.3 | as in the long text |
| L29 | Sparse checkpoints: recomputation at the 55 to 69 stages costs 0.36 times the engine; break-even 633 to 5,229 edges ("the engine does not pay off when values are needed rarely") (E:306-312; D:4-8) | M5.6, M6 | "When values are needed only at sparse checkpoints, recomputation is the economical choice (0.36 times the per-edge cost at the stage grid); per-edge maintenance becomes cheaper once values are needed more often than once every 633 to 5,229 edges." |
| L30 | MLB is within a few per cent and 45 times cheaper: for many uses the better trade-off; the gap changes answers (E:353-366; D:19-25) | M5.6, M6 | "When approximate values suffice, the O(1) relaxation MLB (96.7 % of 2 d_B on average, 45 times cheaper) is the appropriate tool; exact values matter where the remaining gap changes an answer (another nearest prototype on 5.4 % of the edges; 36 % of the fixed-threshold cases with missed or misplaced crossings)." |
| L31 | Scaling runs used the engine before the support-based row builder (E:375-379) | S6.6 | as in the long text |
| L32 | No single law against A; large prototypes (B = 3,000, diverse): 16.6 ms per edge, a sizeable fraction of the worst case (E:409-423; D:40-48) | M5.6, M6 | "With prototypes about as large as the graph and diverse classes, stages grow: 16.6 ms per edge at B = 3,000, still 494 times faster than recomputation; this is the regime where a bound on the stage work would matter most." |
| L33 | Lazy certified recomputation is exact and cheaper for fixed thresholds ("a negative result for the engine") (E:545-552; D:8-10) | M5.6, M6 | "For alarms on a fixed threshold, the Lipschitz certificate with occasional exact recomputation is exact at every edge and cheaper (0.15 to 0.48 times for d_B); the two approaches are complementary: the certificate decides the edges far from the threshold, per-edge maintenance serves values that stay close to it." |
| L34 | d_B+ lazy slower at low quantiles (E:548-550) | M5.6 (Table 3) | "for d_B+ lazy recomputation is cheaper at high quantiles and dearer at low ones (0.07 to 2.27)" |
| L35 | Lazy runs above 45,000 solves not executed; d_B+ trajectory cost estimated in an earlier run (E:486-489) | M (Table 3 footnote), S6.9 | "estimated" marker in Table 3 |
| L36 | MLB screen helps little (0.5 to 18 % of the solves); its cost is estimated from a simulated schedule (estimator 1.02 times measured) (E:489-494, E:550-553) | M5.6 (one clause), S6.9 | as in the long text, neutral |
| L37 | Checkpoints miss transient crossings and report late; denser checkpoints cost more than the engine beyond about one every 2,900 edges; only the engine and lazy recomputation are exact at every edge (E:586-596) | M5.6 (Table 3) | "Checkpoints trade exactness for cost: at the stage grid they miss 23 % of the fixed-threshold crossings of d_B (transient excursions) and report the others 4,013 edges late (median)." |
| L38 | Nearest-prototype tracking alone (0 to 6 changes per graph) does not justify per-edge maintenance (E:594-597) | M5.6 | "Nearest-prototype tracking alone changes rarely (0 to 6 times per graph) and is well served by checkpoints; per-edge values matter when combined with thresholds or per-edge features." |
| L39 | A hybrid (engine only while the certificate cannot decide) needs a batched catch-up; not implemented (D:14-15) | M7 (open question), S8 | as in the long text |
| L40 | No comparison with the exact dynamic OT of Xu & Ding (expected O(A + B) pivots, might be faster when stages are large) or with a warm-started network simplex (POT 0.9.4 has none) (D:50-57; related.tex:49-51) | M6 | "We did not compare with the exact dynamic optimal transport of Xu and Ding (2024), which applies in principle and may be faster when stages are large, nor with a warm-started network simplex (POT 0.9.4 has no warm start)." |
| L41 | Vertex-level baseline (b) uses the square Riesen-Bunke matrix; reduced formulations would shrink it, not to the class size (D:55-57) | S6.3, S8 | as in the long text |
| L42 | One real dataset (StreamSpot) plus synthetic streams; synthetic generators are generic random models, not provenance models (D:57-58, D:79-80) | M6 | "The real-data experiments use one dataset, StreamSpot; the synthetic streams are generic random models." |
| L43 | All timings on one machine under WSL2, shared; ratios hold for our implementations (Python + numba against compiled POT and scipy) (D:75-80) | M5.1 (one clause), M6, S6.1 | "All timings come from one machine (WSL2); the ratios are those of our implementations (Python with numba; compiled POT and scipy for the from-scratch solves)." |
| L44 | Detection: d_B features did not detect better than LEADS under LEADS's protocol; d_B+ missed drive-by instances; 107 times LEADS's CPU per edge, 8.4 to 16.1 times its memory; no detection claim (I:81-85; D:26-38) | M1 (scope sentence), M6 (two sentences), S7 | "This paper is about the exact maintenance of GED bounds on streams, not about an anomaly detector. In a separate comparison under the protocol of LEADS (12 settings), features built from d_B did not improve detection over the LEADS embedding (stream AUC 0.944 against 0.962), so we make no detection claim (Section S7)." |
| L45 | Earlier pass of results/engine_stats.json used an older engine (E:232-235) | S6.2 | same as L24 |
| L46 | Tightness fragments of StreamSpot mostly stars; say little about longer paths (E:166-168) | S6.8 | as in the long text |
| L47 | Searches did not query dblp and Google Scholar (comment in related.tex:1-2, notes) | S1 (Table S1 caption, optional) | "searches of 2026-11-30 (web search, arXiv, Crossref, OpenAlex)" |
| L48 | Open questions (C:19-21): amortised stage bound, deletions in the engine, sparse flow store, batched catch-up, other real streams, comparison with exact dynamic transport and warm-started network simplex | M7 | list them as future work |

Main-text minimum (task rule 3), all covered above: operating regimes (L29, L30, L33), extrapolated baselines (L26),
single real dataset (L42), no comparison with Xu & Ding or a warm-started network simplex (L40), large-prototype
regime 16.6 ms at B = 3,000 (L32), detection scope (L44).

## g. Reference shortlist (main text)

`refs.bib` holds 35 entries copied verbatim from `../paper/refs.bib` (with their `% verified:` blocks); bibtex prints
only the cited ones. Plan: the 32 core entries (about 1.45 columns); the 3 optional ones only if space allows
(about 0.05 column each). `supp_refs.bib` is a verbatim copy of all 94 entries for the supplement.

| role | keys |
|---|---|
| GED, hardness, approximations, survey | `sanfeliu1983distance`, `bunke1983inexact`, `gao2010survey`, `zeng2009comparing`, `riesen2009approximate` |
| branch bound and static bounds | `zheng2013graph`, `zheng2015efficient`, `blumenthal2019new`, `blumenthal2018improved`, `zhao2012efficient`, `bause2022embassi`, `cohen1997earth` |
| pseudometric / certificate | `bause2021metric`, `villani2009optimal` |
| closest GED-specific dynamic update | `chang2023accelerating` |
| building blocks (transportation, SSP, early exit, dynamic assignment, operators, dynamic OT) | `hitchcock1941distribution`, `tomizawa1971some`, `edmonds1972theoretical`, `ahuja1993network`, `jonker1987shortest`, `toroslu2007incremental`, `millstettey2007dynamic`, `srinivasan1972operatorI`, `xu2024novel` |
| one-sided ingredients | `yan2005substructure`, `tu2020inexact` |
| data, prototypes, baselines, ground truth | `manzoor2016fast`, `kiouche2021simple`, `riesen2009classification`, `flamary2021pot`, `lerouge2017new` |
| streams | `wang2009continuous` |
| optional | `tian2008tale` (one-sided), `ramalingam1996computational` (bounded incremental computation, open question), `mcgregor2014graph` (graph-stream model) |

Avoid in the main text: `vincentcuaz2022semirelaxed`, `kriege2016valid`, `le2019tree`, `togninalli2019wasserstein`
(verbatim entries without pages: `elsarticle-harv` emits an "empty pages" bibtex warning for each). The supplement
may cite them if needed (then the warning is expected and must be listed).

## h. Tone (author's requirement)

Total rigour (no number changed, no fact hidden), framed like a published paper:

* Lead with the contribution: exact maintenance of d_B and d_B+ after every edge; at most one shortest
  augmenting-path stage per end vertex and prototype (at most two per edge); O(B) delta rows specific to the GED
  branch cost; stage-free saturated events bounding the number of stages by the degrees of G; on-demand memory
  (71.9 -> 28.3 MiB); verification at scale. Say once, precisely, that the GED-specific rules together give the 4.7
  over generic re-optimisation with the same early exit, and the delta rows alone 3.86.
* Credit known techniques as **building blocks**: "the engine builds on ...", "we use the classical ...", "as in
  ...". Not "what is not new", "only the last factor is ours".
* Replace verdicts by regimes: not "where the engine loses" / "does not pay off" / "negative result", but "per-edge
  maintenance is designed for ...; when ..., periodic recomputation (or lazy certified recomputation, or the O(1)
  relaxation) is the economical choice". Present the regimes as complementary, with their numbers.
* When continuous exact maintenance is the right tool: values needed after every edge; bounded per-edge latency
  (3.14 ms slowest edge with preallocation against 72 to 178 ms for one recomputation); thresholds that move with
  the stream (lazy 1.88 to 2.69 times slower; checkpoints miss 73 % of the crossings); anytime certified values and
  exact comparisons between prototypes. When something cheaper suffices: fixed thresholds and sparse alarms (lazy
  0.15 to 0.48); values at sparse checkpoints (0.36; break-even 633 to 5,229 edges); approximate values (MLB, 96.7 %,
  45 times cheaper).
* Detection: one factual scope statement (L44), no indictment.
* Avoid "weak", "loses", "fails", "thin", "only", "merely", "modest", "unfortunately", "does not pay off" where a
  neutral precise statement exists ("only" is fine when it is a precise restriction, e.g. "insertions only" ->
  prefer "the engine processes insertions"). Never overclaim: no unqualified "first"; no "outperforms" against
  LEADS or MLB; "to our knowledge" with the search scope.

## i. Highlights (`highlights.txt`, 3 to 5 lines, <= 85 characters including spaces)

Candidates (character counts checked; the highlight agent chooses and may rephrase within the facts):

| chars | candidate |
|---|---|
| 80 | Exact GED lower bounds maintained after every edge of a growing typed multigraph |
| 82 | At most one augmenting-path stage per end vertex and prototype restores optimality |
| 80 | GED-specific O(B) cost-row updates; 4.7x faster than generic re-optimisation (rephrase: the 4.7 is the three GED-specific rules together, the cost rows alone 3.86) |
| 81 | 36.4k edges/s with ten prototypes on one core; median state of 28.3 MiB per graph |
| 80 | No mismatch in 950 million comparisons; 9.8 million optimality certificates hold |
| 82 | Clear operating regimes: when per-edge exactness pays, when recomputation suffices |

"950 million" stands for 950,809,950 (the long version's highlights say "951 million"); "9.8 million" for
9,794,180. `make check` verifies the count and the lengths.

## j. Risks and open points

1. **Page budget is tight** (about 3,800 words of body for 25,000 in the long version). Cut order in a. Measure with
   `make check` (pages, last-page fill) after each section.
2. **Cross-document references at submission.** Elsevier's system compiles `main.tex` alone; `\cref{S-...}` needs
   `supplementary.aux`. Before submission either upload `supplementary.aux` with the source files, or freeze the
   references (replace them by their printed text). Same for the supplement if it is compiled by the system.
3. **Dual submission.** The authorship confirmation form (required at submission, template in `template/`) certifies
   that the manuscript "or a large part of it" is not submitted to any other journal. The long version (README:
   target Information Sciences) must not be under review elsewhere at the same time, and any preprint must be
   declared (and must state that it is under consideration at PRL).
4. **Style files.** `prletters.sty` is Elsevier's 2013 file (the 2023 instructions name it `prletter.sty`); it emits
   two overfull boxes of its own (ABSTRACT heading tabular, page-1 header), also in Elsevier's template; `make
   check` lists them separately. Keywords are not printed in the final layout; `elsevier-logo.pdf` is a placeholder.
5. **Abstract box.** `prletters.sty` boxes the abstract: one paragraph only; no `\cite`, no `\ref`.
6. **`\ead`** prints its argument verbatim: the e-mail TODO sits in `\cortext`; replace by `\ead{address}` once known.
7. **Superseded numbers** in `USECASE.md` and `BASELINES.md` (see e): use the re-timed values of the long paper.
8. **bibtex warnings** for four verbatim entries without pages if cited (g).
9. **Figures.** No figure in the main text by default; `revision_lazy.pdf` at column width would have about 6 pt
   fonts (PRL asks figure text at least the caption size).
10. **Equation width.** Long-paper displays overflow the 252 pt column; break them.

## k. Writing conventions

* Statements and numbers are copied from the long manuscript; every number carries `% src: paper/sections/<file>:<line>;
  results/<file>` (as in the long paper's comments). No new numbers; rounding only as listed in e.
* Remove every `\placeholder{...}` (blue; `make check` counts them) and delete the `\placeholder` definitions in
  `main.tex` and `supplementary.tex` when done. Keep every `\TODO{...}` (red) for author-only information.
* `\cref` everywhere; first reference to the supplement in a section: "Supplementary Material, Section S2.3"
  (`\cref{S-s:...}` prints "Section S2.3").
* Tables: `table` (single column) with `\caption` above, `\footnotesize`, booktabs; `[t]`. Algorithm:
  `algorithm2e`, `[t]`, footnotesize (set in the preamble). Display equations broken to the 252 pt column.
* American or British spelling as in the long paper (British: "optimisation", "re-optimisation").
* Build: `make` (both PDFs + check); `make check`; `make clean`. Do not commit or push.
