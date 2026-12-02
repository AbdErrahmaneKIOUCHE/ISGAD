# Pattern Recognition Letters version, third draft (`paper_prl_v3/`)

Tone revision of `../paper_prl_v2/` (left untouched; `../paper_prl/` is the first version) for **Pattern Recognition
Letters**: *Exact maintenance of graph edit distance lower bounds on growing graphs*.

- `main.pdf`: the letter, 7 pages in PRL's final two-column layout, everything included.
- `supplementary.pdf`: the Supplementary Material (45 pages).
- `highlights.txt`: 4 highlights of at most 85 characters.
- `submission/`: the files to upload (`make submission` regenerates them).

No experiment, script or test was run to produce this draft. Every number comes from the long manuscript
(`../paper/`) or from the result files of `../results/`, and carries a `% src:` comment in the sources.

## What changed with respect to `paper_prl_v2/`

No statement, proof, number, table or reference was changed. The revision removes the defensive tone:

| Passage | Change |
|---|---|
| Abstract, Section 1 | Positioned in structural pattern recognition on dynamic graphs; provenance graphs are one example among three. Three contributions: the GED-specific structural reduction with its certificate, the one-sided bound, the certified toolbox (engine, lazy recomputation, MLB). Last sentence: focus on the distance-maintenance primitive |
| Section 2, last paragraph | Says why the existing lines of work do not solve the problem (static bounds, fixed graphs, generic dynamic transport that takes the cost rows as given). The qualifier "to our knowledge, within the searches of Section S1" is kept |
| Section 4.2 | States that the geometry of the branch cost is what avoids rebuilding rows. **New remark**: with one cost per vertex operation and one per edge operation, the bound, Lemma 9 and the engine carry over; argument in supplement S4.3. This remark is not in the long manuscript and is not covered by the automated checks (unit costs): please re-read it |
| Section 5.3 | The decomposition is presented as "each level is needed". The factor 4.7 is still credited to the three rules absent from (c'), 3.86 of it to the delta rows; 4,264 replaces "about 4,300" |
| Section 5.6 | Renamed "Operating regimes and practical guidelines". The regimes in which per-edge maintenance is the fastest exact strategy come first, then the complementary tools. Same Table 3, same numbers; "36 % of the cases with missed or misplaced crossings" replaces "64 % reproduced" |
| Section 6 | Renamed "Discussion and limitations": boundaries of the method, experimental scope, then the use of the values as features (LEADS, AUC 0.944 against 0.962) as the last, neutral paragraph |
| Section 7 | Shorter, oriented towards what structural pattern recognition gains |
| Supplement S1, S4.3, S7, S8 | Wording harmonised with the letter; S4.3 gains the paragraph on costs that are constant per category; no proof and no table touched |

Wording kept deliberately sober where the facts require it: the Lipschitz certificate of Proposition 4(iv) and the
relaxation MLB are known results applied here, so the letter says that they "follow from the same analysis", not that
they are new; 3.14 ms is the slowest observed edge, not a proven latency bound; the operating regimes are
characterised on StreamSpot only.

## What `paper_prl_v2/` had changed with respect to `paper_prl/`

| Change | Where | Why |
|---|---|---|
| New title, abstract, introduction | `main.tex`, `sections/abstract.tex`, `sections/introduction.tex` | Lead with the problem and the result; the test counts leave the abstract; three contributions instead of four |
| Fig. 1, a schematic of the idea (TikZ, no data) | `sections/fig_idea.tex` | The first version had no figure |
| Fig. 2, the existing trajectory figure | `figures/usecase_trajectory.pdf`, Section 5.6 | Shows what the engine delivers and what a trajectory threshold is |
| Proof of the delta-row lemma and proof sketch of the exactness theorem in the letter | `sections/algorithm.tex` | The first version deferred every proof to the supplement |
| The one-sided bound is motivated (partial graphs) and its consequence stated: `d_B+(G_t, P) >= k` holds for every extension of `G_t` | `sections/prelim.tex`, Section 3.4 | Direct consequence of Proposition 6 (i) and (iii); it is the reason to follow this bound edge by edge |
| **UNICORN SC-1 / SC-2 measurements** | Section 5.4; supplement S6.10 (`supp_sections/s6b_unicorn.tex`), Table S12 | Second family of real graphs. **Author decision needed, see below** |
| Section 5.6 reorganised as "When is per-edge exactness needed?" | `sections/experiments.tex` | Same numbers and same Table 3; the regimes where a cheaper strategy suffices are still stated |
| Section 6 shortened to scope and limitations | `sections/discussion.tex` | The complete list stays in supplement S8 |
| Two references added (Han et al. 2020, Serratosa 2014), three removed from the letter (Volgenant 2008, Wang and Chen 2009, Lerouge et al. 2017; all still in the supplement) | `refs.bib` | UNICORN data; link to bipartite GED speed-ups; space |
| Statements, labels and item numbers unchanged (Definition 1 to Proposition 11) | `sections/prelim.tex`, `sections/algorithm.tex` | The supplement refers to them; Proposition 11 is stated in a shortened form (full form: Propositions S9 and S10) |
| Frozen labels in both directions | `tools/freeze_labels.py`, `Makefile`, `main.tex`, `supplementary.tex` | See "Build" |

## Decisions for the authors

1. **UNICORN.** `../README.md` says these experiments were dropped. The letter reports the engine runs on UNICORN
   as feasibility measurements: three graphs per scenario, each configuration once, engine only (no baseline, no
   ablation). The 24 runs were **re-run with the final engine** on 1-2 December 2026
   (`../scripts/unicorn_final_engine.py`, commit b4d12b3, 4 runs at a time, 1-minute load 2.8 to 4.3;
   `../results/gate0/FINAL_ENGINE.md`, `final_engine_sc1.json`, `final_engine_sc2.json`). Their values at every
   checkpoint (900) and their counters (1,320 readings) equal those of the first series (engine of 30 November 2026,
   `results/gate0/GATE0.md`); all certificates hold and the eight from-scratch values are equal. Section 5.4,
   Section 6, Table S12, S6.10, S8 and S9 now use the new runs only, and no longer mention an earlier engine except
   for that comparison in S6.10. Times per edge changed by a factor 0.97 to 1.37 (median 1.19; the first series also
   ran 12 at a time); the arrays take 0.75 to 0.80 GiB for m = 5 (0.80 to 0.84 before). If you prefer not to report
   UNICORN, delete Section 5.4's UNICORN sentences, the UNICORN sentence of Section 5.1, the mentions in the
   abstract, introduction, Section 6 and conclusion, and `\input{supp_sections/s6b_unicorn}` in
   `supplementary.tex`.
2. **Title.** Shortened; the previous one is in `../paper_prl/main.tex`.
3. **Dual submission.** The long manuscript must not be under review elsewhere at the same time (PRL's authorship
   form).

## Submission checklist

1. Fill in the 13 red TODO markers (co-authors, affiliations, e-mail, CRediT, competing interests, generative-AI
   declaration, funding, acknowledgements, release tag and DOI), in `main.tex`, `sections/declarations.tex`,
   `supplementary.tex` and `supp_sections/s9_reproducibility.tex`. The generative-AI declaration must describe the
   tools actually used.
2. Run `make` and check that `main.pdf` still has 7 pages (see "Page count" below), then `make submission`.
3. Upload the sources of `submission/`, `supplementary.pdf`, `highlights.txt` and the signed authorship form
   (`../paper_prl/template/`).

## Build

The build recipe is delivered as `Makefile.txt` (the tool that wrote this folder is not allowed to create a file
named `Makefile`): rename it to `Makefile` after reading it. It needs TeX Live with `algorithm2e` (supplement),
`tikz`, `cleveref`, `xr-hyper`, plus `detex`, `python3` and poppler for the checks.

```
make             # both PDFs, then `make check'
make submission  # copy the sources of the letter to submission/ and compile them as Elsevier's system does
```

Each document reads the labels of the other one from a frozen file written by `tools/freeze_labels.py`
(`supp-labels.tex`, `main-labels.tex`). With TeX Live 2023, xr-hyper's `\externaldocument` prints the name of the
PDF after every cleveref reference ("Section S1supplementary.pdf"); the frozen labels avoid this with every release.

Known messages of `make check`: bibtex reports "empty pages in han2020unicorn" (the NDSS record has no page
numbers), and three underfull boxes remain in `main.log`.

## Page count

The letter has 7 pages with TeX Live 2022 and with TeX Live 2023 (the sources of `submission/` were compiled with
both); `make check` prints the fill of the last column. The space left on the last page is the margin for the author
block and the declarations once the TODO markers are filled in.
