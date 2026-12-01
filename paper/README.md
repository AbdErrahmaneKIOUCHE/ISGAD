# Manuscript: exact edge-by-edge maintenance of branch-based GED lower bounds

Algorithm paper on the ISGAD engine (exact maintenance of the branch bound d_B and of its one-sided variant d_B+
along an edge stream). Target: Information Sciences (also fits Pattern Recognition Letters / IEEE TKDE style).

## Build

Requirements: `pdflatex` and `bibtex` (TeX Live 2022 or later) with natbib, algorithm2e, cleveref, enumitem,
booktabs, tabularx, subcaption, lineno, microtype and lmodern.

```bash
cd paper
make            # pdflatex, bibtex, pdflatex, pdflatex, then `make check`
make check      # undefined references/citations (fails if any), overfull boxes, bibtex warnings, page count
make clean
```

Without make: `pdflatex main && bibtex main && pdflatex main && pdflatex main`.

## Files

| file | content |
|---|---|
| `main.tex` | preamble, front matter, section inputs, bibliography |
| `macros.tex` | notation and theorem environments |
| `refs.bib` | 94 verified references (87 from the first round, see `related_work_notes.md`; 7 added in the revision, each with its `% verified:` source) |
| `related_work_notes.md` | positioning notes and novelty search used for Section 2 |
| `sections/abstract.tex` | abstract (at most 250 words: `detex sections/abstract.tex \| wc -w`) |
| `sections/introduction.tex` | 1 Introduction, contributions |
| `sections/related.tex` | 2 Related work |
| `sections/theory.tex` | 3 Preliminaries and the branch bound (graphs, GED/SED, d_B, classes, W1 form, certificate, not a tree metric) |
| `sections/onesided.tex` | 4 One-sided bound d_B+ and the relaxations SIZE, LMF, CPT, DLB, MLB |
| `sections/algorithm.tex` | 5 Incremental algorithm (state, stage, delta rows, events, correctness, complexity) |
| `sections/experiments.tex` | 6 Experiments |
| `sections/discussion.tex` | 7 Discussion and limitations |
| `sections/conclusion.tex` | 8 Conclusion |
| `sections/declarations.tex` | data/code availability, CRediT, competing interests, AI declaration, funding (TODO placeholders) |
| `sections/appendix.tex` | A deferred proofs, B deletions, C verification table, D additional figures, E reproducibility map |
| `figures/*.pdf` | figures produced by `scripts/revision_report.py` (`revision_*.pdf`), `scripts/usecase_monitoring.py`, `scripts/plot_algo_figures.py`; `baselines_*.pdf` and `usecase_lazy.pdf` (from `scripts/bench_baselines.py` and `usecase_monitoring.py`) are no longer included |
| `highlights.txt` | draft of the Elsevier highlights (5 bullets, at most 85 characters each) |

Sections 3 to 5 and the appendix proofs are checked by `scripts/check_theory.py` and `scripts/check_stages.py`
(results in `results/theory_checks/`); the long proofs are in Appendix A.

## Provenance of the numbers

Every number in the text has a LaTeX comment `% src: <file>` naming the result file it comes from
(`grep -n "src:" sections/*.tex`). Appendix E (`tab:repro`) maps each experiment to its script and result files.
`results/algo/streamspot_stats.json` (dataset statistics) is produced by `scripts/streamspot_stats.py`.

## Switching to Elsevier's class

`elsarticle.cls` is not installed on the build machine. Replace the `\documentclass` line of `main.tex` by
`\documentclass[preprint,12pt]{elsarticle}`; the front matter, natbib and the bibliography style
(`elsarticle-num`) switch automatically (`\ifelsarticle`). This branch has not been compiled.

## To do before submission (authors)

- Fill in every red `[TODO: ...]`: co-authors, affiliations, e-mail, CRediT statement, competing interests,
  declaration of generative AI use, funding, acknowledgements, release tag / archived DOI of the code.
- Check the draft highlights (`highlights.txt`) and submit them as a separate file.
- `\linenumbers` in `main.tex` can be uncommented for a review copy.
