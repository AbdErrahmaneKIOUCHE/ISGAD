# Build the manuscript: make (or make pdf), make clean, make check.
# Requires pdflatex and bibtex (TeX Live with natbib, algorithm2e, cleveref, enumitem, booktabs, tabularx,
# subcaption, lineno, microtype, lmodern).
MAIN    := main
SOURCES := $(MAIN).tex macros.tex refs.bib $(wildcard sections/*.tex) $(wildcard figures/*.pdf)
LATEX   := pdflatex -interaction=nonstopmode -halt-on-error -file-line-error

.PHONY: pdf clean check

pdf: $(MAIN).pdf

$(MAIN).pdf: $(SOURCES)
	$(LATEX) $(MAIN) >/dev/null || (tail -40 $(MAIN).log; exit 1)
	bibtex $(MAIN) >/dev/null || (cat $(MAIN).blg; exit 1)
	$(LATEX) $(MAIN) >/dev/null
	$(LATEX) $(MAIN) >/dev/null || (tail -40 $(MAIN).log; exit 1)
	@n=0; while grep -q "Rerun to get" $(MAIN).log && [ $$n -lt 3 ]; do \
	  $(LATEX) $(MAIN) >/dev/null; n=$$((n + 1)); done
	@$(MAKE) --no-print-directory check

# Report undefined references or citations, multiply defined labels and overfull boxes (exit 1 if any reference
# or citation is undefined).
check:
	@! grep -E "undefined|Citation .* undefined|multiply defined" $(MAIN).log || (echo "undefined references"; exit 1)
	@grep -E "LaTeX Warning|Package .* Warning" $(MAIN).log || true
	@grep -E "^Overfull" $(MAIN).log || true
	@grep -E "Warning--|error message" $(MAIN).blg || true
	@pdfinfo $(MAIN).pdf 2>/dev/null | grep Pages || true

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out $(MAIN).toc $(MAIN).lof $(MAIN).lot \
	      $(MAIN).fls $(MAIN).fdb_latexmk $(MAIN).synctex.gz
