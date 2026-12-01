# Makefile -- Pattern Recognition Letters version (main.tex) and its Supplementary Material (supplementary.tex).
#
#   make          build both PDFs (cross-references resolved both ways with xr-hyper), then `make check'
#   make build    build only
#   make check    fail on undefined references or citations, multiply defined labels, labels that may have
#                 changed, more than 7 pages in main.pdf, an abstract of more than 200 words (every inline math
#                 group counted as one word, thin spaces splitting words, as a word counter or the abstract field
#                 of the submission system counts them) or highlights that break the PRL rules (3 to 5 bullets of
#                 at most 85 characters); print the LaTeX and package warnings, overfull and underfull boxes,
#                 bibtex warnings, page counts, the fill of the last page, and the remaining TODO markers
#   make submission
#                 copy the files of the main document to submission/, with supp-labels.tex (the labels of the
#                 Supplementary Material frozen from supplementary.aux), compile main.tex there without
#                 supplementary.aux, as Elsevier's system does, and fail on any undefined reference or "??"
#   make clean    remove the auxiliary files, supp-labels.tex and the files of submission/ (keeps the PDFs)
#
# Build order: main, supplementary (each writes its .aux, which the other one reads through xr-hyper), bibtex on
# both, then main, supplementary, main, supplementary; finally supp-labels.tex is frozen from supplementary.aux
# (tools/freeze_supp_labels.py), for a compilation of main.tex without supplementary.aux.

LATEX  = pdflatex -interaction=nonstopmode -halt-on-error -file-line-error
BIBTEX = bibtex
PYTHON = python3
MAXPAGES = 7
MAXABSTRACTWORDS = 200
# The two overfull boxes of prletters.sty (ABSTRACT heading of \MaketitleBox, page-1 header of
# \ps@PRlettersTitle; also present in Elsevier's own template) are removed by two patches in main.tex, so no box
# is excused any more.

MAIN_SRC = main.tex macros.tex refs.bib $(wildcard sections/*.tex) prletters.sty elsarticle.cls elsarticle-harv.bst
SUPP_SRC = supplementary.tex macros.tex supp_refs.bib $(wildcard supp_sections/*.tex) $(wildcard figures/*.pdf)
# What Elsevier's system needs to compile the main document (main.bbl and refs.bib both: either can be used).
SUBMISSION_FILES = main.tex macros.tex refs.bib main.bbl supp-labels.tex prletters.sty elsarticle.cls \
                   elsarticle-harv.bst elsevier-logo.pdf

.PHONY: all build check submission clean

all: build check

build: $(MAIN_SRC) $(SUPP_SRC)
	@echo "== pdflatex main (1/3)";          $(LATEX) main > /dev/null || { tail -n 30 main.log; exit 1; }
	@echo "== pdflatex supplementary (1/3)"; $(LATEX) supplementary > /dev/null || { tail -n 30 supplementary.log; exit 1; }
	@echo "== bibtex main";                  $(BIBTEX) main > /dev/null || { cat main.blg; exit 1; }
	@echo "== bibtex supplementary";         $(BIBTEX) supplementary > /dev/null || { cat supplementary.blg; exit 1; }
	@echo "== pdflatex main (2/3)";          $(LATEX) main > /dev/null || { tail -n 30 main.log; exit 1; }
	@echo "== pdflatex supplementary (2/3)"; $(LATEX) supplementary > /dev/null || { tail -n 30 supplementary.log; exit 1; }
	@echo "== pdflatex main (3/3)";          $(LATEX) main > /dev/null || { tail -n 30 main.log; exit 1; }
	@echo "== pdflatex supplementary (3/3)"; $(LATEX) supplementary > /dev/null || { tail -n 30 supplementary.log; exit 1; }
	@# Citations resolved in the second round can move floats and pages, hence label pages: rerun until stable.
	@for i in 1 2 3; do \
	  if grep -qE "Label\(s\) may have changed|Rerun to get" main.log supplementary.log; then \
	    echo "== labels changed: extra round $$i"; \
	    $(LATEX) main > /dev/null || { tail -n 30 main.log; exit 1; }; \
	    $(LATEX) supplementary > /dev/null || { tail -n 30 supplementary.log; exit 1; }; \
	  fi; \
	done
	@$(PYTHON) tools/freeze_supp_labels.py supplementary.aux supp-labels.tex

check:
	@status=0; \
	for f in main supplementary; do \
	  echo "== $$f.log"; \
	  if grep -nE "Reference .* undefined|Citation .* undefined|There were undefined|multiply defined|Label\(s\) may have changed" $$f.log; then \
	    echo "FAIL: undefined or multiply defined references/citations in $$f.log"; status=1; \
	  else echo "references and citations: ok"; fi; \
	  echo "-- LaTeX and package warnings:"; \
	  grep -nE "(LaTeX|Package|Class) [A-Za-z0-9-]* ?Warning|^LaTeX Warning|pdfTeX warning|Missing character" $$f.log || echo "   none"; \
	  echo "-- overfull/underfull boxes: $$(grep -cE '^(Overfull|Underfull)' $$f.log)"; \
	  grep -nE "^(Overfull|Underfull)" $$f.log || true; \
	  echo "-- bibtex warnings ($$f.blg):"; \
	  grep -E "^Warning--|^I couldn't|error message" $$f.blg || echo "   none"; \
	done; \
	echo "== page counts"; \
	pmain=$$(pdfinfo main.pdf | awk '/^Pages:/{print $$2}'); \
	psupp=$$(pdfinfo supplementary.pdf | awk '/^Pages:/{print $$2}'); \
	echo "main.pdf: $$pmain pages (limit $(MAXPAGES), two-column final layout, everything included)"; \
	echo "supplementary.pdf: $$psupp pages"; \
	if [ "$$pmain" -gt $(MAXPAGES) ]; then echo "FAIL: main.pdf has more than $(MAXPAGES) pages"; status=1; fi; \
	if command -v $(PYTHON) > /dev/null; then echo "-- last page of main.pdf:"; $(PYTHON) tools/pagefill.py main.pdf --last; fi; \
	echo "== abstract"; \
	if command -v detex > /dev/null; then \
	  aw=$$(sed -n '/begin{abstract}/,/end{abstract}/p' sections/abstract.tex | grep -v '{abstract}' \
	        | sed 's/\$$[^$$]*\$$/X/g; s/\\,/ /g' | detex | wc -w); \
	  echo "sections/abstract.tex: $$aw words (inline math = one word, thin spaces split; limit $(MAXABSTRACTWORDS))"; \
	  if [ "$$aw" -gt $(MAXABSTRACTWORDS) ]; then echo "FAIL: abstract longer than $(MAXABSTRACTWORDS) words"; status=1; fi; \
	else echo "detex not found: abstract length not checked"; fi; \
	echo "== highlights.txt"; \
	n=$$(grep -c . highlights.txt); \
	long=$$(LC_ALL=C.UTF-8 awk 'length($$0) > 85 {print NR": "length($$0)" characters"}' highlights.txt); \
	LC_ALL=C.UTF-8 awk 'NF {printf "%3d characters: %s\n", length($$0), $$0}' highlights.txt; \
	if [ "$$n" -lt 3 ] || [ "$$n" -gt 5 ]; then echo "FAIL: $$n highlights (3 to 5 required)"; status=1; fi; \
	if [ -n "$$long" ]; then echo "FAIL: highlights longer than 85 characters: $$long"; status=1; fi; \
	echo "== remaining markers"; \
	echo "placeholders (skeleton, to be written): $$(cat sections/*.tex supp_sections/*.tex supplementary.tex highlights.txt | grep -o '\\placeholder{\|PLACEHOLDER' | wc -l)"; \
	echo "TODO markers (author-only information, red): $$(cat main.tex sections/*.tex supplementary.tex supp_sections/*.tex | grep -o '\\TODO{' | wc -l)"; \
	if [ $$status -ne 0 ]; then echo "check: FAILED"; else echo "check: ok"; fi; \
	exit $$status

# Elsevier's submission system compiles main.tex alone. This target reproduces that in submission/ (fresh .aux,
# no supplementary.aux) and checks that every reference to the Supplementary Material resolves through
# supp-labels.tex and that the text of the PDF is the same as that of main.pdf.
submission: build
	@mkdir -p submission/sections
	@cp $(SUBMISSION_FILES) submission/ && cp sections/*.tex submission/sections/
	@cp supplementary.pdf highlights.txt submission/
	@rm -f submission/main.aux submission/supplementary.aux
	@echo "== pdflatex main in submission/ (without supplementary.aux)"
	@cd submission && for i in 1 2 3; do $(LATEX) main > /dev/null || { tail -n 30 main.log; exit 1; }; done
	@cd submission && status=0; \
	  if grep -nE "Reference .* undefined|Citation .* undefined|There were undefined|multiply defined|Label\(s\) may have changed|Warning" main.log; then \
	    echo "FAIL: undefined references in submission/main.log"; status=1; fi; \
	  if grep -n "supplementary.aux" main.log; then echo "FAIL: supplementary.aux was read"; status=1; fi; \
	  pdftotext main.pdf submitted.txt; pdftotext ../main.pdf reference.txt; \
	  if grep -n '??' submitted.txt; then echo "FAIL: '??' in submission/main.pdf"; status=1; fi; \
	  if cmp -s submitted.txt reference.txt; then echo "submission/main.pdf: same text as main.pdf"; \
	  else echo "FAIL: submission/main.pdf differs from main.pdf"; status=1; fi; \
	  rm -f submitted.txt reference.txt; \
	  echo "submission/main.pdf: $$(pdfinfo main.pdf | awk '/^Pages:/{print $$2}') pages"; \
	  if [ $$status -ne 0 ]; then echo "submission: FAILED"; else echo "submission: ok (upload the sources of submission/;" \
	    "supplementary.pdf as Supplementary Material; highlights.txt as Highlights)"; fi; \
	  exit $$status

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.spl *.toc *.lof *.lot *.fls *.fdb_latexmk *.synctex.gz \
	      sections/*.aux supp_sections/*.aux supp-labels.tex
	rm -f submission/sections/*.tex submission/*.*
	-rmdir submission/sections submission 2> /dev/null
