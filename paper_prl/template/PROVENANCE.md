# Template provenance

- `elsarticle.cls` v3.5 (2026/01/09): generated with `latex elsarticle.ins` from the CTAN bundle
  https://mirrors.ctan.org/macros/latex/contrib/elsarticle.zip (LPPL 1.3).
- `elsarticle-harv.bst`: author-year style from the same CTAN bundle (PRL uses name-year citations).
- `prletters.sty` (Elsevier, 2013/05/13, v0.1, LPPL): the Pattern Recognition Letters style of the Elsarticle bundle;
  two independent copies were byte-identical (github.com/shachen/PLDS, gitlab.insa-rouen.fr/bgauzere/deep-graphs).
  Elsevier's current instructions (`patrec-authorship-and-formatting-2023.pdf`, from
  https://legacyfileshare.elsevier.com/promis_misc/patrec-authorship-and-formatting.pdf) name the package
  `prletter.sty`; its rendered layout matches this file. That PDF is the publisher's and is not committed (git-ignored);
  download it from the URL above.
- `elsevier-logo.pdf`: a neutral placeholder; the publisher's logo is not redistributed here. The placeholder is
  smaller than Elsevier's logo (57.8 x 49.3 pt against 73.4 x 80.6 pt); the logo sits in the header of the first
  page, so the page count does not depend on it (with Elsevier's logo, enhanced_version/main.pdf keeps its 7 pages).
  enhanced_version/ uses the same placeholder.
- `prletters-template-with-authorship.tex`: Elsevier's 2013 PRL template (reference only).

PRL rules used (from the 2023 instructions): `\documentclass[times,twocolumn,final,authoryear]{elsarticle}` with
the PRL package; at most 7 pages (plus one page after revision) in this two-column layout, including all material
(text, figures, tables, references); abstract of at most 200 words; 3-5 highlights of at most 85 characters
including spaces; figure captions below, table captions above; figures at most half a page; supplementary material
as a separate file; a signed authorship confirmation form at submission.
