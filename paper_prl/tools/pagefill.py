#!/usr/bin/env python3
"""Print how far the text goes down each column of every page of a PDF typeset with prletters.sty.

Usage: python3 tools/pagefill.py main.pdf [--last]

Uses `pdftotext -bbox` (poppler). The text block of prletters.sty is 693 pt high and starts 15 mm (42.5 pt) below
the top of the page; the two columns are split at the middle of the page. With --last, only the last page is
reported (the target is a last page that is reasonably filled, not 7 pages plus one line).
"""
import re
import subprocess
import sys

TOP, HEIGHT = 42.5, 693.0


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    pdf = sys.argv[1]
    out = subprocess.run(["pdftotext", "-bbox", pdf, "-"], capture_output=True, text=True, check=True).stdout
    pages = out.split("<page ")[1:]
    report = []
    for number, page in enumerate(pages, 1):
        width = float(re.search(r'width="([\d.]+)"', page).group(1))
        words = re.findall(r'xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)"', page)
        fill = {"left": 0.0, "right": 0.0}
        for x0, _y0, _x1, y1 in words:
            x0, y1 = float(x0), float(y1)
            if y1 < TOP:  # running head (page number)
                continue
            side = "left" if x0 < width / 2 else "right"
            fill[side] = max(fill[side], (y1 - TOP) / HEIGHT)
        report.append(f"page {number}: left column {fill['left']:.2f}, right column {fill['right']:.2f} "
                      f"(fraction of the column height reached by the text)")
    print("\n".join(report[-1:] if "--last" in sys.argv else report))


if __name__ == "__main__":
    main()
