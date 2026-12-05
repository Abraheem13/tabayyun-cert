# TIFS manuscript

- `main.tex`: manuscript (IEEEtran journal, 10 pages). All figures are TikZ/pgfplots, black and white.
- `refs.bib`: references. Each entry was checked against Crossref or the arXiv API on 2026-11-17.
- `data/`: every table body (`tab_*.tex`) and plot data file (`*.dat`), generated from `results/` by
  `python scripts/paper_numbers.py`. `data/numbers.json` holds every other number quoted in the text.

Build:

    python scripts/paper_numbers.py
    cd paper/tifs && latexmk -pdf main.tex
- `data/tab_outcomes.tex`: serving outcomes before and after poisoning, generated from the stored rows by
  `python scripts/outcomes_stored.py` (not by `paper_numbers.py`).
- `data/tab_e16_B.tex`, `data/tab_e16_D.tex`: per-query outcomes (E16), from `python scripts/analyze_outcomes.py`.
- `data/tab_e17.tex`: different wordings (E17), from `python scripts/analyze_e17.py`.
- Text marked `\pending{...}` prints **[NOT EXPERIMENTALLY VALIDATED: ...]**: experiments registered under
  Amendment 22 and not yet run. Remove each marker only when its result is in.
