# Put the Bits Where They're Burned

The Blaze paper: a two-column preprint by John Zakkam.

| Path | What it is |
| --- | --- |
| `blaze.pdf` | The built paper (15 pages) |
| `blaze-arxiv.tar.gz` | The arXiv source bundle: `blaze.tex`, `blaze.bbl`, `refs.bib` and the figure sources |
| `blaze.tex` | The source |
| `refs.bib` | The bibliography |
| `figures/` | Fourteen figures as TikZ/pgfplots source, their shared style and a description of each (`figures/README.md`) |
| `data/results.json` | Every number the figures use, each traced to its run |
| `data/collect.py` | Rebuilds `results.json` from the run folders under `logs/jarvis/` |

## Build

```bash
python paper/data/collect.py
cd paper && tectonic -X compile blaze.tex
```

Tectonic (`brew install tectonic`, about 20 MB) fetches only the LaTeX packages the paper uses.
The figures are TikZ and pgfplots, typeset with the paper; nothing else needs to run.

## Before submitting

- **Citations** were checked against the arXiv API on 7 December 2026; none is flagged any more.
- **The benchmark suite and panel were run on Blaze-Q with the English ladder** (fake-quantized,
  drifting identically to the real checkpoint). The paper says so wherever those numbers appear.
- **Compute is stated in GPU-hours** (22.7 A30 hours over 17 runs); no costs appear.
- **The arXiv bundle** was test-compiled with tectonic (XeTeX). arXiv builds with pdfLaTeX; the first
  line sets `\pdfoutput=1` there, and every package used is in TeX Live.
- **Rebuild the bundle** after any change:
  `cd paper && tectonic -X compile --keep-intermediates blaze.tex`, then tar `blaze.tex`, `blaze.bbl`,
  `refs.bib` and `figures/*.tex`.
