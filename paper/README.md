# Put the Bits Where They're Burned

The Blaze paper: a two-column preprint by John Zakkam.

| Path | What it is |
| --- | --- |
| `blaze.pdf` | The built paper (12 pages: 9 of text and references, 3 of appendix) |
| `blaze.tex` | The source |
| `refs.bib` | The bibliography |
| `figures/` | Eleven vector figures, the script that draws them, and a description of each (`figures/README.md`) |
| `data/results.json` | Every number the figures use, each traced to its run |
| `data/collect.py` | Rebuilds `results.json` from the run folders under `logs/jarvis/` |

## Build

```bash
python paper/data/collect.py
uv run --no-project --with matplotlib --with numpy python paper/figures/make_figures.py
cd paper && tectonic -X compile blaze.tex
```

Tectonic (`brew install tectonic`, about 20 MB) fetches only the LaTeX packages the paper uses.
Matplotlib runs in a throwaway uv environment, so the project's dependencies are unchanged.

## Before submitting

- **Check the citations marked `VERIFY` in `refs.bib`:** the arXiv identifier of Ordentlich and
  Polyanskiy (2026), the authors and identifiers of VBQ (Ogilvy, 2026), VocabTailor (Zhang et al.,
  2025) and the Hadamard MLP (Ndubuaku, 2026), the Qwen3.5 reference, and FineWeb-2's author list.
- **The benchmark suite and panel were run on Blaze-Q with the English ladder** (fake-quantized,
  drifting identically to the real checkpoint). The paper says so wherever those numbers appear.
- **Compute is stated in GPU-hours** (22.7 A30 hours over 17 runs); no costs appear.
