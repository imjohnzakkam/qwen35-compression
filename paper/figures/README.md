# Figures

Every figure is LaTeX: TikZ and pgfplots source that the paper inputs directly, so there are no
image files and the figures are typeset with the paper. `style.tex` holds the shared look: the
research page's palette redrawn for paper (warm greys for everything that is not Blaze, one orange
for what Blaze changes), Source Sans for labels and Source Code Pro for numbers.

The numbers in each file come from `../data/results.json` (built by `../data/collect.py` from the run
folders), the run records in `docs/experiments/08-blaze.md`, and the research page's figure data;
the header comment of each file says which.

| File | Figure | What it shows |
| --- | --- | --- |
| `fig_waffle.tex` | 1 | What a 4-bit Qwen3.5-4B checkpoint stores, one cell per 10 MB: the standard W4A16 export, Blaze-Q at the same size and Blaze-S. |
| `fig_family.tex` | 2 | Each Qwen3.5 size, its standard W4A16 export against Blaze-Q at the same size, and the body's resulting bits per weight. |
| `fig_bits.tex` | 3 | (a) Excess loss against bits per body weight, with the 4x-per-bit rule; (b) the bits each lever can add. |
| `fig_vocab.tex` | 4 | (a) All 248,320 vocabulary rows sorted by use; (b) held-out coverage of the K busiest rows for four rankings. |
| `fig_pipeline.tex` | 5 | Blaze's five stages, the two it adds in orange, and how often each runs. |
| `fig_ladder.tex` | 6 | The 4B's vocabulary table before and after the ladder, to scale. |
| `fig_drift.tex` | 7 | Excess loss and flip rate of every 4B checkpoint near 3.78 GB, with the draft's prediction band. |
| `fig_suite.tex` | 8 | Change from BF16 on the 13-task suite for every checkpoint at W4A16's size. |
| `fig_frontier.tex` | 9 | File size against excess loss; arrows for the ladder added to published exports. |
| `fig_multilingual.tex` | 10 | Excess loss per language and on code: GPTQ, Blaze-Q on the English and on the multilingual census. |
| `fig_tasks.tex` | 11 | MGSM, HumanEval and MBPP accuracy change from BF16, with paired 95% intervals. |
| `fig_reads.tex` | 12 | Weight bytes one generated token reads, with measured single-stream speed. |
| `fig_panel.tex` | 13 | The reasoning panel on the 4B and 2B: GPTQ W4A16 against Blaze-Q at the same file size. |
| `fig_market.tex` | 14 | (a) Blaze-Q's measured unit prices and the units it raises to 8 bits; (b) Glaze v2's Fisher-priced choices on the same layer axis. |
