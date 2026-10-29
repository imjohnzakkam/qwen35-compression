# Figures

Every figure is drawn by `make_figures.py` from `../data/results.json` (itself built by
`../data/collect.py` from the run folders), as a vector PDF:

```bash
uv run --no-project --with matplotlib --with numpy python paper/figures/make_figures.py
```

| File | Figure | What it shows |
| --- | --- | --- |
| `fig_teaser.pdf` | 1 | Teaser, top right of the first page. (a) Where four Qwen3.5-4B checkpoints spend their file: GPTQ and AutoRound W4A16 (1.84 GB 4-bit body, 0.67 GB BF16 vision tower, 1.27 GB BF16 vocabulary; 3.78 GB), Blaze-Q (about 3.02 GB 6/8-bit body, 0.35 GB 8-bit vision, 0.41 GB laddered vocabulary; 3.78 GB) and Blaze-S (the 4-bit body with the same 8-bit vision and ladder; 2.60 GB). Blaze splits are approximate. (b) Their excess loss over BF16 (log): 0.054, 0.042, 0.0018 and 0.042. |
| `fig_bytes.pdf` | 2 | (a) The 3.78 GB W4A16 export of Qwen3.5-4B split into its 4-bit body (1.84 GB), BF16 vision tower (0.67 GB) and BF16 vocabulary table (1.27 GB). (b) The vocabulary's share of a standard W4A16 export across the Qwen3.5 family: 53% (0.8B), 43% (2B), 34% (4B), and 48% and 27% for the untied 9B and 27B, which store two tables. |
| `fig_coverage.pdf` | 3 | Share of held-out tokens whose row is among the busiest K rows, K from 1,024 to 65,536 (log axis), for three rankings scored on BF16's benchmark answers (the usage census, chat and Wikipedia text only, and token-ID order) and for the census ranking on non-English text. The census reaches 99.88% on English answers but 26.5% on non-English text; the star marks the multilingual census at 65,536 rows (93.2%). |
| `fig_bits.pdf` | 4 | (a) Drift excess loss against bits per body weight (log y): the 4-bit baselines at 4.12 bits, the in-domain Glaze v2 export at 4.83, and Blaze-Q at about 6.8, with the line that divides AutoRound's 0.042 by 4 per added bit; INT8 W8A8 sits above it because its activations are quantized too. (b) Bits per body weight each lever can add on the 4B at 3.78 GB: at most 0.10 from better rounding and 0.25 from vector codes (WaterSIC's bounds), 0.73 from an 8-bit vision tower, 1.93 from the vocabulary ladder. |
| `fig_pipeline.pdf` | 5 | The five stages of Blaze: usage census, vocabulary ladder, body menu, measured byte market, export and serving. Nothing is trained. |
| `fig_drift.pdf` | 6 | Excess loss over BF16 (log axis) and flip rate on BF16's 1,501 benchmark answers for every Qwen3.5-4B checkpoint near 3.78 GB (and INT8 W8A8 at 5.51 GB), including Blaze ablations: vision tower in BF16 (G2) and 4/8-bit kernels only. |
| `fig_radar.pdf` | 7 | The 13-task suite, each axis a task's score divided by BF16's (WikiText-2 as inverse perplexity), centre 86%: GPTQ, AutoRound, Glaze v2 and Blaze-Q against the dashed BF16 ring. Blaze-Q traces the ring on 12 of 13 tasks. |
| `fig_frontier.pdf` | 8 | File size against excess loss (log y): the published 4-bit checkpoints, their ladder add-ons 0.86 GB to the left at the same drift (arrows), Blaze-S at 2.60 GB, Blaze-Q at 3.78 GB and 0.0018, and INT8 W8A8. |
| `fig_units.pdf` | 9 | The byte market's view of the 4B: each of the 64 units (a token mixer and an FFN per layer), priced by the KL it adds alone at 4 bits; the 23 units Blaze-Q raises from 6 to 8 bits are in orange (layers 0-6, eight more mixers, layer 31's FFN). Prices are flat across most of the depth, which is why a 4/8-bit menu cannot match a 6-bit one. |
| `fig_tasks.pdf` | 10 | Change in accuracy from BF16, with paired 95% bootstrap intervals, for GPTQ W4A16, Blaze-Q and Blaze-S on MGSM in 10 non-English languages (500 questions), HumanEval (164) and MBPP (200). Only Blaze-Q's MGSM interval is centred on zero; GPTQ's lies wholly below it. |
| `fig_multilingual.pdf` | 11 | Excess loss on BF16's code and multilingual answers (log axis) per language for GPTQ W4A16 and for Blaze-Q laddered from the English and from the multilingual census. Bengali and Telugu are omitted: re-tokenizing their stored answers does not reproduce the generated tokens, so their excess losses come out slightly negative. |
| `fig_serving.pdf` | 12 | (a) KV cache vLLM 0.29 allocates at 0.85 of an A30's memory with a 32,768-token context, and (b) single-stream decode speed, for BF16, GPTQ W4A16, Blaze-Q and Blaze-S. |
