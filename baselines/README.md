# Baselines: ways to add fact storage to a small MoE model

Score on this pack's test: validation loss on N = 6,000 stored facts, mean over Muon learning rates 0.10, 0.11, 0.12 (lower is better). `python3 analysis/table.py` recomputes every cell from runs/.

| # | Method | Source (arXiv) | What it adds | How to run it here | Score (N = 6,000) |
|---|---|---|---|---|---|
| 1 | MoE, 8 experts, top 2 | Shazeer et al. 2017 (arXiv:1701.06538) | nothing (base model, 57,344 params) | `--mem none --E 8` | 3.557 |
| 2 | MoE, 16 experts | Fedus et al. 2021 (arXiv:2101.03961) | 8 more experts, +49,152 | `--mem none --E 16` | 3.399 |
| 3 | Product-key memory, 4,096 vector slots | Lample et al. 2019 (arXiv:1907.05242) | gradient keys and vector values, +134,144 | `--mem vec --pk 64 --mlr 0.02` | 3.454 |
| 4 | Product-key memory, memory lr 5x | Berges et al. 2024 (arXiv:2412.09764) | same, with a separately tuned memory learning rate | `--mem vec --pk 64 --mlr 0.1` | 3.411 |
| 5 | Vector values on k-means addresses | Roy et al. 2020 (arXiv:2003.05997) | online k-means keys, vector values, +132,096 | `--mem vec --kmeans 0.05 --mlr 0.1` | 3.386 |
| — | K-means token memory (this paper) | — | token-id values, k-means keys, +5,120 | `--mem tok --kmeans 0.05` | 3.243 |

Exact command lines for every row are in grid.jsonl (rows tagged moe_E8, moe_E16, pkm, veckm, km_tok).
