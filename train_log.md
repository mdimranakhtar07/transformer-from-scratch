# Training log (6L / 192e / 5000 iters / CPU)

| iter | train | val |
|------|-------|-----|
|    0 | 4.18  | 4.17 |
|  500 | 2.61  | 2.66 |
| 1000 | 2.08  | 2.18 |
| 1500 | 1.74  | 1.92 |
| 2000 | 1.55  | 1.79 |
| 2500 | 1.44  | 1.72 |
| 3000 | 1.37  | 1.68 |
| 3500 | 1.33  | 1.66 |
| 4000 | 1.31  | 1.65 |
| 4500 | 1.29  | 1.64 |
| 4999 | 1.28  | 1.63 |

Train keeps improving but val plateaus around iter 3500 — classic overfit on a tiny dataset.
