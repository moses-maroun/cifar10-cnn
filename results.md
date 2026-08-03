# Ablation results

Every row produced by the `run-experiment` protocol: one variable changed,
minimum 3 seeds, mean ± std. Validation accuracy for routine experiments; test
accuracy at phase milestones only.

**Hardware:** Kaggle, Tesla T4 (single GPU)
**PyTorch / CUDA:** 2.10.0 (cu128) / CUDA 12.8
**Baseline seed-to-seed std:** 0.31pp (val acc) — a delta smaller than this is not a result.

| Exp | Change | Val acc | Test acc | Δ | Params | s/epoch | Note |
|---|---|---|---|---|---|---|---|
| v0 | baseline (unmodified template) | 63.17 ± 0.31 | 62.98 ± 1.56 | — | 62,006 | ~23 | train loss (0.83–0.88) already below val loss (1.02–1.18) by epoch 10 — early overfit signature; motivates augmentation as next experiment |
