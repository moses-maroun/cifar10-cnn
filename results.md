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
| exp/01 | + random crop (padding=4) + horizontal flip on train split only (not merged to main — see branch exp/01-augmentation) | 62.79 ± 0.25 | not evaluated (routine experiment, val only per protocol) | -0.38 | 62,006 | ~24 | weak decrease, between 1x and 2x baseline std — not a confident effect either way. Matches the predicted risk: augmented training is a harder per-epoch problem, and 10 epochs likely isn't enough for it to pay off yet. Genuine negative/null result at this epoch count, not adopted as new baseline. |
| exp/02 | + BatchNorm2d after conv1/conv2 (bias=False on convs), fixed dormant model.train()/eval() bug in same change. Adopted into main. | 65.94 ± 0.27 | 65.28 ± 0.25 | +2.77 | 62,028 | ~26 | delta is ~9x baseline std — real, confidently-established improvement, not noise. Train/val gap also tightened slightly (0.85-0.88 vs ~1.0-1.03) though that wasn't the primary goal. New baseline for subsequent experiments (main now = v0 + BatchNorm). |
| exp/03 | + weight decay (wd=5e-4) on top of exp/02 baseline. Merged into main before results were reviewed, at Moses's request under time pressure. | 65.64 ± 0.34 | 65.73 ± 0.13 | -0.30 (val) / +0.45 (test) | 62,028 | ~25 | delta vs exp/02 falls between 1x and 2x exp/02's std on both metrics, and val/test point in opposite directions — inconclusive, not a confidently-established effect either way at this epoch count/wd value. Kept merged (not clearly harmful, theoretically sound regardless) rather than reverted. |
| exp/04 | + label smoothing (eps=0.1) on top of exp/03 baseline. Merged into main before results were reviewed, at Moses's request under time pressure. | 65.84 ± 0.23 | 66.22 ± 0.97 | +0.20 (val) / +0.49 (test) | 62,028 | ~26 | val delta well within 1x exp/03's std — no clear accuracy effect at this epoch count. Note: this experiment's own test std (0.97) is much larger than exp/03's (0.13), so the test delta isn't confidently interpretable against that yardstick either. Consistent with label smoothing targeting calibration/overconfidence rather than raw accuracy directly. Kept merged (theoretically sound, not harmful). |
