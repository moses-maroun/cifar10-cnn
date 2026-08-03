# Explanation debt

Anything implemented without full understanding, to be revisited before the
presentation. Appended to whenever the pedagogical gate is skipped.

| Date | Topic | What was skipped | Resolved |
|---|---|---|---|
| 2026-08-03 | Seeding / determinism fix in train.py | Moses did not restate why an unseeded `random_split`, run across seed 0/1/2, produces a std that conflates real training stochasticity with an uncontrolled change in which images land in validation each run. Full explanation is in `notes/understanding.md` under "Seeding" — read it and be ready to explain it unprompted. | |
| 2026-08-03 | BatchNorm | Moses gave only the generic one-liner ("recenters layers to fit the next one better") and did not restate the specific mechanism asked: why adding BatchNorm forces fixing the `model.train()`/`model.eval()` bug in the same change, and what silently goes wrong in epochs 2-10 if it isn't fixed (frozen running stats instead of live batch stats). Also skipped: why `bias=False` on conv1/conv2 once BatchNorm follows. Full explanation in `notes/understanding.md` under "BatchNorm" — near-certain viva question, practice it before presenting. | |
| 2026-08-03 | Weight decay | Moses's first attempt described it as preventing "overshoot" near zero, which is wrong (it's a constant proportional pull toward zero, stronger the *larger* the weight, not a stability/damping mechanism near zero). Corrected in chat, but no follow-up restatement was given — explicitly skipped under deadline pressure. Full explanation in `notes/understanding.md` under "Weight decay" — review the curve-fitting/smoothness analogy and the BatchNorm-scale-invariance subtlety before presenting. | |
| 2026-08-03 | Label smoothing | No restatement attempted at all — skipped entirely under deadline pressure to move straight to implementation. Full explanation in `notes/understanding.md` under "Label smoothing" — a distinct failure mode (overconfidence) from everything else tried; be ready to explain why train loss looks different with it and why it's not the same mechanism as weight decay/augmentation. | |
