# Explanation debt

Anything implemented without full understanding, to be revisited before the
presentation. Appended to whenever the pedagogical gate is skipped.

| Date | Topic | What was skipped | Resolved |
|---|---|---|---|
| 2026-08-03 | Seeding / determinism fix in train.py | Moses did not restate why an unseeded `random_split`, run across seed 0/1/2, produces a std that conflates real training stochasticity with an uncontrolled change in which images land in validation each run. Full explanation is in `notes/understanding.md` under "Seeding" — read it and be ready to explain it unprompted. | |
| 2026-08-03 | Random crop + horizontal flip (aug) | Moses correctly identified the vertical-flip-is-physically-unrealistic point, but did not complete the restatement connecting v0's measured train/val loss gap (0.83-0.88 vs 1.02-1.18) to the definition of overfitting, and how varying pixel position/mirroring each epoch (so the same exact image rarely repeats) addresses that specific gap. Skipped under deadline pressure. Full explanation is in `notes/understanding.md` under "Data augmentation" — read it and practice saying it out loud before the viva. | |
