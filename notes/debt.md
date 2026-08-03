# Explanation debt

Anything implemented without full understanding, to be revisited before the
presentation. Appended to whenever the pedagogical gate is skipped.

| Date | Topic | What was skipped | Resolved |
|---|---|---|---|
| 2026-08-03 | Seeding / determinism fix in train.py | Moses did not restate why an unseeded `random_split`, run across seed 0/1/2, produces a std that conflates real training stochasticity with an uncontrolled change in which images land in validation each run. Full explanation is in `notes/understanding.md` under "Seeding" — read it and be ready to explain it unprompted. | |
