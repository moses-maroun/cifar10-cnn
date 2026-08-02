---
name: run-experiment
description: Run a single controlled ablation experiment on the CIFAR-10 training pipeline — branch, apply one change, run multiple seeds, record the result in results.md, and propose a commit. Use this whenever Moses wants to try a change to the model, augmentation, optimizer, schedule, or any hyperparameter, and whenever he says "let's try", "what if we", "add", "test whether", or names a technique to evaluate. Also use when he asks to compare two configurations or wants to know whether a change actually helped.
---

# Run experiment

The protocol that makes the ablation table trustworthy. Every row in `results.md`
must have been produced by this exact procedure, or the comparisons are worthless.

Both hard gates in `CLAUDE.md` apply throughout. This skill describes *what* to do
once approved — it never authorises acting without approval.

## Step 1 — State the hypothesis

Write it as a falsifiable prediction before running anything:

> "Adding random crop with padding=4 and horizontal flip will raise validation
> accuracy by 5–8%, because SimpleNet currently overfits — train loss is well
> below val loss — and augmentation expands the effective dataset."

If you cannot state a mechanism and an expected direction, the experiment is not
ready. Say so and work out the reasoning with Moses first.

## Step 2 — Isolate the variable

Exactly one thing changes relative to the current baseline. Check the diff you are
about to propose: if it touches two independent concerns, split it into two
experiments and tell Moses why.

Common accidental confounds to watch for:
- Changing epochs at the same time as anything else
- Changing batch size without holding the LR schedule constant
- Adding augmentation and increasing model capacity together
- Comparing against a baseline that was run with a different epoch count

## Step 3 — Branch

Propose the branch name, then ask before creating it:

```
git checkout -b exp/NN-slug
```

NN matches the row number this will occupy in `results.md`.

## Step 4 — Implement

Follow the pedagogical protocol in `CLAUDE.md` first — explain, get the
restatement, then ask permission to implement. Show the diff after implementing.

## Step 5 — Run seeds

Minimum three seeds. Never report a single run.

```
uv run train.py --seed 0
uv run train.py --seed 1
uv run train.py --seed 2
```

Capture for each run: best validation accuracy, final training loss, seconds per
epoch, peak GPU memory if available. Compute mean and sample standard deviation
across seeds.

Evaluate on the **test set only** if this experiment concludes a phase milestone.
Otherwise validation only — see the scientific integrity section of `CLAUDE.md`.

## Step 6 — Interpret honestly

Compare the delta against the baseline's standard deviation:

- **Delta > 2× baseline std** — a real effect. Report it.
- **Delta between 1× and 2× std** — weak. Say it is suggestive, not established.
  Offer to run more seeds.
- **Delta < 1× std** — indistinguishable from noise. Report it as *no effect*,
  not as a small gain. This is the most common self-deception in ML work and the
  easiest thing for an examiner to catch.

A negative result is a genuine result. Record it and keep the branch — "we tried
X and it hurt, here is why" is a strong presentation moment and evidence of real
experimentation. Never quietly drop a failed experiment.

## Step 7 — Record

Append one row to `results.md`. Never modify an existing row's numbers.

```
| NN | change | test/val acc | delta | params | s/epoch | note |
```

The note field is for interpretation, not description — "closed the train/val gap
from 14pts to 4pts" rather than "added augmentation".

## Step 8 — Propose the commit

Follow Gate 2. Show `git status` and `git diff --stat`, propose a message, ask,
and wait. Two commits are usually right: one for the code change, one for the
`results.md` row.

## Step 9 — Propose the merge

Only after Moses has seen and approved the result:

```
git checkout main
git merge --no-ff exp/NN-slug
```

Ask before each of these. Suggest running the `methodology-auditor` subagent
before any merge into `main`.
