# Understanding notes

Written by Moses. Each entry follows the six-section structure from the
`explain-concept` skill. This file is the presentation script.

---

## Seeding

### 1. One-sentence answer
A random seed is the starting number you hand to a random-number generator so
its entire sequence of "random" outputs becomes fixed and exactly repeatable —
same seed in, identical sequence out, every single time you run it.

### 2. Mechanism
Nothing in `torch.rand()`, weight initialization, or `random_split`'s shuffle is
actually random in the physical sense — it's a PRNG (pseudo-random number
generator): a deterministic algorithm that holds an internal "state," produces
the next number in a sequence that passes statistical tests for randomness, then
advances its state. Without `torch.manual_seed(...)`, PyTorch initializes that
state from OS entropy/clock at process start — different every run. Calling
`torch.manual_seed(42)` forces the state to a known starting point, making every
subsequent draw in that process reproducible.

In this repo, randomness enters at three points, all currently drawing from
PyTorch's uncontrolled global RNG stream:

- **Weight initialization** — `SimpleNet()`'s conv/linear layers draw their
  starting weights from a PRNG (Kaiming/uniform init) the moment the model is
  constructed in `main()`. This is the starting point in weight-space gradient
  descent walks from.
- **`random_split(dataset_train_full, [n_train, n_val])`** in `get_loaders()` —
  shuffles the 50,000 training indices and hands out 45,000/5,000. Which
  specific images land in validation is decided by this one draw.
- **`DataLoader(..., shuffle=True)`** — reshuffles batch order every epoch,
  drawing from the RNG again each time.

### 3. Math
A PRNG is a recurrence `state_{n+1} = f(state_n)`, `output_n = g(state_n)`,
engineered so the output sequence looks statistically random despite being
fully determined by `state_0` (the seed). Illustrative toy example (not what
PyTorch uses): a linear congruential generator,
`state_{n+1} = (a * state_n + c) mod m`. PyTorch uses Mersenne Twister on CPU /
Philox on CUDA — different algorithm, same principle.

### 4. Why it matters specifically for this project
`results.md` requires mean ± std over >=3 seeds per row, and every later
experiment's delta gets judged against that baseline std. If `random_split`
isn't seeded, running "seed 0, 1, 2" doesn't just vary weight init and batch
order (the noise we actually want to measure) — it also silently varies which
5,000 of the 50,000 images are in validation each run. The measured std then
mixes genuine training stochasticity with "we evaluated on a different subset
of images each time" — two different things tangled into one number that can't
be defended under questioning.

### 5. What it costs
Essentially nothing — `torch.manual_seed(seed)`, `numpy.random.seed(seed)`,
`random.seed(seed)`, plus an explicit `generator=torch.Generator().manual_seed(seed)`
passed to `random_split` and to the shuffling `DataLoader` (this is what
CLAUDE.md's code standards already require). No runtime/memory cost. Caveat:
seeding guarantees the same *sequence of draws*, not bit-for-bit identical
results across different GPUs/cuDNN versions — that additionally requires
`torch.backends.cudnn.deterministic = True`, which disables some
faster-but-non-deterministic convolution algorithms (speed-vs-exactness
tradeoff). Not needed here — we only need controlled sources of variation, not
bit-exact reproducibility.

Mechatronics framing: identical to a Monte Carlo tolerance analysis on a
circuit — if the random draw of component values isn't fixed, you can't tell
whether a change in output variance came from your design change or just from
a different random sample of tolerances that run. Seeding fixes the sample so
an A/B comparison is valid.

### 6. Likely examiner questions
- **"If you seed everything, doesn't that defeat the purpose of running
  multiple seeds?"** — No. Reproducibility means "rerunning seed=1 tomorrow
  gives identical numbers," not "all seeds give the same numbers." Seeds
  0/1/2 are three genuinely different, but each individually pinned-down,
  starting points. Seed=0 baseline vs. seed=0 with an added technique share
  the same initial weights and train/val split — isolating the effect of the
  code change from the effect of randomness.
- **"Does seeding make results bit-identical across any machine?"** — No, not
  without also forcing `cudnn.deterministic=True`, which costs speed.
- **"Why pass a separate `generator=` to `random_split` instead of just
  calling `torch.manual_seed()` once?"** — Makes this one random draw (which
  images go to validation) independent of how many other random calls happen
  elsewhere in the script, rather than silently depending on call order
  against the global generator.

---
