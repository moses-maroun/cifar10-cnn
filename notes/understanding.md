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

## BatchNorm (Batch Normalization)

### 1. One-sentence answer
BatchNorm re-centers and re-scales each layer's output to roughly zero mean
and unit variance, per channel, computed across the current batch, then lets
the network learn its own preferred scale and shift back on top, keeping the
numbers flowing through the network in a stable, predictable range at every
layer, every step.

### 2. Mechanism
For a conv layer's output, e.g. after `conv1` in `SimpleNet`, shape
`(8, 6, 28, 28)` (batch, channels, H, W), BatchNorm computes, per channel,
the mean and variance across the batch and spatial dimensions together
(6,272 values per channel collapsed into one mean, one variance). Every
value in that channel is normalized: `x_hat = (x - mu_c) / sqrt(var_c + eps)`.
That alone would strip the network of any ability to represent a different
scale/mean it might need, so BatchNorm immediately applies a learned affine
transform back on top: `y = gamma_c * x_hat + beta_c`, where `gamma_c`
(scale) and `beta_c` (shift) are new learnable parameters, one pair per
channel, trained by ordinary backprop. It sits right after the conv/fc layer
and before the activation (ReLU) — `conv1 -> BatchNorm2d(6) -> ReLU -> pool`,
similarly after `conv2`.

Critical detail: train vs. eval mode differ completely.
- **Train**: computes mean/variance live from the current batch every
  forward pass, and updates a running (exponential moving average) estimate
  (`running_mean`, `running_var`) as a side effect.
- **Eval**: ignores the current batch entirely, normalizes using the frozen
  running stats from training — so the same image always gives the same
  output regardless of what else is in its batch.

This is why `model.train()`/`model.eval()` — currently a no-op in
`SimpleNet` since it has neither BatchNorm nor Dropout — stop being cosmetic
the moment BatchNorm exists. The dormant bug already found (`train()` calls
`model.train()` once before the epoch loop; `evaluate()` flips to `.eval()`
every validation pass without ever flipping back) becomes a real, silently
wrong bug: after epoch 1's validation call, the model stays in eval mode for
epochs 2-10, using frozen running statistics instead of live batch
statistics — training badly while still printing plausible numbers. Adding
BatchNorm requires fixing this in the same change: call `model.train()` at
the top of every epoch, not once before all of them.

### 3. Math
For channel `c`, over `m` elements (`m = batch_size * H * W`):
`mu_c = (1/m) * sum(x_i)`
`var_c = (1/m) * sum((x_i - mu_c)^2)`
`x_hat_i = (x_i - mu_c) / sqrt(var_c + eps)` (eps ~ 1e-5, avoids divide-by-zero)
`y_i = gamma_c * x_hat_i + beta_c`

### 4. Why it helps on CIFAR-10 / for SimpleNet specifically
`SimpleNet` trains with a conservative `lr=0.001` — plausibly conservative
because without normalization, activation scales can drift unpredictably
layer to layer during training, making higher learning rates risk
divergence. BatchNorm re-centers every layer's output at every step, which
generally tolerates a higher learning rate — potentially faster convergence
within the fixed 10-epoch budget, which matters given real Kaggle session
time is the actual constraint here.

Secondary effect: since `batch_size: 8` is small, each batch's mean/variance
is a fairly noisy estimate of the true population statistics — that noise
acts as a mild, incidental regularizer, similar in flavor to Dropout. Given
v0's diagnosed overfitting, this is a small bonus, not the primary fix
(augmentation was meant to be that, though it showed a weak negative result
at 10 epochs — see exp/01 in results.md).

Disputed point, worth stating outright: the original 2015 paper (Ioffe &
Szegedy) explained BatchNorm's benefit as "reducing internal covariate
shift." This has since been challenged — a widely-cited 2018 NeurIPS paper
(Santurkar et al., "How Does Batch Normalization Help Optimization?") argues
the real benefit is smoothing the loss landscape (more predictable
gradients), largely independent of internal covariate shift. This is
genuinely unsettled in the field.

### 5. What it costs
- Extra parameters: 2 per channel (`gamma`, `beta`) — `BatchNorm2d(6)` adds
  12, `BatchNorm2d(16)` adds 32. Negligible against 62,006 total.
- Extra compute: modest at this model's size.
- Extra hidden state: `running_mean`/`running_var` buffers aren't trained
  by gradient but do live in the model's `state_dict` and do change during
  training.
- The train/eval correctness dependency described above — the single
  biggest practical risk.
- Small-batch sensitivity: `batch_size: 8` gives noisy per-batch statistics.
  At the extreme, batch size 1 makes the variance estimate degenerate —
  a classic BatchNorm failure mode.

### 6. Likely examiner questions
- **"Why does the conv bias become redundant when BatchNorm follows it?"**
  — Conv bias adds a constant per output channel. BatchNorm's next step
  subtracts that channel's mean, which now includes the bias (a constant
  shift). The bias gets exactly cancelled every forward pass — not harmful,
  just wasted. Standard practice: `bias=False` on any `Conv2d` immediately
  followed by BatchNorm.
- **"What exactly differs between train and eval?"** — Live batch
  statistics + running-average updates (train) vs. frozen running
  statistics only (eval).
- **"What happens at batch size 1?"** — Variance over one sample is
  degenerate/numerically unstable — defeats the method's purpose; part of
  why LayerNorm/GroupNorm exist for small-batch settings.

Mechatronics framing: biasing an amplifier at mid-rail — keeping a signal
centered in the next stage's well-behaved linear range instead of drifting
toward saturation/clipping, so gain (learning rate) can be pushed higher
without the system going unstable.

---
