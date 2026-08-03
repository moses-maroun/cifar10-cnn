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

## Weight decay (L2 regularization)

### 1. One-sentence answer
Weight decay adds a small extra pull on every weight, every step, nudging it
toward zero regardless of what the loss gradient says — a built-in
preference for smaller weights unless the actual training signal justifies
keeping them large.

### 2. Mechanism
Plain SGD updates `param -= lr * grad(loss)`. Weight decay modifies this to
`param -= lr * (grad(loss) + wd * param)` — an extra term proportional to
the weight's own current value, added every step. Net effect: each weight
gets multiplied by a factor slightly under 1 every step (pure shrinkage
toward zero, proportional to its own size — bigger weights get pulled
harder in absolute terms), on top of whatever the loss gradient does. Not a
stability/damping mechanism that only kicks in near zero — it's a constant
proportional pull, at every magnitude, all the time. In code: just
`weight_decay=5e-4` on the existing `optim.SGD(...)` call in `main()`.

### 3. Math
Equivalent to minimizing an augmented loss:
`L_total = L_data(theta) + (wd/2) * ||theta||^2`.
`dL_total/dtheta = dL_data/dtheta + wd*theta` — matches the update above.
For plain SGD, weight decay and L2 regularization are mathematically
identical (this breaks for Adam — the AdamW distinction — irrelevant here
since this project uses SGD).

### 4. Why it helps on CIFAR-10 / for SimpleNet specifically
Large weights let the network build sharp, high-curvature decision
boundaries that can bend enough to fit every training image exactly,
including noise and outliers — literally what memorization looks like
mathematically. Small weights force a smoother function that can't chase
individual noisy examples, following the broad trend common across many
examples instead — that's generalization. Classic analogy: a high-degree
polynomial can hit every noisy data point exactly but oscillates wildly
between them; a lower-degree, smoother curve misses some points slightly
but tracks the true trend far better on new data. v0 already showed
overfitting (train loss below val loss); weight decay makes "being large/
sharp" costly by default, so a weight only grows large where the data
really demands it. Different mechanism than augmentation (attacks the data)
or BatchNorm (stabilizes training) — a genuinely independent lever.

### 5. What it costs
- One new hyperparameter, `wd` — 5e-4 is standard for CIFAR-10-scale CNNs
  with SGD.
- Zero extra compute/memory.
- Too-large `wd` causes underfitting (shrinks weights so hard the model
  can't even fit training data).
- Debated subtlety given BatchNorm is now in `main`: BatchNorm makes its
  preceding conv layer's weights scale-invariant (scaling `conv1`'s weights
  up/down doesn't change post-BatchNorm output), so classical "L2 shrinks
  weights -> simpler function" reasoning doesn't cleanly apply to
  `conv1`/`conv2` anymore — the actual effect there is more about
  gradient/effective-learning-rate dynamics (active research question:
  van Laarhoven 2017, Zhang et al. 2019). `fc1`/`fc2`/`fc3` still get the
  classical effect cleanly.

### 6. Likely examiner questions
- **"Is weight decay the same as L2 regularization?"** — Yes for plain SGD;
  not for Adam (AdamW exists because they diverge there).
- **"Why is its effect on BatchNorm-preceded layers debated?"** — Scale-
  invariance breaks the classical "shrinks weights -> simpler function"
  intuition for those specific layers.
- **"Why 5e-4?"** — Empirically-validated default; too much causes
  underfitting, too little does nothing measurable.

Mechatronics framing: a light spring-return force pulling a joystick back
to neutral by default — it only deviates from center to the extent the
actual control error (gradient) demands, preventing drift to extreme
positions from accumulated noise alone.

---

## Label smoothing

### 1. One-sentence answer
Label smoothing tells the network "never aim for 100% certainty" —
instead of training against a hard target of 1 for the true class and 0
for everything else, a small amount of probability mass is deliberately
spread onto the wrong classes too, so the model stays slightly less than
fully confident everywhere.

### 2. Mechanism
Normally `CrossEntropyLoss` compares the model's predicted distribution
against a one-hot target: `[0,0,...,1,...,0]`. With
`label_smoothing=0.1`, the true class's target becomes `1 - eps` instead
of `1`, and the remaining `eps` spreads across the other classes instead
of `0`. Since cross-entropy loss is `-sum(target_i * log(pred_i))`, a
hard `target=1` rewards ever-more-extreme logits without bound, even on
already-correct examples. A smoothed target caps that reward, removing
the "free" way for training loss to keep dropping without the model
actually generalizing better. Just one argument to the existing
`nn.CrossEntropyLoss()` call in `main()`.

### 3. Math
Hard target: `y_i = 1` if `i = true class`, else `0`.
Smoothed target: `y_i = 1 - eps` if `i = true class`, else
`eps/(K-1)` for each of the other `K-1` classes (`K=10`).
Loss: `L = -sum(y_i * log(pred_i))` — same formula, smoothed `y_i`.

### 4. Why it helps on CIFAR-10 / for SimpleNet specifically
Targets a different failure mode than what's been tried so far:
augmentation attacks overfitting via data diversity, weight decay via
weight magnitude, BatchNorm via training stability. Label smoothing
targets overconfidence — CIFAR-10 has plenty of genuinely ambiguous
32x32 images (blurry deer vs. horse, oddly-angled truck vs. car) where
blind overconfidence is counterproductive, and a model on hard targets
keeps pushing logits to extremes on already-correct training examples,
widening the train/val loss gap for no accuracy benefit.

### 5. What it costs
- One hyperparameter, `eps=0.1` — standard default (Inception paper),
  used unchanged.
- Zero extra compute/memory.
- Train loss will look *higher* than without smoothing at the same
  accuracy, since the achievable minimum loss itself shifts upward (a
  smoothed target can never be matched exactly). Not a regression.
- Mainly affects calibration more than raw top-1 accuracy (accuracy only
  cares about argmax, not the probability values), though removing free
  overconfidence often nudges accuracy modestly too.

### 6. Likely examiner questions
- **"Doesn't this make the model less confident on easy examples too?"**
  — Yes, deliberately — "90% confident and right 90% of the time" is more
  trustworthy than "99.99% confident and occasionally badly wrong."
- **"Does this target the train/val gap directly?"** — Adjacent failure
  mode (overconfidence), not the same mechanism as augmentation/weight
  decay.
- **"Why does train loss look different?"** — The loss floor shifts
  upward since a smoothed target is never exactly matchable.

Mechatronics framing: a sensor spec that never claims 0% error — it
always states a tolerance band, since claiming perfect certainty is
itself a red flag about the measurement.

---

## Residual connections (ResNet-style skip connections)

### 1. One-sentence answer
A residual connection adds a shortcut that carries a block's input straight
through unchanged and sums it with the block's transformed output, so the
block only has to learn the *difference* from its input rather than the
whole mapping from scratch.

### 2. Mechanism
A plain block computes `y = F(x)`. A residual block computes
`y = F(x) + x`, then applies the block's final ReLU on top of that sum.
The addition is elementwise, so `F(x)` and `x` must have matching shape
(same channels, H, W); when a block changes channel count, `x` is passed
through a 1x1 conv ("projection shortcut") first, to reshape it before the
sum. In backprop, gradient flows back to `x` two ways: through the learned
branch `F` (multiplied by that branch's local Jacobians — this term can
shrink as depth grows, the classic vanishing-gradient problem), and
directly through the identity shortcut (gradient of `x` w.r.t. itself is
exactly 1, unattenuated). Every residual block therefore gets an
undiminished gradient path from deeper in the network back to its input,
regardless of what the learned branch is doing.

### 3. Math
`y = F(x, {W_i}) + x`, or `y = F(x, {W_i}) + W_s x` when a 1x1 projection
`W_s` is needed to match channel counts.
Backward: `dL/dx = dL/dy * (dF/dx + I)` — the `+ I` (identity) term is the
point: even if `dF/dx` becomes very small deep in a stack, gradient still
passes through as if multiplied by 1 via the shortcut.

### 4. Why it helps on CIFAR-10 / at this scale specifically
Honest scoping first: exp/07's ConvNet is only 3 conv blocks deep, so
severe vanishing gradients are not really the problem being solved here —
that motivation is much stronger past ~10-20 layers (the original ResNet
paper's point was training 50-152 layer nets). At 3-4 blocks, the concrete
benefit is different: a residual connection gives an added block an
identity fallback. If a 4th block on top of the existing 32→64→128 stack
turns out not to help, the network can learn to drive `F(x) ≈ 0` and the
shortcut just passes `x` through — a plain stacked conv has no such
fallback and must actively learn the identity mapping, which gradient
descent doesn't reliably do. On 32x32 CIFAR-10 images this matters
concretely: three pools already take you to 4x4; a 4th pool would reach
2x2, so residual blocks let you add depth/capacity while keeping resolution
fixed at a given stage, instead of only gaining capacity by pooling further.

### 5. What it costs
- Extra params only where a projection shortcut is needed for a channel
  change (e.g. 64→128 channels: a 1x1 conv, 64*128 = 8,192 params —
  negligible against the model's ~95k total).
- No new tunable hyperparameter, but a real design decision: how many convs
  each shortcut spans.
- Slightly more memory per block (must hold `x` until the addition point).
- A concrete failure mode: forgetting the projection conv when channel
  counts change across a shortcut is a shape-mismatch bug waiting to
  happen.
- At this shallow a depth, expect a modest effect from the connection
  itself — the honest claim is "makes going deeper safer," not "guarantees
  a big accuracy jump on its own."

### 6. Likely examiner questions
- **"Why does adding `x` back help gradients flow?"** — The identity term
  in `dF/dx + I` guarantees the gradient magnitude reaching `x` never drops
  below what passes through the shortcut, no matter how small the learned
  branch's gradient becomes.
- **"What happens when channel counts change across the block?"** — A 1x1
  projection conv reshapes `x` to the new channel count before the sum.
- **"Your network is only 3-4 blocks deep — do you even need this?"** —
  Fair challenge, and the honest answer is: the vanishing-gradient case for
  residual connections is weak here. The actual justification is the
  identity fallback making it safer to add a block, not solving a severe
  vanishing-gradient problem that doesn't really exist yet at this depth.

Mechatronics framing: a feedforward path around a compensator in a control
loop — the plant sees the raw input directly (a unity-gain path) plus
whatever correction the compensator computes on top. If the compensator's
correction isn't helpful, the system defaults back toward passing the raw
signal through, rather than being forced through a stage that must be
actively tuned just to behave like a wire.

---
