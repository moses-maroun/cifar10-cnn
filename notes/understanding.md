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

## Data augmentation: random crop (padding=4) + horizontal flip

### 1. One-sentence answer
Every epoch, each training image gets randomly shifted a few pixels and
sometimes mirrored left-right — same object, slightly different framing — so
the network sees a continuously varying version of the data instead of
memorizing 45,000 fixed pixel grids.

### 2. Mechanism
- **`RandomCrop(32, padding=4)`**: pads the 32x32 image with 4 pixels of
  border on all four sides (zero-padding by default) -> 40x40 canvas, then
  crops a random 32x32 window out of that canvas. The object can land shifted
  up to +/-4 pixels in any direction relative to its original position. This
  happens fresh, independently, every time an image is loaded.
- **`RandomHorizontalFlip(p=0.5)`**: with 50% probability, mirrors the image
  left-right. Independent per image, per load.

Both operate on the PIL image, so they go at the front of the transform
pipeline, before `ToTensor()`/`Normalize()`. Critical detail: these apply only
to the training transform — val/test need a separate, un-augmented transform,
since evaluating on randomly perturbed images would corrupt the number we're
trying to measure faithfully.

### 3. Math
Crop: given padded image of size `(H+2p)x(W+2p)`, pick offset
`(dx, dy) ~ Uniform{0,...,2p}`, output = `I_pad[dy:dy+H, dx:dx+W]`. With
`p=4`: 9x9 = 81 possible crop positions per draw.
Flip: `output(x,y) = input(W-1-x, y)` with probability 0.5, else identity.

### 4. Why it helps on CIFAR-10 specifically
CIFAR-10 gives only 45,000 training images (after the val split) for 10
classes of small, roughly-centered 32x32 objects, where exact framing is
incidental, not part of what defines the class. The v0 run already shows the
model starting to memorize exact pixel arrangements rather than learning
shift/mirror-invariant features (train loss 0.83-0.88 vs. val loss 1.02-1.18
by epoch 10 — a real, growing gap). `SimpleNet`'s pooling gives only very
local translation tolerance; random crop directly forces the network to learn
robustness to a few pixels of shift, at the exact point we've measured
overfitting starting.

### 5. What it costs
- Zero new parameters, zero architecture change.
- Negligible extra CPU cost (already parallelized across `num_workers`).
- Training loss will likely look worse than v0's, at least early on — the
  training data is genuinely harder (never the same image twice). Not a
  regression.
- `config.yaml` still says `epochs: 10` — a harder per-epoch optimization
  problem might not show its full benefit in 10 epochs. A real limitation of
  this specific test, not the technique; kept fixed per one-variable-per-
  experiment.
- Failure mode: with mild `padding=4`, risk of cropping away the entire
  object is low but non-zero for small/off-center objects.

### 6. Likely examiner questions
- **"Why horizontal flip and not vertical?"** — CIFAR-10 classes (cars,
  planes, birds, cats...) have a canonical "up" from gravity; upside-down
  vehicles/animals essentially don't occur in real photography. Vertical
  flip would inject unrealistic samples, not genuine variation.
- **"Why pad then crop back to the same size?"** — Keeps output shape exactly
  32x32x3, so nothing downstream changes (`SimpleNet`'s conv shapes, `fc1`'s
  `16*5*5` flatten dimension). Lossless — embeds the original image in a
  larger context and chooses a window, rather than permanently discarding
  border content the way a shrink-crop would.
- **"Would you expect train loss to go up or down?"** — Up (or at least not
  as low as v0's) — harder training distribution. Val loss should go down if
  it's working; the two curves converging is the actual signature being
  chased.

---
