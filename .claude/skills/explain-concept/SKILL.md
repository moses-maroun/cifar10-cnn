---
name: explain-concept
description: Produce a structured, viva-ready explanation of a machine learning concept and append it to notes/understanding.md. Use this whenever Moses asks what something is, how something works, why a technique helps, or says "explain", "I don't understand", "what does X do", or names any ML term — BatchNorm, residual connection, weight decay, cosine annealing, mixup, label smoothing, AMP, receptive field, and so on. Also use proactively before implementing any technique Moses has not yet used in this project, since CLAUDE.md requires explanation before implementation.
---

# Explain concept

Moses will be questioned live on everything in this repo. These notes accumulate
into his presentation script, so write them to be *spoken*, not skimmed.

## Structure

Use exactly these six sections. Consistency matters — he will revise from these
under time pressure.

### 1. One-sentence answer
What it is, in plain language, no jargon. If an examiner interrupts after ten
seconds, this is what he says.

### 2. Mechanism
What actually happens to the tensors, the gradients, or the loss surface. This is
the section that separates understanding from memorisation. Be concrete — name the
operation, the dimension it acts on, when it happens in the training step.

### 3. Math
Only where it clarifies. A formula that gets restated in words immediately below
it is worth including; a derivation he cannot reproduce is not. Define every
symbol.

### 4. Why it helps on CIFAR-10 specifically
Not "it improves generalisation" — that is true of everything. Tie it to *this*
dataset: 32×32 images, 50k training samples, 10 classes, small objects centred in
frame, the specific overfitting profile of the current model. This section is
where creativity marks are won.

### 5. What it costs
Compute, memory, extra hyperparameters, interaction effects, failure modes. Every
technique has a downside; knowing it is the mark of someone who has actually used
the method rather than read about it.

### 6. Likely examiner questions
Two or three, with the answers. Favour the questions that catch shallow
understanding. For example, on BatchNorm:
- Why does the conv bias become redundant when BatchNorm follows it?
- What exactly differs between BatchNorm's train and eval behaviour?
- What happens to BatchNorm at batch size 1, and why?

## Rules

- **Ground it in this repo.** Refer to the actual `SimpleNet` shapes, the actual
  measured accuracies, the actual `config.yaml` values. Generic textbook prose is
  worth nothing in a viva.
- **Use analogies from mechatronics, control systems, or embedded work** where they
  genuinely fit. Momentum as a low-pass filter on the gradient signal. LR decay as
  gain scheduling. Normalization as biasing an amplifier at mid-rail. These are
  Moses's native intuitions — use them, but never force one that does not hold.
- **Flag disputed points.** Where the field lacks consensus, say so. The original
  internal-covariate-shift explanation for BatchNorm is contested — knowing that
  is more impressive than reciting the 2015 story.
- **State uncertainty.** If you are unsure, say so and check the docs via Context7
  rather than inventing an answer.

## After writing

Append to `notes/understanding.md` under a heading matching the concept name. Then
ask Moses to restate the mechanism in his own words, per the pedagogical protocol
in `CLAUDE.md`. Do not move on until his restatement is correct — a gap now is a
gap in front of the examiner.
