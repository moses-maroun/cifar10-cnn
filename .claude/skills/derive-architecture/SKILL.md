---
name: derive-architecture
description: Derive an architecture's layer-by-layer tensor shapes, parameter counts, and receptive field on paper BEFORE any code is written. Use this whenever a new or modified network architecture comes up — adding or removing layers, changing kernel sizes, padding, stride, or channel counts, switching to VGG-style blocks, ResNet-9, ResNet-18, adding BatchNorm, or replacing the fully-connected head with global average pooling. Also use when Moses asks how many parameters a model has, why a flatten dimension is what it is, or whether a proposed architecture will even run.
---

# Derive architecture

`CLAUDE.md` forbids writing an architecture whose shapes Moses has not derived by
hand. This skill is that derivation. It runs before any code exists.

The point is not the table — PyTorch would print it. The point is that Moses can
reconstruct it on a whiteboard when asked.

## The two formulas

Spatial dimension through a conv or pool layer:

$$H_{out} = \left\lfloor \frac{H_{in} + 2p - k}{s} \right\rfloor + 1$$

Parameters in a conv layer:

$$C_{in} \times C_{out} \times k \times k + C_{out}$$

The bias term vanishes when the layer is followed by BatchNorm — BN's own shift
parameter subsumes it, so `bias=False` is correct there. Flag this every time it
applies; it is a favourite examiner question.

Parameters in a linear layer: $\text{in} \times \text{out} + \text{out}$.

## Procedure

1. **Ask Moses to derive it first.** Give him the layer specification and let him
   produce the shapes. Check his work rather than doing it for him. This is the
   whole purpose of the skill.
2. Build the table below from his answers, correcting anything wrong and
   explaining the correction.
3. Compute the parameter distribution and comment on it.
4. Compute the receptive field of the final conv layer.
5. Only then, if he approves, offer to implement (Gate 1).

## Output table

| Layer | Op | Output shape (C×H×W) | Params | % of total |
|---|---|---|---|---|

Include a total row. Then answer these explicitly:

- **Where do the parameters live?** If more than half sit in the fully-connected
  head, say so — that is the diagnosis that motivates global average pooling.
- **What is the receptive field of the last conv layer?** If it is much smaller
  than 32 pixels, the network cannot see whole objects and depth is the fix. Note
  that stacked 3×3 convs grow the receptive field as effectively as a single large
  kernel while using fewer parameters and adding nonlinearity — the core VGG
  argument, and worth stating whenever kernel size comes up.
- **What is the parameter-to-training-sample ratio?** Against 50,000 CIFAR-10
  images, what does it predict about overfitting, and does the observed train/val
  gap agree?
- **Will it run?** Check every dimension is a positive integer. A negative or
  fractional spatial dimension means the kernel is larger than the feature map —
  catch it here, not in a stack trace.

## For residual architectures

Additionally derive, for every skip connection, whether the identity path and the
residual path have matching shapes. Where they do not — because a stride-2 conv
halved the spatial dimensions or the channel count changed — state exactly how the
projection shortcut fixes it (a 1×1 conv with matching stride) and count its
parameters. Moses must be able to explain why the shortcut needs a projection at
all, and why the addition happens before the final activation rather than after.
