---
name: profile-training
description: Measure training throughput, per-epoch time, GPU utilisation, and memory using a fixed protocol so before/after comparisons are honest. Use this whenever performance, speed, or efficiency comes up — mixed precision and AMP, torch.compile, channels_last, dataloader tuning, num_workers, pin_memory, batch size effects on throughput — or when Moses asks why training is slow, whether a change made it faster, or wants numbers for the Phase 7 optimisation table.
---

# Profile training

The repo's own description calls out *training code performance*, so speed is a
second axis Moses can win marks on. But a speed claim is only as good as its
measurement protocol.

## Metrics to capture

- **Images per second** — the primary number, comparable across batch sizes
- **Seconds per epoch** — what Moses actually feels
- **Peak GPU memory** — `torch.cuda.max_memory_allocated()`
- **GPU utilisation** — sampled from `nvidia-smi` during a run
- **Data loading wait time** — time the training loop spends blocked on the loader

## Protocol

Deviating from this makes comparisons meaningless, so follow it exactly.

1. **Discard the first epoch.** It includes CUDA context creation, cuDNN
   autotuning, dataset caching into page cache, and — if `torch.compile` is on —
   graph compilation. Report it separately as warmup cost; never average it in.
2. **Measure at least 3 steady-state epochs**, report mean ± std.
3. **Synchronise before timing.** CUDA operations are asynchronous. Without
   `torch.cuda.synchronize()` around the timed region you are measuring queue
   submission, not execution. This is the single most common profiling error and
   an excellent thing to explain in the presentation.
4. **Hold everything else fixed** — same batch size, same model, same machine,
   same power profile. On a laptop, confirm it is plugged in; thermal and power
   throttling will silently invalidate a comparison.
5. **Nothing else running.** Close other GPU consumers.

## Diagnosing the bottleneck

Compare GPU utilisation against data loading wait:

- **GPU util high, loader wait near zero** — compute-bound. AMP, `channels_last`,
  and `torch.compile` will help. A bigger batch may help.
- **GPU util low, loader wait significant** — input-bound. The GPU is starving.
  Raise `num_workers`, enable `pin_memory` and `persistent_workers`, tune
  `prefetch_factor`. No amount of AMP will help here, and saying so demonstrates
  that Moses understands *where* the time goes rather than cargo-culting
  optimisations.
- **Both low** — likely CPU-bound in the augmentation pipeline, or the batch is
  too small to saturate the device.

Diagnose before optimising. A Phase 7 write-up that says "profiling showed we were
input-bound, so dataloader tuning gave 2.1× while AMP gave only 1.1×" is far
stronger than a list of applied optimisations.

## Reporting

| Config | img/s | s/epoch | peak mem | GPU util | speedup |
|---|---|---|---|---|---|

Always include the unoptimised baseline as the first row. State the hardware, the
PyTorch version, and the CUDA version alongside the table — throughput numbers are
meaningless without them.

**Verify accuracy is unchanged.** An optimisation that alters the result is a bug,
not a speedup. AMP in particular can change numerics: confirm final accuracy stays
within the seed-to-seed noise band before claiming the speedup is free.
