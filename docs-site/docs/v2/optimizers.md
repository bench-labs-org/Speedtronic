---
title: v2 Optimizers
sidebar_label: Muon & Cautious
description: Hybrid Muon routing, Newton–Schulz orthogonalization, Muon+, cautious masking, and configuration.
---

# v2 optimizers

## Configuration

AdamW remains the default. Use the mapping form for full control:

```yaml
optimizer:
  name: muon
  lr: 0.0003
  muon_lr: 0.02
  adamw_lr: 0.0003
  weight_decay: 0.1
  muon_plus: true
  cautious: true
```

`muon_lr` and `adamw_lr` optionally override `lr` for their respective branches.

The addendum's scalar form is also accepted:

```yaml
optimizer: muon
muon_plus: true
cautious: true
```

`muon_plus` is valid only with `name: muon`. `cautious` composes with either
base optimizer.

## Hybrid routing

Muon is intended for hidden 2-D matrix weights:

- attention Q/K/V/output projections;
- MLP gate/up/down projections;
- explicit custom modules marked for Muon.

These stay on AdamW:

- embeddings and positional embeddings;
- LM heads, classifiers, and output projections;
- RMSNorm/LayerNorm/BatchNorm parameters;
- biases, scalars, and non-2D tensors;
- frozen parameters;
- arbitrary custom 2-D parameters not owned by an `nn.Linear` unless marked.

The bundled reference transformer routes seven hidden matrices to Muon and
four unique parameters to AdamW when weights are tied.

A module can explicitly override the heuristic:

```python
module._speedtronic_optimizer_role = "muon"  # or "adamw"
```

The role must be valid for a floating 2-D parameter; a bias is still kept on
AdamW.

## Newton–Schulz

`newton_schulz(matrix, steps=5, eps=1e-7)` uses the quintic iteration with
coefficients `(3.4445, -4.7750, 2.0315)` in pure PyTorch. It accepts 2-D or
batched `(..., rows, cols)` matrices, transposes tall matrices internally,
normalizes over the last two dimensions, and transposes back. Zero matrices
remain finite. `Muon` groups parameters of equal shape and calls it once per
shape batch; optional `optimizer.compile_newton_schulz: true` wraps it with
`torch.compile` and falls back on error.

There is no SVD, Triton kernel, custom CUDA extension, or hardware-specific
dependency.

## Muon update

For each routed matrix:

```text
B ← momentum · B + (1 - momentum) · gradient
Q ← lerp(gradient, B, momentum)       # Nesterov form
U ← NewtonSchulz(Q)
W ← (1 - muon_lr · weight_decay) · W
    - muon_lr · max(1, rows / columns)^0.5 · U
```

Momentum state is stored as FP32 (or higher) independently of parameter
precision and remains FP32 after checkpoint reload. Sparse and complex
gradients are rejected with a clear error.

## Muon+

Muon+ adds post-orthogonalization normalization. The default `row_col` mode
first normalizes rows, then columns, with an epsilon inside each square root.
It adds no persistent optimizer state.

```yaml
optimizer:
  name: muon
  muon_plus: true
```

Muon may change which solution a model selects, not only how quickly it trains.
Its convergence/simplicity-bias trade-off is an active research question, so
it is not a guaranteed free lunch.

## Cautious updates

With `cautious: true`, Speedtronic applies the canonical cautious formula:
entries whose update direction aligns with the current gradient are rescaled to
preserve update magnitude, and decoupled weight decay is applied unconditionally
outside the mask:

```text
mask = (update · gradient > 0)
scale = mask / mask.mean().clamp(min=1e-3)
decayed_old = old · (1 - learning_rate · weight_decay)
parameter = decayed_old - update · scale
```

AdamW, Muon, and the hybrid optimizer use native cautious update loops that
avoid full-parameter snapshots (and preserve standard AdamW state keys/FP32
momentum). `CautiousOptimizer(arbitrary_base)` remains available for third-party
optimizers; it snapshots parameters that have gradients, runs the base update
with weight decay disabled, then applies the mask/decay. Closures execute once
before gradients are captured/snapshots are taken. Cautious mode adds no mask
history to checkpoints.

## Scheduler and checkpoint behavior

The hybrid optimizer exposes both groups through one outer optimizer, so the
existing `LambdaLR` updates both learning rates. Its state dictionary contains
ordinary Adam moments and Muon momentum buffers. Clearing inner optimizer state
after a distributed sync clears both branches.

`CautiousOptimizer` delegates state/zero-grad/checkpoint operations to its base
optimizer; native cautious AdamW/hybrid paths use the standard state schema.

## CPU/CUDA/MPS behavior

Muon and Muon+ are pure PyTorch and work on all three devices. Fused AdamW is
only attempted for CUDA and falls back to ordinary AdamW if unavailable. Native
cautious updates use explicit masked loops rather than fused AdamW.

## Evidence

Tests cover routing, tied weights, batched/zero/rectangular Newton–Schulz,
Muon+ normalization, hybrid stepping, separate LRs, native cautious AdamW/Muon
updates, generic closure handling, sparse rejection, FP32 momentum reload,
bounds/epsilon validation, and CPU runtime smoke training. CUDA fused/compiled
paths remain hardware-dependent.
