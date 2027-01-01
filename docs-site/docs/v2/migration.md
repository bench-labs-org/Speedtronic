---
title: Migrating to 3.0.0
sidebar_label: Migration
description: Changes from Speedtronic 2.0.0 and 0.1.0, with compatibility guidance for version 3.0.0.
---

# Migrating to 3.0.0

## Version and package identity

```text
speedtronic==3.0.0
```

The PyPI distribution and import package remain exactly `speedtronic`.

## Optimizer migration

AdamW remains the default. No v1 configuration needs to change.

```yaml
optimizer: muon
muon_plus: true
cautious: true
```

For explicit fields:

```yaml
optimizer:
  name: muon
  muon_plus: true
  cautious: true
  muon_lr: 0.02
  adamw_lr: 0.0003
  muon_momentum: 0.95
  muon_ns_steps: 5
  muon_norm_eps: 1.0e-8
```

Muon receives hidden 2-D matrices; embeddings, heads, normalization weights,
and biases remain on AdamW. Checkpoint state therefore contains both AdamW
moments and Muon momentum when Muon is enabled.

## Causal labels

Speedtronic 2.0 consumes the already-shifted labels emitted by its datasets.
The reference model no longer shifts same-length labels a second time. Custom
models should return one next-token label per input position, or use the
model's own loss mapping.

## Scheduler target

An omitted `scheduler.max_steps` follows the effective target
(`data.max_steps` then `run.max_steps`), while an explicitly supplied horizon
(including `1000`) is preserved. CLI `--max-steps` overrides run, data, and
scheduler targets. Conflicting top-level run aliases vs nested values are
rejected.

## Version 3.0.0 changes

- Strict config types (quoted booleans rejected), default output directory
  `runs/<run-name>`, relative output-path containment unless
  `run.allow_external_paths: true`, and redaction by default (`save()` writes
  `token: null`; token excluded from `repr`/`asdict`).
- DumbDiLoCo requires explicit `role`/`node_id`, supports `huggingface`,
  `filesystem`, `s3`, and custom transports, uses immutable versioned globals
  (`protocol_version: 3`), and fails closed on permanent Hub/privacy errors.
- Checkpoints use `weights_only=True`, private permissions, persist data
  position, bound `keep_last`, select the highest valid step, and fall back from
  corrupt files. `latest.json` stays confined to the checkpoint directory.
- Trainer rejects raw 3-D logits without compatible labels, skips per-microbatch
  loss syncs, shares attention masks, optionally enforces finite checks and
  token-weighted accumulation loss, and writes `run_manifest.json` +
  `report.html`.
- New CLI tools (`init`, `plan`, `doctor`, `bench`, `checkpoint`, `schema`,
  `skill`) and CLI flags (`--set`, `--quiet`, `--log-every`, `--summary-json`,
  `--version`, stdin `--config -`).
- New data options (`token_memmap_path`/dtype, worker byte-range sharding for
  text, deterministic seeded DataLoader workers), native cautious updates,
  batched/optionally compiled Newton–Schulz, and cached capability probes.
- Documentation/PDF/skill/llms mirrors with freshness/version/link gates and
  versioned PDF/release bundles head. Python >=3.11 and PyTorch >=2.6.

## Distributed defaults

DumbDiLoCo now defaults to:

```yaml
distributed:
  async_delta_upload: true
  async_global_poll: true
  delta_upload_queue_size: 1
  delta_upload_overflow: skip
  delta_upload_shutdown_timeout: 5.0
```

Set both async flags to `false` for the v1 synchronous behavior during
debugging or deterministic transport tests.

## Shape and OOO settings

```yaml
shape_validation:
  enabled: true

ooo_backprop: false
ooo_streams: 4
```

OOO backprop is opt-in and unavailable as an active path on CPU/MPS; those
devices use standard sequential backward.

## Checkpoint compatibility

Old checkpoints remain readable where their model and optimizer state shapes
match. Muon/Muon+/cautious state is not interchangeable with an AdamW-only
checkpoint. Resume with a changed optimizer algorithm should start a new run or
use a deliberately migrated checkpoint.

The bundled trainer checkpoint now scrubs configuration secrets and includes
persisted data progress plus one bounded DumbDiLoCo pending-upload job when in
flight. Checkpoint compatibility still requires matching model/optimizer state
shapes; resume warns when optimizer/precision/model config differs.

## Deferred items

Sophia, mixture-of-experts layers, FP8 training, and multi-GPU pipeline or
tensor parallelism are not part of 3.0.0. AoT scheduling remains
subsumed/deferred by `torch.compile`. DumbDiLoCo delta quantization/sharded
streaming updates are also deferred and documented in the limitations page.
