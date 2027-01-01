---
id: index
title: Speedtronic Documentation
sidebar_label: Overview
description: Source-complete documentation for the Speedtronic 3.0.0 PyTorch training framework.
---

# Speedtronic

**GPU-agnostic PyTorch training, built for speed.**

Speedtronic 3.0.0 is an alpha, architecture-neutral Python training framework. A run is assembled from a validated configuration, a registered `torch.nn.Module`, a data source, AdamW or hybrid Muon, an optional scheduler, precision handling, checkpoints, metrics, reports, and—optionally—a pluggable-transport DumbDiLoCo coordinator.

:::info Documentation scope

This site documents every local implementation module, every top-level class and function, every method, the v1 and v2 repository tests, all shipped configurations, both examples, and the packaging surface. The [generated source inventory](/docs/reference/source-inventory) is rebuilt from the Python AST during the documentation build. Documentation coverage is not the same as runtime test coverage; see the [test map](/docs/appendix/test-map).

:::

## Capability map

| Area | What Speedtronic 3.0.0 provides |
|---|---|
| Devices | CPU, CUDA, and Apple MPS selection |
| Model contract | Any module following Speedtronic's loss/batch protocol |
| Reference model | Decoder-only transformer with RoPE, GQA, SwiGLU, RMSNorm, and tied embeddings |
| Optimization | AdamW, hybrid Muon/Muon+, cautious updates, gradient accumulation, clipping, warmup, cosine or constant schedule |
| Precision | FP32, FP16, BF16, CUDA `GradScaler`, fused-AdamW probing |
| Performance | Optional `torch.compile`, opt-in CUDA stream backprop, gradient checkpointing, worker prefetch, pinned memory |
| Data | Deterministic synthetic data, worker-sharded streaming text, pre-tokenized memmap files, serialized/programmatic datasets, token-weighted accumulation |
| Persistence | Private atomic local checkpoints with model/optimizer/scheduler/data progress/RNG/counters, safe loading, `checkpoint list/inspect`, offline manifest + HTML report |
| Distributed | Asynchronous DumbDiLoCo over Hugging Face Hub (default), filesystem, optional S3, or custom transports with secure checks and immutable versioned globals |
| Observability | Tee console/file + JSONL/CSV metrics, bounded history, W&B/TensorBoard/MLflow hooks, lifecycle cleanup |
| Tooling | `init`, strict `validate --check`, `plan`, `doctor`, paired `bench`, JSON `schema`, stdin/`--set` overrides, bundled training Agent Skill and `llms.txt`/Markdown mirrors |

## One-minute path

1. [Install and run the CPU smoke test](/docs/getting-started/quickstart).
2. Read [core concepts](/docs/getting-started/core-concepts).
3. Choose a tutorial: custom model, custom data, performance, checkpointing, or observability.
4. Use the [configuration reference](/docs/reference/configuration) and [complete source inventory](/docs/reference/source-inventory) while integrating.

## System shape

```mermaid
flowchart TD
  accTitle: Speedtronic runtime composition
  accDescr: CLI or Python API builds a validated SpeedtronicConfig, which build_runtime turns into device and precision plan, model, data loader, optimizer, scheduler, checkpoint manager, and logger. An optional DumbDiLoCo coordinator wraps the trainer; training then cycles batches, performs optimizer steps, logs metrics, and writes optional checkpoints.
  A["CLI or Python API"] --> B["SpeedtronicConfig validation"]
  B --> C["build_runtime: device, precision, model, data, optimizer, scheduler, logger"]
  C --> D{"distributed.enabled?"}
  D -->|yes| E["DumbDiLoCoCoordinator"]
  D -->|no| F["Trainer"]
  E --> F
  F --> G["Accumulate batches, optimizer step, metrics, checkpoints"]
```

## Documentation map

### Learn the system

- [Architecture](/docs/reference/architecture) explains composition, training order, and state ownership.
- [Runtime and Trainer](/docs/reference/runtime-and-trainer) documents the public training API and its contracts.
- [Configuration](/docs/reference/configuration) lists every field, default, normalization rule, and precedence edge case.

### Explore v2

- [v2 overview](/docs/v2)
- [Muon, Muon+, and cautious updates](/docs/v2/optimizers)
- [Out-of-order backprop scheduling](/docs/v2/scheduling)
- [Shape validation](/docs/v2/shape-validation)
- [Migration and deferred decisions](/docs/v2/migration)

### Build an integration

- [Custom models](/docs/tutorials/custom-model)
- [Custom data](/docs/tutorials/custom-data)
- [Observability hooks](/docs/tutorials/observability)
- [DumbDiLoCo](/docs/distributed/overview)

### Operate the framework

- [Testing](/docs/operations/testing)
- [Packaging](/docs/operations/packaging)
- [Troubleshooting](/docs/operations/troubleshooting)
- [Security and limitations](/docs/operations/security-and-limitations)
- [Training Agent Skill](/docs/operations/agent-skill)

## Project identity

- Package/distribution name: `speedtronic`
- Version: `3.0.0`
- Python: `>=3.11`
- PyTorch: `>=2.6`
- License: Apache-2.0
- Default training device: `auto` → CUDA, then MPS, then CPU
- Default checkpoint directory: `<run.output_dir>/checkpoints`
- DumbDiLoCo transports: Hugging Face Hub (default), filesystem, optional S3, custom transport protocol
