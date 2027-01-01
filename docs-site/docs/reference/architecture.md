---
id: architecture
title: System Architecture
sidebar_label: Architecture
description: End-to-end composition, training flow, module dependencies, and state ownership in Speedtronic.
---

# System architecture

## Architectural goal

Speedtronic separates the training engine from a reference architecture. `Trainer` consumes a PyTorch module plus a small batch/output protocol; model construction is delegated to a registry. The bundled GPT-style model is an example and convenience, not a dependency of the loop.

## Composition root

```mermaid
flowchart TD
  accTitle: Speedtronic runtime construction
  accDescr: SpeedtronicConfig loads through build_runtime, which resolves device and precision and constructs the model, data loader, optimizer, scheduler, checkpoint manager, logger, and optional DumbDiLoCo coordinator. These feed the Trainer, which optionally restores a checkpoint and then runs fit.
  A["SpeedtronicConfig"] --> B["build_runtime"]
  B --> C["Resolve device and precision"]
  B --> D["Build model, data, optimizer, scheduler, checkpoint, logger"]
  B --> E{"distributed.enabled"}
  E -->|yes| F["DumbDiLoCoCoordinator"]
  E -->|no| G["Trainer"]
  C --> G
  D --> G
  F --> G
  G --> H{"resume requested?"}
  H -->|yes| I["Load checkpoint + restore state"]
  H -->|no| J["fit()"]
  I --> J
```

`build_runtime()` returns both the `Trainer` and `CheckpointManager`. `train_from_config()` keeps only the trainer and immediately calls `fit()`.

## Runtime construction order

1. Convert a dictionary to `SpeedtronicConfig`; validate any config object.
2. Seed Python, NumPy, PyTorch CPU, and all CUDA devices.
3. Resolve `auto`, CPU, CUDA, or MPS.
4. Build the model through the process-global registry.
5. Build the data source and DataLoader.
6. Build AdamW or hybrid Muon, optionally probing/using native cautious paths.
7. Build a `LambdaLR` warmup/cosine or warmup/constant schedule.
8. Resolve checkpoint, logging, cache, and state paths under `run.output_dir` and create private directories.
9. Build the `MetricLogger` (console tee + optional file/JSONL/CSV/hooks).
10. Construct the DumbDiLoCo coordinator/transport when enabled.
11. Compute the effective global step target.
12. Construct the `Trainer`.
13. Load the latest local checkpoint when resume was requested.

Completed runtime runs write an offline `run_manifest.json` and `report.html` (when reporting is enabled).

## One global optimizer step

```mermaid
flowchart TD
  accTitle: One global optimizer step lifecycle
  accDescr: A global step runs the microbatch loop for K accumulation steps with forward passes and loss divided by K. After all microbatches it optionally unscales and clips, performs the optimizer step and scheduler step, invokes the coordinator boundary, emits a metric, optionally writes an atomic checkpoint, and advances to the next global step.
  A["<b>Microbatch loop</b><br/>K = target / micro batch<br/>forward pass, backward of loss / K"]
  B{"All K microbatches done?"}
  C["<b>Optimizer update</b><br/>optional unscale + clip<br/>AdamW step, scheduler step<br/>coordinator boundary"]
  D["<b>Emit</b><br/>metric event"]
  E{"Checkpoint interval?"}
  F["Atomic checkpoint"]
  G["Next global step"]
  A --> B
  B -->|No| A
  B -->|Yes| C
  C --> D
  D --> E
  E -->|No| G
  E -->|Yes| F
  F --> G
  G --> A
```

### Ordering guarantees

Within a global step, Speedtronic performs:

1. Complete forward/backward work for every microbatch.
2. One optimizer update.
3. One scheduler update.
4. One coordinator callback.
5. Optional optimizer-state reset.
6. One metric record.
7. Optional checkpoint write.

## Module dependency map

```mermaid
flowchart TD
  accTitle: High-level module dependencies
  accDescr: The CLI uses config and runtime. Runtime coordinates the registry, training services, and DumbDiLoCo. The trainer uses data, precision, profiling, and checkpointing. DumbDiLoCo uses the Hub transport, outer loop, and tensor format helpers.
  CLI["cli.py"] --> CFG["config.py"]
  CLI --> RT["runtime.py"]
  RT --> CORE["trainer.py, data.py, precision.py, profiling.py, checkpoint.py"]
  RT --> REG["registry.py to model.py"]
  RT --> DIST["distributed/diloco.py"]
  DIST --> IO["distributed/hub.py, outer.py, tensors.py"]
```

## Feature boundaries

### Architecture neutrality

The loop is architecture-neutral when the model follows its contracts. Configuration and factory argument passing are more transformer-oriented: `ModelConfig` carries vocabulary, context, layer, head, width, FFN, dropout, tying, and RoPE fields, and `build_model()` always passes those fields.

### Local versus distributed

`Trainer` has no knowledge of Hub details. It depends only on `SyncCoordinator`:

```python
class SyncCoordinator(Protocol):
    def start(self) -> None: ...
    def after_optimizer_step(self, model: Any, step: int) -> bool | None: ...
    def stop(self) -> None: ...
    def state_dict(self) -> dict[str, Any] | None: ...
    def load_state_dict(self, state: dict[str, Any]) -> None: ...
```

A truthy callback result asks the trainer to clear inner optimizer state when `distributed.reset_inner_optimizer` is enabled.

### Performance fallbacks

Capability-oriented features degrade rather than terminate local training:

- unsupported fused AdamW construction falls back to regular AdamW;
- `torch.compile` construction or runtime failure falls back to eager execution;
- missing/failing gradient-checkpointing hooks log a warning;
- transient Hub failures retry with backoff and log; permanent errors on master setup/resume fail closed;
- unsupported explicit mixed precision generally falls back to FP32, with the CPU BF16 caveat documented on the [precision page](./precision).

## Failure boundaries

| Failure | Policy |
|---|---|
| Invalid configuration key/value | Raise `ConfigError` |
| Model/data/forward error | Propagate and stop the run |
| Checkpoint I/O error | Propagate |
| Metric hook error | Log warning and continue |
| Compile failure | Disable compiled path and retry eagerly |
| Fused AdamW failure | Use regular AdamW |
| Hub transient error | Retry with backoff; log/continue local training |
| Hub permanent/privacy error | Fail closed on master setup or permanent worker resume |
| Resume with no checkpoint | Warn and start without restored state |
| Non-finite loss/gradient (when `finite_check`) | Skip step, emit event, abort after 10 consecutive skips |
| Resume config mismatch | Log warning and emit `resume_config_mismatch` |

## v2/v3 additions

- `optimizers.py` supplies role-aware Muon/AdamW routing, batched/optionally compiled Newton–Schulz, Muon+, separate LRs, and native cautious updates.
- `shapes.py` validates effective batch/model dimensions before optimization.
- `scheduling.py` assigns disjoint CUDA stage streams and falls back to sequential backward on CPU/MPS.
- DumbDiLoCo dispatches I/O through bounded background lanes and supports pluggable Hugging Face/filesystem/S3/custom transports with immutable versioned globals.
- `plan.py`, `bench.py`, `report.py`, `schema.py`, and `skill_bundle.py` provide dry-run planning, paired benchmarks, offline reports, JSON Schema, and bundled Agent Skill installation.

See the [v2 overview](/docs/v2) and [configuration reference](./configuration) for complete composition and compatibility notes.

## Source ownership

Every implementation file is mapped in the [generated source inventory](./generated-source-inventory). The curated [source coverage page](./source-inventory) explains what that inventory means.
