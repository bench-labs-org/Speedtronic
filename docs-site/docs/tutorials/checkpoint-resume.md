---
id: checkpoint-resume
title: Checkpoint and Resume
sidebar_label: Checkpoint & Resume
description: Save, discover, retain, restore, and verify Speedtronic local training state.
---

# Checkpoint and resume

## Configure checkpoints

```yaml
checkpoint:
  enabled: true
  directory: checkpoints
  every_steps: 100
  keep_last: 3
  resume: false
```

A relative directory is resolved under `run.output_dir`:

```text
<run.output_dir>/checkpoints
```

## Request resume

CLI:

```bash
speedtronic train \
  --config run.yaml \
  --output-dir runs/experiment \
  --resume
```

Python:

```python
from speedtronic.runtime import train_from_config

result = train_from_config(config, resume=True)
```

Configuration:

```yaml
checkpoint:
  resume: true
```

## What is restored

| State | Restored immediately | Notes |
|---|---:|---|
| Model parameters/buffers | Yes | Strict `load_state_dict` |
| AdamW state | Yes | Must match current optimizer structure |
| Scheduler state | Yes | `last_epoch` restored |
| Global step | Yes | Controls remaining work |
| Samples/tokens | Yes | Cumulative telemetry restored |
| CUDA GradScaler | Deferred | Loaded after `fit()` creates scaler |
| Coordinator | Deferred | Loaded after coordinator `start()` |
| Python/NumPy/Torch RNG | Yes | Best effort per subsystem |
| CUDA RNG | Yes when present | Best effort |
| Data progress | Yes | Persisted microbatch count; trainer skips consumed batches against seeded initial generator |
| DataLoader shuffle generator | Deferred | Rewound to initial seeded state at fit start |
| Persistent worker state | No | Custom stateful streams need own replay |
| Model train/eval mode | No | Module state remains as constructed |

## Absolute target behavior

```python
target_step = max(self.step, requested_target)
```

Examples:

| Restored step | Requested target | New updates |
|---:|---:|---:|
| 0 | 10 | 10 |
| 4 | 10 | 6 |
| 10 | 10 | 0 |
| 12 | 10 | 0 |

A resumed `TrainResult.steps` is the absolute final step.

## Two-step resume demonstration

```bash
speedtronic train \
  --config configs/smoke.yaml \
  --device cpu \
  --output-dir runs/resume-demo \
  --max-steps 2

speedtronic train \
  --config configs/smoke.yaml \
  --device cpu \
  --output-dir runs/resume-demo \
  --max-steps 4 \
  --resume
```

The CLI updates `run.max_steps`, `scheduler.max_steps`, and clears
`data.max_steps` for that invocation.

## Final-step checkpoint

Saving happens at multiples of `every_steps`, and the trainer forces one final checkpoint after a successful fit if the final step is off interval.

| Final step | Interval | Latest saved |
|---:|---:|---:|
| 3 | 2 | 3 |
| 4 | 2 | 4 |
| 5 | 2 | 5 |

## Pointer behavior

`latest.json` points to a checkpoint file. The loader validates that the pointer
names `step_<digits>.pt` inside the checkpoint directory, ignores invalid/stale
pointers, and selects the highest valid step. If the newest file is corrupt or
unloadable, loading falls back to the next older valid checkpoint.

Crash windows and limitations:

- a higher valid checkpoint always wins over a stale pointer (and is discovered
  by directory scan);
- writes use exclusive private temp files, fsync, and atomic replacement
  (`0600` files, `0700` directories);
- temporary and data-file operations assume a local filesystem supporting atomic
  replacement.

## Retention

`keep_last: 3` prunes old `step_*.pt` files after a successful save. The pointer is not pruned.

Use `keep_last: null` for unlimited local retention, with disk-capacity planning.

## Verify a checkpoint

```python
import torch

state = torch.load(
    "runs/resume-demo/checkpoints/step_000000000002.pt",
    map_location="cpu",
    weights_only=True,
)

print(state.keys())
print(state["step"], state["samples"], state["tokens"])
```

`weights_only=True` rejects arbitrary pickle objects. Malformed or huge tensors can still exhaust resources, so only inspect files you trust. The CLI
`speedtronic checkpoint inspect PATH` and `checkpoint list --directory DIR`
provide safe JSON summaries without inspecting arbitrary pickle objects.

## Distributed checkpoints

A distributed trainer checkpoint can include:

- local model and optimizer;
- coordinator counters/baseline;
- pending-delta fields;
- master global state;
- processed-delta set;
- outer momentum.

This duplicates large tensors and increases checkpoint size and memory pressure.

## Resume limitations

- Data position is restored by skipping persisted microbatch counts against a
  deterministic seeded generator; custom stateful IterableDatasets/persistent
  worker internals may still differ.
- Optimizer updates skipped by GradScaler overflow or `finite_check` emit
  `optimizer_step_skipped` and do not increment the global step, scheduler, or
  coordinator boundary.
- Prepared coordinator state is applied before any remote refresh, and a worker
  resume checks for a newer global before starting local work.
- A worker restart can restore one bounded pending upload, but not every
  uncommitted local optimizer step.
- Resume warns (`resume_config_mismatch`) when optimizer, precision, or model
  config differs; it does not migrate incompatible tensor state.

## Recovery checklist

1. Confirm the output directory is unchanged.
2. Inspect `latest.json`.
3. Load the selected file in a trusted environment.
4. Verify stored step and counters.
5. Use a target greater than the stored step.
6. Expect possible data repetition after restore.
7. Keep the previous checkpoint until the resumed run is validated.

Related: [Checkpoint API](../reference/checkpointing), [CLI](../reference/cli), and [DumbDiLoCo recovery](../distributed/coordinator).
