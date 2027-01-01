# Checkpoints

## Checkpoints and RNG

_Private atomic checkpoint files, safe loading, pointer discovery, retention, persisted data progress, RNG capture, and resume behavior._
### `CheckpointError`

A `RuntimeError` subclass used when a loaded artifact is not a state dictionary or
no checkpoint exists for copying.

### Safe loading helpers

`safe_torch_load(path, map_location="cpu")` calls
`torch.load(..., weights_only=True)` and wraps failures in `CheckpointError`.
Speedtronic requires PyTorch >= 2.6 so checkpoints, serialized datasets, and
master state cannot execute arbitrary pickle payloads.

#### `atomic_torch_save(state, path)`

Creates owner-only parent directories (`0700`), writes through an exclusive
`mkstemp` temp file with mode `0600`, calls `torch.save` to that file, fsyncs,
and atomically replaces the destination. Leftover temps are removed.

#### `atomic_json_dump(value, path)`

Same private atomic write path for indented JSON.

### `CheckpointManager`

```python
CheckpointManager(directory, *, every_steps=500, keep_last=3, enabled=True)
```

Requires a positive interval and a positive `keep_last` (or `None`) even if
disabled.

#### File layout

```text
<directory>/
├── latest.json
├── step_000000000002.pt
├── step_000000000004.pt
└── ...
```

`latest.json`: `{"step": 4, "file": "step_000000000004.pt"}`.

#### Methods

- `should_save(step)`: true when enabled, step > 0, and divisible by interval.
- `path_for(step)`: `step_<step:012d>.pt`.
- `save(step, state)`: atomically writes the checkpoint and updated pointer, then
  prunes. The trainer performs interval/enabled scheduling.
- `latest_path()`: validates `latest.json` filenames against
  `step_<digits>.pt` and confines resolution to the checkpoint directory. It
  chooses the highest valid `step_<digits>.pt` file, so a stale pointer cannot
  beat a newer valid checkpoint and an invalid/traversal pointer is ignored.
- `load_latest()`: iterates candidate checkpoint files from newest to oldest with
  `weights_only=True`, falling back to older valid checkpoints when the newest
  file is corrupt; raises only if no candidate can be loaded.
- `prune()`: deletes old `step_*.pt` files to retain `keep_last`; `None` retains
  all files.
- `copy_to(destination)`: copies the selected checkpoint; raises
  `CheckpointError` when unavailable.

### Trainer checkpoint schema

```python
{
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "scaler": scaler_state_or_none,
    "scheduler": scheduler_state_or_none,
    "step": int,
    "samples": int,
    "tokens": int,
    "data_progress": {
        "micro_batches": int,
        "accumulation_steps": int,
    },
    "config": scrubbed_config_or_none,
    "rng": capture_rng_state(),
    "coordinator": coordinator_state_or_none,
    "precision": {
        "mode": "fp32",
        "autocast_enabled": False,
        "use_scaler": False,
    },
}
```

The saved config is scrubbed of tokens/secrets (legacy objects without
`redact_secrets` are recursively scrubbed). On resume, differences in
`optimizer`, `precision`, or `model` config sections log a warning and emit
`resume_config_mismatch`.

### Persisted data progress

Each optimizer step persists the cumulative microbatch count consumed. On
resume, `Trainer.fit()` rewinds the DataLoader generator to its captured initial
state and skips already-consumed microbatches before training continues. This
makes repeated runs with the same config consume the same next batches for both
sequential and shuffled map-style loaders.

### RNG capture

`capture_rng_state()` records Python `random`, NumPy when available, PyTorch CPU
RNG state, and all CUDA RNG states when CUDA is available. MPS RNG is not
captured. DataLoader shuffle generator state is handled through the initial
generator snapshot used by the trainer for deterministic replay.

### Restore behavior

`restore_rng_state()` independently attempts each state restore and ignores
individual failures. `Trainer.resume()` loads model, optimizer, scheduler,
counters, and data progress immediately. Scaler and coordinator states are
deferred until `fit()` creates the scaler / `start()` reconciles the coordinator.

### Exact resume granularity

A checkpoint does not include arbitrary callback state, model train/eval mode, or
persistent worker internal state. DataLoader position is restored by skipping
microbatches against the seeded initial generator; custom stateful
IterableDatasets remain responsible for their own reproducibility.

### Final-step behavior

The trainer checkpoints at interval boundaries and forces one final checkpoint
after a successful fit when the final step falls off interval. A crash before
the final save resumes from the latest interval checkpoint.

### Coordinator state

DumbDiLoCo checkpoints include local/global counters, baseline, one recoverable
`pending_upload` (step, base outer step, generation, delta, target state), and
master outer state when present. Threads, queues, and locks are never
serialized.

### CLI inspection

```bash
speedtronic checkpoint list --directory runs/demo/checkpoints
speedtronic checkpoint inspect runs/demo/checkpoints/step_000000000020.pt
```

Both use safe loading and print JSON metadata without printing secrets.

### Security and permissions

Local checkpoints, master `outer_state.pt`, and `data.dataset` use
`weights_only=True`. Directories/files are created owner-only (`0700`/`0600`).
Files still require care against resource-exhaustion attacks (huge tensors).
`latest.json` paths are pattern-validated and confined to the checkpoint
directory, and temp files use exclusive random names.

### Operational recommendations

- Use short checkpoint intervals for expensive runs.
- Treat `max_steps` as absolute and retain a stable output directory.
- Copy important checkpoints outside the pruned directory.
- Keep private permissions and avoid untrusted serialized datasets/state.
- Use `checkpoint inspect` to verify step/config before resuming.

See [Checkpoint and Resume](checkpoints.md) and [Security and Limitations](security-and-limitations.md).


---

## Checkpoint and Resume

_Save, discover, retain, restore, and verify Speedtronic local training state._
### Configure checkpoints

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

### Request resume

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

### What is restored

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

### Absolute target behavior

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

### Two-step resume demonstration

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

### Final-step checkpoint

Saving happens at multiples of `every_steps`, and the trainer forces one final checkpoint after a successful fit if the final step is off interval.

| Final step | Interval | Latest saved |
|---:|---:|---:|
| 3 | 2 | 3 |
| 4 | 2 | 4 |
| 5 | 2 | 5 |

### Pointer behavior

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

### Retention

`keep_last: 3` prunes old `step_*.pt` files after a successful save. The pointer is not pruned.

Use `keep_last: null` for unlimited local retention, with disk-capacity planning.

### Verify a checkpoint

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

### Distributed checkpoints

A distributed trainer checkpoint can include:

- local model and optimizer;
- coordinator counters/baseline;
- pending-delta fields;
- master global state;
- processed-delta set;
- outer momentum.

This duplicates large tensors and increases checkpoint size and memory pressure.

### Resume limitations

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

### Recovery checklist

1. Confirm the output directory is unchanged.
2. Inspect `latest.json`.
3. Load the selected file in a trusted environment.
4. Verify stored step and counters.
5. Use a target greater than the stored step.
6. Expect possible data repetition after restore.
7. Keep the previous checkpoint until the resumed run is validated.

Related: [Checkpoint API](checkpoints.md), [CLI](cli.md), and [DumbDiLoCo recovery](distributed.md).
