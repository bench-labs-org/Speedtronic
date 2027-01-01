---
id: checkpointing
title: Checkpoints and RNG
sidebar_label: Checkpoints
description: Private atomic checkpoint files, safe loading, pointer discovery, retention, persisted data progress, RNG capture, and resume behavior.
---

# Checkpoints and RNG

## `CheckpointError`

A `RuntimeError` subclass used when a loaded artifact is not a state dictionary or
no checkpoint exists for copying.

## Safe loading helpers

`safe_torch_load(path, map_location="cpu")` calls
`torch.load(..., weights_only=True)` and wraps failures in `CheckpointError`.
Speedtronic requires PyTorch >= 2.6 so checkpoints, serialized datasets, and
master state cannot execute arbitrary pickle payloads.

### `atomic_torch_save(state, path)`

Creates owner-only parent directories (`0700`), writes through an exclusive
`mkstemp` temp file with mode `0600`, calls `torch.save` to that file, fsyncs,
and atomically replaces the destination. Leftover temps are removed.

### `atomic_json_dump(value, path)`

Same private atomic write path for indented JSON.

## `CheckpointManager`

```python
CheckpointManager(directory, *, every_steps=500, keep_last=3, enabled=True)
```

Requires a positive interval and a positive `keep_last` (or `None`) even if
disabled.

### File layout

```text
<directory>/
├── latest.json
├── step_000000000002.pt
├── step_000000000004.pt
└── ...
```

`latest.json`: `{"step": 4, "file": "step_000000000004.pt"}`.

### Methods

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

## Trainer checkpoint schema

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

## Persisted data progress

Each optimizer step persists the cumulative microbatch count consumed. On
resume, `Trainer.fit()` rewinds the DataLoader generator to its captured initial
state and skips already-consumed microbatches before training continues. This
makes repeated runs with the same config consume the same next batches for both
sequential and shuffled map-style loaders.

## RNG capture

`capture_rng_state()` records Python `random`, NumPy when available, PyTorch CPU
RNG state, and all CUDA RNG states when CUDA is available. MPS RNG is not
captured. DataLoader shuffle generator state is handled through the initial
generator snapshot used by the trainer for deterministic replay.

## Restore behavior

`restore_rng_state()` independently attempts each state restore and ignores
individual failures. `Trainer.resume()` loads model, optimizer, scheduler,
counters, and data progress immediately. Scaler and coordinator states are
deferred until `fit()` creates the scaler / `start()` reconciles the coordinator.

## Exact resume granularity

A checkpoint does not include arbitrary callback state, model train/eval mode, or
persistent worker internal state. DataLoader position is restored by skipping
microbatches against the seeded initial generator; custom stateful
IterableDatasets remain responsible for their own reproducibility.

## Final-step behavior

The trainer checkpoints at interval boundaries and forces one final checkpoint
after a successful fit when the final step falls off interval. A crash before
the final save resumes from the latest interval checkpoint.

## Coordinator state

DumbDiLoCo checkpoints include local/global counters, baseline, one recoverable
`pending_upload` (step, base outer step, generation, delta, target state), and
master outer state when present. Threads, queues, and locks are never
serialized.

## CLI inspection

```bash
speedtronic checkpoint list --directory runs/demo/checkpoints
speedtronic checkpoint inspect runs/demo/checkpoints/step_000000000020.pt
```

Both use safe loading and print JSON metadata without printing secrets.

## Security and permissions

Local checkpoints, master `outer_state.pt`, and `data.dataset` use
`weights_only=True`. Directories/files are created owner-only (`0700`/`0600`).
Files still require care against resource-exhaustion attacks (huge tensors).
`latest.json` paths are pattern-validated and confined to the checkpoint
directory, and temp files use exclusive random names.

## Operational recommendations

- Use short checkpoint intervals for expensive runs.
- Treat `max_steps` as absolute and retain a stable output directory.
- Copy important checkpoints outside the pruned directory.
- Keep private permissions and avoid untrusted serialized datasets/state.
- Use `checkpoint inspect` to verify step/config before resuming.

See [Checkpoint and Resume](../tutorials/checkpoint-resume) and [Security and Limitations](../operations/security-and-limitations).
