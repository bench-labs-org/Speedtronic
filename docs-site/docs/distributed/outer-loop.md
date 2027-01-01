---
id: outer-loop
title: Master Outer Loop
sidebar_label: Outer Loop
description: Nesterov outer SGD, delta discovery and validation, publish-before-commit state transitions, persistence, snapshots, and background polling.
---

# Master outer loop

## `NesterovOuterOptimizer`

Implements Nesterov momentum SGD over a global floating-point state:

1. `momentum = momentum * momentum + gradient`
2. `nesterov_direction = gradient + momentum * momentum`
3. `state = state - lr * nesterov_direction`

`state_dict()` returns cloned CPU momentum tensors; learning rate and momentum
coefficient are not stored in optimizer state. `load_state_dict()` replaces
momentum buffers with cloned CPU FP32 tensors.

## `MasterOuterLoop`

```python
MasterOuterLoop(
    hub,
    initial_state,
    *,
    node_state_dir,
    outer_lr=0.7,
    outer_momentum=0.9,
    poll_interval=60.0,
    on_global_update=None,
    logger=None,
)
```

Construction clones the initial state to CPU, loads local `outer_state.pt` (and
diagnostic metadata) when present, keeping only valid matching-shape local
tensors. Local state wins over stale remote metadata. `state_path` /
`metadata_path` are under `<node_state_dir>`.

`on_global_update(state, outer_step)` receives cloned full state after a
successful publish/commit. `snapshot()` returns `(outer_step, cloned_state)`
under the lock.

## Delta discovery and validation

Processed identity is `(node_id, local_step, base_outer_step)`. Candidate
filenames already present in the processed set are filtered before download.
Discovery parses `nodes/<node_id>/delta_<local_step>.safetensors`; invalid paths
are ignored.

`_download_delta(path)` downloads under a bounded local cache path using the
transport and returns `load_delta()`. For each candidate the loop:

1. Downloads safetensors state + string metadata, skipping unreadable/corrupt
   files with a warning.
2. Rejects `base_outer_step != current_step` as stale.
3. Rejects duplicate identities already processed.
4. Requires exact floating-point key-set equality and shape match.
5. Rejects any non-finite tensor values.
6. Keeps only the highest local step per node for this round.

Persisting each candidate is validated before aggregation; one bad candidate is
skipped without poisoning the round.

## Round algorithm (`sync_once`)

1. Copy processed set, current outer step, expected floating keys, and shapes.
2. List/download/validate candidates outside the state lock.
3. If no valid candidate exists: optionally save diagnostic metadata and emit
   `outer_step` with zero included; return current step unchanged.
4. Average valid deltas equally (`average_deltas`, FP32 accumulation).
5. Under the lock, verify `outer_step` did not change; otherwise return without
   publishing a stale candidate.
6. Build candidate global weights + optimizer momentum on private copies.
7. Compute ledger digest/count over candidate processed identities.
8. Publish immutable `global/step_<candidate_step>.safetensors` and updated
   `global/step_count.json` (with `protocol_version`, processed count/digest)
   **before** committing local state. Publish failure leaves live state
   identical to the previous round for safe retry.
9. Under the lock commit candidate global/step/processed/momentum, then persist
   local `outer_state.pt` and diagnostic `outer_metadata.json` atomically with
   private permissions. A post-publish local-save failure logs a warning (state
   is already published remotely).
10. Invoke `on_global_update` with cloned state and emit `outer_step`.

`sync_once()` wraps `_sync_once()` in a lock so concurrent callers serialize.

## Local persistence

`outer_state.pt` contains global state, outer step, processed deltas, and
momentum; `outer_metadata.json` contains step/processed/updated timestamp for
diagnostics. Both use owner-only atomic temp-file writes. State loads with
`weights_only=True`; invalid/non-finite local tensors are ignored.

## Remote recovery

`adopt_global_state(state, outer_step, reset_momentum=False)` installs a
complete remote global/step after a crash and persists local state. It does not
import the full remote processed list; the remote metadata ledger digest/count is
informational. Deltas with base steps older than the adopted step are rejected
as stale.

## Background thread

`start()` launches `speedtronic-diloco-master` unless one is already alive.
`is_alive` is a boolean property. The loop calls `sync_once()` immediately, waits
`poll_interval`, and retries after logged exceptions. `stop()` signals the event
and joins for at most 10 seconds; it does not force a final synchronization and
can return while network work is still running.

## Unbounded growth and multiple masters

Historical deltas and immutable global step files are never deleted or
compacted automatically; cache/disk usage grows with history. There is no leader
election, lease, or compare-and-swap, so multiple masters maintain independent
momentum/processed sets and can overwrite metadata with conflicting versions;
operate one active master per repository.

Related: [Overview](./overview), [Hub Transport](./hub-transport), and [Tensor Format](./tensor-format).
