---
id: outer-loop
title: Outer Optimizer and Master Loop
sidebar_label: Outer Loop
description: Nesterov outer SGD, delta discovery, validation, aggregation, rollback, persistence, snapshots, and background polling.
---

# Outer optimizer and master loop

## `NesterovOuterOptimizer`

```python
NesterovOuterOptimizer(
    state,
    lr,
    momentum=0.9,
)
```

Maintains CPU FP32 momentum buffers for floating/complex state keys.

### `step(state, delta)`

For every delta key:

1. Require the key to exist in global state.
2. Require matching shape.
3. Skip non-floating/non-complex state.
4. Convert gradient to CPU FP32.
5. Update momentum:

```text
buffer = momentum * buffer + gradient
```

6. Compute:

```text
effective = gradient + momentum * buffer
```

7. Update in the global state's native dtype:

```text
state -= lr * effective
```

This matches PyTorch's Nesterov SGD formulation used by the repository test.

### `state_dict()`

Returns cloned CPU momentum tensors only. Learning rate and momentum coefficient are not stored.

### `load_state_dict(state)`

Replaces momentum buffers with cloned CPU FP32 tensors.

## `OuterState`

A dataclass exists:

```python
OuterState(
    global_state,
    outer_step=0,
    processed_deltas=set(),
    momentum={},
    last_error=None,
)
```

The current `MasterOuterLoop` stores equivalent fields directly and does not use this dataclass.

## `MasterOuterLoop`

```python
MasterOuterLoop(
    hub,
    state,
    *,
    node_state_dir,
    outer_lr=0.7,
    outer_momentum=0.9,
    poll_interval=60.0,
    on_global_update=None,
    logger=None,
)
```

Immediately clones the initial full state to CPU. Loading `outer_state.pt` replaces only matching same-shape tensors.

Properties:

```python
loop.processed_filenames
loop.state_path
loop.metadata_path
```

## Processed identity

```text
(node_id, local_step, base_outer_step)
```

Node and local step come from the path; base step comes from safetensors metadata.

`processed_filenames` reconstructs node/local paths and is used to pre-filter `_delta_candidates()` before download. The identity set also stores base-step metadata for exact dedupe.

## Candidate discovery

`_delta_candidates()` calls `hub.delta_paths()`, skips filenames already in `processed_filenames`, accepts paths parsed as:

```text
nodes/<node>/delta_<integer>.safetensors
```

and sorts them by node, local step, and full path.

## Delta download cache

Downloads are cached under:

```text
<state_dir>/cache/deltas/<node_id>/<basename>
```

The node directory prevents collisions when multiple nodes share a local step number.

## One `sync_once()` round

The round runs under a dedicated sync lock; network I/O happens outside the state lock:

1. List candidate paths not already processed.
2. Download candidates and parse `base_outer_step`.
3. Reject stale deltas whose base step is not the current outer step; reject non-finite values.
4. Require exact delta key-set equality and matching shapes.
5. Keep only the latest local step per node for this round.
6. Log and skip unreadable/corrupt/incompatible files.
7. If no valid delta remains, emit an event and return.
8. Average the round's node deltas in FP32.
9. Build a candidate optimizer/global state on private copies.
10. Publish candidate global weights and metadata to the Hub.
11. Only after publication succeeds, commit candidate global state, step, momentum, and processed identities under the lock.
12. Persist local outer state; a local persistence failure is logged but does not roll back the already-published round.
13. Invoke `on_global_update` with a cloned full state and emit `outer_step`.

`state_dict()` and checkpoints only observe committed rounds.

## Validation

A delta is accepted when:

- safetensors and metadata load;
- `base_outer_step` equals the current outer step;
- keys exactly match all floating/complex global-state keys;
- each shape matches;
- every tensor is finite.

The implementation does not validate:

- magnitude/outlier norms;
- path/header node identity agreement;
- algorithm marker;
- model/config hash;
- dtype compatibility;
- cryptographic publisher identity.

## Average

```python
average = sum(round_deltas) / len(round_deltas)
```

Each node contributes at most one delta per round (the latest local step for that node). There is no participant, sample, token, age, or quality weighting.

## Candidate commit behavior

The outer loop does not mutate live state during publication. It builds a candidate optimizer and candidate global state on private copies, publishes, and swaps them in under the lock only after success. A failed publication leaves the live state unchanged and can be retried. A local persistence failure after a successful publication is logged; the committed remote round is not rolled back.

## Local master state

`outer_state.pt`:

```text
global_state
outer_step
processed_deltas
momentum
```

`outer_metadata.json`:

```text
outer_step
processed_deltas
updated_at
```

Both are written atomically through local temp-and-rename helpers. The JSON is diagnostic; the `.pt` file is authoritative and loads with `weights_only=True`. Invalid or non-finite local tensors are ignored during load.

## Remote recovery

`adopt_global_state()` installs a complete remote state and outer step. It can reset momentum. It does not import the remote processed-delta ledger; deltas with base steps older than the adopted step are rejected as stale.

## Snapshot API

### `snapshot()`

Under the lock, returns the outer step and a clone of the complete global state.

### `start()`

Starts one daemon thread named `speedtronic-diloco-master` unless one is already alive.

### Background loop

The thread calls `sync_once()` immediately, waits `poll_interval`, and repeats. Exceptions are logged and retried on the next interval.

### `stop()`

Sets an event and joins for at most 10 seconds. It does not force a final synchronization and can return while network work is still running.

## `state_dict()` and `load_state_dict()`

`state_dict()` returns:

```text
outer_step
processed_deltas
momentum
global_state
```

`load_state_dict()` restores these values and writes the local state file as a side effect.

## Unbounded growth

The remote delta tree, processed ledger, per-version global cache, and redownload workload grow over time. There is no delta deletion, compaction, or protocol-level processed list.

## Multiple masters

No leader election, lease, or compare-and-swap protects global files. Multiple masters maintain independent momentum/processed sets and can overwrite the same paths with conflicting versions.

Related: [Overview](./overview), [Hub Transport](./hub-transport), and [Tensor Format](./tensor-format).
