---
id: coordinator
title: DumbDiLoCo Coordinator
sidebar_label: Coordinator
description: Master/worker startup, baseline lifecycle, polling, uploads, state serialization, and reset signaling.
---

# DumbDiLoCo coordinator

## Public API

```python
from speedtronic import DumbDiLoCoCoordinator
# alias: DumbDiLoCo
```

Constructor:

```python
DumbDiLoCoCoordinator(
    config,
    model,
    *,
    hub=None,
    state_dir=None,
    logger=None,
)
```

`config` may be:

- `DistributedConfig`;
- a full `SpeedtronicConfig` exposing `.distributed`;
- a root mapping containing a `distributed` section.

The package-level `SyncResult` dataclass exists with `pushed`, `loaded_global`, and `outer_step`, but the current coordinator does not instantiate or return it.

## Node identity and paths

Identity resolution:

```text
config.node_id
→ HF_USERNAME
→ USER
→ "local"
```

Explicit IDs are config-validated. Environment-derived IDs are not revalidated.

State root:

```text
<state_root>/<node_id>/
```

`build_runtime()` resolves a relative `state_dir` under `run.output_dir`. The Hub `cache_dir` remains relative to the process working directory.

## Constructor state

The constructor captures an initial CPU baseline, initializes counters, and may create a `HubClient` or use an injected fake/transport.

Properties:

```python
coordinator.local_step
coordinator.last_global_step
coordinator.outer_step
```

## `start()`

The first call starts the role-specific lifecycle. `stop()` releases the
started flag after bounded shutdown, so a later `fit()` can start fresh
background lanes. If a Hub request outlives the timeout, its daemon thread
continues until the request returns and emits a shutdown warning.

### Master startup

1. Attempt private repository creation with `exist_ok=True`.
2. Attempt `write` collaborator grants.
3. Construct `MasterOuterLoop`; this loads local master state.
4. Read remote global metadata.
5. Select local state, remote state, or bootstrap.
6. Start the background outer thread.

Repository and collaborator failures do not stop local training.

### Worker startup

1. Read global metadata.
2. Download/install the referenced global if available.
3. Establish a new baseline.
4. Continue locally when metadata is absent or the read fails.

## Startup state selection

Let `L` be local outer step and `R` remote outer step.

| Condition | Selection |
|---|---|
| `L > 0` and remote unavailable or `R <= L` | Local global state wins |
| `R > L` | Remote model wins; outer state adopts it and resets momentum |
| `L = 0`, `R = 0` | Remote model is installed into the local model |
| No local state and no remote metadata | Bootstrap current model at outer step 0 |

Remote state does not contain processed deltas or Nesterov momentum.

## Global installation

`_install_state()` filters incoming tensors to keys present locally with identical shapes, then calls:

```python
model.load_state_dict(filtered, strict=False)
```

Missing keys, extra local keys, and shape mismatches are retained/ignored rather than raising. After installation, the complete local model becomes the new baseline.

## Polling

`after_optimizer_step(model, step)` verifies model identity, records local step, and computes:

```python
boundary = step % inner_steps == 0
```

At a boundary it computes and dispatches the pseudo-gradient against the installed baseline, then installs any completed global candidate. At other steps it polls only if `poll_interval` elapsed since the last poll.

Worker poll:

1. Read metadata.
2. Ignore versions `<= last_global_step`.
3. Use a cached per-version safetensors file when valid.
4. Delete and redownload a corrupt cache entry.
5. Install state and advance the baseline.

Master poll:

1. Read the outer loop's local snapshot under its lock.
2. Install it when newer.
3. Otherwise use the callback snapshot fallback.

## Delta upload

At an inner boundary:

```python
current = cpu_state_dict(model.state_dict())
delta = compute_pseudo_gradient(baseline, current)
hub.upload_delta(... base_outer_step=last_global_step ...)
```

The baseline advances only when a global model is installed, never when a local upload succeeds. Uploading only records `_last_uploaded_step`. This keeps the pseudo-gradient origin aligned with the shared global version; the master rejects deltas whose `base_outer_step` is not its current outer step. At a boundary, the upload is computed before any candidate global install so a newly installed model cannot turn the round into an all-zero delta.

## v2 asynchronous dispatch

With `async_delta_upload: true` (the v2 default), a boundary copies the model
state, computes the pseudo-gradient, and calls `put_nowait` on a one-slot
queue. The uploader thread performs serialization and Hub retries. The next
optimizer step is not held behind that network call. A second boundary while
the slot is occupied returns without waiting and emits
`delta_upload_skipped`.

A successful completion records `_last_uploaded_step`; it does not overwrite the
installed baseline. A global installation replaces the model and baseline, and
the master's stale-base check prevents an older in-flight delta from being
mixed into a newer round.

`async_global_poll: true` submits metadata/state fetches to a separate worker.
The uploader/poll workers never mutate the live model; global state is
installed at the next training-thread callback.

## Optimizer-reset signal


The method returns:

```python
pushed or loaded
```

The trainer variable is named `weights_replaced`, but a true return can mean either:

- a delta upload succeeded; or
- newer global state was installed.

When `reset_inner_optimizer=true`, the trainer clears `optimizer.state` after any true result. This can occur mid-inner-loop after a global poll.

## State serialization

`state_dict()` returns:

```text
node_id
role
last_global_step
last_uploaded_step
local_step
baseline
pending_delta
pending_delta_step
outer (master only)
```

`pending_upload` carries the one immutable in-flight job. Legacy `pending_delta` and `pending_delta_step` remain only for older inspection tools and are omitted when `pending_upload` is present. `last_uploaded_step` is informational and does not suppress repeated uploads.

`load_state_dict()` restores counters, baseline, pending fields, and optional master outer state. It does not enforce that saved role/node ID matches the current process.

## Resume ordering

The trainer stages coordinator state through `prepare_state()` before startup. A worker applies the checkpointed baseline and pending upload, then checks for a newer published global before starting local work. A master applies prepared state and starts its outer loop; the next outer round validates base steps before publishing.

## Stop behavior

`stop()` marks the coordinator stopped, sets its worker stop events, and requests the master outer thread to stop. It:

- does not force a partial delta;
- does not force a final outer sync;
- joins worker threads for the configured timeout and the outer thread for up to 10 seconds;
- clears `_started` only once no old worker thread is alive; `start()` is a no-op while an old worker is still alive.

A worker retains its latest local/global state. A master retains its local outer state after successful publication/save.

## Failure semantics

| Failure | Behavior |
|---|---|
| Master public-repository verification | `HubPrivacyError`; startup aborts before publishing |
| Master metadata read failure | Error; refuses to bootstrap and aborts startup |
| Initial repository/create/grant | Warning; local loop continues |
| Initial worker Hub read | Warning; local weights remain |
| Poll failure | Warning; model unchanged |
| Key/shape/non-finite mismatch in delta | Skip/log; no outer update |
| Stale `base_outer_step` delta | Skip/log as stale |
| Upload failure | Warning; baseline unchanged |
| Corrupt local global cache | Delete and redownload |
| Wrong model passed to callback | `ValueError` stops training |

## Direct construction

```python
from speedtronic.config import DistributedConfig
from speedtronic.distributed import DumbDiLoCoCoordinator

config = DistributedConfig(
    enabled=True,
    role="worker",
    node_id="worker-1",
    repo_id="org/run",
)
coordinator = DumbDiLoCoCoordinator(config, model)
coordinator.start()
```

A real Hub token is resolved by the Hugging Face SDK; Speedtronic itself passes the configured token and does not define a separate token environment lookup.

Related: [Overview](./overview), [Outer Loop](./outer-loop), and [Security](../operations/security-and-limitations).
