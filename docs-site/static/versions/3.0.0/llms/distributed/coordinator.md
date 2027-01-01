---
id: coordinator
title: DumbDiLoCo Coordinator
sidebar_label: Coordinator
description: Coordinator roles, explicit node IDs, startup, async upload/poll workers, baseline lifecycle, serialization, checkpoint resume, and failure semantics.
---

# DumbDiLoCo coordinator

`DumbDiLoCoCoordinator` (alias `DumbDiLoCo`) implements `SyncCoordinator` for a
local model. It spreads work across the training thread, optional upload/poll
workers, and (for masters) the outer loop thread.

## Construction

```python
DumbDiLoCoCoordinator(
    config,                    # SpeedtronicConfig, DistributedConfig, or dict
    model,
    *,
    hub=None,                  # injected SyncTransport / HubClient
    state_dir=None,            # runtime/state root
    cache_dir=None,            # runtime/cache root
    logger=None,
)
```

- `node_id` is required by `DistributedConfig` when enabled and validated as
  path-safe (no separators, `.`, or `..`). There is no `USER`/`HF_USERNAME`
  fallback.
- `state_root` and optional `cache_dir` are owner-only directories (`0700`);
  per-node state lives at `<state_root>/<node_id>/`.
- `build_runtime()` resolves relative `distributed.state_dir` and
  `distributed.cache_dir` under `run.output_dir`. The cache is repo-scoped.
- If `hub` is omitted, `build_transport(config, cache_dir=...)` selects Hugging
  Face Hub, filesystem, S3, or rejects `custom` without an injected transport.
- Construction captures an initial CPU baseline and initializes counters; worker
  threads and the outer loop are created in `start()`.

Read-only properties: `local_step`, `last_global_step`, `outer_step`.

## `start()`

`start()` refuses to launch while any previous upload/poll/outer thread is
alive; restart after a stop is allowed only once all old threads exit. It resets
generation-owned stop events and starts role-appropriate lifecycle and I/O
lanes.

### Master startup

1. Creating/verifying a private repository. Public repositories raise
   `HubPrivacyError`; permanent setup errors raise `RuntimeError`; transient
   setup errors log and continue locally.
2. Best-effort `write` collaborator grants (warnings include repository-settings
   guidance; missing SDK APIs are handled as errors rather than fabricated).
3. Construct `MasterOuterLoop` (loads local outer state if present).
4. Read remote metadata. A failed read refuses to bootstrap (`RuntimeError`), so
   a transient outage cannot overwrite a newer remote global with step 0.
5. Select local vs remote global, or bootstrap step 0 when metadata is absent.
6. Start the outer aggregation thread.

### Worker startup

1. If resuming from prepared state, apply it, then check remote metadata for a
   newer global; permanent errors fail closed, transient errors warn and continue
   from local weights.
2. Otherwise read metadata, download/install a newer global when available, or
   continue from local weights when absent. Permanent auth/404 errors fail
   closed; transient read failures warn and retry later at boundaries.

## Startup state selection

| Condition | Selection |
|---|---|
| `L > 0` and remote unavailable or `R <= L` | Local outer state/global |
| `R > L` | Remote model wins; master adopts it and resets momentum |
| `L = 0`, `R = 0` | Download/install remote model |
| No local state and no remote metadata | Bootstrap current model at outer step 0 |

## Global installation

`_install_state()` filters incoming tensors to keys present locally with matching
shapes, loads them with `strict=False`, and atomically updates the baseline and
baseline generation under the coordinator lock. Missing/extra/shape-mismatched
entries are tolerated; `global_loaded` is emitted.

## Boundary lifecycle

`after_optimizer_step(model, step)` checks model identity, records `local_step`,
and computes `boundary = step % inner_steps == 0`.

On a boundary it:

1. Computes/dispatches the pseudo-gradient against the currently installed
   baseline **before** installing any completed candidate global.
2. Installs any completed async candidate.
3. Requests a poll (forced at boundary) for newer globals.
4. Emits `diloco_status` with role, transport, node, local/global steps,
   upload_busy, pending step, and last error.

Between boundaries it installs completed candidates and requests interval-gated
polls. Worker/poll paths never mutate the live model directly; installations
happen on the training thread. Returning true means the trainer may reset inner
optimizer state (`reset_inner_optimizer`).

## Polling and baseline semantics

- Sync/async polling reads metadata, ignores versions `<= last_global_step`,
  reuses a cached per-version safetensors file when valid, deletes/redownloads a
  corrupt cache entry, installs state, and advances `last_global_step` + baseline
  generation.
- Baseline advances only when a global is installed, not when an upload
  succeeds. This keeps `base_outer_step` aligned with the installed global; the
  master rejects stale bases and duplicate per-node rounds.
- A synchronous poll uses a monotonic clock; tests can inject fake time/monotonic
  values.

## Asynchronous I/O lanes

With `async_delta_upload: true` (default), a boundary computes the delta on the
training thread and enqueues one immutable `DeltaUploadJob` (step, base step,
generation, delta, target state) into a one-slot queue. The daemon uploader
serializes/retries. A second boundary while busy skips and logs
`delta_upload_skipped`. Failures emit `delta_upload_failed` and update
`last_error`; success emits `delta_uploaded` and records `last_uploaded_step`.
Completion clears pending state under the lock.

With `async_global_poll: true` (default), metadata/state fetches run in a daemon
poll worker and results are installed at the next training-thread callback. Set
both flags to false for synchronous behavior.

## Serialization and resume

`state_dict()` includes node_id, role, global/uploaded/dispatched/skipped/local
steps, baseline generation, full baseline, one optional immutable
`pending_upload` (with delta + target state), legacy pending fields when no new
job exists, and master `outer` state. It clones tensors to CPU under the lock.

`prepare_state(state)` stores checkpointed coordinator state for startup;
`load_state_dict` can be called directly by tests. Master/worker resume applies
prepared state before publishing/refreshing.

## Stop and restart

`stop()` marks stopped, clears accepting flags, signals worker and outer stop
events, and joins threads with bounded timeouts (`delta_upload_shutdown_timeout`
for I/O workers, 10 s for outer). It never forces a partial delta or final sync.
`_started` is cleared only after no worker/outer thread remains alive; `start()`
raises/refuses overlapping generations while a stuck thread is alive. Outer
`is_alive` is a boolean property used consistently during stop checks.

## Failure semantics

| Failure | Behavior |
|---|---|
| Master public repository verification | `HubPrivacyError`; startup aborts before publishing |
| Master permanent repository setup | `RuntimeError`; aborts startup |
| Master metadata read failure | `RuntimeError`; refuses to bootstrap |
| Worker permanent resume/init Hub error | `RuntimeError`; aborts |
| Initial repository/grant transient error | Warning; local loop continues |
| Initial worker transient read | Warning; local weights remain |
| Poll failure | Warning/event; model unchanged, `last_error` updated |
| Key/shape/non-finite mismatch in delta | Master skips/logs that candidate; no outer update |
| Stale `base_outer_step` / duplicate round | Skipped/logged; no outer update |
| Upload failure | Warning/event; baseline unchanged for cumulative retry |
| Corrupt local global cache | Deleted and redownloaded |
| Wrong model passed to callback | `ValueError` stops training |
| Restart with live old worker | `RuntimeError`; no duplicate workers/uploads |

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

Hugging Face token resolution uses the configured token or SDK environment
authentication. See [Overview](./overview), [Outer Loop](./outer-loop), and
[Security](../operations/security-and-limitations).
