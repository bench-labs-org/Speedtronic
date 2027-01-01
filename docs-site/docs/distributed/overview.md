---
id: overview
title: DumbDiLoCo Overview
sidebar_label: DumbDiLoCo Overview
description: Pluggable-transport asynchronous distributed training concepts, topology, roles, protocol versioning, trust model, and lifecycle.
---

# DumbDiLoCo overview

DumbDiLoCo is Speedtronic's optional asynchronous distributed mode. Nodes train
locally, upload pseudo-gradient deltas to a shared repository transport, and
periodically install newer global weights. A master aggregates deltas and
publishes a new immutable global version.

It does not use `torch.distributed`, NCCL, collectives, a parameter server, a
shared clock, or straggler barriers.

## Topology

```mermaid
sequenceDiagram
  accTitle: DumbDiLoCo boundary synchronization
  accDescr: At a local boundary the worker uploads a pseudo-gradient measured against its installed global baseline. The master lists and validates deltas, averages one round, publishes immutable global weights and metadata, and the worker later installs the newer global and resets its baseline.
  participant W as Worker inner loop
  participant H as Transport
  participant M as Master outer loop
  W->>H: Upload delta from installed baseline
  M->>H: List, validate, and average round deltas
  M->>H: Publish immutable global weights + metadata
  H-->>W: Newer global metadata and weights
  W->>W: Install weights and reset baseline
```

## Roles

| Role | Local training | Uploads deltas | Runs outer aggregation | Owns global state |
|---|---:|---:|---:|---:|
| `master` | Yes | Yes | Yes, background daemon thread | Yes |
| `worker` | Yes | Yes | No | No |
| `single` | N/A when disabled | No | No | No |

A master is also a local worker. Enabled runs require an explicit `master` or
`worker` role and an explicit path-safe `node_id`; there is no username fallback
or master-by-default inference.

## Transports

`distributed.transport` selects the shared repository implementation:

| Transport | `repo_id` | Notes |
|---|---|---|
| `huggingface` (default) | `org/repo` | Private model repo verified at startup; token via config or SDK env auth |
| `filesystem` | shared directory path | Useful for local clusters/shared mounts; permissions managed externally |
| `s3` | `bucket/prefix` | Requires `speedtronic[s3]` (boto3); optional `s3_region`, `s3_endpoint_url` |
| `custom` | arbitrary key | Requires injecting `hub=<SyncTransport>` into `DumbDiLoCoCoordinator` |

All transports implement `SyncTransport` (`create_repo`, metadata/delta
send/receive, JSON read/write, listing/download). Cache paths are repo-scoped
and created owner-only.

## Terminology

| Term | Meaning |
|---|---|
| Local step | One completed local optimizer update after accumulation |
| Inner boundary | `local_step % inner_steps == 0` |
| Baseline | State at the last installed global (or initial model) |
| Pseudo-gradient | `float32(baseline) - float32(current)` |
| Outer round | One successful master aggregation/publication |
| Outer step | Integer version in `global/step_count.json` |
| Global model | Complete cloned `state_dict` at an immutable step path |
| Node delta | Floating/complex state deltas plus safetensors metadata |

## Minimal master config

```yaml
distributed:
  enabled: true
  transport: huggingface   # or filesystem / s3 / custom
  mode: dumb_diloco
  role: master
  node_id: master-1
  repo_id: your-org/your-run
  token: null
  inner_steps: 500
  poll_interval: 60
  outer_lr: 0.7
  outer_momentum: 0.9
  cache_dir: .speedtronic/hub
  state_dir: .speedtronic/diloco
  reset_inner_optimizer: true
  async_delta_upload: true
  async_global_poll: true
```

Prefer `HF_TOKEN` or another Hugging Face SDK credential mechanism over YAML tokens.

## Minimal worker config

```yaml
distributed:
  enabled: true
  transport: huggingface
  mode: dumb_diloco
  role: worker
  node_id: worker-1
  repo_id: your-org/your-run
  inner_steps: 500
  poll_interval: 60
  reset_inner_optimizer: true
```

Every participant needs a unique, explicit, path-safe node ID.

## Inner-loop lifecycle

At every optimizer step:

1. Trainer advances the local scheduler.
2. Coordinator receives the new local step.
3. On a boundary, compute a cumulative pseudo-gradient against the installed
   baseline and dispatch/upload it before installing any newer global candidate.
4. Poll for newer global metadata/weights.
5. Install compatible global state on the training thread when available.
6. Return whether the trainer should reset optimizer state.

Between boundaries, polling occurs no more than once per `poll_interval`. The
first async candidate install is deterministic on the next training-thread
callback; worker threads never mutate the live model.

## Outer-loop lifecycle

The master outer thread:

1. Lists remote delta paths and ignores already-processed filenames.
2. Downloads candidates and skips stale `base_outer_step` values, duplicate
   identities, corrupt files, key/shape mismatches, and non-finite tensors.
3. Keeps each node's highest local-step delta for the current base step.
4. Averages valid deltas equally.
5. Builds candidate global weights/optimizer on private copies.
6. Publishes immutable global weights at
   `global/step_<outer_step:012d>.safetensors`, then updates
   `global/step_count.json` with `protocol_version: 3` and ledger digests.
7. Commits local outer state only after publication succeeds and persists it
   atomically.
8. Notifies the training thread through a lock-free snapshot callback.

## Repository layout

```text
<repo>/
├── global/
│   ├── step_000000000001.safetensors
│   ├── step_000000000002.safetensors
│   └── step_count.json
└── nodes/
    ├── <node-a>/
    │   ├── delta_500.safetensors
    │   └── delta_1000.safetensors
    └── <node-b>/
        └── delta_500.safetensors
```

Legacy `global/latest.safetensors` metadata remains readable for protocol
versions 2/3; new publications use immutable step paths.

See [Coordinator](./coordinator), [Hub Transport](./hub-transport),
[Outer Loop](./outer-loop), and [Tensor Format](./tensor-format) for details.

## Asynchrony boundary

The master's outer aggregation runs in a background thread. By default, worker
delta uploads and global polls also run in separate background lanes; the
training thread snapshots state, installs completed globals at step callbacks,
and queues work. Set `async_delta_upload` and `async_global_poll` to `false` for
synchronous transport. One-slot upload queues skip/log overflow instead of
blocking. Stop/restart is generation-guarded with bounded joins and refuses to
overlap live worker threads.

## Checkpoint interaction

A local trainer checkpoint includes coordinator baseline, pending asynchronous
upload (one bounded job), counters, and full master outer state when present.
Resume restores the latest installed global baseline and may refresh a newer
remote global before local work continues.

## Security model

:::danger Trusted writers only

Any account with repository write access can replace global weights, deltas,
metadata, or referenced files. There is no cryptographic node identity,
signature, checksum binding, Byzantine defense, outlier rejection, or
public-participation model.

:::

- Create and verify a private repository (the master verifies privacy at startup).
- Use a dedicated service account and grant write access only to trusted workers.
- Use explicit unique node IDs; path traversal is rejected.
- Protect local state/cache directories; Speedtronic uses `0700`/`0600` modes.
- Never place tokens in version-controlled YAML.
- Operate one active master per repository.

## Current limitations

- Deltas are full-model pseudo-gradients; optional `distributed.delta_quantization`
  (`fp16`/`bf16`) reduces upload bandwidth, but sharded streaming subset transfer
  and bandwidth-adaptive updates are not implemented in 3.0.0.
- Historical global and delta files are never deleted or compacted automatically.
- Remote metadata carries a processed-ledger digest/count, but the full ledger
  remains local in `outer_state.pt`; candidate deltas are downloaded before
  stale/base-step validation.
- Multiple masters can overwrite each other; there is no compare-and-swap.
- Nodes with the same seed can see identical data unless they configure
  different data/seeds.
- Complex tensors are treated through float32 conversion rather than true
  complex arithmetic.
- A thread that outlives the bounded shutdown timeout remains a daemon resource
  warning; restart is refused while it is alive.
- Restored checkpoints include one bounded pending upload; uncommitted inner
  optimizer steps are not replayed.

Continue with [Coordinator](./coordinator), [Hub Transport](./hub-transport), [Outer Loop](./outer-loop), and [Tensor Format](./tensor-format).
