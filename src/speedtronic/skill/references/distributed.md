# Distributed

## DumbDiLoCo Overview

_Pluggable-transport asynchronous distributed training concepts, topology, roles, protocol versioning, trust model, and lifecycle._
DumbDiLoCo is Speedtronic's optional asynchronous distributed mode. Nodes train
locally, upload pseudo-gradient deltas to a shared repository transport, and
periodically install newer global weights. A master aggregates deltas and
publishes a new immutable global version.

It does not use `torch.distributed`, NCCL, collectives, a parameter server, a
shared clock, or straggler barriers.

### Topology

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

### Roles

| Role | Local training | Uploads deltas | Runs outer aggregation | Owns global state |
|---|---:|---:|---:|---:|
| `master` | Yes | Yes | Yes, background daemon thread | Yes |
| `worker` | Yes | Yes | No | No |
| `single` | N/A when disabled | No | No | No |

A master is also a local worker. Enabled runs require an explicit `master` or
`worker` role and an explicit path-safe `node_id`; there is no username fallback
or master-by-default inference.

### Transports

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

### Terminology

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

### Minimal master config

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

### Minimal worker config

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

### Inner-loop lifecycle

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

### Outer-loop lifecycle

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

### Repository layout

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

See [Coordinator](distributed.md), [Hub Transport](distributed.md),
[Outer Loop](distributed.md), and [Tensor Format](distributed.md) for details.

### Asynchrony boundary

The master's outer aggregation runs in a background thread. By default, worker
delta uploads and global polls also run in separate background lanes; the
training thread snapshots state, installs completed globals at step callbacks,
and queues work. Set `async_delta_upload` and `async_global_poll` to `false` for
synchronous transport. One-slot upload queues skip/log overflow instead of
blocking. Stop/restart is generation-guarded with bounded joins and refuses to
overlap live worker threads.

### Checkpoint interaction

A local trainer checkpoint includes coordinator baseline, pending asynchronous
upload (one bounded job), counters, and full master outer state when present.
Resume restores the latest installed global baseline and may refresh a newer
remote global before local work continues.

### Security model

> **Danger** — Trusted writers only
>
>
> Any account with repository write access can replace global weights, deltas,
> metadata, or referenced files. There is no cryptographic node identity,
> signature, checksum binding, Byzantine defense, outlier rejection, or
> public-participation model.
>

- Create and verify a private repository (the master verifies privacy at startup).
- Use a dedicated service account and grant write access only to trusted workers.
- Use explicit unique node IDs; path traversal is rejected.
- Protect local state/cache directories; Speedtronic uses `0700`/`0600` modes.
- Never place tokens in version-controlled YAML.
- Operate one active master per repository.

### Current limitations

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

Continue with [Coordinator](distributed.md), [Hub Transport](distributed.md), [Outer Loop](distributed.md), and [Tensor Format](distributed.md).


---

## DumbDiLoCo Coordinator

_Coordinator roles, explicit node IDs, startup, async upload/poll workers, baseline lifecycle, serialization, checkpoint resume, and failure semantics._
`DumbDiLoCoCoordinator` (alias `DumbDiLoCo`) implements `SyncCoordinator` for a
local model. It spreads work across the training thread, optional upload/poll
workers, and (for masters) the outer loop thread.

### Construction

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

### `start()`

`start()` refuses to launch while any previous upload/poll/outer thread is
alive; restart after a stop is allowed only once all old threads exit. It resets
generation-owned stop events and starts role-appropriate lifecycle and I/O
lanes.

#### Master startup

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

#### Worker startup

1. If resuming from prepared state, apply it, then check remote metadata for a
   newer global; permanent errors fail closed, transient errors warn and continue
   from local weights.
2. Otherwise read metadata, download/install a newer global when available, or
   continue from local weights when absent. Permanent auth/404 errors fail
   closed; transient read failures warn and retry later at boundaries.

### Startup state selection

| Condition | Selection |
|---|---|
| `L > 0` and remote unavailable or `R <= L` | Local outer state/global |
| `R > L` | Remote model wins; master adopts it and resets momentum |
| `L = 0`, `R = 0` | Download/install remote model |
| No local state and no remote metadata | Bootstrap current model at outer step 0 |

### Global installation

`_install_state()` filters incoming tensors to keys present locally with matching
shapes, loads them with `strict=False`, and atomically updates the baseline and
baseline generation under the coordinator lock. Missing/extra/shape-mismatched
entries are tolerated; `global_loaded` is emitted.

### Boundary lifecycle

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

### Polling and baseline semantics

- Sync/async polling reads metadata, ignores versions `<= last_global_step`,
  reuses a cached per-version safetensors file when valid, deletes/redownloads a
  corrupt cache entry, installs state, and advances `last_global_step` + baseline
  generation.
- Baseline advances only when a global is installed, not when an upload
  succeeds. This keeps `base_outer_step` aligned with the installed global; the
  master rejects stale bases and duplicate per-node rounds.
- A synchronous poll uses a monotonic clock; tests can inject fake time/monotonic
  values.

### Asynchronous I/O lanes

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

### Serialization and resume

`state_dict()` includes node_id, role, global/uploaded/dispatched/skipped/local
steps, baseline generation, full baseline, one optional immutable
`pending_upload` (with delta + target state), legacy pending fields when no new
job exists, and master `outer` state. It clones tensors to CPU under the lock.

`prepare_state(state)` stores checkpointed coordinator state for startup;
`load_state_dict` can be called directly by tests. Master/worker resume applies
prepared state before publishing/refreshing.

### Stop and restart

`stop()` marks stopped, clears accepting flags, signals worker and outer stop
events, and joins threads with bounded timeouts (`delta_upload_shutdown_timeout`
for I/O workers, 10 s for outer). It never forces a partial delta or final sync.
`_started` is cleared only after no worker/outer thread remains alive; `start()`
raises/refuses overlapping generations while a stuck thread is alive. Outer
`is_alive` is a boolean property used consistently during stop checks.

### Failure semantics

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

### Direct construction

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
authentication. See [Overview](distributed.md), [Outer Loop](distributed.md), and
[Security](security-and-limitations.md).


---

## Hub and Pluggable Transports

_SyncTransport interface, Hugging Face HubClient, filesystem/S3 transports, retries, caching, immutable global publication, and delta format._
### Shared contract

`distributed/transport.py` defines `SyncTransport` and the shared
`RepositoryTransport` base used by Hugging Face, filesystem, and S3 backends.
`build_transport(config, cache_dir=None)` selects the configured backend, and a
custom object implementing the protocol can be injected as
`DumbDiLoCoCoordinator(..., hub=custom_transport)`.

Core operations:

- `create_repo(private=True)`
- `list_files()` / `file_exists(path)`
- `upload(local_path, remote_path)` / `download(remote_path, local_path=None)`
- `read_json(path, default=None)` / `write_json(path, value)`
- `global_metadata()`, `publish_global(state, *, outer_step, ...)`
- `download_global(local_path, metadata=None)`
- `upload_delta(state, *, node_id, local_step, base_outer_step, ...)` and `delta_paths()`
- `add_collaborator(username, permission="write")` (optional; raises `HubError` when unsupported)

Errors use `HubError(RuntimeError)`, `HubUnavailable(HubError)` (with
`permanent: bool`), and `HubPrivacyError`.

### `HubClient` (Hugging Face, default)

```python
from speedtronic import HubClient

HubClient(
    repo_id,
    *,
    token=None,
    cache_dir=None,
    api=None,
    retry_initial=1.0,
    retry_max=60.0,
    retry_attempts=6,
    sleeper=time.sleep,
)
```

`repo_id` must be a Hugging Face model repository. `api` and `sleeper` are
injection points. The `api` property lazily constructs
`HuggingFace Hub HfApi(token=token)`; missing SDK raises `HubUnavailable`.

#### Retry classification

`_retry` retries transient failures with exponential backoff (`retry_initial`,
doubling, capped at `retry_max`) and stops immediately on permanent errors
(HTTP 400/401/403/404/422 and Hub not-found/gated/auth exception classes).
`HubUnavailable.permanent` records the classification. There is no jitter or
explicit per-request timeout.

#### Repository privacy and collaborators

`create_repo(private=True)` calls `create_repo(..., exist_ok=True)` and then
queries `repo_info` to verify `private is True`; a public/pre-existing public repo
raises `HubPrivacyError` and fails closed. `add_collaborator()` forwards to the
SDK when present; if the installed SDK lacks that API it raises `HubError` rather
than claiming success. The master logs collaborator-grant failures and continues
local startup, instructing users to grant access in repository settings.

#### Files and JSON

- `file_exists()` prefers `HfApi.file_exists`, falling back to listing.
- `upload()` validates local existence and uses `upload_file` with compatibility
  handling.
- `download()` streams via a private temp directory under the repo-scoped cache
  and atomically copies the result with `0600` permissions.
- `read_json()` checks existence before downloading into
  `<cache_dir>/json/<remote_path>`.
- `write_json()` atomically writes `<cache_dir>/outgoing/<remote_path>`, uploads
  it, then updates the cached copy.
- Remote paths reject empty/absolute paths, `.`/`..`, backslashes, NULs, and
  Windows drive prefixes. Cache destinations are resolved and confined to the
  repo cache directory.

#### Global metadata and publication

```python
@dataclass(frozen=True)
class GlobalMetadata:
    outer_step: int
    updated_at: str
    model_file: str = "global/latest.safetensors"
    protocol_version: int = 3
```

`from_dict()` accepts legacy `step` and missing metadata fields, defaults
`protocol_version` to 2 when absent, and rejects protocol versions outside
`{2, 3}`. `to_dict()` emits `outer_step`, `updated_at`, `model_file`, and
`protocol_version`.

`global_metadata()` reads `global/step_count.json`. On `HubUnavailable` it may
use cached JSON if present; a successful lookup that finds no metadata returns
`None` and never falls back to stale local cache.

`publish_global(state, *, outer_step, work_dir=None, updated_at=None,
metadata_extra=None)`:

1. Saves the full state to an owner-only work file.
2. Uploads immutable `global/step_<outer_step:012d>.safetensors`.
3. Builds metadata (including protocol version 3).
4. Writes/uploads `global/step_count.json` atomically.
5. Returns metadata. A metadata failure leaves weights uploaded for retry.

`metadata_extra` values are stringified and merged into `step_count.json` (for
example `algorithm`, `optimizer`, `processed_delta_count`, `ledger_sha256`).

`download_global(local_path, metadata=None)` validates `model_file` against the
allow-list `global/(latest|step_<digits>).safetensors` before downloading.

#### Delta publication

```text
nodes/<node_id>/delta_<local_step>.safetensors
```

Safetensors header metadata is a string dictionary:

```json
{
  "algorithm": "dumb_diloco",
  "base_outer_step": "7",
  "local_step": "500",
  "node_id": "worker-1"
}
```

The outer loop derives node/local step from the path and `base_outer_step` from
metadata, rejecting stale/mismatched bases and duplicate identities.

### `FilesystemTransport`

`transport: filesystem` treats `repo_id` as a shared directory (resolved
absolute). Uploads/downloads use owner-only atomic copies, remote paths are
confined within the repository root, and `create_repo` ensures the root exists.
The master still publishes the same immutable global and delta layouts.

### `S3Transport`

`transport: s3` uses `repo_id` formatted as `bucket` or `bucket/prefix` and
requires `boto3` (`speedtronic[s3]`). Optional config fields `s3_region` and
`s3_endpoint_url` are passed to the boto3 S3 client. `client=` can be injected in
Python for tests. Object keys are `<prefix>/<remote_path>`; 404/NoSuchKey maps
to missing files; failures surface as `HubUnavailable`; downloads are written
with `0600` permissions. Repository privacy is an external bucket policy concern.

### Custom transport

```python
coordinator = DumbDiLoCoCoordinator(config, model, hub=my_transport)
```

Custom objects need only implement the `SyncTransport` methods used by the
coordinator/outer loop. `distributed.transport: custom` without an injected hub
raises a clear error.

### Cache layout

Cache directories are scoped per repository hash and created owner-only:

```text
<cache_dir>/<repo-slug>-<hash>/
├── downloads/<remote_path>
├── json/global/step_count.json
├── outgoing/global/step_count.json
└── speedtronic-download-<random>/
```

`build_runtime()` resolves a relative `distributed.cache_dir` under
`run.output_dir`. Direct coordinator construction uses the passed path/cwd.

### Security recommendations

- Prefer SDK environment credentials; avoid storing tokens in YAML.
- Use one least-privilege token and restrict writer accounts.
- Rely on privacy verification for Hub repositories; configure bucket/directory
  permissions for S3/filesystem transports.
- Treat repository writers as trusted; metadata still has no signatures.
- Inspect unexpected repository paths and keep local cache/state private.

Related: [Overview](distributed.md), [Outer Loop](distributed.md), and [Security](security-and-limitations.md).


---

## Master Outer Loop

_Nesterov outer SGD, delta discovery and validation, publish-before-commit state transitions, persistence, snapshots, and background polling._
### `NesterovOuterOptimizer`

Implements Nesterov momentum SGD over a global floating-point state:

1. `momentum = momentum * momentum + gradient`
2. `nesterov_direction = gradient + momentum * momentum`
3. `state = state - lr * nesterov_direction`

`state_dict()` returns cloned CPU momentum tensors; learning rate and momentum
coefficient are not stored in optimizer state. `load_state_dict()` replaces
momentum buffers with cloned CPU FP32 tensors.

### `MasterOuterLoop`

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

### Delta discovery and validation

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

### Round algorithm (`sync_once`)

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

### Local persistence

`outer_state.pt` contains global state, outer step, processed deltas, and
momentum; `outer_metadata.json` contains step/processed/updated timestamp for
diagnostics. Both use owner-only atomic temp-file writes. State loads with
`weights_only=True`; invalid/non-finite local tensors are ignored.

### Remote recovery

`adopt_global_state(state, outer_step, reset_momentum=False)` installs a
complete remote global/step after a crash and persists local state. It does not
import the full remote processed list; the remote metadata ledger digest/count is
informational. Deltas with base steps older than the adopted step are rejected
as stale.

### Background thread

`start()` launches `speedtronic-diloco-master` unless one is already alive.
`is_alive` is a boolean property. The loop calls `sync_once()` immediately, waits
`poll_interval`, and retries after logged exceptions. `stop()` signals the event
and joins for at most 10 seconds; it does not force a final synchronization and
can return while network work is still running.

### Unbounded growth and multiple masters

Historical deltas and immutable global step files are never deleted or
compacted automatically; cache/disk usage grows with history. There is no leader
election, lease, or compare-and-swap, so multiple masters maintain independent
momentum/processed sets and can overwrite metadata with conflicting versions;
operate one active master per repository.

Related: [Overview](distributed.md), [Hub Transport](distributed.md), and [Tensor Format](distributed.md).


---

## Tensor and Wire Format

_CPU tensor normalization, private safetensors I/O, pseudo-gradients, averaging, path parsing, and versioned distributed file schema._
### `cpu_tensor(value)`

Detaches, moves to CPU (copying only when needed), clones tied storage, and makes
the tensor contiguous. Cloning ensures tied embedding/LM-head parameters can be
serialized independently as safetensors requires.

`cpu_state_dict(state)` applies this to every value and stringifies keys.

### `save_safetensors(state, path, metadata=None)`

Normalizes tensors, creates an owner-only parent directory, writes via an
exclusive random temp file with `0600` permissions using
`safetensors.torch.save_file`, then atomically replaces the destination. String
metadata is stored in the header. Integer/boolean tensors may appear in global
files but deltas contain only floating/complex state.

`load_safetensors(path)` calls `safetensors.torch.load_file(path, device="cpu")`.
`read_metadata(path)` reads header metadata via `safe_open`.

### Pseudo-gradients and averaging

`floating_state(state)` returns floating-point/complex keys.
`compute_pseudo_gradient(baseline, current)` requires exact key-set and shape
equality, returns `float32(baseline) - float32(current)` for floating/complex
keys, and omits non-floating keys. The sign is outer direction to add to global
weights.

`average_deltas(deltas)` rejects empty/mismatched key sets, accumulates in FP32,
and divides equally by delta count. Shapes must match.

`parse_delta_path(path)` accepts exactly
`nodes/<node_id>/delta_<integer>.safetensors`; embedded metadata is checked by
the outer loop.

`load_delta(path)` reads metadata + tensors and converts load failures to a
stable `ValueError` for skip/log handling. `metadata_json()` decodes JSON-like
metadata strings or returns the original dictionary when any value is non-JSON.

### Global model and metadata

Global weights live at immutable paths:

```text
global/step_<outer_step:012d>.safetensors
```

Each contains the complete cloned `state_dict` (parameters, floating buffers,
integer/boolean buffers, registered state). No tensor metadata accompanies the
model file.

`global/step_count.json`:

```json
{
  "algorithm": "dumb_diloco",
  "ledger_sha256": "...",
  "model_file": "global/step_000000000012.safetensors",
  "optimizer": "nesterov_sgd",
  "outer_step": 12,
  "processed_delta_count": "17",
  "protocol_version": 3,
  "updated_at": "2026-01-01T12:00:00+00:00"
}
```

Bootstrap metadata adds `{"bootstrap": "true"}`. Extra metadata values are
stringified. `GlobalMetadata.from_dict()` validates protocol versions `{2, 3}`
and accepts legacy `step`/missing fields. `model_file` downloads are restricted
to `global/(latest|step_<digits>).safetensors`.

### Node delta file

```text
nodes/<node_id>/delta_<local_step>.safetensors
```

Header:

```json
{
  "algorithm": "dumb_diloco",
  "base_outer_step": "11",
  "local_step": "500",
  "node_id": "worker-1"
}
```

Tensor payload: `baseline - current` in FP32 for floating/complex state keys
(or the configured `distributed.delta_quantization` dtype, recorded in metadata;
the outer loop converts to FP32 while averaging).

### Full remote tree

```text
<repo>/
├── global/
│   ├── step_000000000000.safetensors
│   ├── step_000000000001.safetensors
│   └── step_count.json
└── nodes/
    ├── master-1/
    │   └── delta_500.safetensors
    ├── worker-1/
    │   ├── delta_500.safetensors
    │   └── delta_1000.safetensors
    └── worker-2/
        └── delta_500.safetensors
```

### Local coordinator tree

```text
<state_root>/<node_id>/
├── global/
│   └── latest-<outer_step>.safetensors
├── outgoing/
│   ├── step_<outer_step>.safetensors
│   └── <node_id>_delta_<step>.safetensors
└── cache/
    └── deltas/
        └── <node_id>/<basename>
```

`<state_root>` is `run.output_dir/distributed.state_dir` and the per-repo cache
is under `run.output_dir/distributed.cache_dir`. Master additionally stores
`outer_state.pt` and `outer_metadata.json`. All local state/cache files use
owner-only permissions.

### Compatibility and validation rules

- Global installation is permissive: matching key/shape entries load; missing,
  extra, or mismatched entries are tolerated/ignored.
- Delta aggregation is strict: exact floating key set, matching shapes, finite
  values, and valid base step; one bad delta is skipped in full.
- There is no architecture/configuration fingerprint or delta signature.
- Non-floating entries are published/installed globally but excluded from deltas.
- Complex keys pass floating checks but arithmetic converts to FP32, so
  imaginary components are not preserved as true complex optimization.
- Safetensors prevents arbitrary pickle execution but does not authenticate
  writers, encrypt data, or validate numerical finiteness (the outer loop does
  finiteness validation).

Related: [Hub Transport](distributed.md), [Outer Loop](distributed.md), and [Security](security-and-limitations.md).
