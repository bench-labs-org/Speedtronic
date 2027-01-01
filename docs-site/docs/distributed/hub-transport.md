---
id: hub-transport
title: Hub and Pluggable Transports
sidebar_label: Transports
description: SyncTransport interface, Hugging Face HubClient, filesystem/S3 transports, retries, caching, immutable global publication, and delta format.
---

# Transports

## Shared contract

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

## `HubClient` (Hugging Face, default)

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

### Retry classification

`_retry` retries transient failures with exponential backoff (`retry_initial`,
doubling, capped at `retry_max`) and stops immediately on permanent errors
(HTTP 400/401/403/404/422 and Hub not-found/gated/auth exception classes).
`HubUnavailable.permanent` records the classification. There is no jitter or
explicit per-request timeout.

### Repository privacy and collaborators

`create_repo(private=True)` calls `create_repo(..., exist_ok=True)` and then
queries `repo_info` to verify `private is True`; a public/pre-existing public repo
raises `HubPrivacyError` and fails closed. `add_collaborator()` forwards to the
SDK when present; if the installed SDK lacks that API it raises `HubError` rather
than claiming success. The master logs collaborator-grant failures and continues
local startup, instructing users to grant access in repository settings.

### Files and JSON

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

### Global metadata and publication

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

### Delta publication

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

## `FilesystemTransport`

`transport: filesystem` treats `repo_id` as a shared directory (resolved
absolute). Uploads/downloads use owner-only atomic copies, remote paths are
confined within the repository root, and `create_repo` ensures the root exists.
The master still publishes the same immutable global and delta layouts.

## `S3Transport`

`transport: s3` uses `repo_id` formatted as `bucket` or `bucket/prefix` and
requires `boto3` (`speedtronic[s3]`). Optional config fields `s3_region` and
`s3_endpoint_url` are passed to the boto3 S3 client. `client=` can be injected in
Python for tests. Object keys are `<prefix>/<remote_path>`; 404/NoSuchKey maps
to missing files; failures surface as `HubUnavailable`; downloads are written
with `0600` permissions. Repository privacy is an external bucket policy concern.

## Custom transport

```python
coordinator = DumbDiLoCoCoordinator(config, model, hub=my_transport)
```

Custom objects need only implement the `SyncTransport` methods used by the
coordinator/outer loop. `distributed.transport: custom` without an injected hub
raises a clear error.

## Cache layout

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

## Security recommendations

- Prefer SDK environment credentials; avoid storing tokens in YAML.
- Use one least-privilege token and restrict writer accounts.
- Rely on privacy verification for Hub repositories; configure bucket/directory
  permissions for S3/filesystem transports.
- Treat repository writers as trusted; metadata still has no signatures.
- Inspect unexpected repository paths and keep local cache/state private.

Related: [Overview](./overview), [Outer Loop](./outer-loop), and [Security](../operations/security-and-limitations).
