---
id: troubleshooting
title: Troubleshooting
sidebar_label: Troubleshooting
---

# Troubleshooting

Start with the fast preflight commands before spending GPU time:

```bash
speedtronic validate --config run.yaml --check
speedtronic plan --config run.yaml
speedtronic doctor --config run.yaml
```

`speedtronic validate` strictly parses YAML/JSON and prints a redacted normalized
config; `--check` adds path/model/device/precision/shape preflight. `plan` shows
optimizer routing and parameter/token/memory estimates without training. `doctor`
reports installed packages, CUDA/MPS availability, optional extras, and whether
an HF token environment variable is present (never its value).

## Configuration errors

### Unknown keys / "did you mean"

Unknown root/nested keys are rejected. Error messages include a close-match
suggestion (`did you mean max_steps?`). Check spelling and indentation.

### Quoted booleans or wrong scalar types

YAML `"false"` is a string and is rejected; use unquoted `false`. The same strict
typing applies to numeric/string fields and list items across every section.

### Conflicting aliases

Top-level run aliases (`name`, `max_steps`, `output_dir`, `seed`, `device`,
`log_every`) and nested `run.*` values must agree if both are present; conflicting
values fail. `hub`/`diloco` aliases are accepted only without `distributed`.

### Path containment errors

`checkpoint.directory`, `logging.file`/`json_file`/`csv_file`/`tensorboard_dir`,
and `distributed.cache_dir`/`state_dir` must be relative paths without `..`
because they resolve under `run.output_dir`. For intentionally external output
paths, set `run.allow_external_paths: true`; otherwise move them under the run
directory. Input paths (`data.text_path`, `data.token_memmap_path`, `dataset`)
are not restricted.

### Dimension/vocab/scheduler mismatches

- `data.block_size` must be `<= model.max_seq_len`.
- `data.vocab_size` must match `model.vocab_size` (omit it to default).
- `model.head_dim` must be even for RoPE and `model.rope_base` finite positive.
- An explicit `scheduler.max_steps` is preserved; omit it to follow the effective
  run/data target. CLI `--max-steps` overrides the target and horizon.

### Malformed YAML/JSON

Errors report source path and line/column without tracebacks. `--config -`
reads stdin; `--set key=value` overrides nested fields (values YAML-parsed) before
validation.

## Training and precision issues

### Unexpected precision (FP16 on CPU fell back to FP32)

Unsupported mixed modes fall back to FP32 with a `RuntimeWarning` and
`PrecisionPlan.fallback_reason`; `plan` lists it under warnings. CPU auto is
FP32, MPS mixed modes are disabled, and CUDA auto prefers BF16 when the cached
probe succeeds, else FP16 with `GradScaler`.

### Loss becomes NaN/Inf

By default Speedtronic does not synchronize per-step finite checks. Enable
`optimizer.finite_check: true` to skip+log non-finite loss/gradient steps
(`optimizer_step_skipped` events with `non_finite_loss`/`non_finite_gradient`)
and abort after ten consecutive skips. Lower learning rate, fix data/labels, or
inspect the first finite step.

### Gradient accumulation looks wrong with padded batches

By default microbatch losses are averaged equally across accumulation steps. Set
`data.token_weighted_loss: true` to weight gradients by valid non-`-100` label
counts. `speedtronic plan` shows the effective accumulation steps and tokens per
step.

### CUDA OOM / compile fallback

Use smaller `micro_batch_size`/`block_size`, gradient checkpointing, or
`precision.mode: fp32`/`bf16` as appropriate. `torch.compile` failures log and
rerun eagerly; inspect the `compile` event. `ooo_backprop` is disabled when
compile is enabled.

### Custom model errors

- Return a scalar loss, `{"loss": ...}`, or causal logits with compatible labels.
- Raw 3-D logits without labels are rejected; they are not treated as a loss.
- Dict batches are passed as `model(**batch)`; tuple batches as
  `model(inputs, labels)`.
- Labels follow Speedtronic's already-shifted contract (one next-token label per
  input position). Do not shift labels a second time.
- Register custom models with `register_model` in the same process.

## Data issues

### Text dataset shuffle warning

`TextFileTokenDataset` is an `IterableDataset`; `data.shuffle: true` warns and is
ignored. Shuffle inside the stream or use `data.token_memmap_path` with map-style
`shuffle: true` (deterministic seeded DataLoader generator).

### Worker sharding and tokenizer boundaries

Text workers shard byte ranges (newline-aligned) and tokenize only their slice.
The bundled `CharTokenizer` is safe across chunks; BPE/SentencePiece tokenizers
can split merges at chunk boundaries. Pre-tokenize with `token_memmap_path` for
fast O(1) random access and no worker tokenization.

### Missing data file / synthetic disabled

`synthetic: false` requires `text_path`, `token_memmap_path`, or a serialized
`dataset` path. Relative input paths resolve from the process working directory.
`validate --check` and `plan` verify local paths exist.

## Checkpoints and resume

### Final loss is null after resume

`max_steps` is an absolute global target; resuming at or beyond the target
performs no updates (`final_loss=None`). This is expected.

### Checkpoint files and pointer

Checkpoints are written beneath `<output_dir>/<checkpoint.directory>` as
`step_<12 digits>.pt` plus `latest.json`. Files use `0600`, directories `0700`,
and atomic replacement. Loading chooses the highest valid step, confines pointer
paths to the directory, and falls back to older checkpoints if the newest is
corrupt. `speedtronic checkpoint list/inspect` shows steps and safe metadata.

### Resume mismatch or data position

Resume skips already-consumed microbatches using persisted `data_progress` and
warns (`resume_config_mismatch`) when optimizer, precision, or model config
changed. Custom stateful IterableDatasets need their own deterministic replay;
worker RNG uses a seeded DataLoader generator.

### `latest.json` ignored / corrupt checkpoint

An invalid filename or path traversal in `latest.json` is ignored. Corrupt newest
checkpoint triggers fallback to the next valid file. If all files fail, inspect
with safe loading; do not unserialize untrusted pickles.

## DumbDiLoCo

### Role/node_id required

Enabled distributed mode needs explicit `role: master` or `worker` and a unique
path-safe `node_id` (no separators, `.`, `..`). There is no username fallback.

### Placeholder or public repository

`repo_id` placeholders (`org/run`, `your-org/your-run`) fail preflight. The master
creates a private repository and verifies privacy via `repo_info`; public repos
raise `HubPrivacyError` before publishing. Permanent auth/404/403 errors fail
closed; transient errors retry with exponential backoff and log.

### Deltas skipped

The master logs and skips:

- corrupt/unreadable safetensors;
- key/shape mismatches;
- non-finite values;
- stale `base_outer_step` (not equal to current outer step);
- duplicate `(node_id, local_step, base_outer_step)` identities;
- malformed path/header combinations.

Uploads use immutable `global/step_<n>.safetensors` and `protocol_version: 3`
metadata. `model_file` must match `global/(latest|step_<digits>).safetensors`.

### Transports

Set `distributed.transport` to `huggingface` (default), `filesystem` (shared
`repo_id` directory), `s3` (`bucket/prefix`, requires `speedtronic[s3]`), or
`custom` (inject `hub=` in Python). Relative `cache_dir`/`state_dir` resolve under
`run.output_dir`; caches are repo-scoped and private. Restart is refused while old
worker threads are alive; wait for bounded shutdown or investigate stuck network
calls.

### Local paths and private state

Coordinator state lives under `<output_dir>/<state_dir>/<node_id>/`; Hub cache
under `<output_dir>/<cache_dir>/<repo-hash>/`. Both have private permissions.
`resume` restores one bounded pending upload and the latest installed baseline.

## CLI and artifacts

### Validate does not check model/data

Use `validate --check` or `plan`. Plain `validate` is schema/type/precedence
normalization only and prints redacted config (`<redacted>` token placeholder).

### Where are results and reports?

CLI completion prints `artifacts:` with output dir, latest checkpoint, log/JSONL
paths, `report.html`, and `run_manifest.json` when present. Use
`--summary-json PATH` for a machine summary and `--quiet` to reduce console noise
while keeping files.

### Benchmarks

`speedtronic bench` runs paired seeds in temporary directories with checkpoints
disabled and logs quieted. It reports phase timings, throughput, memory, sync/
fallback events, and optional MFU with `--peak-tflops`; fixed-step loss is not a
convergence claim.

### Docs site / PDF / skill

Run docs build as documented in [Testing](./testing): prebuild regenerates
inventory, llms mirrors, and skill references. If `build_skill.py --check` or
`generate_llms.py --check` reports stale files, regenerate them. PDF validation
checks version/fingerprint/outline/tagging/links/font sizes and rejects stale or
localhost-linked exports. Skill installation uses `speedtronic skill install`.

Related: [Configuration](../reference/configuration), [Checkpoints](../reference/checkpointing), [Security and Limitations](./security-and-limitations).
