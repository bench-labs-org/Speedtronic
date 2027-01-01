---
id: security-and-limitations
title: Security and Limitations
sidebar_label: Security & Limits
description: Trust boundaries, safe loading, secret handling, path containment, Hub writer risks, tested scope, and known limitations in Speedtronic 3.0.0.
---

# Security and limitations

## Security boundaries

### Safe local loading

Trainer/local checkpoints, serialized `data.dataset` files, and master
`outer_state.pt` use `torch.load(..., weights_only=True)` through
`safe_torch_load`, and Speedtronic requires PyTorch >= 2.6 (which also covers
the historical weights_only bypass advisory). Arbitrary pickle payloads are
rejected. Files still require care against resource exhaustion: malformed or
huge tensors can consume memory. Custom `Dataset` classes cannot be serialized
into `data.dataset`; pass them programmatically.

Checklist files, `latest.json` pointers, and checkpoint/config output files are
created with owner-only modes (`0700` dirs, `0600` files) using exclusive random
temp files and atomic replacement. Checkpoint load picks the highest valid
`step_<digits>.pt` file and falls back to older valid checkpoints if the newest
file is corrupt.

### Secret handling

- `distributed.token` is excluded from dataclass `repr()` and
  `dataclasses.asdict()`.
- `config.to_dict()` and `config.to_yaml()` redact by default (`<redacted>`
  placeholder when a token is configured). Pass `redact_secrets=False` only for
  explicit internal use.
- `config.save()` writes `token: null` instead of a secret or placeholder, so
  reloading cannot accidentally pass the literal string `<redacted>` as a token.
- Checkpoints scrub secrets recursively from config snapshots, including legacy
  config objects that reject `redact_secrets`.
- `speedtronic validate` prints redacted output.
- Prefer Hugging Face SDK environment authentication (`HF_TOKEN` or
  `HUGGING_FACE_HUB_TOKEN`). Never place tokens in shared YAML or metric payloads.

Never inspect or print credential files during diagnostics.

### Path containment and permissions

- Run-controlled output paths (`checkpoint.directory`, `logging.file`,
  `logging.json_file`, `logging.tensorboard_dir`, `logging.csv_file`,
  `distributed.cache_dir`, `distributed.state_dir`) must be relative paths without
  `..`; they resolve under `run.output_dir`. Absolute/external paths require the
  explicit `run.allow_external_paths: true` opt-out.
- `run.output_dir` itself may be absolute (for example a mounted experiment
  directory).
- Input paths (`data.text_path`, `data.token_memmap_path`, serialized
  `data.dataset`) are intentionally read from anywhere the process can access;
  treat shared configs as trusted code-adjacent input.
- `node_id` is a required path-safe identifier (no separators, `.`, or `..`).
  `distributed.repo_id`/config validation reject malformed ids; remote paths
  reject empty paths, absolute paths, `.`/`..` segments, backslashes, NULs, and
  Windows drive prefixes.
- `model_file` metadata is restricted to `global/(latest|step_<digits>).safetensors`.
- Checkpoint `latest.json` filenames must match `step_<digits>.pt` and resolve
  inside the checkpoint directory. Hub cache destinations are resolved under the
  repo-scoped cache directory; cache directories are scoped by repository hash
  so identical repo names cannot cross-contaminate.
- Hub/system files are written with restrictive modes; explicit local paths still
  inherit the trust of their parent directory.

### Hub writer trust

DumbDiLoCo assumes a closed set of trusted repository writers. A collaborator
with write access can replace model/delta files or alter metadata. Mitigations in
3.0.0 include private-repository verification, immutable versioned global paths
(`global/step_<outer_step>.safetensors`), protocol-version validation, stale
`base_outer_step` rejection, duplicate per-node round rejection, finite delta
checks, and a ledger digest in the manifest. There is still no:

- node signature or content-addressed pinning;
- compare-and-swap on the Hub;
- Byzantine quorum or outlier rejection;
- per-delta norm clipping or contribution-size limit;
- identity verification or public/open participation mode.

A master that encounters a permanent Hub/auth/404 error fails closed instead of
continuing as a silent local-only run. Transient errors retry with exponential
backoff and are classified so permanent errors are not retried.

### DumbDiLoCo protocol and transports

- Built-in transports: `huggingface` (default), `filesystem` (shared directory),
  and optional `s3` (`speedtronic[s3]`, boto3). `custom` requires injecting a
  transport implementing `SyncTransport` into `DumbDiLoCoCoordinator(..., hub=...)`.
- Metadata carries `protocol_version` (currently 3; legacy missing versions are
  read as 2); unsupported versions fail closed.
- Global publications write new immutable step files before updating metadata;
  candidate state is committed locally only after successful publish.
- Deltas are full-model pseudo-gradients in safetensors format; optional
  `distributed.delta_quantization` (`fp16`/`bf16`) casts uploaded floating
  deltas to reduce bandwidth (outer averaging still accumulates in FP32). 3.0.0
  does not implement sharded streaming subset updates or bandwidth-adaptive
  transfer. Custom transports inherit responsibility for their own
  authentication, retry, and atomicity semantics.
- S3/filesystem/custom transports do not enforce Hugging Face repository privacy;
  configure bucket/directory permissions externally.

### Dependency and docs-site supply chain

CI uses read-only permissions, pinned action major versions, a committed npm
lockfile, and explicit Python extras (`dev`, `docs`, `logging`, `s3`, `release`).
`npm audit` still reports transitive build-tooling advisories in Docusaurus
3.10.2 (the final v3 line at time of writing); 3.0.0 updates the lockfile where
non-breaking fixes exist and limits exposure by only building static docs in CI
(no dev server is deployed). The Python runtime has no Docusaurus dependency.
PDF/website publication is static; monitor Docusaurus v4 and the remaining audit
findings before adding untrusted docs plugins or exposing a dev server.

### Denial of service

A malicious delta can use valid keys and finite but extreme values. Non-finite
deltas are rejected, but finite outliers are averaged without norm clipping or
outlier rejection. Hub operations use configurable bounded retries; there is no
explicit per-request timeout at the SDK boundary, so a stuck request can occupy a
background worker thread until daemon shutdown. Bounded join timeouts prevent
training-thread deadlocks on stop/restart.

## Known correctness and design issues

### Causal label contract

Speedtronic consumes the already-shifted labels emitted by its synthetic, text,
and memmap datasets. Custom models/datasets must follow one-next-token-label per
input position; shifting both sides skips a target. The trainer rejects a raw
3-D logits tensor when labels are missing or incompatible instead of treating it
as a scalar loss.

### Data pipeline

- `TextFileTokenDataset` shards byte ranges per worker and incrementally decodes
  UTF-8, so workers no longer tokenize the whole file; boundary-sensitive char
  tokenization can still split BPE/SentencePiece merges across chunks.
- `PreTokenizedMemmapDataset` requires a flat integer token file with the
  configured dtype; it validates block size but not token range against the model
  vocabulary at load time.
- Shuffling an `IterableDataset` stream is unsupported and emits a warning;
  map-style synthetic/memmap/serialized datasets use a deterministic seeded
  DataLoader generator.
- `data.vocab_size` must match `model.vocab_size` and `data.block_size` must not
  exceed `model.max_seq_len`; mismatches fail early.

### Resume and data position

- Checkpoints persist cumulative microbatch progress; resume rewinds the DataLoader
  generator to its initial seeded state and skips consumed microbatches.
- Custom stateful `IterableDataset`s, persistent worker internal state, and
  arbitrary callback state are not captured. Exact replay depends on deterministic
  dataset implementation and worker seeding.
- Checkpoint config changes in `optimizer`, `precision`, or `model` emit a
  warning (`resume_config_mismatch`) but still load compatible state.

### Optimizers and precision

- Cautious updates use canonical active-mask rescaling and unconditional
  decoupled weight decay. Built-in AdamW/Muon/hybrid paths update natively;
  arbitrary third-party base optimizers still use a slower per-parameter snapshot
  fallback.
- Muon batches Newton–Schulz across parameters of equal shape; optional
  `compile_newton_schulz` uses `torch.compile` with runtime fallback.
- Finite checks (`optimizer.finite_check`) are opt-in because they synchronize the
  host; they skip non-finite loss/gradient updates and abort after ten consecutive
  skips.
- Unsupported mixed precision modes warn and fall back to FP32 instead of failing;
  `plan` surfaces `fallback_reason`.
- A `GradScaler` may skip an overflowing optimizer update; the trainer emits
  `optimizer_step_skipped` with reason `grad_scaler_overflow` and leaves the step
  unchanged.
- Fused AdamW is only probed/cached on CUDA and silently falls back to ordinary
  AdamW if unavailable; cautious mode does not use fused AdamW.
- `torch.compile` failures disable compilation and rerun eagerly; this broad
  fallback can hide a genuine model exception if eager execution succeeds and can
  duplicate side effects/RNG.

### Scheduler and target semantics

- An explicit `scheduler.max_steps` (including `1000`) is preserved; an omitted
  horizon defaults to the effective target (`data.max_steps` then `run.max_steps`).
- CLI `--max-steps` overrides run, data, and scheduler targets for that invocation.
- Conflicts between top-level run aliases and nested `run.*` values are rejected;
  identical duplicates are accepted.

### Reporting and provenance

- `run_manifest.json` and `report.html` are self-contained/offline and include
  config/model/device/timing provenance, but they are not cryptographically
  signed and may include a git commit if available.
- `report.html` contains no external assets/network requests; metrics history is
  capped by `logging.metric_history_limit` while full logs remain in files/hooks.
- `speedtronic plan` is a dry-run and does not contact a remote Hub or verify
  credentials/privacy; startup performs those checks.
- `speedtronic bench` compares paired fixed-step runs by default and labels MFU as
  unavailable unless `--peak-tflops` is supplied; fixed-step loss differences are
  not proof of convergence quality.

### Docs/PDF/skill artifacts

- The committed PDF is a rendered binary; CI validates version metadata, docs
  fingerprint, links, outline, tagging, text size, and no localhost URLs, and
  rebuilds the PDF/large-print/versioned copies. Generated skill references,
  bundled skill copy, `llms.txt`, and Markdown mirrors are checked for drift.
- The Agent Skill is a training-operator guide generated from docs; it is not a
  sandbox and its helper scripts still rely on the installed `speedtronic` package
  and user-provided configs/data.
