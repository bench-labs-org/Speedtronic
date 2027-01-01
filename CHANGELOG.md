# Changelog

All notable Speedtronic changes are documented here. The project follows
[Semantic Versioning](https://semver.org/).

## 3.0.0 - 2027-01-01

### Fixed

- Plain `optimizer.name: adamw` owns every trainable parameter (deduplicated)
  instead of dropping Muon-eligible matrices; hybrid routing remains confined to
  `muon` mode.
- Configuration parsing rejects quoted booleans and all wrong scalar types with
  path-qualified errors, rejects conflicting top-level/nested run aliases, keeps
  explicit scheduler horizons (including `1000`), validates dimensions/vocab/
  `rope_base`/head parity early, derives default `runs/<name>` output directories,
  and rejects relative output-path traversal unless `run.allow_external_paths` is
  true.
- Trainer rejects raw 3-D logits when compatible labels are absent; optional
  token-weighted accumulation weights padded microbatches by valid non-`-100`
  label counts; optional finite checks skip+log non-finite losses/gradients and
  abort after repeated skips.
- DumbDiLoCo requires explicit role and path-safe node IDs, fails closed on
  permanent Hub/privacy errors, guards worker restart races with generation-owned
  state and unique temps, uploads boundary deltas before installing candidates,
  advances baselines only on global installs, rejects stale/duplicate/non-finite/
  shape-mismatched deltas, publishes immutable global weights before committing
  state, scopes caches per repository, and persists one bounded pending upload.
- Muon and AdamW have separate learning-rate controls; cautious updates use
  canonical active-mask rescaling with unconditional decoupled weight decay and
  run natively for AdamW/Muon/hybrid (snapshot fallback for arbitrary bases);
  `col_row` normalization is correct and Muon momentum reloads as FP32.
- Local checkpoints, master state, and serialized datasets use
  `weights_only=True` (torch>=2.6), `latest.json` paths are pattern-validated and
  directory-confined, loading selects the highest valid step and falls back from
  corrupt files, and `keep_last=0` is rejected.
- Resume skips persisted microbatch progress against the seeded DataLoader
  generator, warns on changed optimizer/precision/model config, and reuses
  safe/logged retry classification for Hub calls.
- Text dataset workers shard by byte range instead of tokenizing the whole file;
  map-style shuffling and worker base seeds use deterministic generators; padded
  collation uses a direct stack fast path and unpadded batches skip masks.
- PDF export rewrites links internally/to public URLs, adds bookmarks, tagged
  structure, language/metadata, cover logo, quick-reference and large-print
  variants, readable diagrams/print CSS, docs fingerprints, and versioned copies;
  Agent Skill references are generated with per-file link and drift checks.
- Config path containment/permissions (`0700` dirs, `0600` files), token
  exclusion from `repr`/`asdict`, redaction by default in `to_dict`/`to_yaml`,
  `token: null` in saved configs, recursive checkpoint secret scrubbing, Hub
  remote/cache path validation, and direct Hub file-existence checks.
- Metrics tee console+file, keep JSONL handles open, filter cadence before memory
  probes, bound `TrainResult.metrics`, emit progress/ETA and clean warnings, and
  close hooks idempotently.
- Stale documentation, PDF, template, and CLI error-handling behavior reconciled
  with code behavior.

### Added

- Pluggable DumbDiLoCo transports: Hugging Face Hub (default), shared
  filesystem, optional S3 (`speedtronic[s3]`), and custom injected `SyncTransport`.
- Protocol version 3 metadata, immutable `global/step_<n>.safetensors` global
  files, processed-ledger count/SHA-256 digest in metadata, and optional
  `distributed.delta_quantization` (`fp16`/`bf16`) delta upload casting.
- Pre-tokenized memory-mapped token datasets (`data.token_memmap_path`/dtype)
  with O(1) random access and seeded shuffle support.
- Batched Newton–Schulz orthogonalization (one call per shape batch) with optional
  `optimizer.compile_newton_schulz` and cached CUDA BF16/fused-AdamW probes.
- CLI suite: `init` bundled templates, strict `validate --check`, `plan`,
  `doctor`, paired `bench` with phase/sync/memory/fallback telemetry and optional
  MFU, `checkpoint list/inspect`, JSON Schema export, `skill install/path`,
  `--version`, stdin configs, `--set` overrides, `--quiet`, `--log-every`, `--summary-json`, `--csv-log`, `--tensorboard-dir`, `--wandb-project/mode`, and checked-in JSON Schema.
- Bundled training-operator Agent Skill mirror in the wheel with helper scripts
  (`validate_config.py`, `scaffold_config.py`), install targets `.agents/skills`
  and `.claude/skills`, generated 16-reference layout, and validation tests.
- Offline `run_manifest.json` + self-contained `report.html` with inline
  accessible loss chart and phase timings; CSV, W&B, TensorBoard, and MLflow
  tracker configuration/lifecycle; dependency-free CSV hook.
- `llms.txt`, per-page Markdown mirrors, versioned mirror snapshots, versioned
  PDF URLs, large-print PDF, and SHA-256 release artifact bundles.
- Added `py.typed`, mypy configuration/CI gate, coverage gate (70%), pytest
  timeout/randomized order/strict markers, thread-leak checks,
  resume-equivalence tests, deterministic fake clock/retry tests, and CUDA-marked
  smoke tests.
- `speedtronic[s3]`, `speedtronic[docs]`, and `speedtronic[logging]` extras;
  separate optional tracker tooling; docs/PDF extras no longer pulled by `dev`.

### Changed

- Requires Python >=3.11 and PyTorch >=2.6; huggingface-hub floor raised to
  >=1.26; CI matrix covers 3.11-3.13 plus macOS/Windows jobs with current action
  majors, Node 24, docs build gates, and clean-wheel installation smoke tests.
- Version is canonical in `src/speedtronic/_version.py` and consumed dynamically;
  docs/package/skill/PDF/CHANGELOG/versioned mirrors are synchronized by CI.
- Added a PyPI Trusted Publishing release workflow (`publish.yml`, OIDC,
  environment `pypi`) so future releases do not require stored API tokens.
- Logging/checkpoint/distributed state and cache paths resolve under
  `run.output_dir` by default; relative paths without `..` are enforced.
- README quickstart/PDF/skill/Python/CLI sections reorganized; `speedtronic init`
  templates ship inside the wheel and source checkout.
- DumbDiLoCo metadata defaults to immutable versioned global paths while still
  reading legacy `global/latest.safetensors` metadata.

## 2.0.0 - 2026-09-25

### Added

- **Hybrid Muon optimizer** with pure-PyTorch Newton–Schulz orthogonalization.
  Hidden 2-D linear/attention/MLP matrices route to Muon; embeddings, heads,
  normalization parameters, biases, and other tensors remain on AdamW.
- **Muon+** post-orthogonalization normalization, enabled with
  `optimizer.muon_plus: true`.
- **Cautious optimizer wrapper**, enabled with `optimizer.cautious: true`,
  compatible with AdamW and Muon.
- **Conservative CUDA stream scheduling** for opt-in out-of-order backprop,
  with dependency events and sequential CPU/MPS fallback. Configure with
  `ooo_backprop: true`.
- **Startup shape-efficiency validation** with hardware/dtype-aware,
  non-fatal warnings and nearby alignment suggestions.
- **Non-blocking DumbDiLoCo delta dispatch** by default, with bounded queue
  size, skip-and-log overflow behavior, asynchronous global polling, and
  bounded shutdown.
- New `optimizers.py`, `shapes.py`, and `scheduling.py` modules.
- New CPU and fake-Hub tests covering the v2 optimizer, systems, and
  asynchronous distributed paths.

### Changed

- The distribution is now version `2.0.0`.
- The reference model's causal loss consumes the already-shifted labels emitted
  by Speedtronic datasets, avoiding a double target shift.
- Runtime builds the model on the resolved device before optimizer creation,
  making fused-AdamW probing consistent with actual parameter placement.
- Trainer explicitly sets `model.train()` before fitting.
- Configuration validation keeps the default scheduler horizon synchronized
  with a shorter explicit `run.max_steps` target.
- `speedtronic validate` redacts distributed tokens in printed output.
- Metric emission is serialized for safe asynchronous event handling.
- DumbDiLoCo defaults to asynchronous delta upload and global polling; the
  synchronous path remains available with `async_delta_upload: false` and
  `async_global_poll: false`.

### Documentation decisions

- Muon may change the selected solution's simplicity bias as well as its
  convergence speed; it is not a guaranteed free lunch.
- Ahead-of-time kernel scheduling is treated as **subsumed/deferred** for this
  release. `torch.compile` and Inductor already perform graph capture and
  kernel scheduling; Speedtronic does not add a duplicate private-API flag.
- Sophia, mixture-of-experts layers, FP8 training, and multi-GPU
  pipeline/tensor parallelism remain deferred or out of scope.

## 0.1.0 - 2026-09-25

- Initial public PyPI release of the configuration-driven PyTorch training
  engine, reference transformer, checkpoints, metrics, and DumbDiLoCo.
