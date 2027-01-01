---
id: configuration
title: Configuration Reference
sidebar_label: Configuration
description: Every Speedtronic 3.0 configuration class and field, including defaults, strict typing, validation, path containment, aliases, redaction, and precedence.
---

# Configuration reference

Speedtronic configuration is implemented by mutable dataclasses in `speedtronic.config`. Each section validates invariants in `__post_init__`, and the aggregate validates cross-section constraints. Quoted booleans and wrong scalar types are rejected rather than coerced.

## Accepted forms

```python
from speedtronic import SpeedtronicConfig, load_config

config = SpeedtronicConfig.from_dict({...})
config = SpeedtronicConfig.from_yaml("run.yaml")
config = SpeedtronicConfig.load("run.json")
config = SpeedtronicConfig.load("name: demo\nmax_steps: 10")
config = load_config({"max_steps": 10})
```

`load()` distinguishes inline YAML/JSON from paths. YAML/JSON syntax errors are reported with line and column context. Unknown keys raise `ConfigError` with a "did you mean" suggestion when a close key exists. `load_config()` and `Config` remain compatibility aliases for `SpeedtronicConfig`.

## Root sections

```yaml
run: {}
model: {}
data: {}
optimizer: {}
scheduler: {}
precision: {}
checkpoint: {}
logging: {}
distributed: {}
shape_validation: {}
gradient_checkpointing: false
compile: false
ooo_backprop: false
ooo_streams: 4
```

## `RunConfig`

| Field | Type | Default | Meaning and validation |
|---|---|---:|---|
| `name` | `str` | `speedtronic-run` | Descriptive run name; default output directory slug is derived from it |
| `seed` | `int` | `1234` | Seeds Python, NumPy when available, PyTorch CPU, and CUDA |
| `device` | `str` | `auto` | Requested device; `auto` selects CUDA, MPS, then CPU |
| `max_steps` | `int` | `1000` | Positive absolute local optimizer-step target |
| `output_dir` | `str \| null` | derived | Defaults to `runs/<slugified run.name>`; must be non-empty when set |
| `log_every` | `int \| null` | `null` | Positive; copied to logging cadence only when logging cadence remains `1` |
| `allow_external_paths` | `bool` | `false` | Explicit opt-out from relative path containment for output/log/state/cache paths |

## `ModelConfig`

| Field | Type | Default | Meaning and validation |
|---|---|---:|---|
| `name` | `str` | `reference_transformer` | Registry key |
| `vocab_size` | `int` | `512` | Positive vocabulary size |
| `max_seq_len` | `int` | `128` | Positive reference-model context limit; mapped to `block_size` |
| `n_layer` | `int` | `4` | Positive layer count |
| `n_head` | `int` | `8` | Positive query-head count |
| `n_kv_head` | `int \| null` | `null` | Resolves to `n_head`; positive and divides `n_head` |
| `d_model` | `int` | `256` | Positive hidden width; divisible by `n_head`; head dimension must be even for RoPE |
| `d_ff` | `int \| null` | `null` | Resolves to `4 * d_model`; positive; tiny values are safe (MLP width has a floor of 1) |
| `dropout` | `float` | `0.0` | Must satisfy `0 <= dropout < 1` |
| `tie_weights` | `bool` | `true` | Reference-model embedding/output weight tying |
| `rope_base` | `float` | `10000.0` | Positive finite rotary base |
| `gradient_checkpointing` | `bool` | `false` | Synchronized with root-level flag |

These fields are reference-transformer-oriented even though the trainer itself is architecture-neutral.

## `DataConfig`

| Field | Type | Default | Meaning and validation |
|---|---|---:|---|
| `text_path` | `str \| null` | `null` | UTF-8 text file streamed in blocks and sharded by worker byte range |
| `dataset` | `str \| null` | `null` | Serializable map-style dataset loaded with `weights_only=True`; pass Dataset objects programmatically |
| `token_memmap_path` | `str \| null` | `null` | Flat pre-tokenized token file read through `numpy.memmap`; takes precedence over text/dataset/synthetic |
| `token_memmap_dtype` | `str` | `uint32` | One of `uint16`, `uint32`, `int32`, `int64` |
| `synthetic` | `bool` | `true` | Enables synthetic fallback |
| `num_tokens` | `int` | `100000` | Positive; synthetic implementation uses it as **sample count** |
| `vocab_size` | `int \| null` | `null` | Filled from model when null; explicit values must equal `model.vocab_size` |
| `block_size` | `int \| null` | `null` | Filled from `model.max_seq_len`; must be positive and `<= model.max_seq_len` |
| `micro_batch_size` | `int` | `1` | Positive loader batch size |
| `target_batch_size` | `int` | `1` | Positive, at least microbatch, and divisible by microbatch |
| `num_workers` | `int` | `0` | Non-negative DataLoader worker count |
| `prefetch_factor` | `int \| null` | `null` | Positive if explicit; defaults to 2 when workers are enabled |
| `pin_memory` | `bool \| null` | `null` | Explicit override or runtime device-derived default |
| `shuffle` | `bool` | `false` | Applied to map-style datasets with a deterministic seeded generator; iterable datasets warn and ignore |
| `drop_last` | `bool` | `true` | Drop incomplete loader batches |
| `seed` | `int \| null` | `null` | Filled from `run.seed`; seeds dataset/shuffle/worker ordering deterministically |
| `max_steps` | `int \| null` | `null` | Positive; effective target beats `run.max_steps` when set |
| `token_weighted_loss` | `bool` | `false` | Weight accumulation microbatch losses by valid non-`-100` label counts |

Derived accumulation:

```python
config.data.accumulation_steps
# target_batch_size // micro_batch_size
```

:::caution `num_tokens` naming

For synthetic data, `num_tokens=256` creates 256 samples, each containing `block_size` input tokens and one next-token target. Small synthetic datasets (`num_samples * (block_size + 1) <= 1,000,000`) are materialized once for faster repeated epochs.

:::

## `OptimizerConfig`

| Field | Type | Default | Meaning and validation |
|---|---|---:|---|
| `name` | `str` | `adamw` | `adamw` or `muon` |
| `lr` | `float` | `0.0003` | Positive base learning rate; used when branch-specific values are unset |
| `betas` | `tuple[float, float]` | `(0.9, 0.95)` | Exactly two values in `[0, 1)` |
| `eps` | `float` | `1e-8` | Positive Adam epsilon |
| `weight_decay` | `float` | `0.1` | Non-negative |
| `fused` | `bool \| null` | `null` | Auto-probe, force, or disable fused AdamW |
| `grad_clip` | `float \| null` | `null` | Positive global gradient-norm limit |
| `muon_plus` | `bool` | `false` | Muon+ post-orthogonalization normalization (requires `name: muon`) |
| `cautious` | `bool` | `false` | Canonical cautious updates for either base optimizer |
| `muon_lr` | `float \| null` | `null` | Positive; defaults to `lr` |
| `adamw_lr` | `float \| null` | `null` | Positive; defaults to `lr` |
| `muon_momentum` | `float` | `0.95` | Muon momentum in `[0, 1)` |
| `muon_ns_steps` | `int` | `5` | Positive Newton–Schulz iterations |
| `muon_norm_eps` | `float` | `1e-8` | Positive Muon+ normalization epsilon |
| `muon_eps` | `float` | `1e-7` | Positive Newton–Schulz normalization epsilon |
| `finite_check` | `bool` | `false` | Opt-in skip+log for non-finite loss/gradient steps |
| `compile_newton_schulz` | `bool` | `false` | Attempt `torch.compile` around batched Newton–Schulz |

Plain `adamw` owns every trainable parameter (deduplicated). With `name: muon`, hidden 2-D `nn.Linear` matrices route to Muon while embeddings, heads, normalization weights, biases, and other tensors remain on AdamW. Muon calls `newton_schulz` once per unique flattened parameter shape (batched). `muon_plus` is valid only with `name: muon`. Cautious AdamW/Muon/hybrid updates run natively with active-mask rescaling and unconditional decoupled weight decay; arbitrary base optimizers use the `CautiousOptimizer` snapshot fallback, which disables fused paths. Finite checks, when enabled, skip the update, emit `optimizer_step_skipped`, and abort after 10 consecutive skips.

## `SchedulerConfig`

| Field | Type | Default | Meaning and validation |
|---|---|---:|---|
| `name` | `str` | `cosine` | `cosine` or `constant` |
| `warmup_steps` | `int` | `100` | Non-negative optimizer-step warmup |
| `max_steps` | `int \| null` | `null` | Positive when set; defaults to the effective run/data target |
| `min_lr_ratio` | `float` | `0.1` | Cosine floor in `[0, 1]`; ignored by constant schedule |

The warmup factor is `(step + 1) / warmup_steps`, floored at `1e-8`. The cosine factor clamps progress to `[0, 1]`. An explicitly supplied horizon (including `1000`) is preserved. `data.max_steps` beats `run.max_steps` when set. CLI `--max-steps` overrides both run and scheduler targets.

## `PrecisionConfig`

| Field | Type | Default | Meaning and validation |
|---|---|---:|---|
| `mode` | `str` | `auto` | `auto`, `bf16`, `fp16`, or `fp32` |
| `dtype` | `str \| null` | `null` | `bf16`, `fp16`, or `fp32`; affects resolution only when mode is `auto` |

A string section is accepted as shorthand:

```yaml
precision: bf16
```

Explicit unsupported modes (for example FP16 on CPU or MPS) fall back with a `RuntimeWarning` and populate `PrecisionPlan.fallback_reason`; the fallback appears in logs and `speedtronic plan`.

## `CheckpointConfig`

| Field | Type | Default | Meaning and validation |
|---|---|---:|---|
| `enabled` | `bool` | `true` | Enable interval saves from the trainer |
| `directory` | `str` | `checkpoints` | Relative path under `run.output_dir` unless external paths are explicitly allowed |
| `every_steps` | `int` | `500` | Positive global-step interval |
| `keep_last` | `int \| null` | `3` | Positive retained count or `null` for unlimited; zero is rejected |
| `resume` | `bool` | `false` | Request local checkpoint loading during runtime construction |

Saving happens at exact interval boundaries, and the trainer forces one final checkpoint after a successful fit when the final step falls off interval.

## `LoggingConfig`

| Field | Type | Default | Meaning and validation |
|---|---|---:|---|
| `level` | `str` | `INFO` | Uppercased; unknown names map to INFO in the logger |
| `file` | `str \| null` | `null` | Optional text log tee; relative to `run.output_dir` |
| `every_steps` | `int` | `1` | Positive cadence for `train_step` text, JSONL, CSV, and hook delivery |
| `json_file` | `str \| null` | `null` | Optional JSONL log; relative to `run.output_dir` |
| `csv_file` | `str \| null` | `null` | Optional CSV event log; relative to `run.output_dir` |
| `metric_history_limit` | `int` | `1000` | Positive cap on `TrainResult.metrics`; full history remains in files/hooks |
| `tensorboard_dir` | `str \| null` | `null` | Enables TensorBoard hooks (`speedtronic[logging]`) with an output-relative dir |
| `wandb_project` | `str \| null` | `null` | Enables W&B hook; requires `speedtronic[logging]` |
| `wandb_run_name` / `wandb_mode` | `str \| null` | `null` | Optional W&B run options |
| `mlflow_experiment` | `str \| null` | `null` | Enables MLflow hook if `mlflow` is installed |
| `mlflow_tracking_uri` | `str \| null` | `null` | Optional MLflow tracking URI |
| `run_report` | `bool` | `true` | Write `run_manifest.json` and offline `report.html` at run end |

`logging.file` tees console output rather than replacing stdout. JSONL keeps one open handle and flushes each event. Hook `finish()`/`close()` methods run at logger close. There is no YAML `hooks` field; custom hooks are programmatic.

## `DistributedConfig`

| Field | Type | Default | Meaning and validation |
|---|---|---:|---|
| `enabled` | `bool` | `false` | Construct `DumbDiLoCoCoordinator` |
| `transport` | `str` | `huggingface` | `huggingface`, `filesystem`, `s3`, or `custom` |
| `mode` | `str` | `dumb_diloco` | `dumb_diloco` or disabled `single` |
| `role` | `str` | `single` | `single`, `master`, or `worker`; enabled runs require explicit `master` or `worker` |
| `node_id` | `str \| null` | `null` | Required when enabled; path-safe unique ID (no separators, `.`, or `..`) |
| `collaborators` | `list[str]` | `[]` | Master attempts write grants where the installed Hub SDK supports it |
| `inner_steps` | `int` | `500` | Positive local steps between uploads |
| `poll_interval` | `float` | `60.0` | Positive worker/master polling interval |
| `outer_lr` | `float` | `0.7` | Positive Nesterov outer learning rate |
| `outer_momentum` | `float` | `0.9` | Value in `[0, 1)` |
| `repo_id` | `str \| null` | `null` | Required for enabled mode: Hub repo, filesystem path, S3 `bucket/prefix`, or custom key |
| `s3_region` / `s3_endpoint_url` | `str \| null` | `null` | Optional S3 client settings (`speedtronic[s3]`) |
| `token` | `str \| null` | `null` | Optional Hub token; excluded from `repr()`/`asdict()`, redacted by serialization, prefer SDK env auth |
| `cache_dir` | `str` | `.speedtronic/hub` | Repo-scoped cache under `run.output_dir` |
| `state_dir` | `str` | `.speedtronic/diloco` | Node state under `run.output_dir`, then `/<node_id>` |
| `retry_initial` / `retry_max` | `float` | `1.0` / `60.0` | Positive exponential retry bounds |
| `retry_attempts` | `int` | `6` | Positive total attempts per Hub operation; permanent errors stop immediately |
| `reset_inner_optimizer` | `bool` | `true` | Clear optimizer state after a global install |
| `async_delta_upload` / `async_global_poll` | `bool` | `true` | Non-blocking I/O lanes |
| `delta_quantization` | `str` | `none` | Optional delta upload cast: `none`, `fp16`, or `bf16` |
| `delta_upload_queue_size` | `int` | `1` | Must be 1 |
| `delta_upload_overflow` | `str` | `skip` | Must be `skip`; overflow logs/skips instead of blocking |
| `delta_upload_shutdown_timeout` | `float` | `5.0` | Positive bounded thread join timeout |

Enabling distributed mode requires explicit `role` and `node_id`; there is no username or master-by-default fallback. `custom` transport requires injecting `hub=` into `DumbDiLoCoCoordinator`. Protocol metadata is versioned (`protocol_version: 3`), globals are published at immutable `global/step_<outer_step>.safetensors` paths, and the manifest includes a processed-ledger SHA-256 digest.

## Root booleans

```yaml
gradient_checkpointing: true
compile: true
```

`compile` also accepts:

```yaml
compile:
  enabled: true
```

Root flags must be real YAML booleans; quoted strings such as `"false"` are rejected. `ooo_streams` must be an integer in `1–8`.

## Aggregate normalization

`SpeedtronicConfig.__post_init__` and `validate()` perform:

1. Strict type validation for every section and root flag.
2. Derived defaults: `data.block_size`, `data.vocab_size`, `data.seed`, `run.output_dir`, `logging.every_steps` from `run.log_every`, and scheduler horizon when unset.
3. Cross-section checks: `data.block_size <= model.max_seq_len`, `data.vocab_size == model.vocab_size`, positive run target.
4. Path containment validation for `checkpoint.directory`, `logging.file`, `logging.json_file`, `logging.tensorboard_dir`, `logging.csv_file`, `distributed.cache_dir`, and `distributed.state_dir` unless `run.allow_external_paths` is true: absolute paths and `..` segments are rejected.
5. Synchronization of root and model `gradient_checkpointing` flags.
6. Distributed validation of explicit role/node ID and repo ID when enabled.

## Top-level aliases

These keys are moved into `run` before schema validation:

```yaml
name: demo
seed: 42
device: cpu
max_steps: 100
output_dir: runs/demo
log_every: 10
```

If both a top-level alias and a nested `run` field exist with conflicting values, parsing fails; identical duplicates are accepted. `optimizer: muon` string shorthand and root `muon_plus` / `cautious` flags are normalized into `OptimizerConfig` with conflict rejection. Compatibility aliases `hub:` and `diloco:` are accepted only when `distributed` is absent.

## Serialization and redaction

```python
redacted = config.to_dict()
yaml_text = config.to_yaml()
secret = config.to_dict(redact_secrets=False)
path = config.save("run.yaml")
```

`to_dict()` and `to_yaml()` redact `distributed.token` by default (`<redacted>` when set). The token is an excluded init-only field: it never appears in `repr(config)` or `dataclasses.asdict(config)`. `save()` writes `distributed.token: null` (never the secret or a placeholder token) so the saved file can be reloaded safely. Checkpoints scrub secrets from saved config copies, including legacy config objects that reject `redact_secrets`.

## Path semantics

| Setting | Relative-path base |
|---|---|
| `checkpoint.directory` | `run.output_dir` |
| `distributed.state_dir` | `run.output_dir`, then `node_id` |
| `distributed.cache_dir` | `run.output_dir` |
| `logging.file` | `run.output_dir` |
| `logging.json_file` | `run.output_dir` |
| `logging.tensorboard_dir` | `run.output_dir` |
| `logging.csv_file` | `run.output_dir` |
| `data.text_path` / `data.token_memmap_path` | Process working directory (input paths are not restricted) |
| serialized `data.dataset` | Process working directory |

Directories and sensitive files are created owner-only (`0700` dirs, `0600` files). Set `run.allow_external_paths: true` to intentionally allow absolute or `..` output paths.

## Optimization and systems fields

```yaml
optimizer: muon
muon_plus: true
cautious: true

shape_validation:
  enabled: true
  alignment: auto
  check_batch: true
  check_sequence: true
  check_model: true
  check_vocab: false
  warn_on_cpu: false

ooo_backprop: false
ooo_streams: 4

distributed:
  async_delta_upload: true
  delta_upload_queue_size: 1
  delta_upload_overflow: skip
  delta_upload_shutdown_timeout: 5.0
  async_global_poll: true
```

The canonical optimizer mapping is:

```yaml
optimizer:
  name: muon          # adamw or muon
  lr: 0.0003
  muon_lr: null       # defaults to lr
  adamw_lr: null      # defaults to lr
  muon_plus: false
  cautious: false
  muon_momentum: 0.95
  muon_ns_steps: 5
  muon_norm_eps: 0.00000001
  muon_eps: 0.0000001
  finite_check: false
  compile_newton_schulz: false
```

`ooo_streams` is constrained to 1–8. Shape warnings are non-fatal. See the
[optimizer page](../v2/optimizers), [scheduling](../v2/scheduling), and
[shape validation](../v2/shape-validation) pages. Queue size is intentionally one; an occupied upload slot causes the next boundary to skip and log rather than block the inner loop. Set both async flags to `false` for synchronous transport.

## Complete example

```yaml
run:
  name: local
  seed: 1234
  device: cpu
  max_steps: 4
  output_dir: runs/local

model:
  name: reference_transformer
  vocab_size: 128
  max_seq_len: 32
  n_layer: 2
  n_head: 4
  n_kv_head: 2
  d_model: 64
  d_ff: 128

data:
  synthetic: true
  num_tokens: 32
  block_size: 32
  micro_batch_size: 1
  target_batch_size: 2
  num_workers: 0
  token_weighted_loss: false

optimizer:
  lr: 0.0003
  weight_decay: 0.01
  finite_check: false

scheduler:
  name: cosine
  warmup_steps: 1
  max_steps: 4

precision:
  mode: fp32

checkpoint:
  enabled: true
  directory: checkpoints
  every_steps: 2
  keep_last: 2

logging:
  level: INFO
  every_steps: 1
  metric_history_limit: 1000
  csv_file: logs/events.csv
  run_report: true
```

For loader and model implementation details, continue to [Data](./data) and [Reference model](./reference-model). For execution, see [Runtime and Trainer](./runtime-and-trainer).
