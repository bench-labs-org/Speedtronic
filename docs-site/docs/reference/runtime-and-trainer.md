---
id: runtime-and-trainer
title: Runtime and Trainer API
sidebar_label: Runtime & Trainer
description: Public composition helpers, Trainer lifecycle, model contracts, accumulation, feature fallback, resume, and metrics.
---

# Runtime and Trainer API

## Runtime functions

### `seed_everything(seed: int) -> None`

Seeds:

- Python `random`;
- `PYTHONHASHSEED` in the current process environment;
- NumPy if it can be imported;
- PyTorch CPU;
- all CUDA devices when CUDA is available.

NumPy failures are ignored.

### `build_optimizer(model, config, device) -> torch.optim.Optimizer`

Builds the configured optimizer: plain AdamW, hybrid Muon/AdamW routing, or either wrapped with cautious update masking. AdamW owns every trainable parameter in `adamw` mode; Muon mode routes hidden 2-D linear matrices to Muon and leaves embeddings, heads, normalization weights, and biases on AdamW.

When `optimizer.fused` is null, `supports_fused_adamw(device)` probes CUDA. A forced fused value is also attempted. `TypeError`, `RuntimeError`, `ValueError`, or `NotImplementedError` during construction falls back to ordinary AdamW. Cautious mode disables fused construction so the base update can be observed.

### `build_scheduler(optimizer, config) -> LambdaLR`

Creates warmup and either cosine or constant decay:

```text
warmup: max(1e-8, (step + 1) / warmup_steps)
constant: 1.0
cosine: min_ratio + (1 - min_ratio) * 0.5 * (1 + cos(pi * progress))
```

The scheduler advances once per global optimizer update, not per microbatch.

### `build_hooks(logging_config, base_dir=None)`

Builds configured tracker adapters (`CsvHook`, `TensorboardHook`, `WandbHook`,
`MlflowHook`) lazily; optional packages are imported only when configured.

### `build_logger(config, base_dir=None) -> MetricLogger`

Resolves `logging.file`, `json_file`, and `csv_file` under `base_dir` (the run
output directory) unless absolute paths are explicitly allowed, maps logging
levels/cadence, and attaches configured hooks. Console output remains enabled
while files are tees.

### `build_runtime(...)`

```python
build_runtime(
    config: SpeedtronicConfig | dict[str, Any],
    *,
    resume: bool = False,
    device: str | torch.device | None = None,
    max_steps: int | None = None,
) -> tuple[Trainer, CheckpointManager]
```

The function validates, seeds, resolves hardware, and constructs every local component. If distributed mode is enabled, it also creates `DumbDiLoCoCoordinator`.

Effective target precedence:

```text
explicit build_runtime(max_steps=...)
→ data.max_steps
→ run.max_steps
```

The expression is implemented as `max_steps if provided else (data.max_steps or run.max_steps)`; explicit `max_steps` overrides both run and scheduler horizons. Output, checkpoint, logging, state, and cache paths are resolved under `run.output_dir`. Resume lookup happens after the trainer is created; a missing checkpoint is a warning, not an error.

### `train_from_config(...) -> TrainResult`

Builds the runtime and immediately calls `Trainer.fit()`.

Aliases:

```python
run = train_from_config
train = train_from_config
```

## `SyncCoordinator`

```python
@runtime_checkable
class SyncCoordinator(Protocol):
    def start(self) -> None: ...
    def after_optimizer_step(self, model: Any, step: int) -> bool | None: ...
    def stop(self) -> None: ...
    def state_dict(self) -> dict[str, Any] | None: ...
    def load_state_dict(self, state: dict[str, Any]) -> None: ...
```

`after_optimizer_step()` may return true to request inner optimizer state reset. DumbDiLoCo returns true after a successful upload **or** global installation.

## `TrainResult`

```python
@dataclass
class TrainResult:
    steps: int
    samples: int
    tokens: int
    final_loss: float | None
    elapsed_s: float
    metrics: list[dict[str, Any]]
    forward_time_s: float = 0.0
    backward_optim_time_s: float = 0.0
    sync_time_s: float = 0.0
    checkpoint_time_s: float = 0.0
```

| Field | Meaning |
|---|---|
| `steps` | Final absolute global step, including resumed state |
| `samples` | Cumulative sample counter |
| `tokens` | Cumulative token counter |
| `final_loss` | Mean final-update loss for this invocation, or null when no update ran |
| `elapsed_s` | Duration of this invocation |
| `metrics` | Recent metric records bounded by `logging.metric_history_limit` |
| timing fields | Accumulated forward, backward+optimizer, coordinator sync, and checkpoint time |

`metrics` is bounded by `logging.metric_history_limit` (default 1000); complete
history remains available via text/JSONL/CSV logs and hooks. `train_from_config`
and runtime CLI runs close the logger and write `run_manifest.json` plus an
offline `report.html` when `logging.run_report` is true.

## `Trainer`

```python
Trainer(
    model,
    optimizer,
    dataloader,
    *,
    device,
    config=None,
    scheduler=None,
    precision=None,
    logger=None,
    checkpoint_manager=None,
    coordinator=None,
    max_steps=None,
    start_step=0,
    shape_report=None,
)
```

The constructor:

- converts a dictionary config;
- stores the model/optimizer/loader/device;
- creates a default logger;
- resolves a precision plan when omitted;
- establishes cumulative counters and an initial DataLoader generator snapshot;
- configures gradient checkpointing, OOO scheduling, and optional compilation.

Compatibility aliases:

```python
TrainingEngine = Trainer
SpeedtronicTrainer = Trainer
```

## Batch movement and counting

`_move_batch()` recursively transfers tensors in dictionaries, tuples, and lists to the selected device with `non_blocking=True`.

`_batch_size_and_tokens()` chooses:

- dictionary `input_ids`, then `inputs`; or
- the first tuple/list field.

For a multi-dimensional dictionary input with `attention_mask`, tokens equal the mask sum. Unsupported values report one sample and one token.

## Loss resolution

### Mapping output

- `{"loss": tensor}` uses the loss directly.
- `{"logits": 3d_tensor}` without loss triggers trainer-side causal cross-entropy.

### Tensor output

A scalar/non-3-D tensor is a direct loss. A bare 3-D tensor is accepted only as
causal logits when compatible labels are present in the batch; otherwise the
trainer raises a clear `ValueError` instead of treating logits as a loss.

### Tuple/list output

- A scalar first tensor is a direct loss.
- A 3-D first tensor is treated as causal logits when labels have compatible shapes.

### Inferred causal loss

For logits `(B, T, V)`:

- same-length labels are treated as already next-token aligned and use the full
  logit row;
- logits are truncated to `logits[:, :-1]` only for `(B, T-1)` labels;
- `-100` is ignored;
- all-ignored labels produce a differentiable zero tied to the logits.

The bundled datasets and the bundled model share this one-label-per-position
contract, so the first target is not skipped.

## Accumulation and optimization

For `K = accumulation_steps`:

1. Run each of K microbatches.
2. Mean any non-scalar loss.
3. Backpropagate `loss / K` immediately.
4. On the final microbatch, optionally unscale and clip.
5. Perform one optimizer update.
6. Clear gradients with `set_to_none=True`.

The reported loss is the arithmetic mean of the K unscaled microbatch losses by
default. With `data.token_weighted_loss: true`, microbatches are staged for the
step and each loss gradient is scaled by its valid non-`-100` label count divided
by the total valid label count for that accumulation group; reported loss is the
same token-weighted mean.

With `optimizer.finite_check: true`, non-finite microbatch losses skip the step
(`non_finite_loss`) and post-backward non-finite gradients skip the optimizer
step (`non_finite_gradient`); the trainer emits `optimizer_step_skipped`, leaves
the global step unchanged, and aborts after 10 consecutive skips. This check is
opt-in because it intentionally performs host synchronization.

## Feature setup

### Gradient checkpointing

If enabled, the trainer calls:

```python
model.set_gradient_checkpointing(True)
```

A missing hook, attribute error, or any hook exception logs a warning and continues.

### Compilation

`torch.compile` construction failure leaves the eager model active. Any exception from a compiled forward disables compilation and reruns that batch eagerly. The fallback is broad: it can hide a non-compilation model exception if eager execution succeeds.

## Global-step lifecycle

```mermaid
flowchart TD
  accTitle: Global step lifecycle
  accDescr: fit resolves a target step and creates the scaler, runs one full accumulation group, increments the global step and scheduler, invokes the coordinator callback, emits metrics, and checks whether to checkpoint. It repeats until the target is reached, then stops the coordinator and returns.
  A["Resolve target + create scaler"] --> B["Accumulation group: K microbatches"]
  B --> C["Optimizer step + scheduler"]
  C --> D["Coordinator callback + metric"]
  D --> E{"Checkpoint interval?"}
  E -->|yes| F["Atomic checkpoint"]
  E -->|no| G{"More steps?"}
  F --> G
  G -->|yes| B
  G -->|no| H["Stop coordinator and return"]
```

The target is `max(self.step, requested_target)`. `fit()` always calls coordinator `stop()` in `finally`, even on failure.

## `fit(max_steps=None) -> TrainResult`

1. Validate positive target and snapshot generator initial state.
2. Move model to device and select original/compiled model.
3. Create a new `GradScaler` and restore deferred scaler state.
4. Zero gradients, capture timing/counters, rewind loader and skip persisted
   microbatch progress, then wrap in `infinite_batches`.
5. Start coordinator if needed and apply deferred coordinator state.
6. Emit `train_start`; run complete global steps with optional finite/token
   weighted handling and phase timing.
7. Stop/dispose resources in `finally`, force a final checkpoint when step > 0.
8. Write offline report/manifest (when enabled) and emit `train_end`.

`Trainer.train` is an alias for `fit`.

## Resume

`Trainer.resume(state)` immediately restores:

- model state;
- optimizer state;
- scheduler state;
- global step/sample/token counters and persisted data progress;
- RNG state.

Scaler and coordinator state are staged for `fit()`; v2 coordinators apply
prepared baseline state during startup before any remote refresh. Saved config
sections are compared against the current config for `optimizer`, `precision`,
and `model`; differences log a warning and emit `resume_config_mismatch`.

## Per-step metrics

| Key | Meaning |
|---|---|
| `step` / `target_step` | Cumulative step and resolved target |
| `progress` / `eta_s` | Fraction of target and estimated remaining seconds |
| `loss` | Mean (or token-weighted) microbatch loss |
| `lr` | First parameter-group LR after scheduler advancement |
| `steps_per_sec` / `samples_per_sec` / `tokens_per_sec` | Invocation-local rates |
| `samples` / `tokens` | Cumulative counters |
| `micro_batches` | Microbatches in this update |

The reported LR is one scheduler position ahead of the LR that produced the just-completed update.

## v2 integration

`build_runtime()` resolves precision, validates startup shapes, builds AdamW or hybrid Muon, and passes a resolved `PrecisionPlan` to the trainer. The trainer starts the opt-in conservative CUDA stage scheduler when `ooo_backprop` is enabled and removes its hooks when the fit ends.

See [v2 optimizers](../v2/optimizers), [out-of-order backprop](../v2/scheduling), and [shape validation](../v2/shape-validation).

## Important caveats


- A `GradScaler` may skip an overflowing optimizer update; the trainer emits an
  event and keeps the global step unchanged for that attempt.
- The trainer explicitly switches the model to `train()` mode before fitting.
- `fit()` creates a new scaler each invocation.
- A stopped v2 coordinator resets its started flag; a later `fit()` can start fresh background lanes subject to bounded shutdown and live-thread guards.
- A compile runtime failure reruns the same batch eagerly, which can duplicate side effects.
- Per-microbatch loss values remain on device; the final mean is synchronized when the step metric is computed (token-weighted mode and finite checks add intentional host synchronization).

The [generated source inventory](./generated-source-inventory) lists all private methods and exact AST-derived signatures.
