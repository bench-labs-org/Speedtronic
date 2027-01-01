# Observability

## Metrics, Events, and Hooks

_MetricLogger, memory reporting, event payloads, cadence, JSONL/CSV output, hook lifecycle, and offline run reports._
### `TrainingHook`

```python
class TrainingHook(Protocol):
    def on_event(self, event: str, payload: dict[str, Any]) -> None: ...
```

A plain callable `(event, payload)` is also accepted. Hooks may implement
`finish()` or `close()`; `MetricLogger.close()` calls it once during shutdown.

### `memory_usage_bytes()`

Returns `torch.cuda.memory_allocated()` when CUDA is available,
`torch.mps.current_allocated_memory()` on MPS, otherwise `None`. It queries the
current default device, not an explicit trainer device.

### `MetricLogger`

```python
MetricLogger(
    level="INFO",
    file=None,
    json_file=None,
    every_steps=1,
    stream=None,
    hooks=None,
)
```

Creates one dedicated Python logger with propagation disabled. Console output is
always attached (`stream` or stdout); `file` **tees** a copy to disk instead of
replacing the console. Directories for files are created with mode `0700` and
files with mode `0600`.

#### `emit(event, payload)`

1. For `train_step`, returns immediately when `every_steps > 1` and the step is
   not divisible by it (filtering happens **before** memory queries or hook
   dispatch).
2. Copies the payload, adds `elapsed_s` when absent, and adds accelerator
   `memory_bytes` when available.
3. Writes a text log line to console and optional `file`.
4. Appends one JSON object to the single open `json_file` handle and flushes.
5. Dispatches to hooks through `hooks.dispatch_event`; exceptions are caught and
   logged without stopping training.

#### Text output

```text
2026-01-01 12:00:00 | INFO | train_step step=1 target_step=100 progress=0.01 eta_s=... loss=1.2 lr=0.0003 ...
```

#### JSONL output

Each line is a self-contained object such as:

```json
{"event":"train_step","step":1,"target_step":100,"loss":1.2,"elapsed_s":0.01}
```

Non-JSON-native values use `default=str`.

#### `close()`

Idempotently flushes/removes logger handlers, closes file and JSONL handles, and
calls each hook's `finish()` or `close()` method. Runtime/CLI paths close the
logger; long-lived programmatic loops should also call `logger.close()`.

### `CallbackList`

Fan-out adapter whose `on_event` uses the shared hook dispatcher for each
callback; it shares the same lifecycle helper as the logger.

### Event catalog

| Event | Producer | Typical payload |
|---|---|---|
| `train_start` | Trainer | start/target step, device, precision, accumulation, parameters, shape summary |
| `train_step` | Trainer | step, target_step, progress, eta_s, loss, LR, rates, counters, micro_batches |
| `checkpoint` | Trainer | step, path |
| `train_end` | Trainer | steps, elapsed_s, loss, optional report/manifest paths |
| `optimizer_step_skipped` | Trainer | step, reason (`non_finite_loss`, `non_finite_gradient`, `grad_scaler_overflow`) |
| `resume_config_mismatch` | Trainer | changed config sections |
| `compile` | Trainer | enabled flag and failure reason |
| `precision_fallback` | (plan/precision helpers) | fallback details where emitted |
| `outer_step` | Master outer loop | outer_step, deltas_found, deltas_included |
| `delta_upload_queued` | Coordinator | step, base_outer_step |
| `delta_uploaded` / `delta_upload_failed` / `delta_upload_stale` | Coordinator/uploader | step, error or generation details |
| `delta_upload_skipped` | Coordinator | step, reason |
| `global_loaded` | Coordinator | outer_step installed |
| `diloco_status` | Coordinator boundary | role, transport, node, step, upload busy, last error |
| `shape_profile` | Runtime | device, precision, alignment, warning count |
| `shape_warning` | Runtime | structured fields plus human message |
| `ooo_backprop` | Trainer | enabled, reason, streams, stage names |

### Tracker adapters

`integrations.py` provides:

- `CsvHook(path)` — dependency-free CSV with `event`, `step`, `loss`, `lr`,
  `elapsed_s`, and `payload_json` columns.
- `TensorboardHook(log_dir)` — scalar events under `<event>/<key>`; requires
  `tensorboard` (`speedtronic[logging]`).
- `WandbHook(project, name=..., mode=...)` — `wandb.log({**payload, "event": event})`;
  requires `wandb` (`speedtronic[logging]`).
- `MlflowHook(experiment_name, tracking_uri=...)` — numeric metrics per step;
  requires the optional `mlflow` package.

All adapters implement `close()` and `finish()` and are finished automatically
when the logger closes.

### Configuring trackers from YAML

```yaml
logging:
  file: logs/train.log
  json_file: logs/metrics.jsonl
  csv_file: logs/events.csv
  tensorboard_dir: tensorboard
  wandb_project: my-project
  wandb_run_name: demo
  wandb_mode: offline
  mlflow_experiment: speedtronic-demo
  metric_history_limit: 1000
  run_report: true
```

All output paths are relative to `run.output_dir` (or absolute only with
`run.allow_external_paths: true`). Optional packages load lazily when configured.

### Offline run report

When `logging.run_report` is true (default) and a checkpoint manager is present,
the trainer writes two self-contained files after fitting:

- `<output_dir>/run_manifest.json` — package/Python/torch/platform provenance,
  git commit when available, device/precision, model parameter count,
  redacted config, result counters, elapsed time, phase timings (forward,
  backward+optimizer, synchronization, checkpoints), and checkpoint path.
- `<output_dir>/report.html` — self-contained summary with an inline SVG loss
  chart (`role="img"`, `aria-label`, `<title>`), recent-step table, and config
  snapshot. It makes no network requests.

### Concurrency

`MetricLogger` serializes emission, file writes, and hook dispatch with a
per-logger lock. Hook implementations should still be thread-safe and avoid
blocking work because they run on the emitting thread. DumbDiLoCo worker threads
catch and report their errors via events instead of allowing uncaught thread
exceptions.

See [Observability Tutorial](observability.md) and [DumbDiLoCo](distributed.md).


---

## Observability

_Send Speedtronic metrics to console/files, CSV, JSONL, W&B, TensorBoard, MLflow, run reports, or custom Python hooks._
### Console and files

Every event is written to stdout. Configure `logging.file` to tee text output to
a file, `logging.json_file` for JSONL, and `logging.csv_file` for spreadsheet
friendly CSV events:

```yaml
run:
  name: demo
  max_steps: 100
  output_dir: runs/demo
logging:
  level: INFO
  file: logs/train.log
  json_file: logs/metrics.jsonl
  csv_file: logs/events.csv
  every_steps: 10
  metric_history_limit: 1000
  run_report: true
```

All output paths resolve under `run.output_dir`; absolute paths require
`run.allow_external_paths: true`. `logging.file` tees rather than replacing
stdout. JSONL keeps one open handle and flushes every event. `metric_history_limit`
bounds the in-memory `TrainResult.metrics` list; complete history remains in files
and hooks.

`speedtronic train --quiet` suppresses console info output while still writing
files and the final CLI summary; `--log-every N` overrides the metric cadence.

### Cadence and progress

`logging.every_steps` filters `train_step` events before text, JSONL, CSV, and
hook dispatch. Lifecycle, checkpoint, compile, skip, and distributed events are
not filtered. Step metrics include `step`, `target_step`, `progress`, `eta_s`,
throughput, samples/tokens, and memory when available.

### Trackers from YAML

```yaml
logging:
  tensorboard_dir: tensorboard
  wandb_project: my-project
  wandb_run_name: demo
  wandb_mode: offline
  # mlflow_experiment: speedtronic-demo
```

Install `speedtronic[logging]` for TensorBoard/W&B, and the `mlflow` package for
MLflow. `build_hooks()` constructs configured adapters; the logger calls their
`finish()`/`close()` methods at shutdown.

### Custom hooks

```python
events = []


def collect(event: str, payload: dict) -> None:
    events.append((event, dict(payload)))


trainer, _ = build_runtime(config)
trainer.logger.hooks.append(collect)
result = trainer.fit()
trainer.logger.close()
```

Class hooks may implement `on_event(event, payload)` and optional `finish()` or
`close()`. Hook exceptions are caught and logged; they do not stop training.

### Offline report card

With `logging.run_report: true`, completed runs write:

```text
runs/demo/run_manifest.json
runs/demo/report.html
```

The manifest records package/device/config provenance (secrets redacted), phase
timings, throughput, and checkpoint path. The HTML report embeds an accessible
SVG loss chart and recent-step table with no network dependencies. Inspect them
or attach them to a run review without a hosted dashboard.

### Distributed events

DumbDiLoCo emits `outer_step`, `diloco_status`, `delta_upload_*`,
`global_loaded`, and related events. Errors from background workers are surfaced
through `delta_upload_failed`/`last_error` payloads and logs rather than being
silently swallowed. Because worker threads emit concurrently, hook
implementations should be thread-safe.

### Operational recommendations

- Close loggers/hooks explicitly in long-lived processes (runtime CLI closes
  them automatically).
- Keep hooks cheap and nonblocking.
- Use JSONL/CSV for durable machine-readable telemetry and the manifest/report
  for offline review.
- Monitor hook warnings; failures are isolated but visible.
- Never place secrets in metric payloads.

Related: [Observability API](observability.md) and [DumbDiLoCo](distributed.md).
