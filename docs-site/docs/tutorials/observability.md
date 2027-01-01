---
id: observability
title: Observability
sidebar_label: Observability Guide
description: Send Speedtronic metrics to console/files, CSV, JSONL, W&B, TensorBoard, MLflow, run reports, or custom Python hooks.
---

# Observability

## Console and files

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

## Cadence and progress

`logging.every_steps` filters `train_step` events before text, JSONL, CSV, and
hook dispatch. Lifecycle, checkpoint, compile, skip, and distributed events are
not filtered. Step metrics include `step`, `target_step`, `progress`, `eta_s`,
throughput, samples/tokens, and memory when available.

## Trackers from YAML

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

## Custom hooks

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

## Offline report card

With `logging.run_report: true`, completed runs write:

```text
runs/demo/run_manifest.json
runs/demo/report.html
```

The manifest records package/device/config provenance (secrets redacted), phase
timings, throughput, and checkpoint path. The HTML report embeds an accessible
SVG loss chart and recent-step table with no network dependencies. Inspect them
or attach them to a run review without a hosted dashboard.

## Distributed events

DumbDiLoCo emits `outer_step`, `diloco_status`, `delta_upload_*`,
`global_loaded`, and related events. Errors from background workers are surfaced
through `delta_upload_failed`/`last_error` payloads and logs rather than being
silently swallowed. Because worker threads emit concurrently, hook
implementations should be thread-safe.

## Operational recommendations

- Close loggers/hooks explicitly in long-lived processes (runtime CLI closes
  them automatically).
- Keep hooks cheap and nonblocking.
- Use JSONL/CSV for durable machine-readable telemetry and the manifest/report
  for offline review.
- Monitor hook warnings; failures are isolated but visible.
- Never place secrets in metric payloads.

Related: [Observability API](../reference/observability) and [DumbDiLoCo](../distributed/overview).
