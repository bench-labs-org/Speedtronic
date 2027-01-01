---
id: cli
title: Command-Line Interface
sidebar_label: CLI
description: Complete reference for speedtronic train, validate, init, plan, doctor, bench, checkpoint, schema, skill, and python -m speedtronic.
---

# Command-line interface

The package installs one console entry point (`speedtronic = speedtronic.cli:main`);
`python -m speedtronic` delegates to the same function. Every subcommand has
`--help` examples, and `speedtronic --version` prints the package version.

## `speedtronic init`

```text
speedtronic init [--template {smoke,v2_smoke,diloco}] [-o PATH] [--force]
```

Writes a starter configuration from templates bundled inside the wheel (default
destination `<template>.yaml`). It refuses to overwrite existing files unless
`--force` is passed.

## `speedtronic validate`

```text
speedtronic validate --config PATH_OR_DASH [--format {yaml,json}]
  [--check] [--device DEVICE] [--max-steps N] [--output-dir PATH]
  [--set KEY=VALUE ...]
```

Validation loads YAML/JSON (or stdin when `--config -`), applies strict type and
cross-section validation, optional `--set` overrides, and prints the normalized
configuration with secrets redacted. `--check` additionally runs preflight:
data paths, placeholder repo checks, model construction, device/precision
resolution, and startup shape validation. `validate` without `--check` does not
resolve hardware or build models.

## `speedtronic train`

```text
speedtronic train --config PATH_OR_DASH [--resume] [--device DEVICE]
  [--max-steps N] [--output-dir PATH] [--set KEY=VALUE ...]
  [--quiet] [--log-every N] [--summary-json PATH]
  [--csv-log PATH] [--tensorboard-dir PATH] [--wandb-project NAME] [--wandb-mode MODE]
```

| Option | Behavior |
|---|---|
| `--config` | YAML or JSON configuration path, or `-` for stdin |
| `--resume` | Load the latest local checkpoint if present |
| `--device` | Override `run.device` (`auto`, `cpu`, `cuda`, `mps`) |
| `--max-steps` | Override the optimizer-step target and scheduler horizon |
| `--output-dir` | Override `run.output_dir` before runtime composition |
| `--set KEY=VALUE` | Repeatable nested config override; values are YAML-parsed and revalidated |
| `--quiet` | Suppress per-step console output (files and reports still write) |
| `--log-every` | Override `logging.every_steps` |
| `--summary-json` | Write a machine-readable completion summary |
| `--csv-log` | Write CSV event log (output-relative unless external paths allowed) |
| `--tensorboard-dir` | Enable TensorBoard hook in an output-relative directory |
| `--wandb-project` / `--wandb-mode` | Enable/configure W&B hook |

Override precedence is: file/inline config → `--set` overrides → explicit CLI
flags (`--device`, `--max-steps`, `--output-dir`, `--quiet`, `--log-every`) →
runtime keyword overrides. `--set` keys use dots (`run.name=demo`,
`optimizer.name=muon`); unknown paths fail validation.

After completion the CLI prints:

```text
completed steps=<global-step> samples=<cumulative-samples> tokens=<cumulative-tokens> loss=<value-or-None> elapsed_s=<seconds>
artifacts: output_dir=... checkpoint=... log_file=... metrics_file=... report=... run_manifest=...
```

The summary JSON contains result counters, elapsed time, recorded metric count,
and artifact paths. Counters are cumulative and include restored state.

## `speedtronic plan`

```text
speedtronic plan --config PATH_OR_DASH [--format {text,json}]
  [--device DEVICE] [--max-steps N] [--output-dir PATH] [--set KEY=VALUE ...]
```

Dry-run preflight that resolves device/precision, verifies data inputs,
summarizes optimizer routing (Muon/AdamW tensor and parameter counts), runs
shape warnings, describes Hub/transport configuration, and prints parameter,
tensor, token, and rough memory estimates without training. `plan` does not make
network calls; remote connectivity and repository privacy are checked at
startup.

## `speedtronic doctor`

```text
speedtronic doctor [--config PATH] [--device DEVICE] [--format {text,json}]
```

Reports package/torch versions, CUDA/MPS availability, optional dependency
presence (`safetensors`, PyYAML, numpy, huggingface-hub, boto3, wandb,
tensorboard), and whether a Hugging Face environment token variable is present
(without printing values). With `--config`, also runs the plan preflight.
Returns exit code `1` when checks fail.

## `speedtronic bench`

```text
speedtronic bench --config-a PATH --config-b PATH [--steps N]
  [--seeds 1,2] [--device DEVICE] [--peak-tflops F] [--output PATH]
  [--set-a KEY=VALUE ...] [--set-b KEY=VALUE ...]
```

Runs both configs for paired seeds in temporary output directories (checkpoints
disabled, console logging quieted) and reports elapsed time, step/token
throughput, forward/backward/sync/checkpoint phase timings, peak memory,
estimated FLOPs/s, optional MFU (`--peak-tflops`), sync/fallback event counts,
and the final fixed-step loss. The report includes a note that fixed-step loss
comparisons are not equal-token convergence claims. Only one config may use `-`.

## `speedtronic checkpoint`

```text
speedtronic checkpoint list --directory PATH
speedtronic checkpoint inspect PATH
```

`list` prints JSON entries (`step`, `file`, `size_bytes`) for `step_<digits>.pt`
files. `inspect` loads a checkpoint with `weights_only=True` and prints step,
samples, tokens, top-level keys, precision, and selected config sections.

## `speedtronic schema`

```text
speedtronic schema [-o PATH]
```

Prints or writes a JSON Schema (draft 2020-12) generated from configuration
dataclasses, including canonical sections and accepted top-level aliases. The
repository also ships a checked-in `speedtronic.schema.json` for editor
autocomplete/validation (`# yaml-language-server: $schema=...`).

## `speedtronic skill`

```text
speedtronic skill install [--target {agents,claude,both}] [--directory DIR] [--force]
speedtronic skill path
```

Installs the bundled training-operator Agent Skill (`SKILL.md`, 16 generated
references, helper scripts) into `.agents/skills/speedtronic` and/or
`.claude/skills/speedtronic`. `path` prints the bundled skill directory.

## Exit codes

| Outcome | Exit code |
|---|---:|
| Success | `0` |
| Handled configuration, file, key, runtime, type, or value error | `2` |

Examples:

```bash
speedtronic init --template smoke -o smoke.yaml
speedtronic validate --config smoke.yaml --check
speedtronic plan --config smoke.yaml --format json
speedtronic train --config smoke.yaml --device cpu --summary-json run.json
speedtronic train --config - --set run.name=demo --set optimizer.name=muon < smoke.yaml
speedtronic bench --config-a a.yaml --config-b b.yaml --steps 20 --seeds 1,2
```

## Programmatic equivalent

```python
from speedtronic import SpeedtronicConfig
from speedtronic.runtime import train_from_config

config = SpeedtronicConfig.load("configs/smoke.yaml")
result = train_from_config(config, resume=True, device="cpu", max_steps=100)
```

`train_from_config()` accepts a config object or dictionary and returns
`TrainResult`; see [Runtime and Trainer](./runtime-and-trainer).
