---
name: speedtronic
description: >-
  Use Speedtronic to configure, launch, monitor, resume, and optimize PyTorch
  training runs. Covers `speedtronic init`, `validate`, and `train`; YAML
  configs; micro-batch accumulation; AdamW and hybrid Muon/Muon+/cautious
  optimizers; precision; checkpoint/resume; startup shape warnings; opt-in CUDA
  out-of-order scheduling; DumbDiLoCo distributed training over Hugging Face
  Hub, filesystem, S3, or a custom transport; metrics; and troubleshooting.
  Triggers on "speedtronic", training with Speedtronic, editing or validating a
  Speedtronic YAML, configuring optimizers, resuming a run, or diagnosing a
  Speedtronic training job. Not for developing or contributing to the
  Speedtronic framework itself.
license: Apache-2.0
compatibility: Requires Python 3.11+ and PyTorch 2.6+. Runs on CPU, CUDA, or MPS.
metadata:
  author: BenchLabs
  version: "3.0.0"
  audience: training-agents
  upstream: https://github.com/bench-labs-org/Speedtronic
  docs: https://speedtronic-docs.pages.dev/
---

# Speedtronic training operations

Speedtronic runs PyTorch training jobs from a validated YAML config. You supply
the model, data, and training objective; Speedtronic supplies the loop,
gradient accumulation, mixed precision, optimizer routing, checkpointing,
metrics, and optional DumbDiLoCo distributed synchronization.

This skill is for an agent **training with Speedtronic**. It is not a guide to
hacking the framework internals or releasing Speedtronic.

## Quick start

```bash
pip install speedtronic

# write starter configs from bundled templates (smoke, v2_smoke, diloco)
speedtronic init --template smoke

# validate schema without launching a run (add --check for preflight)
speedtronic validate --config smoke.yaml --check

# estimate routing/tokens/memory before spending device time
speedtronic plan --config smoke.yaml

# launch a CPU-safe synthetic training run
speedtronic train --config smoke.yaml --device cpu

# exercise Muon + cautious updates + shape/OOO paths on CPU
speedtronic init --template v2_smoke
speedtronic train --config v2_smoke.yaml --device cpu
```

Useful operational commands: `speedtronic doctor`, `speedtronic bench
--config-a a.yaml --config-b b.yaml --steps 20`, `speedtronic checkpoint
list/inspect`, `speedtronic schema`, `speedtronic skill install`, and
`speedtronic --version`. `validate` and `train` accept stdin (`--config -`),
repeatable `--set key=value`, `--quiet`, `--log-every N`, and
`--summary-json PATH`.

`init` refuses to overwrite an existing file unless `--force` is passed.

## Agent workflow for a training job

1. **Inspect the goal and inputs.** Identify the model class/factory, dataset
   or file, target number of steps, device, precision, and whether this is a
   single-node or DumbDiLoCo run.
2. **Start from a known template** (`smoke`, `v2_smoke`, or `diloco`) and edit
   the minimum fields. Do not invent config keys: unknown keys fail fast.
3. **Validate and plan first.** `speedtronic validate --config <file>` parses
   strictly and prints redacted config (`--format json` for tools). Add
   `--check` for data/model/device/shape preflight, or run `speedtronic plan`
   for routing and token/memory estimates. Validation alone does not open data
   files or instantiate the model.
4. **Launch.** `speedtronic train --config <file>` with optional `--device`,
   `--max-steps`, `--output-dir`, `--set`, `--quiet`, `--summary-json`, and
   `--resume`.
5. **Read events and artifacts.** `train_start` reports resolved
   device/precision, accumulation, parameter count, shape alignment/warnings,
   and OOO state. `train_step` includes loss, LR, progress/ETA, throughput,
   counters, and microbatches. Completed runs write `run_manifest.json` and a
   self-contained `report.html` under `run.output_dir` (when `run_report` is
   enabled); skipped-step events explain overflows/non-finite guards.
6. **Persist and resume.** Checkpoints go under `run.output_dir` with persisted
   data progress; `max_steps` is an absolute target. Use
   `speedtronic checkpoint list/inspect` to review safely.
7. **Tune deliberately.** Change one axis at a time: learning rate(s), batch
   accumulation, precision, data workers, compile, or optimizer mode. Use
   `speedtronic bench` for paired seeds and compare loss and throughput honestly
   (fixed-step loss is not a convergence proof).

## Config essentials

```yaml
run:
  name: demo
  max_steps: 100
  device: auto          # auto | cpu | cuda | mps
  output_dir: runs/demo
model:
  name: reference_transformer
  vocab_size: 256
  max_seq_len: 64
data:
  micro_batch_size: 2
  target_batch_size: 8  # accumulation_steps = 8 / 2 = 4
optimizer:
  name: adamw           # adamw | muon
  lr: 0.0003
scheduler:
  name: cosine
  warmup_steps: 10
  max_steps: 100
precision:
  mode: auto            # auto | fp32 | bf16 | fp16
checkpoint:
  enabled: true
  directory: checkpoints
  every_steps: 50
  keep_last: 3
```

### Facts agents get wrong

- **`target_batch_size` must be divisible by `micro_batch_size`.** The
  accumulation factor is derived; do not set it independently.
- **`max_steps` is an absolute global target.** Resuming with the same target
  continues from the checkpoint; if already there, it is a no-op.
- **Quoted booleans are rejected.** YAML `"false"` is a string, not a boolean;
  use unquoted `false`.
- **Datasets emit already-shifted next-token labels.** Do not shift same-length
  labels again in a custom model; use full logits for `T` labels or `logits[:, :-1]`
  for `T-1` labels.
- **AdamW mode owns every trainable parameter.** Muon mode routes hidden
  `nn.Linear` matrices to Muon and leaves embeddings, heads, norms, biases, and
  other parameters on AdamW. Explicitly mark custom modules with
  `_speedtronic_optimizer_role = "muon"` or `"adamw"` if needed.
- **Muon and AdamW have separate learning rates.** Use `muon_lr` and
  `adamw_lr`; both fall back to `lr` when omitted. Typical Muon learning rates
  are much larger than AdamW's; do not blindly reuse one value.
- **`muon_plus` requires `optimizer.name: muon`.**
- **Cautious updates rescale aligned entries and apply decoupled weight decay
  unconditionally.** `cautious: true` works with AdamW and Muon but disables
  fused AdamW.
- **OOO backprop is opt-in and CUDA-only in its active path.** It is a no-op
  on CPU/MPS, disabled when `compile: true`, and currently conservative; do not
  promise a speedup.
- **Shape validation never fails or mutates config.** It prints warnings with a
  nearby alignment suggestion when that suggestion remains valid.
- **`speedtronic validate` redacts `distributed.token`.** Checkpoints and
  `config.save()` also redact it; prefer environment/HF authentication anyway.
- **Checkpoints and datasets load with `weights_only=True`.** Arbitrary pickle
  dataset classes are rejected; pass Dataset objects programmatically or use a
  safe tensor/primitive file. `latest.json` is constrained to local
  `step_<digits>.pt` names.
- **Resume does not restore exact DataLoader position.** Expect approximate
  replay; repeated `fit()` also starts a new data iteration unless you handle
  state yourself.
- **The trainer forces a final checkpoint** after a successful fit even if the
  final step is off interval.
- **DumbDiLoCo is asynchronous by default.** The boundary uploads a
  pseudo-gradient against the last installed global, then installs any newer
  global. The master accepts only deltas based on its current outer step, one
  delta per node per round. The upload queue is one-slot; overflow skips and
  logs rather than blocking.

## Optimizer selection

```yaml
# Plain AdamW (default)
optimizer:
  name: adamw
  lr: 0.0003

# Hybrid Muon + AdamW
optimizer:
  name: muon
  muon_plus: true
  cautious: false
  muon_lr: 0.02
  adamw_lr: 0.0003
  weight_decay: 0.1
```

Muon uses pure-PyTorch Newton–Schulz orthogonalization on hidden 2-D linear
matrices. `cautious: true` masks gradient-misaligned entries; test convergence
because it is an optimization-policy change, not just a speed switch.

## Precision and performance

- `precision.mode: auto` resolves per device; explicit unsupported modes fall
  back to FP32. Check `train_start` or `precision` events.
- `compile: true` and `ooo_backprop: true` are mutually exclusive; OOO is
  ignored when compile is enabled.
- `gradient_checkpointing: true` calls `model.set_gradient_checkpointing(True)`
  if the model provides it.
- Use `speedtronic validate` plus `train_start` to inspect resolved precision,
  device, accumulation, shape alignment, and scheduler target before a long
  run.

## Checkpoints and resume

```bash
speedtronic train --config run.yaml --resume
speedtronic train --config run.yaml --max-steps 500 --resume
```

`--max-steps` updates the run and scheduler targets. `--output-dir` changes
the checkpoint base; keep it stable when resuming. Checkpoints include model,
optimizer, scheduler, RNG, counters, redacted config, scaler state, and
coordinator state (including one recoverable pending upload).

## DumbDiLoCo distributed training

```yaml
distributed:
  enabled: true
  transport: huggingface   # huggingface | filesystem | s3
  role: master             # master | worker
  node_id: node-a
  repo_id: my-org/my-run   # HF repo, local directory, or S3 bucket/prefix
  inner_steps: 500
  poll_interval: 60
  outer_lr: 0.7
  outer_momentum: 0.9
  async_delta_upload: true
  async_global_poll: true
```

- Use one master per repository/root and a unique `node_id` per worker.
- The master verifies a private Hub repository and refuses to publish to a
  public one. For filesystem/S3, choose appropriate local/cloud permissions.
- `transport: filesystem` treats `repo_id` as a shared directory; `transport:
  s3` treats it as `<bucket>/<prefix>` and requires `boto3` to be installed.
- Custom transports can be injected programmatically by passing any object
  implementing the repository transport protocol to
  `DumbDiLoCoCoordinator(hub=...)`.
- Keep the output directory and transport consistent across restarts. Worker
  resumes refresh the latest global before local work.
- Set `async_delta_upload: false` and `async_global_poll: false` only for
  debugging or deterministic transport tests.

## Observability and troubleshooting

- `MetricLogger` writes text/log files/JSONL and calls hooks; event emission is
  serialized across threads. Hooks are programmatic, not YAML fields.
- Common diagnostics: `speedtronic validate`; inspect `train_start`/`train_step`;
  check checkpoint `latest.json`; check `shape_warning`, `ooo_backprop`,
  `compile`, `optimizer_step_skipped`, `delta_upload_*`, and `outer_step`
  events.
- For failed Hub/distributed connections, verify credentials, repo privacy,
  `node_id`, `repo_id`/transport, role, and permissions. A master refuses to
  bootstrap after a metadata read failure rather than overwriting remote state.
- Do not print or commit tokens. Use environment/HF authentication and
  redacted config output.

## Training reference map

Load only what the task needs:

| Task | Read |
|---|---|
| First run, core concepts | `references/getting-started.md` |
| Every config field and validation rule | `references/configuration.md` |
| Python Trainer/build_runtime API | `references/training-api.md` |
| AdamW/Muon/Muon+/cautious details | `references/optimizers.md` |
| OOO scheduling, shapes, precision, perf | `references/performance.md` |
| Datasets, collators, DataLoader | `references/data.md` |
| Reference transformer and custom models | `references/models.md` |
| Checkpoints and resume | `references/checkpoints.md` |
| DumbDiLoCo and transports | `references/distributed.md` |
| Metrics, hooks, W&B/TensorBoard | `references/observability.md` |
| CLI flags, init, validate, train | `references/cli.md` |
| Symptom-to-cause table | `references/troubleshooting.md` |
| Security and known limitations | `references/security-and-limitations.md` |
| Shipped configs and examples | `references/examples.md` |
| Upgrading older configs | `references/migration.md` |
| Terms and definitions | `references/glossary.md` |

## Scope guardrails

- Do not edit the Speedtronic package itself to make a training run work; use
  configuration, custom modules/datasets via Python, or a custom transport.
- Do not use untrusted `.pt` files; loading is `weights_only=True`, but large
  or malformed tensors can still exhaust resources.
- Do not claim OOO/Muon speedups without measured training results; Muon can
  change the selected solution, not just speed.
- Treat `3.0.0` as alpha and keep the limitations page in mind.

## Bundled helper scripts

- `scripts/validate_config.py CONFIG` validates strict config types and prints a summary.
- `scripts/scaffold_config.py --template smoke -o smoke.yaml` writes a starter config.
