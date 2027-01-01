# Getting Started

## Speedtronic Documentation

_Source-complete documentation for the Speedtronic 3.0.0 PyTorch training framework._
**GPU-agnostic PyTorch training, built for speed.**

Speedtronic 3.0.0 is an alpha, architecture-neutral Python training framework. A run is assembled from a validated configuration, a registered `torch.nn.Module`, a data source, AdamW or hybrid Muon, an optional scheduler, precision handling, checkpoints, metrics, reports, and—optionally—a pluggable-transport DumbDiLoCo coordinator.

> **Info** — Documentation scope
>
>
> This site documents every local implementation module, every top-level class and function, every method, the v1 and v2 repository tests, all shipped configurations, both examples, and the packaging surface. The [generated source inventory](https://speedtronic-docs.pages.dev/docs/reference/source-inventory) is rebuilt from the Python AST during the documentation build. Documentation coverage is not the same as runtime test coverage; see the [test map](https://speedtronic-docs.pages.dev/docs/appendix/test-map).
>

### Capability map

| Area | What Speedtronic 3.0.0 provides |
|---|---|
| Devices | CPU, CUDA, and Apple MPS selection |
| Model contract | Any module following Speedtronic's loss/batch protocol |
| Reference model | Decoder-only transformer with RoPE, GQA, SwiGLU, RMSNorm, and tied embeddings |
| Optimization | AdamW, hybrid Muon/Muon+, cautious updates, gradient accumulation, clipping, warmup, cosine or constant schedule |
| Precision | FP32, FP16, BF16, CUDA `GradScaler`, fused-AdamW probing |
| Performance | Optional `torch.compile`, opt-in CUDA stream backprop, gradient checkpointing, worker prefetch, pinned memory |
| Data | Deterministic synthetic data, worker-sharded streaming text, pre-tokenized memmap files, serialized/programmatic datasets, token-weighted accumulation |
| Persistence | Private atomic local checkpoints with model/optimizer/scheduler/data progress/RNG/counters, safe loading, `checkpoint list/inspect`, offline manifest + HTML report |
| Distributed | Asynchronous DumbDiLoCo over Hugging Face Hub (default), filesystem, optional S3, or custom transports with secure checks and immutable versioned globals |
| Observability | Tee console/file + JSONL/CSV metrics, bounded history, W&B/TensorBoard/MLflow hooks, lifecycle cleanup |
| Tooling | `init`, strict `validate --check`, `plan`, `doctor`, paired `bench`, JSON `schema`, stdin/`--set` overrides, bundled training Agent Skill and `llms.txt`/Markdown mirrors |

### One-minute path

1. [Install and run the CPU smoke test](getting-started.md).
2. Read [core concepts](getting-started.md).
3. Choose a tutorial: custom model, custom data, performance, checkpointing, or observability.
4. Use the [configuration reference](configuration.md) and [complete source inventory](https://speedtronic-docs.pages.dev/docs/reference/source-inventory) while integrating.

### System shape

```mermaid
flowchart TD
  accTitle: Speedtronic runtime composition
  accDescr: CLI or Python API builds a validated SpeedtronicConfig, which build_runtime turns into device and precision plan, model, data loader, optimizer, scheduler, checkpoint manager, and logger. An optional DumbDiLoCo coordinator wraps the trainer; training then cycles batches, performs optimizer steps, logs metrics, and writes optional checkpoints.
  A["CLI or Python API"] --> B["SpeedtronicConfig validation"]
  B --> C["build_runtime: device, precision, model, data, optimizer, scheduler, logger"]
  C --> D{"distributed.enabled?"}
  D -->|yes| E["DumbDiLoCoCoordinator"]
  D -->|no| F["Trainer"]
  E --> F
  F --> G["Accumulate batches, optimizer step, metrics, checkpoints"]
```

### Documentation map

#### Learn the system

- [Architecture](https://speedtronic-docs.pages.dev/docs/reference/architecture) explains composition, training order, and state ownership.
- [Runtime and Trainer](training-api.md) documents the public training API and its contracts.
- [Configuration](configuration.md) lists every field, default, normalization rule, and precedence edge case.

#### Explore v2

- [v2 overview](https://speedtronic-docs.pages.dev/docs/v2)
- [Muon, Muon+, and cautious updates](optimizers.md)
- [Out-of-order backprop scheduling](performance.md)
- [Shape validation](performance.md)
- [Migration and deferred decisions](migration.md)

#### Build an integration

- [Custom models](models.md)
- [Custom data](data.md)
- [Observability hooks](observability.md)
- [DumbDiLoCo](distributed.md)

#### Operate the framework

- [Testing](https://speedtronic-docs.pages.dev/docs/operations/testing)
- [Packaging](https://speedtronic-docs.pages.dev/docs/operations/packaging)
- [Troubleshooting](troubleshooting.md)
- [Security and limitations](security-and-limitations.md)
- [Training Agent Skill](https://speedtronic-docs.pages.dev/docs/operations/agent-skill)

### Project identity

- Package/distribution name: `speedtronic`
- Version: `3.0.0`
- Python: `>=3.11`
- PyTorch: `>=2.6`
- License: Apache-2.0
- Default training device: `auto` → CUDA, then MPS, then CPU
- Default checkpoint directory: `<run.output_dir>/checkpoints`
- DumbDiLoCo transports: Hugging Face Hub (default), filesystem, optional S3, custom transport protocol


---

## Local Quickstart

_Install Speedtronic and run the bundled four-step CPU smoke configuration._
This path uses synthetic data, does not download a model or dataset, and does
not require Hugging Face credentials. The installed package is self-sufficient
because `speedtronic init` writes starter configurations from bundled templates.

### Prerequisites

- Python 3.11 or newer
- PyTorch 2.6 or newer
- A writable working directory
- For CPU-only installation, install an appropriate PyTorch CPU wheel first when needed

### Install and run from PyPI

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install speedtronic

speedtronic init --template smoke
speedtronic validate --config smoke.yaml --check
speedtronic plan --config smoke.yaml
speedtronic train --config smoke.yaml --device cpu
```

`speedtronic init` accepts `smoke`, `v2_smoke`, and `diloco`; use `--output`
to choose a path and `--force` to overwrite an existing file. `validate --check`
runs strict parsing plus preflight model/data/device shape checks, and `plan`
prints optimizer routing and parameter/token/memory estimates before training.
You can also install the bundled training Agent Skill with
`speedtronic skill install --target both`.

### Install from a source checkout

```bash
cd /path/to/speedtronic
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

A source checkout also ships the templates under `configs/`.

The package installs the `speedtronic` console command. The equivalent module entry point is:

```bash
python -m speedtronic --help
```

### Validate the configuration

```bash
speedtronic validate --config configs/smoke.yaml
speedtronic validate --config configs/smoke.yaml --check
```

Plain `validate` parses, strictly type-checks, applies defaults, and prints the
normalized redacted configuration. Add `--check` to verify data paths, model
dimensions/shapes, and device/precision resolution without training; `plan`
adds routing and resource estimates.

The effective smoke configuration has these important properties:

| Property | Value |
|---|---|
| Target | 4 global optimizer steps |
| Model | 2-layer reference transformer, 66,880 parameters |
| Data | Deterministic synthetic token blocks |
| Microbatch | 1 sample |
| Target batch | 2 samples |
| Accumulation | 2 microbatches per optimizer update |
| Precision | FP32 |
| Device | `auto` in YAML; pass `--device cpu` to force it |
| Checkpoint interval | Every 2 steps |
| Retention | Last 2 checkpoints |

### Run four steps

```bash
speedtronic train --config configs/smoke.yaml --device cpu
```

A successful run ends with output similar to:

```text
completed steps=4 samples=8 tokens=256 loss=<value> elapsed_s=<seconds>
artifacts: output_dir=runs/smoke checkpoint=... log_file=... report=... run_manifest=...
```

Loss is stochastic for synthetic input and initialization state, so the exact value is not contractual.

Artifacts are written beneath:

```text
runs/smoke/
├── checkpoints/
│   ├── latest.json
│   ├── step_000000000002.pt
│   └── step_000000000004.pt
├── run_manifest.json
└── report.html
```

`run_manifest.json` records package/device/config provenance and timings;
`report.html` is a self-contained offline loss/throughput report. Use
`--summary-json summary.json` for a machine-readable completion summary and
`--quiet` to suppress per-step console lines while still writing files.

The pointer is:

```json
{"step": 4, "file": "step_000000000004.pt"}
```

### Resume semantics

`max_steps` is an absolute global target, not a count of additional work:

```bash
speedtronic train --config configs/smoke.yaml --device cpu --resume
```

If the newest checkpoint is at step 4, this invocation performs no optimizer updates. To demonstrate resume, use a temporary output directory, run two steps, then resume to four:

```bash
speedtronic train \
  --config configs/smoke.yaml \
  --device cpu \
  --output-dir runs/resume-demo \
  --max-steps 2

speedtronic train \
  --config configs/smoke.yaml \
  --device cpu \
  --output-dir runs/resume-demo \
  --max-steps 4 \
  --resume
```

The second command reports cumulative `steps=4`, even though it performed two updates.

### Python equivalent

```python
from speedtronic.runtime import train_from_config

result = train_from_config(
    {
        "run": {
            "name": "demo",
            "max_steps": 4,
            "device": "cpu",
            "output_dir": "runs/python-demo",
        },
        "model": {
            "name": "reference_transformer",
            "vocab_size": 128,
            "max_seq_len": 32,
            "n_layer": 2,
            "n_head": 4,
            "n_kv_head": 2,
            "d_model": 64,
            "d_ff": 128,
        },
        "data": {
            "micro_batch_size": 1,
            "target_batch_size": 2,
            "num_tokens": 32,
        },
        "precision": {"mode": "fp32"},
        "scheduler": {"warmup_steps": 1, "max_steps": 4},
    }
)

print(result.steps, result.samples, result.tokens, result.final_loss)
```

> **Tip** — Scheduler horizon
>
>
> An omitted `scheduler.max_steps` defaults to the effective run/data target; an
> explicit value (including `1000`) is preserved. CLI `--max-steps` overrides the
> run, data, and scheduler targets for that invocation.
>

### What the four steps execute

For each global step:

1. Fetch two synthetic microbatches (deterministic and seed-reproducible).
2. Run each through the reference model in FP32.
3. Compute a causal-language-model loss.
4. Backpropagate each loss divided by two.
5. Clip only if `optimizer.grad_clip` is configured; optionally skip and log
   non-finite loss/gradients when `optimizer.finite_check` is enabled.
6. Perform one AdamW update.
7. Advance the cosine scheduler.
8. Emit `train_step` metrics (with progress/ETA).
9. Save a checkpoint at steps 2 and 4 and write manifest/report at completion.

Continue with [core concepts](getting-started.md) or the [architecture reference](https://speedtronic-docs.pages.dev/docs/reference/architecture).


---

## Core Concepts

_Understand configuration, microbatch accumulation, global steps, checkpoints, and DumbDiLoCo terminology._
### Configuration is the composition contract

`SpeedtronicConfig` is a tree of mutable dataclasses:

```text
SpeedtronicConfig
├── run
├── model
├── data
├── optimizer
├── scheduler
├── precision
├── checkpoint
├── logging
├── distributed
├── shape_validation
├── gradient_checkpointing
├── compile
├── ooo_backprop / ooo_streams
```

The runtime composition root, `build_runtime()`, converts that declarative description into concrete objects. Config parsing strictly validates types, cross-section dimensions/vocab, and output path containment; `speedtronic validate --check` / `plan` additionally verify local data paths and model construction.

### Microbatch versus optimizer step

A loader emits `data.micro_batch_size` examples. The trainer consumes:

```text
accumulation_steps = target_batch_size / micro_batch_size
```

microbatches before one optimizer update. Every loss is divided by that count before backward propagation. The scheduler, global step counter, coordinator callback, and checkpoint cadence advance once per complete optimizer update.

If the final emitted microbatch is smaller than `micro_batch_size` and `drop_last=False`, the update can contain fewer than the nominal target batch.

### Absolute global steps

`run.max_steps`, `data.max_steps`, the `Trainer` constructor, and `Trainer.fit()` describe an absolute target:

```python
target_step = max(self.step, requested_target)
```

A trainer resumed at step 900 with a target of 1000 performs 100 steps. A trainer already at step 1000 performs none and returns `final_loss=None`.

### Model input contract

The built-in trainer recognizes two batch forms:

| Batch form | Forward call |
|---|---|
| `dict` | `model(**batch)` |
| `tuple` or `list` with at least two elements | `model(batch[0], batch[1])` |

The built-in causal loader emits:

```python
{
    "input_ids": LongTensor[batch, sequence],
    "labels": LongTensor[batch, sequence],
    # optional; present only when sequences were padded, for bool attention_mask
}
```

A custom dataset that returns arbitrary dictionaries does not automatically receive a general-purpose collator; the bundled collator specifically understands causal dictionaries.

### Model output contract

A model can return:

- a scalar loss tensor;
- `{"loss": loss, ...}`;
- `{"logits": logits, ...}` plus compatible labels;
- a tuple/list whose first item is a loss;
- a tuple/list whose first item is 3-D causal logits with compatible labels.

A bare tensor is a loss only when it is scalar/not 3-D. A raw 3-D tensor without
compatible labels is rejected with a clear error instead of being treated as a
loss. Extra metrics returned in an output mapping are not currently forwarded to
`MetricLogger`; emit metrics through hooks/events instead.

### Precision resolution

`precision.mode: auto` means:

- CUDA with BF16 support → BF16;
- CUDA without BF16 support → FP16 plus `GradScaler`;
- CPU or MPS → FP32.

Explicit FP16 on CPU and mixed precision on MPS fall back to FP32 with a
`RuntimeWarning` and `PrecisionPlan.fallback_reason`. Unsupported BF16 on CUDA
also falls back. Explicit CPU BF16 is not capability-checked by Speedtronic;
`plan` reports fallback reasons.

### Checkpoint versus distributed global state

A local trainer checkpoint contains model, optimizer, scheduler, scaler,
counters, persisted data progress (microbatches), RNG, scrubbed config, and
coordinator state. It is written atomically under the local filesystem with
owner-only permissions.

DumbDiLoCo additionally maintains:

- a transport-global immutable model version and outer step metadata;
- a master's local processed-delta ledger and Nesterov momentum;
- per-node baselines, one bounded pending upload, and repo-scoped cached global files.

These are separate state domains. Resume restores the latest installed global
baseline and skips persisted data microbatches; worker restart checks for a newer
global version before local work continues.

### DumbDiLoCo vocabulary

| Term | Meaning in Speedtronic |
|---|---|
| Local step | One completed local AdamW optimizer update |
| Inner step | A local step; the name emphasizes that it belongs to the local objective |
| Inner boundary | `local_step % inner_steps == 0` |
| Baseline | Model state captured at the last installed global (or initial model) |
| Pseudo-gradient | `baseline - current`; not an autograd gradient |
| Outer round | One successful master aggregation/publication |
| Outer step | Monotonic integer published in `global/step_count.json` |
| Node delta | Floating-state safetensors plus path/header metadata |
| Global model | Complete CPU-cloned `state_dict` at immutable `global/step_<n>.safetensors` |

### State ownership

| State | Primary owner | Local checkpoint | Hub |
|---|---|---:|---:|
| Parameters and buffers | `torch.nn.Module` | Yes | Global model |
| AdamW moments | `torch.optim.AdamW` | Yes | No |
| Scheduler | `LambdaLR` | Yes | No |
| CUDA scaler | `GradScaler` | Yes | No |
| Step/sample/token counters | `Trainer` | Yes | No |
| Global RNG | Python/NumPy/PyTorch | Yes | No |
| DataLoader position | `Trainer` microbatch counter + seeded generator | Yes (`data_progress`) | No |
| Global outer model | `MasterOuterLoop` | Master state | Yes |
| Processed deltas | `MasterOuterLoop` | Master state | No |
| Nesterov momentum | `MasterOuterLoop` | Master state | No |
| Worker baseline | Coordinator | Yes | No |

### Extension seams

- **Model factory:** `ModelRegistry` / `register_model`
- **Gradient checkpointing:** `model.set_gradient_checkpointing(enabled)`
- **Dataset and tokenizer:** `build_dataloader(dataset=..., tokenizer=...)`
- **Distributed transport:** implement `SyncTransport` and inject `hub=` or `build_transport`
- **Coordinator:** implement the `SyncCoordinator` protocol
- **Metrics:** callables or objects with `on_event(event, payload)` and optional `finish()`/`close()`

See [architecture](https://speedtronic-docs.pages.dev/docs/reference/architecture), [extensions](models.md), and [DumbDiLoCo](distributed.md).
