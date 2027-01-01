<div align="center">

<img width="256" height="256" alt="Speedtronic Logo" src="https://raw.githubusercontent.com/bench-labs-org/Speedtronic/main/docs-site/static/img/speedtronic-logo.png" />

# Speedtronic

*GPU-agnostic PyTorch training, built for speed.*

</div>

[![PyPI version](https://img.shields.io/pypi/v/speedtronic.svg)](https://pypi.org/project/speedtronic/)

**Be Fast, Be Efficient.**

Speedtronic is an open-source PyTorch training framework. You bring your own `nn.Module`, dataset, and a single YAML config; it runs an efficient training loop on CPU, CUDA, or MPS, with optional asynchronous multi-node training (DumbDiLoCo) over a pluggable Hugging Face Hub, local filesystem, S3, or custom transport instead of a dedicated parameter server.

- **Docs:** https://speedtronic-docs.pages.dev/
- **PDF:** https://speedtronic-docs.pages.dev/pdf/speedtronic-documentation.pdf
- **Agent Skill:** https://speedtronic-docs.pages.dev/docs/operations/agent-skill

## What you get

- Architecture-neutral training engine: works with any `nn.Module`, not just the bundled model.
- Reference GPT-style decoder-only transformer (RoPE, GQA, SwiGLU, tied embeddings) so the repo runs out of the box.
- Single config file per run: local and distributed runs share the same code path.
- Efficiency defaults: auto mixed precision, gradient accumulation, streaming data loading with prefetch, fused AdamW when available, opt-in `torch.compile` and gradient checkpointing.
- v2 optimizer stack: hybrid Muon/AdamW routing, Muon+, and cautious sign-aligned updates.
- v2 systems stack: conservative CUDA stream-backed out-of-order backprop, startup shape-alignment warnings, and non-blocking DumbDiLoCo dispatch.
- Local resumable checkpoints (model, optimizer, scheduler, data position, RNG, step counters) with safe loading and `speedtronic checkpoint list/inspect`.
- DumbDiLoCo: DiLoCo-style local-steps-then-sync with immutable versioned globals, ledger digests, explicit roles/node IDs, and Hugging Face Hub (default), filesystem, optional S3, or custom transports.
- Pluggable metrics: stdout+file/JSONL, CSV, and optional W&B, TensorBoard, or MLflow hooks with clean lifecycle.
- Run tooling: `speedtronic init`, `validate --check`, `plan`, `doctor`, `bench`, `schema`, `skill install`, offline `run_manifest.json` + self-contained `report.html`, and a bundled training-operator Agent Skill.
- Data options: streaming text, pre-tokenized memory-mapped token files, token-weighted accumulation loss, and deterministic worker seeding.
- Reliability guards: strict config types, path containment, private file modes, finite loss/gradient skip (opt-in), safe checkpoint/data loading, and restart-safe locking.

## Optimization and systems highlights

```yaml
optimizer: muon
muon_plus: true
cautious: true
compile_newton_schulz: false

shape_validation:
  enabled: true
  alignment: auto

ooo_backprop: false
```

Muon routes hidden 2-D matrices through a batched pure-PyTorch Newton–Schulz
orthogonalizer (with optional `compile_newton_schulz`) and leaves embeddings,
heads, normalization weights, biases, and other tensors on AdamW. Separate
`muon_lr` and `adamw_lr` controls are available. `cautious` applies canonical
active-mask rescaling with unconditional decoupled weight decay natively on
AdamW, Muon, and hybrid routing; arbitrary base optimizers use a snapshot
fallback. `ooo_backprop` uses dependency-aware CUDA streams and falls back to
standard sequential backward on CPU/MPS. Shape validation emits startup
warnings, never hard failures.

Muon may change which solution a model selects as well as how quickly it
trains; compare convergence, not just throughput with `speedtronic bench`.
Ahead-of-time kernel scheduling is deferred as subsumed by `torch.compile`. See
[CHANGELOG.md](CHANGELOG.md), the [v2 reference](https://speedtronic-docs.pages.dev/docs/v2), and
[the configuration reference](https://speedtronic-docs.pages.dev/docs/reference/configuration).

## Requirements

- Python >= 3.11 (tested on 3.11–3.13)
- PyTorch >= 2.6 (install the CPU or CUDA wheel appropriate for your machine first)
- `safetensors`, `PyYAML`, `numpy`, `huggingface-hub>=1.26` (installed automatically)
- Optional extras: `speedtronic[s3]` for S3 transport, `speedtronic[logging]` for W&B/TensorBoard, `speedtronic[docs]` for PDF/site tooling

## Install

```bash
pip install speedtronic
# optional integrations
pip install 'speedtronic[s3]'       # S3 DumbDiLoCo transport
pip install 'speedtronic[logging]'  # W&B / TensorBoard adapters
```

For a source checkout:

```bash
pip install -e .
# dev tools (pytest, ruff)
pip install -e '.[dev]'
```

## Quickstart (60 seconds)

Install the package and write a starter configuration:

```bash
pip install speedtronic
speedtronic init --template smoke
speedtronic validate --config smoke.yaml --check
speedtronic plan --config smoke.yaml
speedtronic train --config smoke.yaml --device cpu
```

Every completed training run writes a redacted `run_manifest.json` and a
self-contained `report.html` (plus checkpoints/logs) under `run.output_dir`.
`speedtronic validate` and `train` accept repeatable `--set key=value`
overrides, `--config -` for stdin, and `validate --check` for preflight.

Exercise the v2 Muon/cautious/systems path on CPU:

```bash
speedtronic init --template v2_smoke
speedtronic train --config v2_smoke.yaml --device cpu
```

A source checkout also ships the same templates under `configs/`:

```bash
speedtronic train --config configs/smoke.yaml --device cpu
```

## Same run from Python

```python
from speedtronic import SpeedtronicConfig
from speedtronic.runtime import train_from_config

config = SpeedtronicConfig.from_dict({
    "run": {"name": "demo", "max_steps": 100, "device": "cpu"},
    "model": {
        "name": "reference_transformer",
        "vocab_size": 256,
        "max_seq_len": 64,
        "n_layer": 2,
        "n_head": 4,
        "n_kv_head": 2,
        "d_model": 64,
    },
    "data": {"micro_batch_size": 2, "target_batch_size": 8},
    "precision": {"mode": "fp32"},
})
result = train_from_config(config)
print(result.steps, result.final_loss)
```

## PDF documentation

The full documentation is also available as a single print-ready PDF
(Letter, with a linked table of contents, bookmarks, running headers, page
numbers, tagged structure, and rendered Mermaid diagrams):

```text
docs-site/static/pdf/speedtronic-documentation.pdf
```

It is rebuilt from the Docusaurus site with a headless browser. The PDF embeds
a fingerprint of the documentation sources, and CI regenerates and validates
the PDF so a stale or broken export fails the build:

```bash
cd docs-site
npm ci
python -m pip install playwright pymupdf
python -m playwright install chromium
npm run build && npm run build:pdf
```

The PDF is also served from the docs site at `/pdf/speedtronic-documentation.pdf`,
with a large-print variant (`speedtronic-documentation-large-print.pdf`) and
versioned copies under `/pdf/speedtronic-documentation-3.0.0.pdf`.
`docs-site/scripts/package_release_artifacts.py` builds versioned PDF, skill,
and docs bundles with `SHA256SUMS`; `docs-site/scripts/generate_llms.py`
publishes `/llms.txt` and per-page Markdown mirrors (plus a versioned snapshot).

## Agent skill

The documentation is also packaged as a training-operator
[Agent Skill](https://agentskills.io) so coding agents can configure, launch,
monitor, resume, and troubleshoot runs:

```text
skills/speedtronic/
├── SKILL.md          # training-operator entry point
├── references/       # 16 topic-focused references generated from docs
└── scripts/          # validate_config.py, scaffold_config.py
```

Install the wheel-bundled copy into the current project:

```bash
pip install speedtronic
speedtronic skill install --target both   # .agents/skills + .claude/skills
speedtronic skill path                    # print bundled skill directory
```

`SKILL.md` stays small (progressive disclosure) and routes to `references/`
for detail. Reference files and the bundled copy are generated from canonical
docs with `python docs-site/scripts/build_skill.py` (`--check` in CI). From a
source checkout validate the skill with:

```bash
pip install skills-ref
agentskills validate skills/speedtronic
python docs-site/scripts/validate_skill_links.py
```

See the [Agent Skill guide](https://speedtronic-docs.pages.dev/docs/operations/agent-skill).

## CLI and run tools

```bash
speedtronic train --config configs/smoke.yaml --max-steps 100 --output-dir runs/demo --resume
speedtronic train --config smoke.yaml --set optimizer.name=muon --quiet --summary-json run.json
speedtronic plan --config smoke.yaml --format json
speedtronic doctor --config smoke.yaml
speedtronic bench --config-a a.yaml --config-b b.yaml --steps 20 --seeds 1,2
speedtronic train --config smoke.yaml --csv-log events.csv --tensorboard-dir tb --quiet
speedtronic checkpoint list --directory runs/demo/checkpoints
speedtronic checkpoint inspect runs/demo/checkpoints/step_000000000100.pt
speedtronic schema --output speedtronic.schema.json  # checked-in copy: speedtronic.schema.json
```

## Project layout

```text
src/speedtronic/
  config.py        # SpeedtronicConfig: strict validation, YAML/JSON/dict loading
  trainer.py       # Trainer: accumulation, precision, finite checks, checkpoints
  runtime.py       # build_runtime / train_from_config wiring
  model.py         # reference transformer (example model, not a framework dependency)
  registry.py      # model registry for custom architectures
  data.py          # synthetic, streaming text, and pre-tokenized memmap datasets
  precision.py     # device/dtype resolution, cached capability probes
  optimizers.py    # Muon, Muon+, native cautious updates, hybrid routing
  shapes.py        # startup shape-alignment warnings
  scheduling.py    # CUDA stream-backed out-of-order backprop
  checkpoint.py    # atomic private checkpoints and safe loading
  profiling.py     # MetricLogger: stdout+file/JSONL, hooks, history bound
  integrations.py  # CSV, W&B, TensorBoard, MLflow adapters
  plan.py          # speedtronic plan / doctor preflight
  bench.py         # paired A/B benchmark harness
  report.py        # run_manifest.json and offline report.html
  schema.py        # JSON Schema generation
  skill_bundle.py  # bundled Agent Skill installer
  cli.py           # train | validate | init | plan | doctor | bench | checkpoint | schema | skill
  distributed/     # hub.py, transport.py, diloco.py, outer.py, tensors.py
  templates/       # bundled starter configs
  skill/           # wheel-bundled Agent Skill mirror
configs/           # source-checkout starter configs
examples/          # Python and DumbDiLoCo examples
tests/             # CPU-only tests, fakes, CUDA-marked skips, coverage gate
```

## Configuration

One `SpeedtronicConfig` drives everything. Load from YAML, JSON, a JSON/YAML string, or a plain dict. Unknown keys are rejected so typos fail fast.

| Section | Controls |
|---|---|
| `run` | name, seed, device (`auto`/`cpu`/`cuda`/`mps`), `max_steps`, `output_dir` (default `runs/<name>`), `allow_external_paths` |
| `model` | registered model name + architecture params; validates dimensions, RoPE base, even head dim |
| `data` | batch sizes, streaming text path, pre-tokenized `token_memmap_path`, synthetic source, `token_weighted_loss`, workers, prefetch, pin_memory, seeded shuffle |
| `optimizer` | AdamW or hybrid Muon, Muon+, cautious updates, separate LR, `finite_check`, `compile_newton_schulz`, betas, decay, clipping |
| `scheduler` | `cosine` (default) or `constant`, warmup steps, min LR ratio |
| `precision` | `auto`/`bf16`/`fp16`/`fp32`; auto picks bf16 on capable CUDA, fp32 elsewhere |
| `compile` | opt-in `torch.compile`; logs and continues uncompiled if unsupported |
| `gradient_checkpointing` | calls the model's `set_gradient_checkpointing()` hook if present |
| `checkpoint` | directory, interval, retention (`keep_last`), resume flag |
| `logging` | level, tee file, JSONL, CSV, `metric_history_limit`, TensorBoard/W&B/MLflow fields, `run_report` |
| `shape_validation` | startup shape alignment profile and warning toggles |
| `distributed` | explicit role/node_id, transport (`huggingface`/`filesystem`/`s3`/`custom`), repo, S3 endpoint, async dispatch, inner/outer tuning |
| `ooo_backprop` / `ooo_streams` | opt-in CUDA stage scheduling |

Top-level aliases (`name`, `max_steps`, `output_dir`, `seed`, `device`) are accepted as shorthand for `run.*`; conflicting nested values are rejected. Output/log/checkpoint/cache paths are relative to `run.output_dir` unless `run.allow_external_paths: true`.

## Bring your own model

The engine only requires a module that maps a batch to a loss. Return a tensor, a `{"loss": ...}` dict, or a `(loss, ...)` tuple. Dict batches are passed as kwargs; tuple batches are passed as `(inputs, labels)`.

```python
import torch
from torch import nn
from torch.nn import functional as F
from speedtronic import register_model

class SmallCausalLM(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids, labels=None, attention_mask=None):
        logits = self.output(self.embedding(input_ids))
        if labels is None:
            return {"logits": logits}
        return {
            "logits": logits,
            "loss": F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=-100,
            ),
        }

@register_model("my_model")
def make_model(**kwargs):
    return SmallCausalLM(kwargs["vocab_size"], kwargs["d_model"])
```

```yaml
model:
  name: my_model
  vocab_size: 256
  d_model: 256
```

Registration is process-local. A separate `speedtronic train` process needs an
application import step or a plugin loader to discover a custom factory.

For activation checkpointing, expose `set_gradient_checkpointing(enabled)` on your module; the trainer calls it and warns if it is absent.

## Bring your own data

- Default: deterministic synthetic token stream (small synthetic datasets are cached once for fast epochs).
- `data.text_path`: streams a UTF-8 file in fixed-size token blocks; workers shard byte ranges instead of each tokenizing the whole file.
- `data.token_memmap_path` + `token_memmap_dtype`: memory-mapped pre-tokenized integer token IDs (`uint16`/`uint32`/`int32`/`int64`) with O(1) random access and shuffle.
- `data.token_weighted_loss: true`: weights accumulation microbatch losses by valid non-`-100` label counts.
- `build_dataloader(..., dataset=..., tokenizer=...)`: pass any PyTorch `Dataset`/`IterableDataset` directly; shuffled map-style loaders use deterministic seeded generators.
- `micro_batch_size` is what the loader emits; `target_batch_size` is the effective batch after accumulation. The trainer handles the math and keeps mixed precision correct across accumulation steps.

## Efficiency behavior

- **Precision:** `auto` uses cached BF16 probing on CUDA with fp16+`GradScaler` otherwise, and fp32 on CPU/MPS. Explicit unsupported modes warn and fall back instead of crashing; the fallback reason appears in logs and `plan`.
- **`torch.compile`:** never a hard failure. Unsupported combinations log and continue eagerly, including a runtime fallback if a compiled step throws.
- **Fused AdamW:** used only when construction with `fused=True` succeeds on CUDA (cached probe); cautious mode uses native masked updates.
- **Attention:** the reference model uses `scaled_dot_product_attention` with one shared per-batch mask, so PyTorch picks flash / memory-efficient / math per device. No flash-attn dependency.
- **Data:** `num_workers`, `prefetch_factor`, and `pin_memory` are configurable; iterable datasets warn when shuffle is requested and ignore sampler shuffling.
- **Muon:** hidden 2-D matrices use batched pure-PyTorch Newton–Schulz; AdamW handles embeddings, heads, normalization, and biases.
- **Muon+:** opt-in post-orthogonalization normalization after Muon, including batched updates.
- **Cautious:** opt-in canonical active-mask rescaling with unconditional weight decay, native for AdamW/Muon and composable with arbitrary optimizers.
- **Finite checks:** opt-in `optimizer.finite_check` skips non-finite loss/gradient steps, logs the reason, and aborts after repeated skips instead of looping forever.
- **OOO backprop:** opt-in CUDA stream scheduling; CPU/MPS use standard backward.
- **Shape validation:** warns on unaligned batch/sequence/model dimensions with a nearby suggestion.

## Checkpoints and resume

Checkpoints store model weights, optimizer state, scheduler/scaler state, step/sample/token counters, persisted data progress (`micro_batches`), RNG state, a redacted config copy, and (for DumbDiLoCo) coordinator state. Files are written via exclusive private temp files (`0600`, directories `0700`) and atomic replacement; `latest.json` tracks the newest checkpoint, while loading picks the highest valid step and falls back if the newest file is corrupt. Loading uses `weights_only=True`. Checkpoints store only documented/runtime state and resume warns when optimizer, precision, or model config changed.

```bash
speedtronic train --config configs/smoke.yaml --resume
speedtronic checkpoint list --directory runs/smoke/checkpoints
speedtronic checkpoint inspect runs/smoke/checkpoints/step_000000000010.pt
```

`max_steps` is a global step target, so resuming with the same config continues rather than restarting. Saved configs write `token: null` (never the secret or a redaction placeholder); provide tokens via environment at runtime.

## DumbDiLoCo (distributed without a parameter server)

Each node trains locally for `inner_steps` optimizer steps, dispatches a pseudo-gradient (`weights_at_last_sync - current_weights`) to its own `nodes/<node_id>/` folder, and periodically pulls the newest global weights. Boundary uploads are computed before adopting a newer global; the master validates finite deltas and matching base steps, rejects duplicates/stale rounds, publishes an immutable global before committing state, and records a ledger digest. Transports are pluggable: Hugging Face Hub (default), local/shared filesystem, optional S3 (`speedtronic[s3]`), or a custom transport object passed to `DumbDiLoCoCoordinator(..., hub=...)`.

```yaml
distributed:
  enabled: true
  transport: huggingface   # huggingface | filesystem | s3 | custom
  mode: dumb_diloco
  role: master             # explicit: master or worker
  node_id: node-a          # required, path-safe, unique per participant
  repo_id: my-org/my-run
  # token: prefer HF_TOKEN env var over YAML
  inner_steps: 500
  poll_interval: 60
  outer_lr: 0.7
  outer_momentum: 0.9
```

Filesystem example: `transport: filesystem` and `repo_id: /shared/speedtronic/run`.
S3 example: `transport: s3` and `repo_id: my-bucket/my-prefix` plus optional
`s3_region` / `s3_endpoint_url`. `custom` requires `hub=` injection in Python.

Versioned repo layout (protocol version 3 in metadata):

```text
<run>/
  global/step_000000000001.safetensors
  global/step_count.json          # outer_step, model_file, protocol_version, ledger_sha256
  nodes/<node_id>/delta_<local_step>.safetensors
```

Operational notes:

- Roles and node IDs are explicit; no username fallback. The master requires a private repo and verifies visibility; permanent Hub errors fail closed rather than silently degrading.
- `node_id` is required and path-safe; remote paths reject absolute paths, `..`, backslashes, NULs, and disallowed `model_file` targets.
- Transient Hub failures retry with exponential backoff; permanent errors are classified and not retried. Failed uploads keep the baseline for cumulative retry. Corrupt/non-finite/stale deltas are logged and skipped.
- Restart/stop is generation-scoped with bounded join and unique temp names; a pending asynchronous upload can be restored from a local checkpoint.
- `distributed.reset_inner_optimizer` (default `true`) clears Adam/Muon state at a successful sync event.
- `async_delta_upload` and `async_global_poll` default to `true`; set both to `false` for synchronous behavior. One-slot queue overflow skips and logs.
- `cache_dir` and `state_dir` are relative to `run.output_dir` (override with `run.allow_external_paths: true` plus absolute paths).

Security model: trusted repository writers only. There is no node signature, Byzantine fault tolerance, or outlier rejection yet; repo privacy and path validation are enforced. Do not use a public-write repository.

## Metrics

Every run logs `loss`, `lr`, `steps_per_sec`, `samples_per_sec`, `tokens_per_sec`, `progress`, `target_step`, `eta_s`, memory when available, shape warnings, OOO scheduling state, and — for DumbDiLoCo — outer step plus delta dispatch/upload/skip/global events. Output goes to stdout by default; `logging.file` tees a copy to disk, `logging.json_file` appends JSONL, and `logging.csv_file` writes CSV events. `metric_history_limit` bounds `TrainResult.metrics` (default 1000). Configure `tensorboard_dir`, `wandb_project`, `mlflow_experiment`, etc. in YAML or pass `MetricLogger(hooks=[...])` programmatically; all hooks receive a `finish()`/`close()` lifecycle at logger shutdown. Completed runs also write `run_manifest.json` and offline `report.html`.

## Releasing to PyPI

Tagged releases use PyPI Trusted Publishing through `.github/workflows/publish.yml` (no stored API token). Configure the PyPI pending publisher for project `speedtronic`: owner `bench-labs-org`, repository `Speedtronic`, workflow `publish.yml`, environment `pypi`. Then publish a GitHub Release or run the workflow manually with the release tag selected.

## Development

```bash
pip install -e '.[dev]'
pytest -q --cov=speedtronic --cov-fail-under=70
ruff check src tests examples
ruff format --check src tests examples
mypy src/speedtronic
python -m compileall src
```

Tests are CPU-only by default with CUDA-marked skips; Hub tests use fakes; no network or credentials required. CI also runs clean-wheel smoke tests, platform checks, docs/PDF validation, and Agent Skill validation.

## Scope and non-goals

- One reference model, not a model zoo.
- No tokenizer training tooling.
- No FSDP or pipeline parallelism.
- No open/adversarial participation mode.
- No hosted dashboard; CLI + offline report card and config files only.
- Mid-inner-loop worker resume restores persisted data position, latest global, and bounded pending upload; exact DataLoader worker RNG replay is best-effort.
- AoT kernel scheduling is deferred as subsumed by `torch.compile`.
- Sophia, MoE layers, FP8 training, and multi-GPU pipeline/tensor parallelism remain deferred or out of scope.

## License

Apache-2.0. See `LICENSE`.
