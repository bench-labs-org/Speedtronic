# Performance

## Out-of-Order Backprop

_Opt-in CUDA stream scheduling for autograd's dependency-aware backward engine, with portable fallback._
```yaml
ooo_backprop: true
ooo_streams: 4
```

The feature is off by default and opt-in because its benefit is model and
hardware dependent.

### What PyTorch already does

PyTorch's autograd engine already computes ready nodes from the autograd DAG
rather than forcing a strict Python reverse-layer loop. Its remaining stream
behavior follows the stream that created each forward node. Speedtronic's v2
scheduler supplies streams to disjoint module stages, records producer
dependencies, and synchronizes each stage back to the ambient stream before an
untracked parent operation runs. This preserves correctness while keeping the
scheduling boundary explicit. It is a conservative first implementation and
does not promise kernel overlap on every model.

### Stage selection

1. A model may expose `ooo_stage_names`, a sequence of dotted module names.
2. Otherwise the scheduler expands container modules into disjoint leaf
   stages.
3. Each stage is assigned round-robin to at most `ooo_streams` streams.

For every stage:

- inputs wait on the recorded producer stream;
- tensors crossing streams use `record_stream` for allocator safety;
- stage outputs are associated with their producer stream;
- the ambient stream waits for each stage before untracked parent/container
  operations continue, avoiding a read of an unfinished stage;
- the current stream waits for all stage streams before host-visible loss use.

### Failure and fallback

| Condition | Behavior |
|---|---|
| CPU or MPS | Standard sequential backward; event reports disabled |
| CUDA unavailable | Standard sequential backward |
| Fewer than two stages | Standard sequential backward |
| Setup failure | Hooks removed, warning/event emitted, training continues |
| `compile: true` | OOO disabled with a warning; compiled path wins |
| CUDA graph capture | Not supported by this scheduler |

### Honest performance expectations

Published out-of-order backprop work reports roughly 1.03–1.58× single-GPU
throughput depending on the model, but those results use a lower-level
implementation. Speedtronic's first pure-PyTorch path prioritizes dependency
correctness and conservative synchronization; it is intended to provide a
portable scheduling seam, not a fixed multiplier. A compute-saturated model may
see no speedup, and a small model may see only kernel-overhead changes.

Speedtronic does not claim a fixed multiplier. Benchmark warm-up separately
from steady state and compare against the same model, shapes, precision, and
seed.

### Reference-model behavior

The bundled transformer is mostly a sequential chain at block granularity.
Its value is still explicit stream placement and reduced ambiguity about
producer dependencies, but it cannot expose a large reorderable DAG. Custom
models with independent towers or branches have more scheduling freedom.

### Correctness

The feature changes stream placement, not gradient mathematics. Autograd's
`.grad` accumulation, gradient scaling, clipping, accumulation, and coordinator
boundaries remain in the trainer. CPU parity is the default test path; CUDA
parity and race testing should be run on the target accelerator before enabling
the flag in production.

### Interaction with compilation

`ooo_backprop` and `torch.compile` are mutually exclusive in v2. Dynamo does
not expose a stable API for tracing arbitrary `torch.cuda.stream` contexts
inside a compiled region. Choose one scheduling mode and benchmark it.

### AoT scheduling decision

The addendum's ahead-of-time kernel scheduling item is **deferred as
subsumed** for this release. Inductor already performs graph capture, fusion,
topological scheduling, and autotuning inside `torch.compile`. Speedtronic does
not expose a duplicate `aot_scheduling` flag that would depend on private
PyTorch APIs or claim a hardware-specific speedup.


---

## Shape Validation

_Startup warnings for batch, sequence, token, and model GEMM alignment._
Shape validation catches awkward tensor-core/GEMM dimensions before they
silently reduce throughput.

```yaml
shape_validation:
  enabled: true
  alignment: auto
  check_batch: true
  check_sequence: true
  check_model: true
  check_vocab: false
  warn_on_cpu: false
```

### Automatic profiles

| Device and resolved precision | Automatic alignment |
|---|---:|
| CUDA FP16/BF16 | 8 |
| CUDA FP32/TF32 | None by default; set an explicit alignment for a benchmark profile |
| CPU | None by default |
| MPS | None by default |

An explicit positive `alignment` overrides the profile. On CPU or MPS, set
`warn_on_cpu: true` to enable that explicit benchmark profile. `"none"`
disables warnings.

### Inspected values

- `data.micro_batch_size`;
- `data.block_size`;
- `micro_batch_size * block_size`;
- `nn.Linear` input/output features;
- embedding dimensions;
- 2-D convolution channels;
- optionally vocabulary/output width.

Warnings are deduplicated and include a nearby upward-aligned suggestion when
that suggestion remains valid for the configured target batch. They never
change configuration, memory use, or model architecture. Set
`alignment: none` to disable them.

### Example

```text
shape warning: data.micro_batch_size=3 is not a multiple of 8; consider 8 (kernel batches near this alignment are usually more efficient)
```

If the nearby micro-batch suggestion would violate the target-batch
divisibility rule, `suggested` is emitted as `null` instead.

The warning is a hint, not an error. A user may intentionally choose an
unaligned shape for memory, debugging, or data semantics.

### Custom models

A model may expose:

```python
def speedtronic_shape_metadata(self) -> Mapping[str, int]:
    return {"block1.mlp_hidden": 300}
```

The validator falls back to standard PyTorch module introspection when the
hook is absent or fails. Shape metadata is observational and has no effect on
training.

### Runtime integration

`build_runtime()` resolves precision first, runs validation, then constructs
the optimizer. Direct `Trainer` users receive the same validation on the first
`fit()` call. The `train_start` event includes alignment and warning count.


---

## Device and Precision

_Device selection, mixed-precision resolution, GradScaler, autocast, and fused AdamW behavior._
### `PrecisionPlan`

```python
@dataclass(frozen=True)
class PrecisionPlan:
    mode: str
    dtype: Any
    use_scaler: bool
    autocast_enabled: bool
    device_type: str
    fallback_reason: str | None = None
```

`is_mixed_precision` is true for `bf16` and `fp16`.

### `resolve_device(requested="auto")`

Auto order:

1. CUDA when `torch.cuda.is_available()`.
2. MPS when exposed and available.
3. CPU.

Explicit CUDA and MPS requests verify availability and raise `RuntimeError` when unavailable. Other device strings are passed to `torch.device` directly.

### `resolve_precision(config, device)`

The resolved plan is used by the trainer; parameters and buffers themselves are not globally cast to the mixed dtype.

#### Resolution matrix

| Device | Request | Resolved mode | Scaler | Autocast |
|---|---|---|---|---:|
| CUDA | `auto`, BF16 supported | `bf16` | No | Yes |
| CUDA | `auto`, BF16 unsupported | `fp16` | Yes | Yes |
| CUDA | explicit `bf16`, supported | `bf16` | No | Yes |
| CUDA | explicit `bf16`, unsupported/error | `fp32` | No | No |
| CUDA | explicit `fp16` | `fp16` | Yes | Yes |
| CPU | `auto` | `fp32` | No | No |
| CPU | explicit `fp32` | `fp32` | No | No |
| CPU | explicit `fp16` | `fp32` | No | No |
| CPU | explicit `bf16` | `bf16` | No | Yes |
| any | unsupported mixed mode | `fp32` | No | No (warns with `fallback_reason`) |
| MPS | `auto` | `fp32` | No | No |
| MPS | explicit mixed mode | `fp32` | No | No |
| MPS | explicit `fp32` | `fp32` | No | No |

> **Caution** — Explicit CPU BF16
>
>
> The code does not probe CPU BF16 capability. Explicit BF16 on CPU enables CPU
> autocast; behavior depends on the installed PyTorch build and custom operators.
> Unsupported mixed modes that are downgraded emit a `RuntimeWarning` and populate
> `fallback_reason`, which `plan` reports as a warning.
>

### `precision.dtype`

`PrecisionConfig.dtype` affects resolution only when `mode == "auto"`. For example:

```yaml
precision:
  mode: auto
  dtype: fp16
```

requests FP16. With `mode: fp32`, `dtype: bf16` is ignored.

### `autocast_context(plan, device)`

Returns `nullcontext()` for FP32. For mixed precision, returns `torch.autocast(device_type, dtype)`, with a compatibility fallback for older signatures. The `device` argument is accepted but not directly consulted; the plan's `device_type` controls the context.

### `make_grad_scaler(plan)`

Returns a scaler only for FP16 on CUDA. It prefers:

```python
torch.amp.GradScaler("cuda")
```

and falls back to `torch.cuda.amp.GradScaler()` for older PyTorch.

The trainer creates a new scaler on every `fit()` invocation, then restores deferred checkpoint state when present.

### `supports_fused_adamw(device)`

Returns false on non-CUDA devices. On CUDA it constructs a zero-step fused AdamW optimizer with a one-element parameter, catches `TypeError`, `RuntimeError`, and `ValueError`, and caches the result per device. CUDA BF16 capability probing is similarly cached.

`build_runtime()` moves the model to the resolved device before constructing the optimizer. The fused probe therefore runs against the same device as the actual parameters; a failed construction still falls back to ordinary AdamW.

### Fused AdamW configuration

```yaml
optimizer:
  fused: null   # probe
```

```yaml
optimizer:
  fused: true   # attempt
```

```yaml
optimizer:
  fused: false  # disable
```

A failed explicit/probed attempt falls back to ordinary AdamW; cautious mode uses native masked updates instead of fused AdamW.

### Performance implications

- BF16 generally avoids CUDA `GradScaler`.
- FP16 CUDA uses dynamic loss scaling.
- CPU auto precision stays FP32 for broad custom-module compatibility.
- MPS auto precision stays FP32.
- Per-microbatch loss accumulation stays on device; the step loss is synchronized once per step for reporting (and more often only when opt-in finite checks or token-weighted stamping are enabled).
- Metric memory queries can also synchronize the current accelerator.

### Test evidence

The repository tests CPU auto FP32, explicit CPU FP16 fallback warnings, cached BF16 probes, and CPU runtime behavior. CUDA/MPS hardware paths are covered by CUDA-marked tests that skip on CPU CI; fused AdamW and scaler behavior remain runtime/hardware dependent.

See [Local Performance](performance.md) and [Runtime and Trainer](training-api.md).


---

## Local Performance

_Tune accumulation, precision, workers, fused AdamW, compilation, gradient checkpointing, and reference-model attention._
This page describes mechanisms implemented in Speedtronic 3.0.0 and their trade-offs. Repository tests are CPU-focused and do not validate every hardware path.

### Gradient accumulation

```yaml
data:
  micro_batch_size: 1
  target_batch_size: 8
```

This produces eight microbatches per AdamW update. Each loss is divided by eight before backward propagation.

Accumulation:

- keeps per-microbatch parameter memory bounded;
- increases wall time for the same examples;
- allows the nominal target batch to exceed loader batch size;
- still counts one global optimizer step and one scheduler step.

The final microbatch may be smaller when `drop_last=False`.

### Precision

| Mode | Typical use |
|---|---|
| `fp32` | Maximum portability and numerical stability |
| `bf16` | CUDA devices with native BF16 support |
| `fp16` | CUDA fallback with dynamic loss scaling |
| `auto` | BF16, FP16, or FP32 based on device |

See [Precision](performance.md) for the exact matrix and caveats.

### DataLoader throughput

```yaml
data:
  num_workers: 2
  prefetch_factor: 2
  pin_memory: true
```

- Workers run in separate processes and can overlap data preparation.
- Persistent workers remain alive between loader epochs.
- Pinning accelerates CPU-to-CUDA transfers.
- Iterable datasets cannot be shuffled by a sampler (a warning is emitted).
- Text workers shard byte ranges and tokenize only their slice; pre-tokenized
  memmap datasets avoid tokenization entirely.
- Synthetic datasets cache small/medium token blocks once.
- Worker base seeds come from a deterministic seeded DataLoader generator.

Benchmark worker changes rather than assuming monotonic speedup.

### Fused AdamW

```yaml
optimizer:
  fused: null
```

Speedtronic moves the model to the resolved device before constructing the optimizer, so the fused-AdamW capability probe and actual parameters share a device. Construction failures still fall back to ordinary AdamW.

### `torch.compile`

```yaml
compile: true
```

or:

```yaml
compile:
  enabled: true
```

Compilation is best-effort. Construction failure continues eagerly. A runtime exception from a compiled forward disables compilation and retries the same batch eagerly.

The broad runtime catch can mask a model bug if eager execution succeeds, and rerunning can duplicate RNG or side effects. Enable it after establishing a correct eager baseline.

### Gradient checkpointing

```yaml
gradient_checkpointing: true
```

The model must expose:

```python
set_gradient_checkpointing(enabled: bool)
```

The reference transformer propagates the flag to every block.

Trade-off:

- lower activation memory;
- additional forward recomputation;
- potentially lower throughput;
- smaller feasible model/batch sizes.

### Reference attention

The reference model uses `torch.nn.functional.scaled_dot_product_attention`, allowing PyTorch to choose flash, memory-efficient, or math kernels without a separate attention package.

The model builds one shared attention mask per forward pass when padding requires
it and passes that prepared mask to every layer. With no padding/mask, it uses
`is_causal=True` directly. A dense `(B, 1, T, T)` additive mask can still be
slower than the no-mask fast path; prefer fixed-length/unpadded blocks where
possible.

### Scheduler and measured LR

The optimizer updates, then the scheduler advances, then metrics read the current LR. The logged LR is therefore the next step's LR, not the rate that produced the just-completed update.

### Throughput synchronization

Loss accumulation stays on device across microbatches; the step loss is
synchronized once per step for reporting. Optional `optimizer.finite_check` and
`data.token_weighted_loss` intentionally perform host synchronization (accounting
for labels/validity counts), so enable them only when needed. Masked token
counting and metric memory queries can also synchronize the current accelerator.

`TrainResult` reports separate forward, backward+optimizer, coordinator sync, and
checkpoint timing totals. `speedtronic bench` collects these timings, peak
memory, sync events, fallbacks, and throughput across paired seeds; pass
`--peak-tflops` to estimate MFU. Every completed runtime run also writes
`run_manifest.json` and an offline `report.html`.

### Fused outer operations

DumbDiLoCo outer aggregation occurs in FP32 on CPU. The Hub upload/download path is I/O-heavy and can dominate outer rounds for small deltas or large models.

### v2 additions

- [Hybrid Muon](optimizers.md) changes the optimizer algorithm, not just kernel scheduling.
- [OOO backprop](performance.md) is opt-in and CUDA-specific in its active path.
- [Shape validation](performance.md) warns about unaligned effective dimensions.

Muon, Muon+, and cautious updates can compose with local performance settings,
but benchmark convergence as well as throughput.

### Recommended optimization order


1. Establish a correct eager FP32 baseline.
2. Tune microbatch and target batch.
3. Benchmark workers and prefetch.
4. Enable a supported precision mode.
5. Verify numerical behavior.
6. Benchmark fused AdamW on CUDA with `speedtronic bench`.
7. Add gradient checkpointing only when memory pressure requires it.
8. Add `torch.compile` last and verify eager fallback behavior; benchmark
   `compile_newton_schulz` separately if using Muon.

### Measurement cautions

Speedtronic logs cumulative counters but computes rates from the start of the
current `fit()` invocation. `TrainResult` exposes forward, backward+optimizer,
coordinator synchronization, and checkpoint timing totals; `bench` reports them
per run. Logging/file I/O still contributes to elapsed wall time and is not
isolated as a separate phase.

Related: [Precision](performance.md), [Data](data.md), and [Architecture](https://speedtronic-docs.pages.dev/docs/reference/architecture).
