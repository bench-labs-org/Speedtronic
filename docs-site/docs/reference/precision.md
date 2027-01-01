---
id: precision
title: Device and Precision
sidebar_label: Precision
description: Device selection, mixed-precision resolution, GradScaler, autocast, and fused AdamW behavior.
---

# Device and precision

## `PrecisionPlan`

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

## `resolve_device(requested="auto")`

Auto order:

1. CUDA when `torch.cuda.is_available()`.
2. MPS when exposed and available.
3. CPU.

Explicit CUDA and MPS requests verify availability and raise `RuntimeError` when unavailable. Other device strings are passed to `torch.device` directly.

## `resolve_precision(config, device)`

The resolved plan is used by the trainer; parameters and buffers themselves are not globally cast to the mixed dtype.

### Resolution matrix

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

:::caution Explicit CPU BF16

The code does not probe CPU BF16 capability. Explicit BF16 on CPU enables CPU
autocast; behavior depends on the installed PyTorch build and custom operators.
Unsupported mixed modes that are downgraded emit a `RuntimeWarning` and populate
`fallback_reason`, which `plan` reports as a warning.

:::

## `precision.dtype`

`PrecisionConfig.dtype` affects resolution only when `mode == "auto"`. For example:

```yaml
precision:
  mode: auto
  dtype: fp16
```

requests FP16. With `mode: fp32`, `dtype: bf16` is ignored.

## `autocast_context(plan, device)`

Returns `nullcontext()` for FP32. For mixed precision, returns `torch.autocast(device_type, dtype)`, with a compatibility fallback for older signatures. The `device` argument is accepted but not directly consulted; the plan's `device_type` controls the context.

## `make_grad_scaler(plan)`

Returns a scaler only for FP16 on CUDA. It prefers:

```python
torch.amp.GradScaler("cuda")
```

and falls back to `torch.cuda.amp.GradScaler()` for older PyTorch.

The trainer creates a new scaler on every `fit()` invocation, then restores deferred checkpoint state when present.

## `supports_fused_adamw(device)`

Returns false on non-CUDA devices. On CUDA it constructs a zero-step fused AdamW optimizer with a one-element parameter, catches `TypeError`, `RuntimeError`, and `ValueError`, and caches the result per device. CUDA BF16 capability probing is similarly cached.

`build_runtime()` moves the model to the resolved device before constructing the optimizer. The fused probe therefore runs against the same device as the actual parameters; a failed construction still falls back to ordinary AdamW.

## Fused AdamW configuration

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

## Performance implications

- BF16 generally avoids CUDA `GradScaler`.
- FP16 CUDA uses dynamic loss scaling.
- CPU auto precision stays FP32 for broad custom-module compatibility.
- MPS auto precision stays FP32.
- Per-microbatch loss accumulation stays on device; the step loss is synchronized once per step for reporting (and more often only when opt-in finite checks or token-weighted stamping are enabled).
- Metric memory queries can also synchronize the current accelerator.

## Test evidence

The repository tests CPU auto FP32, explicit CPU FP16 fallback warnings, cached BF16 probes, and CPU runtime behavior. CUDA/MPS hardware paths are covered by CUDA-marked tests that skip on CPU CI; fused AdamW and scaler behavior remain runtime/hardware dependent.

See [Local Performance](../tutorials/local-performance) and [Runtime and Trainer](./runtime-and-trainer).
