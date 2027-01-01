---
id: tensor-format
title: Tensor and Wire Format
sidebar_label: Tensor Format
description: CPU tensor normalization, private safetensors I/O, pseudo-gradients, averaging, path parsing, and versioned distributed file schema.
---

# Tensor and wire format

## `cpu_tensor(value)`

Detaches, moves to CPU (copying only when needed), clones tied storage, and makes
the tensor contiguous. Cloning ensures tied embedding/LM-head parameters can be
serialized independently as safetensors requires.

`cpu_state_dict(state)` applies this to every value and stringifies keys.

## `save_safetensors(state, path, metadata=None)`

Normalizes tensors, creates an owner-only parent directory, writes via an
exclusive random temp file with `0600` permissions using
`safetensors.torch.save_file`, then atomically replaces the destination. String
metadata is stored in the header. Integer/boolean tensors may appear in global
files but deltas contain only floating/complex state.

`load_safetensors(path)` calls `safetensors.torch.load_file(path, device="cpu")`.
`read_metadata(path)` reads header metadata via `safe_open`.

## Pseudo-gradients and averaging

`floating_state(state)` returns floating-point/complex keys.
`compute_pseudo_gradient(baseline, current)` requires exact key-set and shape
equality, returns `float32(baseline) - float32(current)` for floating/complex
keys, and omits non-floating keys. The sign is outer direction to add to global
weights.

`average_deltas(deltas)` rejects empty/mismatched key sets, accumulates in FP32,
and divides equally by delta count. Shapes must match.

`parse_delta_path(path)` accepts exactly
`nodes/<node_id>/delta_<integer>.safetensors`; embedded metadata is checked by
the outer loop.

`load_delta(path)` reads metadata + tensors and converts load failures to a
stable `ValueError` for skip/log handling. `metadata_json()` decodes JSON-like
metadata strings or returns the original dictionary when any value is non-JSON.

## Global model and metadata

Global weights live at immutable paths:

```text
global/step_<outer_step:012d>.safetensors
```

Each contains the complete cloned `state_dict` (parameters, floating buffers,
integer/boolean buffers, registered state). No tensor metadata accompanies the
model file.

`global/step_count.json`:

```json
{
  "algorithm": "dumb_diloco",
  "ledger_sha256": "...",
  "model_file": "global/step_000000000012.safetensors",
  "optimizer": "nesterov_sgd",
  "outer_step": 12,
  "processed_delta_count": "17",
  "protocol_version": 3,
  "updated_at": "2026-01-01T12:00:00+00:00"
}
```

Bootstrap metadata adds `{"bootstrap": "true"}`. Extra metadata values are
stringified. `GlobalMetadata.from_dict()` validates protocol versions `{2, 3}`
and accepts legacy `step`/missing fields. `model_file` downloads are restricted
to `global/(latest|step_<digits>).safetensors`.

## Node delta file

```text
nodes/<node_id>/delta_<local_step>.safetensors
```

Header:

```json
{
  "algorithm": "dumb_diloco",
  "base_outer_step": "11",
  "local_step": "500",
  "node_id": "worker-1"
}
```

Tensor payload: `baseline - current` in FP32 for floating/complex state keys
(or the configured `distributed.delta_quantization` dtype, recorded in metadata;
the outer loop converts to FP32 while averaging).

## Full remote tree

```text
<repo>/
├── global/
│   ├── step_000000000000.safetensors
│   ├── step_000000000001.safetensors
│   └── step_count.json
└── nodes/
    ├── master-1/
    │   └── delta_500.safetensors
    ├── worker-1/
    │   ├── delta_500.safetensors
    │   └── delta_1000.safetensors
    └── worker-2/
        └── delta_500.safetensors
```

## Local coordinator tree

```text
<state_root>/<node_id>/
├── global/
│   └── latest-<outer_step>.safetensors
├── outgoing/
│   ├── step_<outer_step>.safetensors
│   └── <node_id>_delta_<step>.safetensors
└── cache/
    └── deltas/
        └── <node_id>/<basename>
```

`<state_root>` is `run.output_dir/distributed.state_dir` and the per-repo cache
is under `run.output_dir/distributed.cache_dir`. Master additionally stores
`outer_state.pt` and `outer_metadata.json`. All local state/cache files use
owner-only permissions.

## Compatibility and validation rules

- Global installation is permissive: matching key/shape entries load; missing,
  extra, or mismatched entries are tolerated/ignored.
- Delta aggregation is strict: exact floating key set, matching shapes, finite
  values, and valid base step; one bad delta is skipped in full.
- There is no architecture/configuration fingerprint or delta signature.
- Non-floating entries are published/installed globally but excluded from deltas.
- Complex keys pass floating checks but arithmetic converts to FP32, so
  imaginary components are not preserved as true complex optimization.
- Safetensors prevents arbitrary pickle execution but does not authenticate
  writers, encrypt data, or validate numerical finiteness (the outer loop does
  finiteness validation).

Related: [Hub Transport](./hub-transport), [Outer Loop](./outer-loop), and [Security](../operations/security-and-limitations).
