---
id: test-map
title: Test Map
sidebar_label: Test Map
description: How repository tests map to Speedtronic modules and where the authoritative generated inventory lives.
---

# Test map

The generated [source inventory](../reference/generated-source-inventory) is the
authoritative list, rebuilt from the Python AST during docs builds. It enumerates
every source module, class/function/method anchor, shipped config/example, and
test function, and the coverage gate verifies sidebar/module/symbol/test paths
against it.

## Suites by responsibility

| Suite | Primary modules | Evidence focus |
|---|---|---|
| `tests/test_config.py` | `config.py` | Strict types/aliases, redaction, output path containment, precedence, dimension/vocab/rope validation |
| `tests/test_model.py` | `model.py` | Reference forward/loss, weight tying, tiny `d_ff`, RoPE/head validation |
| `tests/test_precision_data.py` | `precision.py`, `data.py` | Fallbacks/warnings, cached probes, byte-range worker sharding, seeded loaders, shuffle warnings |
| `tests/test_training.py` | `trainer.py`, `runtime.py` | Accumulation, checkpoints, resume-equivalence, finite guards, token-weighted loss, logits contract |
| `tests/test_distributed.py` | `distributed/tensors.py`, `outer.py` | Pseudo-gradient sign/average, Nesterov formula, path parsing, tied-state safetensors |
| `tests/test_hub.py` | `distributed/hub.py`, `outer.py` | Fakes for privacy, corrupt/non-finite/stale deltas, publish rollback, cache scoping, retries, protocol versions |
| `tests/test_v2_optimizers.py` | `optimizers.py` | Routing, separate LRs, Muon+, batched NS, native cautious AdamW/Muon, closures, bounds |
| `tests/test_v2_systems.py` | `shapes.py`, `profiling.py`, `scheduling.py` | Shape profiles/warnings, metrics tee/cadence/history, CPU OOO fallback |
| `tests/test_v2_distributed.py` | `distributed/diloco.py` | Async lanes, restart races, boundary ordering, fake-clock polling, events, resume |
| `tests/test_v2_release.py` | `cli.py`, `config.py` | Version sync, `init`, stdin/preflight, CLI validation/redaction |
| `tests/test_security.py` | `checkpoint.py`, `config.py`, `distributed/hub.py` | Safe loading, pointer confinement, permissions, path rules, secret scrubbing |
| `tests/test_transports.py` | `distributed/transport.py` | Filesystem/S3/custom round trips and selection |
| `tests/test_tools.py` | `cli.py`, `plan.py`, `bench.py`, `schema.py`, `report.py`, `integrations.py` | CLI tools/overrides, CSV hook, report/plan/schema, memmap dataset, batched Muon |
| `tests/test_skill.py` | `skill_bundle.py`, `skills/` | Generated skill freshness/links, install, helper scripts, resume warning |
| `tests/test_cuda_gpu.py` | precision/CUDA paths | `cuda` marker; auto-skipped when no CUDA device is available |

## CI and coverage

- Pytest runs randomized with `--strict-markers --timeout=60` and
  `--cov=speedtronic --cov-fail-under=70`.
- Hub and distributed tests use in-memory fakes, deterministic fake clocks, and
  thread-leak/unhandled-error fixtures; no GPU or network credentials are needed
  for the default suite.
- CUDA hardware paths are marked and require a CUDA runner.
- Docs gates validate source inventory coverage, generated skill references,
  llms mirrors, production links, PDF metadata/links/tagging/font sizes, and
  release artifact checksums.
- CI also runs macOS/Windows platform jobs and a clean-wheel install smoke test.

See [Testing](../operations/testing) and [Generated Source Inventory](../reference/generated-source-inventory).
