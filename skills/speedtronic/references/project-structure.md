## Source Coverage

_How this site covers every Speedtronic source file, symbol, test, configuration, and example._
### Coverage claim

This documentation project inventories:

- all implementation modules under `src/speedtronic` (v1 plus v2);
- every top-level class and function;
- every direct class method;
- module constants and compatibility aliases;
- all v1 and v2 test functions in the repository;
- all three shipped YAML configurations;
- both shipped examples;
- package metadata, source manifest, license, and ignore rules through the operational pages.

The exhaustive AST listing is generated during `npm run build` and appears as [Generated Source Inventory](api-inventory.md).

### Build-time coverage gate

`scripts/validate_coverage.py` fails the build when:

- a Python implementation file is absent from the generated inventory;
- a top-level class/function or class method lacks a generated anchor;
- a test file or test function is absent;
- a shipped config or example is absent;
- a documentation page is not represented in the sidebar.

The source inventory generator uses `ast.parse`; it does not import Speedtronic, load PyTorch, read credentials, or access the network.

### Implementation module map

| Module | Responsibility | Curated page |
|---|---|---|
| `__init__.py` | Eager/lazy public exports and version | [Generated inventory](api-inventory.md) |
| `__main__.py` | `python -m speedtronic` | [CLI](cli.md) |
| `config.py` | Dataclasses, parsing, defaults, redaction | [Configuration](configuration.md) |
| `runtime.py` | Composition helpers | [Runtime and Trainer](architecture.md) |
| `trainer.py` | Optimization loop and state | [Runtime and Trainer](architecture.md) |
| `data.py` | Tokenizers, datasets, collators, loader | [Data](data.md) |
| `model.py` | Reference transformer | [Reference Model](models-and-extensions.md) |
| `registry.py` | Model factory registry | [Extensions](models-and-extensions.md) |
| `precision.py` | Device and precision capability | [Precision](precision-and-performance.md) |
| `checkpoint.py` | Atomic persistence and RNG | [Checkpoints](checkpointing.md) |
| `profiling.py` | Metrics and callbacks | [Observability](observability.md) |
| `hooks.py` | Event wrapper | [Observability](observability.md) |
| `integrations.py` | W&B and TensorBoard adapters | [Observability](observability.md) |
| `module_utils.py` | Gradient-checkpointing helper | [Extensions](models-and-extensions.md) |
| `cli.py` | Argument parser and command dispatch | [CLI](cli.md) |
| `distributed/__init__.py` | Distributed re-exports | [DumbDiLoCo overview](distributed.md) |
| `distributed/diloco.py` | Master/worker coordinator | [Coordinator](distributed.md) |
| `distributed/hub.py` | Hub file transport and retries | [Hub Transport](distributed.md) |
| `distributed/outer.py` | Outer optimizer and master loop | [Outer Loop](distributed.md) |
| `distributed/tensors.py` | Safetensors and delta wire format | [Tensor Format](distributed.md) |
| `optimizers.py` | Hybrid Muon, Muon+, cautious wrapper, routing | [v2 Optimizers](optimizers.md) |
| `shapes.py` | Startup shape profiles and warnings | [Shape Validation](scheduling-and-shapes.md) |
| `scheduling.py` | CUDA stage streams and OOO fallback | [OOO Backprop](scheduling-and-shapes.md) |

### Supporting file map

| File | Coverage |
|---|---|
| `README.md` | User overview reconciled against implementation in all pages |
| `pyproject.toml` | [Packaging](operations.md) |
| `MANIFEST.in` | [Packaging](operations.md) |
| `LICENSE` | Apache-2.0 summary and [glossary](glossary-and-tests.md) |
| `.gitignore` | Generated/artifact guidance in operations pages |
| `configs/smoke.yaml` | [Shipped Configs](examples-and-configs.md) |
| `configs/v2_smoke.yaml` | [Shipped Configs](examples-and-configs.md) |
| `configs/diloco.yaml` | [Shipped Configs](examples-and-configs.md) |
| `CHANGELOG.md` | Release and deferred-decision record |
| `.github/workflows/ci.yml` | Python, documentation, and distribution gates |
| `examples/train_reference.py` | [Shipped Examples](examples-and-configs.md) |
| `examples/diloco_master.yaml` | [Shipped Examples](examples-and-configs.md) |

### Evidence labels

| Label | Meaning |
|---|---|
| Verified by tests | Directly asserted by a repository test |
| Example exercised | Present in a shipped runnable configuration or Python example |
| Implementation-derived | Read directly from source but not directly tested |
| External dependent | Requires real CUDA, MPS, compilation, filesystem failure, or Hub networking |

Documentation completeness does not imply every documented path is tested. The [test map](glossary-and-tests.md) makes that distinction explicit.
