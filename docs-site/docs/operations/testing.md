---
id: testing
title: Testing and Development
sidebar_label: Testing
description: Development setup, quality gates, test suite map, coverage threshold, platform/CUDA policy, and docs build gates.
---

# Testing and development

## Development install

```bash
git clone https://github.com/bench-labs-org/Speedtronic.git
cd Speedtronic
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev,docs]'
```

The `dev` extra installs pytest with plugins (`pytest-cov`, `pytest-timeout`,
`pytest-randomly`), Ruff, and mypy. The `docs` extra installs Playwright and
PyMuPDF for the documentation PDF pipeline. Logging, S3, and release extras are
separate.

## Prescribed checks

```bash
pytest -q --cov=speedtronic --cov-fail-under=70
ruff check src tests examples
ruff format --check src tests examples
mypy src/speedtronic
python -m compileall -q src
python docs-site/scripts/build_skill.py --check
python docs-site/scripts/generate_llms.py --check
python docs-site/scripts/validate_skill_links.py
```

Pytest uses `tests/`, `pythonpath = ["src"]`, `-ra --strict-markers --timeout=60`,
and markers including `cuda`. Tests run in randomized order by default; a
shared fixture asserts no unhandled DumbDiLoCo thread errors and no leaked
`speedtronic-diloco-*` threads after each test.

## Test suite map

The generated [source inventory](../reference/generated-source-inventory) is
the authoritative list of every test function and module symbol.

| Test module | Primary coverage |
|---|---|
| `test_config.py` | YAML aliases/types, round-trip, secret redaction, precedence, path containment, early dimension/vocab/rope validation |
| `test_model.py` | Reference forward/loss, weight tying, tiny MLP width, RoPE/dimension validation |
| `test_precision_data.py` | Precision fallbacks/warnings, cached BF16 probe, text worker sharding, seeded DataLoader generators, shuffle warnings |
| `test_training.py` | Accumulation math, checkpoints, resume data-position equivalence, finite loss/gradient skips, token-weighted loss, logits contract |
| `test_distributed.py` | Pseudo-gradient sign/averaging, Nesterov formula, delta path parsing, tied-state safetensors |
| `test_hub.py` | Fake Hub round trips, privacy verification, corrupt/non-finite/stale deltas, publish-before-commit rollback, cache scoping, retry backoff/permanent errors, protocol/immutable globals |
| `test_v2_optimizers.py` | Routing, AdamW coverage, separate LRs, Muon+ normalization, batched Newton–Schulz, cautious native/fallback updates, closures, momentum dtype, bounds |
| `test_v2_systems.py` | Shape profiles/warnings, logger teeing/filtering, bounded metric history, scheduler defaults, CPU OOO fallback |
| `test_v2_distributed.py` | Async poll/upload lanes, restart races, boundary upload ordering, final/global events, fake clock polling, failure events, pending upload resume |
| `test_v2_release.py` | Version sync, CLI init/validate/stdin/preflight, template shipping, config serialization |
| `test_security.py` | Safe loading, pointer traversal, retention/corruption fallback, private permissions, runtime output paths, Hub path validation, config scrubbing |
| `test_transports.py` | Filesystem/S3/custom transport round trips and selection |
| `test_tools.py` | CLI plan/doctor/schema/bench/train/checkpoint, CSV hook, report card, memmap data, batched Muon |
| `test_skill.py` | Skill bundle freshness/links, install/helper scripts, resume mismatch warning |
| `test_cuda_gpu.py` | CUDA-marked (auto-skipped on CPU) bf16 matmul/backward smoke |

## Coverage and reliability policy

CI enforces `--cov=speedtronic --cov-fail-under=70` (current suite is around
74–75%). Hub/network behavior is tested with in-memory fakes and deterministic
fake clocks/sleepers; no credentials are required. CUDA-specific paths are
marked `cuda` and skip on CPU runners. Platform jobs run the suite on macOS and
Windows in addition to Linux/Python 3.11–3.13.

## Docs and artifact gates

The Docusaurus project runs prebuild generation/checking:

```bash
cd docs-site
npm ci
npm run build
python scripts/validate_pdf.py
```

Prebuild:

1. regenerates the AST-based source inventory and validates module/symbol/test/
   sidebar coverage;
2. regenerates `llms.txt`, per-page Markdown mirrors, and versioned snapshots;
3. validates generated Agent Skill references and bundled copy separately.

The build validates internal URLs and static assets. The PDF job builds both
regular and large-print PDFs, adds bookmarks/tags/metadata/internal links,
validates them (`validate_pdf.py`), checks docs fingerprints with
`validate_release_artifacts.py`, and packages versioned release bundles with
SHA-256 checksums in CI. A clean-wheel install smoke test runs the CLI
(`init`, `validate --check`, one train step) in the distribution job.

## Adding a source module or test

1. Add unit/integration tests with fakes rather than network/GPU assumptions.
2. Keep public helpers typed; run `mypy src/speedtronic`.
3. Update affected docs, regenerate skill references/bundles, llms mirrors, and
   generated inventory.
4. Run Ruff, mypy, coverage, docs build/PDF validation, and package checks.

## Code style

- Ruff rules `E`, `F`, `I`, 100-character line length, target Python 3.11.
- `from __future__ import annotations`, dataclasses for config/results.
- Explicit warning/fallback logging for optional capabilities.
- Never commit real tokens/credentials; tests use fakes and temporary dirs.

Related: [Test Map](../appendix/test-map), [Generated Source Inventory](../reference/generated-source-inventory), and [Troubleshooting](./troubleshooting).
