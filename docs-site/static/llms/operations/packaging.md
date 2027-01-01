---
id: packaging
title: Packaging and Release
sidebar_label: Packaging
description: PyPI metadata, dynamic versioning, wheel/sdist contents, extras, release artifact bundles, and local release gates.
---

# Packaging and release

## Distribution identity

```text
name: speedtronic
requires-python: >=3.11
license: Apache-2.0
```

The distribution and import package are both named `speedtronic`; PyPI
normalization preserves that identity. Version `3.0.0` is defined once in
`src/speedtronic/_version.py`, imported by the package, and exposed to setuptools
as a dynamic version attribute.

## Build system

```toml
[build-system]
requires = ["setuptools>=77.0.3", "wheel"]
build-backend = "setuptools.build_meta"

[tool.setuptools.dynamic]
version = {attr = "speedtronic._version.__version__"}
```

The modern SPDX license expression and `license-files = ["LICENSE"]` require a
recent setuptools backend.

## Runtime dependencies

```text
torch>=2.6
safetensors>=0.4
PyYAML>=6.0
numpy>=1.24
huggingface-hub>=1.26
```

Install the appropriate CPU or CUDA PyTorch wheel for the target environment
when the default PyPI wheel is not appropriate. PyTorch >=2.6 is required for
safe `weights_only=True` loading guarantees.

## Optional dependencies

| Extra | Contents |
|---|---|
| `dev` | pytest (+cov/timeout/randomly), Ruff, mypy |
| `docs` | Playwright, PyMuPDF (version-ranged for PDF tooling) |
| `logging` | W&B and TensorBoard adapters |
| `s3` | boto3 for `S3Transport` |
| `release` | build, check-wheel-contents, twine |

## Console entry point

```toml
[project.scripts]
speedtronic = "speedtronic.cli:main"
```

Installs `speedtronic ...`; `python -m speedtronic ...` delegates to the same
function.

## Source layout and package data

```toml
[tool.setuptools]
package-dir = {"" = "src"}

[tool.setuptools.packages.find]
where = ["src"]
include = ["speedtronic*"]
namespaces = false

[tool.setuptools.package-data]
speedtronic = [
  "py.typed",
  "templates/*.yaml",
  "skill/*.md",
  "skill/references/*.md",
  "skill/scripts/*.py",
]
```

The wheel includes importable packages plus `py.typed`, starter templates used
by `speedtronic init`, and the training Agent Skill installed by
`speedtronic skill install`. Tests, repository docs, and source-checkout
`configs/` are not installed as top-level wheel directories.

## Source distribution manifest

`MANIFEST.in` includes LICENSE, README, pyproject, changelog, configs, examples,
tests, and docs/build metadata as needed for source review. Bytecode, virtual
environments, runs, checkpoints, state caches, and build outputs are excluded.

## Version synchronization

`src/speedtronic/_version.py` is canonical. Checks enforce consistency across:

- `docs-site/package.json` and `package-lock.json` (`3.0.0`);
- `skills/speedtronic/SKILL.md` metadata version;
- `CHANGELOG.md` top release section;
- PDF metadata/cover and versioned PDF filename;
- generated versioned mirrors.

`docs-site/scripts/validate_release_artifacts.py` verifies the version and docs
fingerprint embedded in the committed PDF and that bundled skill references are
current.

## Local release sequence

```bash
python -m pip install -e '.[dev,docs]'
pytest -q --cov=speedtronic --cov-fail-under=70
ruff check src tests examples
ruff format --check src tests examples
mypy src/speedtronic
python -m compileall -q src

# Docs/PDF/artifacts
cd docs-site && npm ci && cd ..
npm --prefix docs-site run build
python docs-site/scripts/build_skill.py --check
python docs-site/scripts/generate_llms.py --check
python docs-site/scripts/validate_release_artifacts.py
python docs-site/scripts/build_pdf.py
python docs-site/scripts/validate_pdf.py
python docs-site/scripts/package_release_artifacts.py

# Distribution
python -m pip install build twine check-wheel-contents
rm -rf dist build
python -m build
python -m twine check dist/*
check-wheel-contents dist/speedtronic-3.0.0-py3-none-any.whl
```

Install the wheel into a clean environment and smoke test before upload:

```bash
python -m venv /tmp/st-venv
/tmp/st-venv/bin/pip install dist/speedtronic-3.0.0-py3-none-any.whl
/tmp/st-venv/bin/speedtronic init --template smoke -o smoke.yaml
/tmp/st-venv/bin/speedtronic validate --config smoke.yaml --check
/tmp/st-venv/bin/speedtronic train --config smoke.yaml --device cpu --max-steps 1
```

## PyPI Trusted Publishing

The repository includes `.github/workflows/publish.yml`, which builds the sdist
and wheel and publishes them with PyPI Trusted Publishing (OIDC) rather than a
stored API token. Configure a PyPI **pending publisher** for project
`speedtronic` with:

| Field | Value |
|---|---|
| PyPI project name | `speedtronic` |
| Owner | `bench-labs-org` |
| Repository name | `Speedtronic` |
| Workflow name | `publish.yml` |
| Environment name | `pypi` |

Then publish via a GitHub release publication event or manual
`workflow_dispatch` (select the release tag as ref). The workflow requests
`id-token: write`, builds/twine-checks distributions, and uploads `dist/*`.
No PyPI API token is stored in repository secrets.

## Release artifacts

`docs-site/scripts/package_release_artifacts.py` creates versioned PDFs (regular
and large-print), skill/docs zip bundles, `release-manifest.json`, and
`SHA256SUMS` under `dist/release-artifacts/3.0.0/`. The site also serves
versioned PDF URLs (`/pdf/speedtronic-documentation-3.0.0.pdf`) and versioned
Markdown mirrors under `/versions/3.0.0/`.

## Artifact inspection

For a wheel verify `Name: speedtronic`, dynamic version metadata, Python
requirement `>=3.11`, Apache license, console entry point, `py.typed`, bundled
templates, and bundled skill files; reject unexpected top-level packages. For an
sdist inspect `SOURCES.txt`/archive contents and confirm no environments, runs,
checkpoints, or bytecode are included.

## CI platform/tooling policy

GitHub Actions uses current pinned major versions (checkout/setup-python/
setup-node v7), Python matrix 3.11–3.13 on Ubuntu plus macOS/Windows platform
jobs, Node 24, and explicit dependency extras. Tests run randomized with 60 s
per-test timeout and coverage floor; docs/PDF/artifact validation and clean-wheel
install are separate gates. `npm audit` remaining transitive Docusaurus 3.10
build-tool advisories are tracked under [Security and Limitations](./security-and-limitations).

See [Testing](./testing) and [Security and Limitations](./security-and-limitations).
