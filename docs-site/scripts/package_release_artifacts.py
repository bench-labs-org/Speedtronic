#!/usr/bin/env python3
"""Build versioned PDF, skill, and docs release bundles with SHA-256 checksums."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent


def read_version() -> str:
    text = (REPO / "src" / "speedtronic" / "_version.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
    if not match:
        raise RuntimeError("could not read version")
    return match.group(1)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_tree(archive: zipfile.ZipFile, root: Path, prefix: str) -> None:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            archive.write(path, f"{prefix}/{path.relative_to(root).as_posix()}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="bundle destination (default: dist/release-artifacts/<version>)",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=ROOT / "static" / "pdf" / "speedtronic-documentation.pdf",
    )
    args = parser.parse_args()
    version = read_version()
    pdf = args.pdf
    large_pdf = pdf.with_name("speedtronic-documentation-large-print.pdf")
    if not pdf.is_file():
        print(f"missing PDF: {pdf}", file=sys.stderr)
        return 1
    if not large_pdf.is_file():
        print(f"missing large-print PDF: {large_pdf}", file=sys.stderr)
        return 1
    destination = args.output_dir or (REPO / "dist" / "release-artifacts" / version)
    destination.mkdir(parents=True, exist_ok=True)

    versioned_pdf = destination / f"speedtronic-documentation-{version}.pdf"
    shutil.copy2(pdf, versioned_pdf)
    versioned_large = destination / f"speedtronic-documentation-{version}-large-print.pdf"
    shutil.copy2(large_pdf, versioned_large)

    skill_zip = destination / f"speedtronic-skill-{version}.zip"
    with zipfile.ZipFile(skill_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        add_tree(archive, REPO / "skills" / "speedtronic", "speedtronic")

    docs_zip = destination / f"speedtronic-docs-{version}.zip"
    with zipfile.ZipFile(docs_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        add_tree(archive, ROOT / "docs", f"docs-{version}")
        sidebars = ROOT / "sidebars.js"
        if sidebars.is_file():
            archive.write(sidebars, f"docs-{version}/sidebars.js")

    artifacts = [versioned_pdf, versioned_large, skill_zip, docs_zip]
    checksum_lines = [f"{sha256(path)}  {path.name}" for path in artifacts]
    checksums = destination / "SHA256SUMS"
    checksums.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    manifest = {
        "version": version,
        "files": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in artifacts
        },
        "checksums_file": checksums.name,
    }
    (destination / "release-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote release artifacts for {version} to {destination}")
    for path in artifacts:
        print(f"  {path.name} ({path.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
