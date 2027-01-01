#!/usr/bin/env python3
"""Check that release version metadata stays synchronized across surfaces."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
VERSION_FILE = REPO / "src" / "speedtronic" / "_version.py"
SKILL = REPO / "skills" / "speedtronic" / "SKILL.md"
PDF = ROOT / "static" / "pdf" / "speedtronic-documentation.pdf"


def read_version() -> str:
    match = re.search(
        r'^__version__\s*=\s*["\']([^"\']+)["\']',
        VERSION_FILE.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    if not match:
        raise ValueError(f"no __version__ in {VERSION_FILE}")
    return match.group(1)


def current_docs_fingerprint() -> str:
    digest = hashlib.sha256()
    paths = sorted((ROOT / "docs").rglob("*.md"))
    sidebar = ROOT / "sidebars.js"
    if sidebar.is_file():
        paths.append(sidebar)
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def main() -> int:
    version = read_version()
    problems: list[str] = []

    def expect(label: str, actual: str | None) -> None:
        if actual != version:
            problems.append(f"{label}: expected {version}, found {actual!r}")

    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    if re.search(r'^version\s*=\s*"', pyproject, re.MULTILINE):
        problems.append("pyproject.toml should use dynamic version from _version.py")
    package = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    expect("docs-site/package.json version", package.get("version"))
    lock = json.loads((ROOT / "package-lock.json").read_text(encoding="utf-8"))
    expect("docs-site/package-lock.json version", lock.get("version"))
    expect(
        "docs-site/package-lock.json package version",
        lock.get("packages", {}).get("", {}).get("version"),
    )
    skill_text = SKILL.read_text(encoding="utf-8")
    match = re.search(r'^\s{2}version:\s*"([^"]+)"', skill_text, re.MULTILINE)
    expect("skills/speedtronic/SKILL.md metadata.version", match.group(1) if match else None)
    changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    if f"## {version} - " not in changelog:
        problems.append(f"CHANGELOG.md has no '## {version} - ' section")

    expected_hash = current_docs_fingerprint()
    pdf_candidates = [
        PDF,
        PDF.with_name(f"speedtronic-documentation-{version}.pdf"),
    ]
    try:
        import pymupdf
    except ImportError:
        pymupdf = None
    for pdf_path in pdf_candidates:
        if not pdf_path.is_file():
            problems.append(f"missing documentation PDF: {pdf_path}")
            continue
        if pymupdf is not None:
            with pymupdf.open(pdf_path) as doc:
                metadata = doc.metadata or {}
                title = metadata.get("title") or ""
                subject = metadata.get("subject") or ""
                if version not in title or version not in subject:
                    problems.append(
                        f"{pdf_path.name} metadata version mismatch: "
                        f"title={title!r} subject={subject!r}"
                    )
                first_page = doc[0].get_text() if doc.page_count else ""
                if version not in first_page:
                    problems.append(f"{pdf_path.name} cover page does not show current version")
                keywords = metadata.get("keywords") or ""
                if f"docs-sha256:{expected_hash}" not in keywords:
                    problems.append(
                        f"{pdf_path.name} is stale: rebuild with "
                        "`python docs-site/scripts/build_pdf.py`"
                    )

    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        print(f"release artifact validation failed ({len(problems)} problems)", file=sys.stderr)
        return 1
    print(f"release artifacts synchronized at version {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
