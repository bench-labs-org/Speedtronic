#!/usr/bin/env python3
"""Validate the generated documentation PDF for portability and accessibility."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
PDF = ROOT / "static" / "pdf" / "speedtronic-documentation.pdf"
VERSION_FILE = REPO / "src" / "speedtronic" / "_version.py"


def read_version() -> str:
    import re

    match = re.search(
        r'^__version__\s*=\s*["\']([^"\']+)["\']',
        VERSION_FILE.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    if not match:
        raise RuntimeError("could not read package version")
    return match.group(1)


def main() -> int:
    try:
        import pymupdf
    except ImportError:
        print("pymupdf is required to validate the PDF", file=sys.stderr)
        return 1

    problems: list[str] = []
    if not PDF.is_file():
        print(f"missing PDF: {PDF}", file=sys.stderr)
        return 1
    if PDF.stat().st_size < 200_000:
        problems.append("PDF is suspiciously small")
    version = read_version()
    with pymupdf.open(PDF) as doc:
        if doc.page_count < 50:
            problems.append(f"only {doc.page_count} pages")
        metadata = doc.metadata or {}
        if version not in (metadata.get("title") or ""):
            problems.append("PDF title metadata does not include the current version")
        if "docs-sha256:" not in (metadata.get("keywords") or ""):
            problems.append("PDF metadata is missing the docs content fingerprint")
        if not doc.get_toc():
            problems.append("PDF has no outline/bookmarks")
        catalog = doc.pdf_catalog()
        struct = doc.xref_get_key(catalog, "StructTreeRoot")
        if not struct or struct[1] in {"null", ""}:
            problems.append("PDF is not tagged (no StructTreeRoot)")
        if not (metadata.get("language") or metadata.get("lang")):
            # PyMuPDF exposes language through the catalog /Lang entry.
            lang_type, lang_value = doc.xref_get_key(catalog, "Lang")
            if not lang_value or lang_value == "null":
                problems.append("PDF has no document language")

        text_parts: list[str] = []
        local_links = 0
        small_spans = 0
        for page in doc:
            text_parts.append(page.get_text())
            for link in page.get_links():
                uri = link.get("uri") or ""
                if "127.0.0.1" in uri or "localhost" in uri:
                    local_links += 1
            for block in page.get_text("dict").get("blocks", []):
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        if span.get("text", "").strip() and float(span.get("size", 0)) < 7:
                            small_spans += 1
        text = " ".join(text_parts)
        for needle in (
            "Speedtronic Documentation",
            "Local quickstart",
            "DumbDiLoCo",
            "Muon",
            "Glossary",
        ):
            if needle not in text:
                problems.append(f"missing section text: {needle}")
        if local_links:
            problems.append(f"{local_links} links point at localhost")
        if "PGMARK" in text:
            problems.append("PGMARK debug markers remain in the PDF")
        if small_spans:
            problems.append(f"{small_spans} text spans are smaller than 7 pt")
        print(
            f"PDF OK: {doc.page_count} pages, {PDF.stat().st_size // 1024} KB, "
            f"{len(doc.get_toc())} outline entries"
        )

    if problems:
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        print(f"PDF validation failed ({len(problems)} problems)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
