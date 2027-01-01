#!/usr/bin/env python3
"""Generate llms.txt and per-page Markdown mirrors for agent browsing."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
DOCS = ROOT / "docs"
STATIC = ROOT / "static"
LLMS_DIR = STATIC / "llms"
LLMS_TXT = STATIC / "llms.txt"
PUBLIC_BASE = "https://speedtronic-docs.pages.dev"
PUBLIC_DOCS = f"{PUBLIC_BASE}/docs"


def read_version() -> str:
    import re

    text = (REPO / "src" / "speedtronic" / "_version.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
    if not match:
        raise RuntimeError("could not read version")
    return match.group(1)


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 3)
    if end == -1:
        return {}, text
    meta: dict[str, str] = {}
    for line in text[4:end].splitlines():
        if ":" in line and not line.startswith((" ", "\t")):
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip().strip("\"'")
    return meta, text[end + 5 :]


def route_for(path: Path) -> str:
    relative = path.relative_to(DOCS).with_suffix("").as_posix()
    return "" if relative == "index" else relative


def render() -> tuple[dict[str, str], str]:
    mirrors: dict[str, str] = {}
    entries: list[tuple[str, str, str, str]] = []
    for path in sorted(DOCS.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        meta, _ = parse_frontmatter(text)
        route = route_for(path)
        name = "index.md" if not route else f"{route}.md"
        mirrors[name] = text
        title = meta.get("title") or route.replace("/", " ").title() or "Speedtronic"
        description = meta.get("description", "")
        doc_url = f"{PUBLIC_DOCS}/{route}" if route else f"{PUBLIC_DOCS}/"
        mirror_url = f"{PUBLIC_BASE}/llms/{name}"
        entries.append((route, title, description, f"- [{title}]({mirror_url}) — {description} (canonical: {doc_url})"))
    version = read_version()
    lines = [
        "# Speedtronic",
        "",
        "> GPU-agnostic PyTorch training, built for speed.",
        "",
        f"Version: {version}",
        f"Documentation: {PUBLIC_DOCS}/",
        f"PDF: {PUBLIC_BASE}/pdf/speedtronic-documentation.pdf",
        f"Source: https://github.com/bench-labs-org/Speedtronic",
        "",
        "## Docs",
        "",
    ]
    lines.extend(entry[3] for entry in entries)
    lines.extend(
        [
            "",
            "## Optional",
            "",
            f"- [Agent Skill]({PUBLIC_BASE}/docs/operations/agent-skill): install the "
            "training-operator skill with `speedtronic skill install`",
        ]
    )
    return mirrors, "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    check = args == ["--check"]
    if args and not check:
        print("usage: generate_llms.py [--check]", file=sys.stderr)
        return 2
    mirrors, manifest = render()
    if check:
        problems: list[str] = []
        if not LLMS_TXT.is_file() or LLMS_TXT.read_text(encoding="utf-8") != manifest:
            problems.append("static/llms.txt is stale")
        existing = {p.relative_to(LLMS_DIR).as_posix() for p in LLMS_DIR.rglob("*.md")} if LLMS_DIR.is_dir() else set()
        for name, content in mirrors.items():
            path = LLMS_DIR / name
            if not path.is_file():
                problems.append(f"missing mirror: {name}")
            elif path.read_text(encoding="utf-8") != content:
                problems.append(f"stale mirror: {name}")
        for name in sorted(existing - set(mirrors)):
            problems.append(f"unexpected mirror: {name}")
        version = read_version()
        versioned_dir = STATIC / "versions" / version / "llms"
        versioned_txt = STATIC / "versions" / version / "llms.txt"
        if not versioned_txt.is_file() or versioned_txt.read_text(encoding="utf-8") != manifest:
            problems.append(f"static/versions/{version}/llms.txt is stale")
        versioned_existing = (
            {p.relative_to(versioned_dir).as_posix() for p in versioned_dir.rglob("*.md")}
            if versioned_dir.is_dir()
            else set()
        )
        for name, content in mirrors.items():
            path = versioned_dir / name
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                problems.append(f"stale versioned mirror: {name}")
        for name in sorted(versioned_existing - set(mirrors)):
            problems.append(f"unexpected versioned mirror: {name}")
        if problems:
            for problem in problems:
                print(problem, file=sys.stderr)
            print("run: python docs-site/scripts/generate_llms.py", file=sys.stderr)
            return 1
        print(f"llms.txt and {len(mirrors)} Markdown mirrors are current")
        return 0
    LLMS_DIR.mkdir(parents=True, exist_ok=True)
    for stale in LLMS_DIR.rglob("*.md"):
        if stale.relative_to(LLMS_DIR).as_posix() not in mirrors:
            stale.unlink()
    for name, content in mirrors.items():
        path = LLMS_DIR / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    LLMS_TXT.write_text(manifest, encoding="utf-8")
    # Keep an immutable versioned snapshot of the markdown mirrors for this release.
    version = read_version()
    versioned_dir = STATIC / "versions" / version / "llms"
    versioned_dir.mkdir(parents=True, exist_ok=True)
    for stale in versioned_dir.rglob("*.md"):
        if stale.relative_to(versioned_dir).as_posix() not in mirrors:
            stale.unlink()
    for name, content in mirrors.items():
        path = versioned_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    versioned_txt = STATIC / "versions" / version / "llms.txt"
    versioned_txt.write_text(manifest, encoding="utf-8")
    print(f"wrote llms.txt and {len(mirrors)} Markdown mirrors (version {version})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
