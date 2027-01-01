#!/usr/bin/env python3
"""Generate the Agent Skill reference files from canonical Docusaurus docs.

The skill is a view over the same Markdown sources as the docs site, so
running this script after a docs edit keeps both surfaces in sync. Reference
files live one level below the skill root; cross-links between them are
therefore emitted as sibling filenames rather than ``references/...`` paths.
"""

from __future__ import annotations

import posixpath
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
DOCS = ROOT / "docs"
SKILL = REPO / "skills" / "speedtronic"
REFS = SKILL / "references"
PACKAGE_SKILL = REPO / "src" / "speedtronic" / "skill"

PUBLIC_DOCS_URL = "https://speedtronic-docs.pages.dev"

LAYOUT: dict[str, list[str]] = {
    "getting-started.md": [
        "index.md",
        "getting-started/quickstart.md",
        "getting-started/core-concepts.md",
    ],
    "configuration.md": ["reference/configuration.md"],
    "training-api.md": ["reference/runtime-and-trainer.md"],
    "optimizers.md": ["v2/optimizers.md"],
    "performance.md": [
        "v2/scheduling.md",
        "v2/shape-validation.md",
        "reference/precision.md",
        "tutorials/local-performance.md",
    ],
    "data.md": ["reference/data.md", "tutorials/custom-data.md"],
    "models.md": [
        "reference/reference-model.md",
        "reference/extensions.md",
        "tutorials/custom-model.md",
    ],
    "checkpoints.md": ["reference/checkpointing.md", "tutorials/checkpoint-resume.md"],
    "distributed.md": [
        "distributed/overview.md",
        "distributed/coordinator.md",
        "distributed/hub-transport.md",
        "distributed/outer-loop.md",
        "distributed/tensor-format.md",
    ],
    "observability.md": ["reference/observability.md", "tutorials/observability.md"],
    "cli.md": ["reference/cli.md"],
    "troubleshooting.md": ["operations/troubleshooting.md"],
    "security-and-limitations.md": ["operations/security-and-limitations.md"],
    "examples.md": ["examples/shipped-configs.md", "examples/shipped-examples.md"],
    "migration.md": ["v2/migration.md"],
    "glossary.md": ["appendix/glossary.md"],
}

PAGE_TO_REF = {page: ref for ref, pages in LAYOUT.items() for page in pages}

ROUTE_TO_PAGE = {
    "": "index.md",
    "v2": "v2/index.md",
    "v2/optimizers": "v2/optimizers.md",
    "v2/roadmap": "v2/roadmap.md",
    "v2/scheduling": "v2/scheduling.md",
    "v2/shape-validation": "v2/shape-validation.md",
    "v2/migration": "v2/migration.md",
    "getting-started/quickstart": "getting-started/quickstart.md",
    "getting-started/core-concepts": "getting-started/core-concepts.md",
    "reference/architecture": "reference/architecture.md",
    "reference/runtime-and-trainer": "reference/runtime-and-trainer.md",
    "reference/configuration": "reference/configuration.md",
    "reference/data": "reference/data.md",
    "reference/reference-model": "reference/reference-model.md",
    "reference/extensions": "reference/extensions.md",
    "reference/precision": "reference/precision.md",
    "reference/checkpointing": "reference/checkpointing.md",
    "reference/observability": "reference/observability.md",
    "reference/cli": "reference/cli.md",
    "reference/source-inventory": "reference/source-inventory.md",
    "reference/generated-source-inventory": "reference/generated-source-inventory.md",
    "distributed/overview": "distributed/overview.md",
    "distributed/coordinator": "distributed/coordinator.md",
    "distributed/hub-transport": "distributed/hub-transport.md",
    "distributed/outer-loop": "distributed/outer-loop.md",
    "distributed/tensor-format": "distributed/tensor-format.md",
    "operations/packaging": "operations/packaging.md",
    "operations/testing": "operations/testing.md",
    "operations/troubleshooting": "operations/troubleshooting.md",
    "operations/security-and-limitations": "operations/security-and-limitations.md",
    "operations/agent-skill": "operations/agent-skill.md",
    "examples/shipped-configs": "examples/shipped-configs.md",
    "examples/shipped-examples": "examples/shipped-examples.md",
    "tutorials/custom-data": "tutorials/custom-data.md",
    "tutorials/custom-model": "tutorials/custom-model.md",
    "tutorials/local-performance": "tutorials/local-performance.md",
    "tutorials/checkpoint-resume": "tutorials/checkpoint-resume.md",
    "tutorials/observability": "tutorials/observability.md",
    "appendix/glossary": "appendix/glossary.md",
    "appendix/test-map": "appendix/test-map.md",
}

ADMONITION = re.compile(r"^:::(tip|info|caution|warning|danger|note)\s*(.*)$")
HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
FENCE = re.compile(r"^\s*```")


def strip_frontmatter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 3)
    if end == -1:
        return {}, text
    block = text[4:end]
    body = text[end + 5 :]
    meta: dict[str, str] = {}
    for line in block.splitlines():
        if ":" in line and not line.startswith((" ", "\t")):
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip()
    return meta, body


def _page_public_url(page: str) -> str:
    route = page[:-3] if page.endswith(".md") else page
    if route == "index":
        route = ""
    elif route.endswith("/index"):
        route = route[: -len("/index")]
    return f"{PUBLIC_DOCS_URL}/docs" + (f"/{route}" if route else "")


def resolve_link(source: str, target: str) -> str | None:
    path_part, _, fragment = target.partition("#")
    if target.startswith("/docs"):
        route = path_part[len("/docs") :].strip("/")
        page = ROUTE_TO_PAGE.get(route)
        fallback = PUBLIC_DOCS_URL + target
    elif target.startswith(("/", "http://", "https://", "mailto:")):
        return None
    else:
        base = Path(source).parent.as_posix()
        joined = posixpath.normpath(posixpath.join(base, path_part))
        page = joined if joined.endswith(".md") else f"{joined}.md"
        fallback = _page_public_url(page) + (f"#{fragment}" if fragment else "")
    if page is None:
        return fallback if target.startswith("/docs") else None
    ref = PAGE_TO_REF.get(page)
    if ref is not None:
        return ref
    if (DOCS / page).exists():
        return _page_public_url(page) + (f"#{fragment}" if fragment else "")
    return fallback if target.startswith("/docs") else None


def rewrite_links(text: str, source: str) -> str:
    def sub(match: re.Match[str]) -> str:
        label, target = match.group(1), match.group(2)
        resolved = resolve_link(source, target)
        return f"[{label}]({resolved})" if resolved else match.group(0)

    return re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", sub, text)


def convert_admonitions(lines: list[str]) -> list[str]:
    out: list[str] = []
    index = 0
    while index < len(lines):
        match = ADMONITION.match(lines[index])
        if not match:
            out.append(lines[index])
            index += 1
            continue
        kind, title = match.group(1), match.group(2).strip()
        heading = f"**{kind.capitalize()}**" + (f" — {title}" if title else "")
        block: list[str] = []
        index += 1
        while index < len(lines) and lines[index].strip() != ":::":
            block.append(lines[index])
            index += 1
        index += 1
        out.append(f"> {heading}")
        out.append(">")
        for entry in block:
            out.append(f"> {entry}" if entry.strip() else ">")
    return out


def demote_headings(lines: list[str]) -> list[str]:
    out: list[str] = []
    in_fence = False
    for line in lines:
        if FENCE.match(line):
            in_fence = not in_fence
            out.append(line)
            continue
        if not in_fence:
            match = HEADING.match(line)
            if match:
                hashes, text = match.group(1), match.group(2)
                if len(hashes) < 6:
                    hashes += "#"
                out.append(f"{hashes} {text}")
                continue
        out.append(line)
    return out


def port_page(page: str) -> str:
    source_path = DOCS / page
    text = source_path.read_text(encoding="utf-8")
    meta, body = strip_frontmatter(text)
    title = meta.get("title") or page.replace("/", " ").replace(".md", "").title()
    description = meta.get("description", "")
    lines = body.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines:
        first = HEADING.match(lines[0])
        if first and len(first.group(1)) == 1:
            lines.pop(0)
    lines = convert_admonitions(demote_headings(lines))
    body_text = rewrite_links("\n".join(lines), page)
    header = [f"## {title}", ""]
    if description:
        header += [f"_{description}_", ""]
    return "\n".join(header) + body_text.strip() + "\n"


def render_references() -> tuple[dict[str, str], int]:
    rendered: dict[str, str] = {}
    lines_written = 0
    for ref, pages in LAYOUT.items():
        for page in pages:
            if not (DOCS / page).exists():
                raise FileNotFoundError(f"missing source page: {page}")
        body = "\n\n---\n\n".join(port_page(page) for page in pages)
        title = ref[:-3].replace("-", " ").title()
        rendered[ref] = f"# {title}\n\n{body.rstrip()}\n"
        lines_written += len(body.splitlines())
    return rendered, lines_written


def package_files(rendered: dict[str, str]) -> dict[str, str]:
    """Return the wheel-bundled mirror of SKILL.md, references, and scripts."""
    files: dict[str, str] = {}
    skill_md = SKILL / "SKILL.md"
    if not skill_md.is_file():
        raise FileNotFoundError(f"missing {skill_md}")
    files["SKILL.md"] = skill_md.read_text(encoding="utf-8")
    for name, content in rendered.items():
        files[f"references/{name}"] = content
    scripts = SKILL / "scripts"
    if scripts.is_dir():
        for script in sorted(scripts.glob("*.py")):
            files[f"scripts/{script.name}"] = script.read_text(encoding="utf-8")
    return files


def write_bundle() -> int:
    rendered, lines_written = render_references()
    REFS.mkdir(parents=True, exist_ok=True)
    for stale in REFS.glob("*.md"):
        if stale.name not in rendered:
            stale.unlink()
    for name, content in rendered.items():
        (REFS / name).write_text(content, encoding="utf-8")
    PACKAGE_SKILL.mkdir(parents=True, exist_ok=True)
    bundle = package_files(rendered)
    expected_paths = {PACKAGE_SKILL / name for name in bundle}
    for path in PACKAGE_SKILL.rglob("*"):
        if path.is_file() and path not in expected_paths:
            path.unlink()
    for name, content in bundle.items():
        target = PACKAGE_SKILL / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    print(
        f"wrote {len(rendered)} reference files ({lines_written} lines) "
        f"and {len(bundle)} bundled skill files"
    )
    return 0


def check_references() -> int:
    rendered, _ = render_references()
    existing = {path.name: path for path in REFS.glob("*.md")} if REFS.is_dir() else {}
    problems: list[str] = []
    for name, expected in rendered.items():
        path = existing.get(name)
        if path is None:
            problems.append(f"missing reference: {name}")
        elif path.read_text(encoding="utf-8") != expected:
            problems.append(f"stale reference: {name}")
    for name in sorted(set(existing) - set(rendered)):
        problems.append(f"unexpected reference: {name}")
    bundle = package_files(rendered)
    for name, expected in bundle.items():
        path = PACKAGE_SKILL / name
        if not path.is_file():
            problems.append(f"missing bundled skill file: {name}")
        elif path.read_text(encoding="utf-8") != expected:
            problems.append(f"stale bundled skill file: {name}")
    if PACKAGE_SKILL.is_dir():
        for path in sorted(PACKAGE_SKILL.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(PACKAGE_SKILL)
            if "__pycache__" in relative.parts or path.suffix in {".pyc", ".pyo"}:
                continue
            if relative.as_posix() not in bundle:
                problems.append(f"unexpected bundled skill file: {relative}")
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        print(
            "Agent Skill references are out of date; run "
            "python docs-site/scripts/build_skill.py",
            file=sys.stderr,
        )
        return 1
    print(f"Agent Skill references and bundle are current ({len(rendered)} references)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args == ["--check"]:
        try:
            return check_references()
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
    if args:
        print("usage: build_skill.py [--check]", file=sys.stderr)
        return 2
    try:
        return write_bundle()
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
