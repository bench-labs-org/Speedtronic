#!/usr/bin/env python3
"""Render the built Speedtronic documentation into a single print-ready PDF.

Docusaurus has no first-party PDF export, so this script drives a headless
browser instead:

1. Read the sidebar to obtain the canonical page order.
2. Visit each page, wait for Mermaid diagrams to finish rendering, then capture
   the live DOM (so client-rendered SVG diagrams are preserved).
3. Namespace every ``id``/fragment href per page so anchors stay unique once
   the pages are concatenated into one document.
4. Emit a cover page, a linked table of contents, and the merged body, then
   print to PDF with running headers and page numbers.

Usage (from ``docs-site/``)::

    python scripts/build_pdf.py [--output path.pdf]
"""

from __future__ import annotations

import argparse
import html
import os
import re
import shutil
import sys
import time
from datetime import date
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
BUILD = ROOT / "build"
DEFAULT_OUTPUT = ROOT / "static" / "pdf" / "speedtronic-documentation.pdf"
BASE_URL = "http://127.0.0.1:8765"
PUBLIC_DOCS_URL = "https://speedtronic-docs.pages.dev"
TITLE = "Speedtronic Documentation"


def project_version() -> str:
    version_file = REPO / "src" / "speedtronic" / "_version.py"
    match = re.search(
        r'^__version__\s*=\s*["\']([^"\']+)["\']',
        version_file.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    if not match:
        raise RuntimeError(f"could not read __version__ from {version_file}")
    return match.group(1)


VERSION = project_version()


def docs_fingerprint() -> str:
    """Return a stable hash of the documentation sources rendered into the PDF."""
    import hashlib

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


DOCS_HASH = docs_fingerprint()

# Wait for this long for Mermaid to finish before capturing a page.
MERMAID_TIMEOUT_MS = 20_000


def slugify(route: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", route.lower()).strip("-") or "docs"


def page_url(route: str) -> str:
    """Map a docs route to its built file.

    ``trailingSlash`` is false, so the overview lives at ``/docs.html``. Using
    ``/docs`` would hit the real ``build/docs/`` directory and return a
    directory listing instead of the page.
    """
    return f"{BASE_URL}/docs.html" if not route else f"{BASE_URL}/docs/{route}.html"


ORDER_JS = """
() => {
  const out = [];
  const nav = document.querySelector("nav[aria-label='Docs sidebar']");
  if (!nav) return out;
  const seen = new Set();
  const walk = (listEl, category) => {
    for (const li of listEl.children) {
      if (!li.classList.contains('menu__list-item')) continue;
      const cat = li.classList.contains('theme-doc-sidebar-item-category')
        ? li
        : li.querySelector(':scope > .theme-doc-sidebar-item-category');
      let group = category;
      if (cat) {
        const label = cat.querySelector('.categoryLinkLabel, span');
        group = label ? label.textContent.trim() : category;
      }
      const link = li.querySelector(':scope > .theme-doc-sidebar-item-link > a.menu__link')
                || li.querySelector(':scope > a.menu__link');
      if (link) {
        const href = link.getAttribute('href') || '';
        if (href.startsWith('/docs')) {
          const route = href.replace('/docs', '').replace(/^\\//, '').replace(/\\/$/, '');
          if (!seen.has(route)) {
            seen.add(route);
            out.push({category: group, title: link.innerText.trim(), route});
          }
        }
      }
      const nested = li.querySelector(':scope > ul.menu__list');
      if (nested) walk(nested, group);
    }
  };
  const root = nav.querySelector('ul.menu__list');
  if (root) walk(root, '');
  return out;
}
"""


def read_doc_order(page) -> list[tuple[str, str, str]]:
    """Return ``(category, title, route)`` triples in sidebar order.

    Category headers are also ``<a class="menu__link">`` elements, so they are
    excluded from the page list and instead used to group the table of
    contents.
    """
    page.goto(page_url(""), wait_until="networkidle")
    page.wait_for_selector(
        "nav[aria-label='Docs sidebar'] a.menu__link", state="attached", timeout=30_000
    )
    entries = page.evaluate(ORDER_JS)
    return [(e["category"], e["title"], e["route"]) for e in entries]


def wait_for_mermaid(page) -> int:
    """Block until every Mermaid container holds a rendered SVG."""
    containers = page.evaluate(
        """() => document.querySelectorAll(
             '.docusaurus-mermaid-container, pre.mermaid').length"""
    )
    if containers == 0:
        return 0
    deadline = time.time() + MERMAID_TIMEOUT_MS / 1000
    pending = containers
    while time.time() < deadline:
        pending = page.evaluate(
            """() => Array.from(document.querySelectorAll(
                 '.docusaurus-mermaid-container, pre.mermaid'))
               .filter(el => !el.querySelector('svg')).length"""
        )
        if pending == 0:
            break
        page.wait_for_timeout(100)
    if pending:
        raise RuntimeError(f"{pending} Mermaid diagram(s) did not render before timeout")
    return page.locator(".docusaurus-mermaid-container svg").count()


def capture_page(page, route: str) -> tuple[str, str, int]:
    """Return ``(route, article_html, diagram_count)`` for one documentation page."""
    url = page_url(route)
    page.goto(url, wait_until="networkidle")
    page.wait_for_selector("article .theme-doc-markdown", timeout=30_000)
    diagrams = wait_for_mermaid(page)
    article = page.locator("article").first
    body = article.inner_html()
    return route, body, diagrams


SVG_BLOCK = re.compile(r"<svg\b.*?</svg>", re.S)


def namespace_ids(markup: str, prefix: str) -> str:
    """Prefix element ids and same-document fragment hrefs to avoid collisions.

    ``<svg>`` blocks are left untouched on purpose. Mermaid scopes all of its
    styling through an id selector that also appears inside the SVG's embedded
    ``<style>`` text; renaming only the attribute would break every rule and
    leave the diagram filled black.
    """

    def fix_segment(segment: str) -> str:
        segment = re.sub(r'id="([^"]+)"', lambda m: f'id="{prefix}-{m.group(1)}"', segment)
        return re.sub(r'href="#([^"]+)"', lambda m: f'href="#{prefix}-{m.group(1)}"', segment)

    out: list[str] = []
    cursor = 0
    for match in SVG_BLOCK.finditer(markup):
        out.append(fix_segment(markup[cursor : match.start()]))
        out.append(match.group(0))
        cursor = match.end()
    out.append(fix_segment(markup[cursor:]))
    return "".join(out)


def rewrite_site_links(markup: str, routes: set[str]) -> str:
    """Map root-relative documentation links to internal anchors or public URLs."""

    def replace(match: re.Match[str]) -> str:
        attribute, target = match.group(1), match.group(2)
        path, separator, fragment = target.partition("#")
        if path.startswith("/docs"):
            route = path[len("/docs") :].strip("/")
            if route in routes:
                return f'{attribute}="#page-{slugify(route)}"'
            suffix = f"#{fragment}" if separator else ""
            return f'{attribute}="{PUBLIC_DOCS_URL}/docs/{route}{suffix}"'
        if path.startswith("/") and not path.startswith("//"):
            suffix = f"#{fragment}" if separator else ""
            return f'{attribute}="{PUBLIC_DOCS_URL}{path}{suffix}"'
        return match.group(0)

    return re.sub(r'(href|src)="([^"]+)"', replace, markup)


def strip_nav_chrome(markup: str) -> str:
    """Remove breadcrumbs, pagination and edit links that do not print well."""
    for pattern in (
        r'<nav class="theme-doc-breadcrumbs.*?</nav>',
        r'<nav class="docusaurus-mt-lg pagination-nav.*?</nav>',
        r'<div class="tocCollapsible.*?</div>',
    ):
        markup = re.sub(pattern, "", markup, flags=re.S)
    return markup


PRINT_CSS = """
@page { size: Letter; margin: 18mm 16mm 16mm; }
* { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
html, body { background: #fff !important; color: #111 !important; }
:root, [data-theme='dark'], [data-theme='light'] {
  --ifm-color-emphasis-0: #fff; --ifm-color-emphasis-100: #1b1b1d;
  --ifm-background-color: #fff; --ifm-font-color-base: #111;
  --ifm-heading-color: #111; --ifm-toc-border-color: #d0d0d0;
}
body { font-family: "Liberation Sans", Arial, Helvetica, sans-serif;
       font-size: 10.5pt; line-height: 1.5; margin: 0; }
h1, h2, h3, h4, h5, h6 { font-family: "Liberation Sans", Arial, Helvetica, sans-serif; }

.cover { height: 238mm; display: flex; flex-direction: column;
         justify-content: center; align-items: center; text-align: center;
         page-break-after: always; }
.cover img { width: 30mm; height: 30mm; margin-bottom: 8mm; }
.cover h1 { font-size: 30pt; margin: 0 0 6mm; letter-spacing: -0.5pt; }
.cover .sub { font-size: 13pt; color: #333; margin: 0 0 14mm; }
.cover .meta { font-size: 10pt; color: #555; line-height: 1.9; }
.cover .meta code { font-size: 9.5pt; }

.toc { page-break-after: always; }
.toc h2 { font-size: 17pt; margin: 0 0 3mm; }
.toc ol { list-style: none; padding-left: 0; margin: 0;
          columns: 2; column-gap: 7mm; column-fill: balance; }
.toc li { margin: 0 0 0.7mm; font-size: 8.2pt; line-height: 1.25; break-inside: avoid; }
.toc a { color: #111; text-decoration: none; display: flex;
         align-items: baseline; gap: 1.8mm; }
.toc a .t { flex: 0 1 auto; }
.toc a .dots { flex: 1 1 auto; border-bottom: 0.6pt dotted #999;
               min-width: 4mm; transform: translateY(-1pt); }
.toc a .n { flex: 0 0 auto; color: #444; font-variant-numeric: tabular-nums; }
.toc .grp { font-weight: 700; margin-top: 1.8mm; font-size: 8.7pt;
            break-after: avoid; }
.toc li:first-child { margin-top: 0; }

.quickref { page-break-after: always; }
.quickref h2 { font-size: 17pt; margin: 0 0 3mm; }
.quickref p { margin: 0 0 2.5mm; font-size: 9.5pt; }
.quickref .cols { display: grid; grid-template-columns: 1fr 1fr; gap: 5mm; }
.quickref .card { border: 0.7pt solid #c8cdd3; border-radius: 3pt;
                  padding: 2.5mm 3mm; background: #f7f9fb; break-inside: avoid; }
.quickref .card h3 { font-size: 10pt; margin: 0 0 1.5mm; }
.quickref .card pre { font-size: 7.6pt; margin: 1.5mm 0 0; padding: 2mm;
                      page-break-inside: avoid; }
.quickref ul { margin: 1mm 0 0 4mm; padding: 0; font-size: 8.6pt; }
.quickref li { margin-bottom: 0.8mm; }
.large-print body { font-size: 13pt; line-height: 1.6; }
.large-print pre { font-size: 10.2pt; }
.large-print :not(pre) > code { font-size: 10.5pt; }
.large-print table { font-size: 11pt; }
.large-print .toc li { font-size: 10pt; margin-bottom: 1.1mm; }
.large-print .toc .grp { font-size: 10.5pt; }
.large-print h2 { font-size: 17pt; }
.large-print h3 { font-size: 14pt; }
.large-print h4, .large-print h5, .large-print h6 { font-size: 12.5pt; }
.large-print section.doc h1 { font-size: 24pt; }

section.doc { page-break-before: always; }
section.doc h1 { font-size: 20pt; margin: 0 0 5mm; padding-bottom: 2mm;
                 border-bottom: 1.5pt solid #d0d0d0; }
h2 { font-size: 14pt; margin: 6mm 0 2.5mm; page-break-after: avoid; }
h3 { font-size: 12pt; margin: 4.5mm 0 2mm; page-break-after: avoid; }
h4, h5, h6 { font-size: 10.5pt; margin: 3.5mm 0 1.5mm; page-break-after: avoid; }
p, li { orphans: 3; widows: 3; }

pre { display: flow-root; background: #f6f8fa !important; border: 1pt solid #d8dee4;
      border-radius: 3pt; padding: 2.5mm 3mm; font-size: 8.2pt; line-height: 1.42;
      overflow: visible; white-space: pre-wrap; word-break: break-word;
      page-break-inside: avoid; }
pre > code { display: block !important; float: none !important;
             white-space: pre-wrap !important; font-size: inherit; }
code { font-family: "Liberation Mono", "DejaVu Sans Mono", monospace; }
:not(pre) > code { background: #f0f2f4; padding: 0.3mm 1.1mm; border-radius: 2pt;
                   font-size: 8.8pt; }
pre .token { color: #1f2328 !important; }
pre .token.comment { color: #4b5563 !important; font-style: italic; }
pre .token.keyword, pre .token.operator, pre .token.boolean { color: #7c1d6f !important; }
pre .token.string, pre .token.char, pre .token.regex { color: #0b5d34 !important; }
pre .token.function, pre .token.class-name { color: #0b4fa8 !important; }
pre .token.number, pre .token.builtin { color: #8a3b00 !important; }

table { border-collapse: collapse; width: 100%; margin: 3mm 0; font-size: 9pt;
        break-inside: auto; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td { border: 0.6pt solid #c8cdd3; padding: 1.6mm 2mm; text-align: left;
         vertical-align: top; }
th { background: #eef1f4; font-weight: 700; }

blockquote { margin: 3mm 0; padding: 1.5mm 3mm; border-left: 2.5pt solid #b9c0c8;
             background: #f7f9fb; break-inside: auto; }

.docusaurus-mermaid-container { text-align: center; margin: 4mm 0;
                                page-break-inside: avoid; }
.docusaurus-mermaid-container svg { width: auto !important; height: auto !important;
                                    max-width: 100%; max-height: 220mm; }

a { color: #0b5cad; text-decoration: none; }
.admonition { border-left: 3pt solid #6b7a8a; background: #f5f7f9;
              padding: 2mm 3mm; margin: 3mm 0; page-break-inside: avoid; }
.alert { --ifm-alert-foreground: #111; }
hr { border: 0; border-top: 0.6pt solid #d0d0d0; margin: 5mm 0; }
img, svg { max-width: 100%; }
.pagination-nav, .theme-doc-breadcrumbs, .hash-link { display: none !important; }
"""


QUICK_REFERENCE = """
<section class="quickref" id="quick-reference">
  <h2>Quick reference</h2>
  <p>Speedtronic runs from one strict configuration: <code>init</code>, validate,
  plan, train, and resume are all one command each.</p>
  <div class="cols">
    <div class="card">
      <h3>First run and preflight</h3>
      <pre><code>pip install speedtronic
speedtronic init --template smoke -o smoke.yaml
speedtronic validate --config smoke.yaml --check
speedtronic plan --config smoke.yaml
speedtronic train --config smoke.yaml --device cpu --max-steps 20</code></pre>
    </div>
    <div class="card">
      <h3>Common overrides and tools</h3>
      <pre><code>speedtronic train --config - --set run.name=demo \
  --set optimizer.name=muon --quiet --summary-json run.json
speedtronic checkpoint list --directory runs/demo/checkpoints
speedtronic checkpoint inspect runs/demo/checkpoints/step_000000000020.pt
speedtronic bench --config-a a.yaml --config-b b.yaml --steps 20
speedtronic skill install --target both
speedtronic schema --output speedtronic.schema.json</code></pre>
    </div>
    <div class="card">
      <h3>Minimal config</h3>
      <pre><code>run:
  name: demo
  max_steps: 100
  device: cpu
model:
  name: reference_transformer
  vocab_size: 256
  max_seq_len: 64
  n_layer: 2
  n_head: 4
  d_model: 64
data:
  block_size: 64
  micro_batch_size: 2
  target_batch_size: 8
optimizer:
  name: adamw
  lr: 3e-4
precision:
  mode: auto</code></pre>
    </div>
    <div class="card">
      <h3>Where things live</h3>
      <ul>
        <li><code>output_dir/checkpoints/</code> — resumable safe checkpoints</li>
        <li><code>output_dir/run_manifest.json</code> — provenance and timings</li>
        <li><code>output_dir/report.html</code> — offline loss report card</li>
        <li><code>logging.json_file</code> — JSONL metric stream (relative to output_dir)</li>
        <li><code>.agents/skills/speedtronic/</code> — installed training Agent Skill</li>
        <li>Default ports/credentials: none; Hugging Face uses SDK env auth by default</li>
      </ul>
      <p>Docs: <code>speedtronic-docs.pages.dev</code> · Source:
      <code>github.com/bench-labs-org/Speedtronic</code></p>
    </div>
  </div>
</section>
"""


def build_html(
    pages: list[tuple[str, str, str, str]],
    css_href: str,
    generated: str,
    page_numbers: dict[str, int] | None = None,
    *,
    large_print: bool = False,
) -> str:
    """Assemble the merged print document.

    ``pages`` holds ``(category, title, route, markup)``. When
    ``page_numbers`` is omitted the table of contents renders placeholder
    numbers of the same width, so a second pass cannot shift pagination and
    invalidate the page numbers it is about to embed.
    """
    counts = page_numbers or {}
    width = len(str(max(counts.values(), default=999))) if counts else 3

    toc: list[str] = []
    current: str | None = None
    for category, title, route, _ in pages:
        if category and category != current:
            current = category
            toc.append(f'<li class="grp">{html.escape(category)}</li>')
        number = counts.get(route, 0)
        toc.append(
            f'<li><a href="#page-{slugify(route)}">'
            f'<span class="t">{html.escape(title)}</span>'
            f'<span class="dots"></span>'
            f'<span class="n">{number if number else "&nbsp;" * width}</span></a></li>'
        )

    body: list[str] = []
    for _, _, route, markup in pages:
        body.append(f'<section class="doc" id="page-{slugify(route)}">{markup}</section>')

    body_class = ' class="large-print"' if large_print else ""
    variant_note = " · Large Print" if large_print else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{TITLE} {VERSION}{variant_note}</title>
<link rel="stylesheet" href="{css_href}">
<style>{PRINT_CSS}</style>
</head><body{body_class}>
<div class="cover">
  <img src="img/speedtronic-logo.png" alt="Speedtronic logo">
  <h1>{TITLE}</h1>
  <p class="sub">GPU-agnostic PyTorch training, built for speed</p>
  <div class="meta">
    Version <code>{VERSION}</code><br>
    Generated {generated}{variant_note}<br>
    <code>github.com/bench-labs-org/Speedtronic</code><br>
    <code>speedtronic-docs.pages.dev</code>
  </div>
</div>
{QUICK_REFERENCE}
<div class="toc">
  <h2>Contents</h2>
  <ol>{"".join(toc)}</ol>
</div>
{"".join(body)}
</body></html>"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--large-print-output",
        type=Path,
        default=None,
        help="large-print PDF destination (default: speedtronic-documentation-large-print.pdf)",
    )
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if not (BUILD / "index.html").exists():
        print(f"error: {BUILD} not found. Run `npm run build` first.", file=sys.stderr)
        return 1

    global BASE_URL
    BASE_URL = f"http://127.0.0.1:{args.port}"

    import http.server
    import socketserver
    import threading

    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(BUILD))
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", args.port), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            run(args)
        finally:
            server.shutdown()
    return 0


def postprocess_pdf(
    path: Path,
    pages: list[tuple[str, str, str, str]],
    numbers: dict[str, int],
    *,
    large_print: bool = False,
) -> None:
    """Add metadata, outline, language, and remove cover header/footer chrome."""

    import pymupdf

    doc = pymupdf.open(path)
    metadata = dict(doc.metadata or {})
    suffix = " — Large Print" if large_print else ""
    metadata.update(
        {
            "title": f"{TITLE} {VERSION}{suffix}",
            "author": "BenchLabs",
            "subject": f"Speedtronic {VERSION} documentation{' (large print)' if large_print else ''}",
            "keywords": (
                "Speedtronic, PyTorch, Muon, DumbDiLoCo, shapes, training, "
                f"docs-sha256:{DOCS_HASH}"
            ),
            "creator": "Speedtronic docs builder",
        }
    )
    doc.set_metadata(metadata)
    try:
        doc.set_language("en-US")
    except Exception:
        pass

    # Chromium's header/footer templates apply to every page; remove them on
    # the cover only, leaving the interior headers/page numbers intact.
    cover = doc[0]
    width, height = cover.rect.width, cover.rect.height
    top = pymupdf.Rect(0, 0, width, 15 * 72 / 25.4)
    bottom = pymupdf.Rect(0, height - 14 * 72 / 25.4, width, height)
    for rect in (top, bottom):
        cover.add_redact_annot(rect, fill=(1, 1, 1))
    cover.apply_redactions()

    outline: list[list[object]] = []
    current: str | None = None
    for category, title, route, _ in pages:
        if category and category != current:
            current = category
            outline.append([1, category, numbers[route]])
        level = 2 if category else 1
        if not outline:
            level = 1
        outline.append([level, title, numbers[route]])
    if outline:
        doc.set_toc(outline)

    temporary = path.with_name(f".{path.name}.post.pdf")
    try:
        doc.save(temporary, garbage=4, deflate=True, deflate_fonts=True)
    finally:
        doc.close()
    os.replace(temporary, path)


def run(args) -> None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        # The site defaults to dark mode; Mermaid bakes its theme into the SVG,
        # so capture under a light colour scheme or diagrams print as black
        # blocks on white paper.
        context = browser.new_context(
            viewport={"width": 1280, "height": 1800}, color_scheme="light"
        )
        page = context.new_page()
        order = read_doc_order(page)
        if not order:
            raise SystemExit("no documentation pages found in the sidebar")
        print(f"discovered {len(order)} pages from the sidebar")

        routes = {route for _, _, route in order}
        pages: list[tuple[str, str, str, str]] = []
        diagrams = 0
        for index, (category, title, route) in enumerate(order, 1):
            _, markup, count = capture_page(page, route)
            diagrams += count
            markup = strip_nav_chrome(namespace_ids(markup, f"page-{slugify(route)}"))
            markup = rewrite_site_links(markup, routes)
            pages.append((category, title or route or "Overview", route, markup))
            print(f"  [{index:2d}/{len(order)}] {route or '/'}  ({count} diagrams)")

        css_files = sorted((BUILD / "assets" / "css").glob("*.css"))
        css_href = f"assets/css/{css_files[0].name}" if css_files else ""
        generated = date.today().isoformat()
        temp = BUILD / "__print.html"

        def render(
            target: Path, numbers: dict[str, int] | None, *, large_print: bool = False
        ) -> None:
            temp.write_text(
                build_html(pages, css_href, generated, numbers, large_print=large_print),
                encoding="utf-8",
            )
            page.goto(f"{BASE_URL}/__print.html", wait_until="load")
            page.emulate_media(media="print")
            page.wait_for_timeout(500)
            page.pdf(
                path=str(target),
                format="Letter",
                print_background=True,
                display_header_footer=True,
                outline=True,
                tagged=True,
                header_template=(
                    '<div style="font-size:8pt;width:100%;padding:0 16mm;color:#555;'
                    'font-family:sans-serif;display:flex;justify-content:space-between;">'
                    f"<span>{TITLE}</span><span>Speedtronic {VERSION}</span></div>"
                ),
                footer_template=(
                    '<div style="font-size:8pt;width:100%;padding:0 16mm;color:#555;'
                    'font-family:sans-serif;text-align:center;">'
                    '<span class="pageNumber"></span> / <span class="totalPages"></span></div>'
                ),
                margin={"top": "16mm", "bottom": "14mm", "left": "0", "right": "0"},
            )

        def build_variant(target: Path, *, large_print: bool) -> None:
            import pymupdf

            probe = BUILD / "__probe.pdf"
            render(probe, None, large_print=large_print)
            with pymupdf.open(probe) as doc:
                target_pages: list[int] = []
                for page_index in range(1, doc.page_count):
                    for link in doc[page_index].get_links():
                        if link.get("page") is not None and not link.get("uri"):
                            target_pages.append(int(link["page"]) + 1)
                            if len(target_pages) == len(pages):
                                break
                    if len(target_pages) == len(pages):
                        break
            probe.unlink(missing_ok=True)
            if len(target_pages) != len(pages):
                raise RuntimeError(
                    f"resolved {len(target_pages)} TOC page targets for {len(pages)} sections"
                )
            numbers = {route: target_pages[i] for i, (_, _, route, _) in enumerate(pages)}
            print(f"resolved start pages for {len(numbers)}/{len(pages)} sections")
            # Pass 2: placeholders and real numbers share a width, so the table
            # of contents cannot reflow and invalidate the numbers.
            render(target, numbers, large_print=large_print)
            postprocess_pdf(target, pages, numbers, large_print=large_print)

        try:
            build_variant(args.output, large_print=False)
            large_output = args.large_print_output or args.output.with_name(
                "speedtronic-documentation-large-print.pdf"
            )
            build_variant(large_output, large_print=True)
        finally:
            temp.unlink(missing_ok=True)
        browser.close()

    # Versioned copies make `/pdf/speedtronic-documentation-<version>.pdf`
    # permanent alongside the moving `latest` filename.
    versioned = args.output.with_name(f"speedtronic-documentation-{VERSION}.pdf")
    shutil.copy2(args.output, versioned)
    large_output = args.large_print_output or args.output.with_name(
        "speedtronic-documentation-large-print.pdf"
    )
    large_versioned = large_output.with_name(
        f"speedtronic-documentation-{VERSION}-large-print.pdf"
    )
    shutil.copy2(large_output, large_versioned)

    # The PDF is authored in static/ (the Docusaurus source of truth) but the
    # deployed artifact is build/. Mirroring it here means `build:pdf` can run
    # after `build` without needing a second full build, and a stale copy can
    # never be published by accident.
    if (BUILD / "index.html").exists():
        deployed_dir = BUILD / "pdf"
        deployed_dir.mkdir(parents=True, exist_ok=True)
        for source in (args.output, large_output, versioned, large_versioned):
            shutil.copy2(source, deployed_dir / source.name)

    size_kb = args.output.stat().st_size / 1024
    print(f"\nwrote {args.output} ({size_kb:.0f} KB, {len(pages)} pages, {diagrams} diagrams)")
    print(f"wrote large print: {large_output}")
    print(f"wrote versioned PDF: {versioned}")


if __name__ == "__main__":
    from functools import partial

    raise SystemExit(main())
