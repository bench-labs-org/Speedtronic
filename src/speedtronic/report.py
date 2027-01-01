"""Offline run manifest and self-contained HTML report card."""

from __future__ import annotations

import html
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from ._io import atomic_write_text


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip() or None
    except Exception:
        pass
    return None


def _svg_loss_chart(metrics: list[dict[str, Any]]) -> str:
    points: list[tuple[float, float]] = []
    for metric in metrics:
        loss = metric.get("loss")
        step = metric.get("step")
        if isinstance(loss, (int, float)) and isinstance(step, (int, float)):
            points.append((float(step), float(loss)))
    if len(points) < 1:
        return "<p>No loss points were recorded.</p>"
    width, height, pad = 720, 220, 28
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1e-9)
    coords = []
    for x, y in points:
        sx = pad + (x - min_x) / span_x * (width - 2 * pad)
        sy = height - pad - (y - min_y) / span_y * (height - 2 * pad)
        coords.append(f"{sx:.1f},{sy:.1f}")
    polyline = " ".join(coords)
    aria = (
        f"Line chart of training loss across {len(points)} recorded steps; "
        f"minimum {min_y:.4g}, maximum {max_y:.4g}."
    )
    return (
        f'<svg role="img" aria-label="{html.escape(aria)}" viewBox="0 0 {width} {height}" '
        f'width="100%" height="220" xmlns="http://www.w3.org/2000/svg">'
        f"<title>{html.escape(aria)}</title>"
        '<rect x="0" y="0" width="100%" height="100%" fill="#f8fafc"/>'
        f'<polyline fill="none" stroke="#3f5fd7" stroke-width="3" points="{polyline}"/>'
        "</svg>"
    )


def _config_summary(config: Any) -> dict[str, Any]:
    if config is None or not hasattr(config, "to_dict"):
        return {}
    try:
        return config.to_dict(redact_secrets=True)
    except Exception:
        return {}


def write_run_report(
    output_dir: str | Path,
    config: Any,
    trainer: Any,
    result: Any,
    *,
    checkpoint_path: str | None = None,
) -> dict[str, Path]:
    """Write ``run_manifest.json`` and ``report.html`` without network access."""

    import torch

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    device = str(getattr(trainer, "device", "unknown"))
    precision = getattr(getattr(trainer, "precision", None), "mode", "unknown")
    parameters = (
        sum(parameter.numel() for parameter in trainer.model.parameters())
        if getattr(trainer, "model", None) is not None
        else None
    )
    manifest = {
        "schema_version": 1,
        "package_version": __version__,
        "created_at": created_at,
        "run_name": getattr(getattr(config, "run", None), "name", None),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "git_commit": _git_commit(),
        "device": device,
        "precision": precision,
        "model_parameters": parameters,
        "seed": getattr(getattr(config, "run", None), "seed", None),
        "steps": result.steps,
        "samples": result.samples,
        "tokens": result.tokens,
        "final_loss": result.final_loss,
        "elapsed_s": result.elapsed_s,
        "timings": {
            "forward_s": getattr(result, "forward_time_s", 0.0),
            "backward_optim_s": getattr(result, "backward_optim_time_s", 0.0),
            "sync_s": getattr(result, "sync_time_s", 0.0),
            "checkpoint_s": getattr(result, "checkpoint_time_s", 0.0),
        },
        "tokens_per_second": (result.tokens / result.elapsed_s if result.elapsed_s else None),
        "steps_per_second": result.steps / result.elapsed_s if result.elapsed_s else None,
        "checkpoint": checkpoint_path,
        "config": _config_summary(config),
    }
    manifest_path = directory / "run_manifest.json"
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2, default=str) + "\n")

    rows = []
    for metric in result.metrics[-50:]:
        rows.append(
            "<tr>"
            + "".join(
                f"<td>{html.escape(str(metric.get(key, '')))}</td>"
                for key in ("step", "loss", "lr", "steps_per_sec", "eta_s", "samples", "tokens")
            )
            + "</tr>"
        )
    rows_html = "\n".join(rows)
    chart = _svg_loss_chart(result.metrics)
    run_name = html.escape(str(manifest["run_name"] or "run"))
    title = f"Speedtronic run report — {run_name}"
    html_text = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; color: #111827;
       background: #ffffff; margin: 0; padding: 2rem; line-height: 1.5; }}
main {{ max-width: 960px; margin: 0 auto; }}
h1 {{ font-size: 1.7rem; margin-top: 0; }}
section {{ margin: 1.5rem 0; }}
table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }}
th, td {{ border: 1px solid #d1d5db; padding: 0.35rem 0.5rem; text-align: right; }}
th {{ background: #eef2ff; }}
dt {{ font-weight: 600; }} dd {{ margin: 0 0 0.35rem 0; }}
@media print {{ body {{ padding: 0; }} }}
</style>
</head>
<body><main>
<h1>{title}</h1>
<p><strong>Speedtronic {html.escape(__version__)}</strong> · {html.escape(created_at)} ·
{html.escape(device)} · {html.escape(str(precision))}</p>
<section>
<h2>Summary</h2>
<dl>
<dt>Steps</dt><dd>{result.steps}</dd>
<dt>Samples</dt><dd>{result.samples}</dd>
<dt>Tokens</dt><dd>{result.tokens}</dd>
<dt>Final loss</dt><dd>{result.final_loss}</dd>
<dt>Elapsed</dt><dd>{result.elapsed_s:.6g} s</dd>
<dt>Parameters</dt><dd>{parameters}</dd>
<dt>Checkpoint</dt><dd>{html.escape(str(checkpoint_path or "none"))}</dd>
</dl>
</section>
<section>
<h2>Loss</h2>
{chart}
</section>
<section>
<h2>Recent steps</h2>
<table>
<thead><tr><th>step</th><th>loss</th><th>lr</th><th>steps/s</th><th>ETA (s)</th>
<th>samples</th><th>tokens</th></tr></thead>
<tbody>
{rows_html}
</tbody>
</table>
</section>
<section>
<h2>Configuration</h2>
<pre>{html.escape(json.dumps(manifest["config"], indent=2, default=str))}</pre>
</section>
</main></body></html>
"""
    report_path = directory / "report.html"
    atomic_write_text(report_path, html_text)
    return {"manifest": manifest_path, "report": report_path}


__all__ = ["write_run_report"]
