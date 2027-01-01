"""Paired A/B benchmark harness with efficiency telemetry."""

from __future__ import annotations

import json
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from .config import ConfigError, SpeedtronicConfig


def _load_for_bench(path: str, assignments: list[str]) -> SpeedtronicConfig:
    from .cli import _apply_set_overrides

    if path == "-":
        import sys

        config = SpeedtronicConfig.from_yaml_text(sys.stdin.read(), source="<stdin>")
    else:
        config = SpeedtronicConfig.load(path)
    if assignments:
        config = _apply_set_overrides(config, assignments)
    return config


def _config_for_run(
    base: SpeedtronicConfig,
    *,
    seed: int,
    device: str | None,
    steps: int | None,
    workdir: Path,
) -> SpeedtronicConfig:
    data = base.to_dict(redact_secrets=False)
    data["run"]["seed"] = seed
    data["run"]["output_dir"] = str(workdir)
    data["data"]["seed"] = seed
    if device:
        data["run"]["device"] = device
    if steps:
        data["run"]["max_steps"] = steps
        data["scheduler"]["max_steps"] = steps
        data["data"]["max_steps"] = None
    data["checkpoint"]["enabled"] = False
    data["logging"]["level"] = "ERROR"
    data["logging"]["file"] = None
    data["logging"]["json_file"] = None
    return SpeedtronicConfig.from_dict(data)


class _EventCollector:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.fallbacks: list[str] = []

    def __call__(self, event: str, payload: dict[str, Any]) -> None:
        self.counts[event] = self.counts.get(event, 0) + 1
        if event == "compile" and payload.get("enabled") is False:
            self.fallbacks.append(f"compile disabled: {payload.get('reason', 'unknown')}")
        if event == "optimizer_step_skipped":
            self.fallbacks.append(f"optimizer step skipped: {payload.get('reason', 'unknown')}")
        if event == "delta_upload_skipped":
            self.fallbacks.append(f"delta upload skipped: {payload.get('reason', 'unknown')}")
        if event == "precision_fallback":
            self.fallbacks.append(str(payload.get("reason", "precision fallback")))
        if event == "shape_warning":
            self.fallbacks.append(f"shape warning: {payload.get('field')}")


def _run_one(
    config: SpeedtronicConfig,
    *,
    seed: int,
    device: str | None,
    steps: int | None,
    peak_tflops: float | None = None,
) -> dict[str, Any]:
    import torch

    from .profiling import memory_usage_bytes
    from .runtime import build_runtime

    with tempfile.TemporaryDirectory(prefix="speedtronic-bench-") as temporary:
        run_config = _config_for_run(
            config, seed=seed, device=device, steps=steps, workdir=Path(temporary)
        )
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        trainer, _ = build_runtime(run_config)
        setup_time = time.perf_counter() - started
        collector = _EventCollector()
        hooks = getattr(trainer.logger, "hooks", None)
        if isinstance(hooks, list):
            hooks.append(collector)
        if getattr(trainer.precision, "fallback_reason", None):
            collector.fallbacks.append(f"precision fallback: {trainer.precision.fallback_reason}")
        result = trainer.fit()
        peak_memory = memory_usage_bytes()
        if torch.cuda.is_available():
            peak_memory = int(torch.cuda.max_memory_allocated())
        tokens_per_second = result.tokens / max(result.elapsed_s, 1e-9)
        parameters = sum(parameter.numel() for parameter in trainer.model.parameters())
        return {
            "seed": seed,
            "steps": result.steps,
            "samples": result.samples,
            "tokens": result.tokens,
            "final_loss": result.final_loss,
            "elapsed_s": result.elapsed_s,
            "setup_time_s": setup_time,
            "steps_per_sec": result.steps / max(result.elapsed_s, 1e-9),
            "tokens_per_sec": tokens_per_second,
            "forward_time_s": result.forward_time_s,
            "backward_optim_time_s": result.backward_optim_time_s,
            "sync_time_s": result.sync_time_s,
            "checkpoint_time_s": result.checkpoint_time_s,
            "peak_memory_bytes": peak_memory,
            "estimated_flops_per_step": 6 * parameters * (result.tokens / max(result.steps, 1)),
            "estimated_flops_per_sec": 6 * parameters * tokens_per_second,
            "mfu": (
                (6 * parameters * tokens_per_second) / (peak_tflops * 1e12) if peak_tflops else None
            ),
            "mfu_note": (
                "computed from --peak-tflops"
                if peak_tflops
                else "MFU requires device peak FLOPs; pass --peak-tflops to estimate it"
            ),
            "sync_events": collector.counts,
            "fallbacks": sorted(set(collector.fallbacks)),
            "precision": trainer.precision.mode,
            "device": str(trainer.device),
        }


def run_paired_benchmark(
    config_a: SpeedtronicConfig,
    config_b: SpeedtronicConfig,
    *,
    steps: int | None = None,
    seeds: list[int] | None = None,
    device: str | None = None,
    peak_tflops: float | None = None,
) -> dict[str, Any]:
    seeds = seeds or [1234]
    runs_a: list[dict[str, Any]] = []
    runs_b: list[dict[str, Any]] = []
    for seed in seeds:
        runs_a.append(
            _run_one(config_a, seed=seed, device=device, steps=steps, peak_tflops=peak_tflops)
        )
        runs_b.append(
            _run_one(config_b, seed=seed, device=device, steps=steps, peak_tflops=peak_tflops)
        )

    def average(runs: list[dict[str, Any]], key: str) -> float | None:
        values = [run[key] for run in runs if isinstance(run.get(key), (int, float))]
        return statistics.fmean(values) if values else None

    summary: dict[str, Any] = {
        "a": {
            "elapsed_s": average(runs_a, "elapsed_s"),
            "steps_per_sec": average(runs_a, "steps_per_sec"),
            "tokens_per_sec": average(runs_a, "tokens_per_sec"),
            "peak_memory_bytes": average(runs_a, "peak_memory_bytes"),
            "final_loss": average(runs_a, "final_loss"),
        },
        "b": {
            "elapsed_s": average(runs_b, "elapsed_s"),
            "steps_per_sec": average(runs_b, "steps_per_sec"),
            "tokens_per_sec": average(runs_b, "tokens_per_sec"),
            "peak_memory_bytes": average(runs_b, "peak_memory_bytes"),
            "final_loss": average(runs_b, "final_loss"),
        },
    }
    elapsed_a = summary["a"]["elapsed_s"] or 0.0
    elapsed_b = summary["b"]["elapsed_s"] or 0.0
    summary["speedup_b_over_a"] = elapsed_a / elapsed_b if elapsed_b else None
    summary["note"] = (
        "Paired seeds compare equal-step runs; timing varies by host. A lower fixed-step "
        "loss is not proof of faster convergence or better final quality—validate with "
        "matched tokens and multiple seeds before choosing an optimizer."
    )
    return {
        "seeds": seeds,
        "steps": steps,
        "config_a": config_a.to_dict(redact_secrets=True),
        "config_b": config_b.to_dict(redact_secrets=True),
        "runs_a": runs_a,
        "runs_b": runs_b,
        "summary": summary,
    }


def run_bench_command(args: Any) -> int:
    if args.config_a == "-" and args.config_b == "-":
        raise ConfigError("only one benchmark config can be read from stdin")
    steps = getattr(args, "steps", None)
    if steps is not None and steps <= 0:
        raise ConfigError("--steps must be positive")
    try:
        seeds = [int(item.strip()) for item in str(args.seeds).split(",") if item.strip()]
    except ValueError as exc:
        raise ConfigError("--seeds must be comma-separated integers") from exc
    if not seeds:
        raise ConfigError("--seeds must contain at least one seed")
    config_a = _load_for_bench(args.config_a, getattr(args, "set_a", []) or [])
    config_b = _load_for_bench(args.config_b, getattr(args, "set_b", []) or [])
    report = run_paired_benchmark(
        config_a,
        config_b,
        steps=steps,
        seeds=seeds,
        device=getattr(args, "device", None),
        peak_tflops=getattr(args, "peak_tflops", None),
    )
    if getattr(args, "output", None):
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    summary = report["summary"]
    print(
        f"bench A: elapsed={summary['a']['elapsed_s']:.6g}s "
        f"tokens/s={summary['a']['tokens_per_sec']:.6g} "
        f"loss={summary['a']['final_loss']}"
    )
    print(
        f"bench B: elapsed={summary['b']['elapsed_s']:.6g}s "
        f"tokens/s={summary['b']['tokens_per_sec']:.6g} "
        f"loss={summary['b']['final_loss']}"
    )
    if summary["speedup_b_over_a"] is not None:
        print(f"speedup B/A (wall-clock): {summary['speedup_b_over_a']:.4g}x")
    print(f"note: {summary['note']}")
    return 0


__all__ = ["run_bench_command", "run_paired_benchmark"]
