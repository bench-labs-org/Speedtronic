"""Command-line interface for Speedtronic."""

from __future__ import annotations

import argparse
import json
import sys
from importlib import resources
from pathlib import Path
from typing import Any, Sequence

import yaml

from . import __version__
from .config import ConfigError, SpeedtronicConfig, _validate_relative_output_path

EXAMPLES = """examples:
  speedtronic init --template smoke -o smoke.yaml
  speedtronic validate --config smoke.yaml --check
  speedtronic train --config smoke.yaml --device cpu --max-steps 50
  speedtronic train --config - --set run.name=demo --set optimizer.name=muon
  speedtronic plan --config smoke.yaml
  speedtronic bench --config-a a.yaml --config-b b.yaml --steps 20
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="speedtronic",
        description="Efficient training with optional DumbDiLoCo",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init = subparsers.add_parser(
        "init",
        help="write a starter configuration",
        epilog="example: speedtronic init --template diloco -o diloco.yaml",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    init.add_argument(
        "--template",
        choices=("smoke", "v2_smoke", "diloco"),
        default="smoke",
        help="starter configuration to write",
    )
    init.add_argument(
        "--output", "-o", default=None, help="destination path (default: <template>.yaml)"
    )
    init.add_argument("--force", action="store_true", help="overwrite an existing file")

    train = subparsers.add_parser(
        "train",
        help="run or resume a training job",
        epilog=(
            "example: speedtronic train --config smoke.yaml --device cpu --summary-json run.json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    train.add_argument("--config", required=True, help="YAML/JSON path, or - for stdin")
    train.add_argument("--resume", action="store_true", help="resume the latest local checkpoint")
    train.add_argument("--device", default=None, help="override run.device (auto, cpu, cuda, mps)")
    train.add_argument(
        "--max-steps", type=int, default=None, help="override the total local optimizer-step target"
    )
    train.add_argument("--output-dir", default=None, help="override run.output_dir")
    train.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override any nested config field (repeatable; YAML-parsed value)",
    )
    train.add_argument(
        "--quiet",
        action="store_true",
        help="suppress per-step console output (files still written)",
    )
    train.add_argument(
        "--log-every",
        type=int,
        default=None,
        help="override logging.every_steps for train_step metrics",
    )
    train.add_argument(
        "--summary-json",
        default=None,
        help="write a machine-readable completion summary to this path",
    )
    train.add_argument(
        "--csv-log",
        default=None,
        help="write metric events as CSV (relative to run.output_dir)",
    )
    train.add_argument(
        "--tensorboard-dir",
        default=None,
        help="enable TensorBoard logging in this output-relative directory",
    )
    train.add_argument("--wandb-project", default=None, help="enable W&B logging for this project")
    train.add_argument("--wandb-mode", default=None, help="optional W&B mode (online/offline)")

    validate = subparsers.add_parser(
        "validate",
        help="validate and print a configuration",
        epilog="example: speedtronic validate --config - --format json",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    validate.add_argument("--config", required=True, help="YAML/JSON path, or - for stdin")
    validate.add_argument("--format", choices=("yaml", "json"), default="yaml")
    validate.add_argument(
        "--check",
        action="store_true",
        help="also resolve the model/device and verify data paths and shapes",
    )
    validate.add_argument("--device", default=None, help="override run.device for preview")
    validate.add_argument("--max-steps", type=int, default=None, help="override the run target")
    validate.add_argument("--output-dir", default=None, help="override run.output_dir")
    validate.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override any nested config field (repeatable; YAML-parsed value)",
    )

    plan = subparsers.add_parser(
        "plan",
        help="dry-run preflight with routing, shapes, and resource estimates",
        description="Resolve device, precision, model/data, Hub config, optimizer routing, "
        "shape warnings, and parameter/token/memory estimates without training.",
    )
    plan.add_argument("--config", required=True, help="YAML/JSON path, or - for stdin")
    plan.add_argument("--device", default=None, help="override run.device")
    plan.add_argument("--max-steps", type=int, default=None, help="override the run target")
    plan.add_argument("--output-dir", default=None, help="override run.output_dir")
    plan.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override any nested config field (repeatable)",
    )
    plan.add_argument("--format", choices=("text", "json"), default="text")

    doctor = subparsers.add_parser(
        "doctor",
        help="check environment and configuration readiness",
    )
    doctor.add_argument("--config", default=None, help="optional YAML/JSON config to preflight")
    doctor.add_argument("--device", default=None, help="override run.device")
    doctor.add_argument("--format", choices=("text", "json"), default="text")

    schema = subparsers.add_parser(
        "schema", help="print the JSON Schema for Speedtronic configuration"
    )
    schema.add_argument("--output", "-o", default=None, help="write the schema to a file")

    skill = subparsers.add_parser("skill", help="install or locate the bundled Agent Skill")
    skill_sub = skill.add_subparsers(dest="skill_command", required=True)
    skill_install = skill_sub.add_parser("install", help="install the bundled Agent Skill")
    skill_install.add_argument(
        "--target",
        choices=("agents", "claude", "both"),
        default="both",
        help="install under .agents/skills and/or .claude/skills (default: both)",
    )
    skill_install.add_argument(
        "--directory", default=".", help="project directory that receives the skill (default: .)"
    )
    skill_install.add_argument("--force", action="store_true", help="overwrite existing files")
    skill_sub.add_parser("path", help="print the bundled Agent Skill directory")

    checkpoint = subparsers.add_parser("checkpoint", help="inspect local checkpoints")
    checkpoint_sub = checkpoint.add_subparsers(dest="checkpoint_command", required=True)
    checkpoint_list = checkpoint_sub.add_parser("list", help="list checkpoints in a directory")
    checkpoint_list.add_argument("--directory", required=True, help="checkpoint directory")
    checkpoint_inspect = checkpoint_sub.add_parser("inspect", help="safely inspect one checkpoint")
    checkpoint_inspect.add_argument("path", help="path to a step_*.pt checkpoint")

    bench = subparsers.add_parser(
        "bench",
        help="paired A/B benchmark harness with efficiency telemetry",
        description="Run two configs with paired seeds and report timing, memory, syncs, "
        "and convergence notes.",
    )
    bench.add_argument(
        "--config-a", required=True, help="baseline YAML/JSON config or '-' for stdin"
    )
    bench.add_argument("--config-b", required=True, help="candidate YAML/JSON config")
    bench.add_argument("--steps", type=int, default=None, help="override optimizer-step count")
    bench.add_argument("--seeds", default="1234", help="comma-separated paired seeds")
    bench.add_argument("--device", default=None, help="override run.device")
    bench.add_argument("--output", "-o", default=None, help="write JSON results to this path")
    bench.add_argument(
        "--peak-tflops",
        type=float,
        default=None,
        help="optional device peak FLOP/s in TFLOP/s used to estimate MFU",
    )
    bench.add_argument(
        "--set-a", action="append", default=[], metavar="KEY=VALUE", help="override config A"
    )
    bench.add_argument(
        "--set-b", action="append", default=[], metavar="KEY=VALUE", help="override config B"
    )
    return parser


def _load_config(path: str) -> SpeedtronicConfig:
    if path == "-":
        return SpeedtronicConfig.from_yaml_text(sys.stdin.read(), source="<stdin>")
    return SpeedtronicConfig.load(path)


def _apply_set_overrides(
    config: SpeedtronicConfig, assignments: Sequence[str]
) -> SpeedtronicConfig:
    if not assignments:
        return config
    data: dict[str, Any] = config.to_dict(redact_secrets=False)
    for assignment in assignments:
        if "=" not in assignment:
            raise ConfigError(f"--set expects KEY=VALUE, got {assignment!r}")
        key, _, raw_value = assignment.partition("=")
        parts = [part for part in key.strip().split(".") if part]
        if not parts:
            raise ConfigError(f"--set has an empty key in {assignment!r}")
        target = data
        for part in parts[:-1]:
            current = target.get(part)
            if not isinstance(current, dict):
                raise ConfigError(f"--set path {key!r} does not exist in the configuration")
            target = current
        target[parts[-1]] = yaml.safe_load(raw_value)
    return SpeedtronicConfig.from_dict(data)


def _apply_overrides(config: SpeedtronicConfig, args: argparse.Namespace) -> None:
    if getattr(args, "device", None):
        config.run.device = str(args.device)
    if getattr(args, "output_dir", None):
        config.run.output_dir = str(args.output_dir)
        if config.run.output_dir.strip() == "":
            raise ConfigError("--output-dir must be non-empty")
    if getattr(args, "max_steps", None) is not None:
        value = int(args.max_steps)
        if value <= 0:
            raise ConfigError("--max-steps must be positive")
        config.run.max_steps = value
        config.scheduler.max_steps = value
        config.data.max_steps = None
    if getattr(args, "quiet", False):
        config.logging.level = "ERROR"
    if getattr(args, "log_every", None) is not None:
        value = int(args.log_every)
        if value <= 0:
            raise ConfigError("--log-every must be positive")
        config.logging.every_steps = value
    for arg_name, attr in (("csv_log", "csv_file"), ("tensorboard_dir", "tensorboard_dir")):
        path_value = getattr(args, arg_name, None)
        if path_value:
            if not config.run.allow_external_paths:
                _validate_relative_output_path(str(path_value), f"logging.{attr}")
            setattr(config.logging, attr, str(path_value))
    if getattr(args, "wandb_project", None):
        config.logging.wandb_project = str(args.wandb_project)
    if getattr(args, "wandb_mode", None):
        config.logging.wandb_mode = str(args.wandb_mode)


def _preflight(config: SpeedtronicConfig) -> list[str]:
    from .precision import resolve_device, resolve_precision
    from .registry import build_model
    from .shapes import validate_startup_shapes

    data = config.data
    if data.text_path:
        path = Path(data.text_path)
        if not path.is_file():
            raise ConfigError(f"data.text_path: file not found: {path}")
    if data.token_memmap_path:
        path = Path(data.token_memmap_path)
        if not path.is_file():
            raise ConfigError(f"data.token_memmap_path: file not found: {path}")
    if data.dataset:
        path = Path(data.dataset)
        if not path.is_file():
            raise ConfigError(f"data.dataset: file not found: {path}")
    if not data.synthetic and not data.text_path and not data.dataset:
        raise ConfigError("data.synthetic=false requires data.text_path or data.dataset")
    if config.model.name in {"reference_transformer", "gpt"}:
        if data.block_size is not None and data.block_size > config.model.max_seq_len:
            raise ConfigError(
                f"data.block_size={data.block_size} exceeds "
                f"model.max_seq_len={config.model.max_seq_len}"
            )
    if config.distributed.enabled and config.distributed.repo_id in {
        "your-org/your-run",
        "org/run",
    }:
        raise ConfigError("distributed.repo_id is still a placeholder")
    model = build_model(config.model)
    device = resolve_device(config.run.device)
    precision = resolve_precision(config.precision, device)
    report = validate_startup_shapes(config, model, device, precision, logger=None)
    messages = [
        f"shape warning: {item.field}={item.value} is not a multiple of "
        f"{item.alignment}; suggested={item.suggested} ({item.reason})"
        for item in report.warnings
    ]
    messages.append(
        f"preflight ok: model={config.model.name} device={device} precision={precision.mode} "
        f"parameters={sum(p.numel() for p in model.parameters())} "
        f"shape_alignment={report.profile.alignment} shape_warnings={report.warning_count}"
    )
    return messages


def _run_init(args: argparse.Namespace) -> int:
    template = resources.files("speedtronic.templates").joinpath(f"{args.template}.yaml")
    destination = Path(args.output or f"{args.template}.yaml")
    if destination.exists() and not args.force:
        print(
            f"speedtronic: error: {destination} already exists; use --force to overwrite",
            file=sys.stderr,
        )
        return 2
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(template.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"wrote {destination}")
    if args.template == "diloco":
        print("edit repo_id, role, and data.text_path before running")
    print(f"next: speedtronic validate --config {destination}")
    return 0


def _artifact_paths(config: SpeedtronicConfig) -> dict[str, str | None]:
    from .runtime import resolve_run_path

    output_value = config.run.output_dir
    if not output_value:
        raise ConfigError("run.output_dir must be set")
    output_dir = resolve_run_path(Path.cwd(), output_value)
    checkpoint_dir = resolve_run_path(output_dir, config.checkpoint.directory)
    checkpoint = None
    if config.checkpoint.enabled:
        latest = checkpoint_dir / "latest.json"
        if latest.exists():
            try:
                value = json.loads(latest.read_text(encoding="utf-8"))
                candidate = checkpoint_dir / str(value["file"])
                if candidate.is_file():
                    checkpoint = str(candidate)
            except Exception:
                pass
    log_file = (
        str(resolve_run_path(output_dir, config.logging.file)) if config.logging.file else None
    )
    metrics_file = (
        str(resolve_run_path(output_dir, config.logging.json_file))
        if config.logging.json_file
        else None
    )
    report = None
    manifest = None
    if config.logging.run_report:
        report_path = output_dir / "report.html"
        manifest_path = output_dir / "run_manifest.json"
        if report_path.is_file():
            report = str(report_path)
        if manifest_path.is_file():
            manifest = str(manifest_path)
    return {
        "output_dir": str(output_dir),
        "checkpoint": checkpoint,
        "log_file": log_file,
        "metrics_file": metrics_file,
        "report": report,
        "run_manifest": manifest,
    }


def _write_summary(path: str, payload: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def _run_train(config: SpeedtronicConfig, args: argparse.Namespace) -> int:
    from .runtime import train_from_config

    result = train_from_config(
        config,
        resume=bool(args.resume),
        device=getattr(args, "device", None),
        max_steps=getattr(args, "max_steps", None),
    )
    artifacts = _artifact_paths(config)
    summary = {
        "steps": result.steps,
        "samples": result.samples,
        "tokens": result.tokens,
        "final_loss": result.final_loss,
        "elapsed_s": result.elapsed_s,
        "metrics_recorded": len(result.metrics),
        **artifacts,
    }
    if getattr(args, "summary_json", None):
        _write_summary(args.summary_json, summary)
        summary["summary_json"] = str(Path(args.summary_json))
    print(
        f"completed steps={result.steps} samples={result.samples} "
        f"tokens={result.tokens} loss={result.final_loss} elapsed_s={result.elapsed_s:.6g}"
    )
    print(
        "artifacts: "
        + " ".join(
            f"{key}={value}"
            for key, value in (
                ("output_dir", artifacts["output_dir"]),
                ("checkpoint", artifacts["checkpoint"]),
                ("log_file", artifacts["log_file"]),
                ("metrics_file", artifacts["metrics_file"]),
                ("report", artifacts.get("report")),
                ("run_manifest", artifacts.get("run_manifest")),
                ("summary_json", summary.get("summary_json")),
            )
            if value is not None
        )
    )
    return 0


def _run_checkpoint(args: argparse.Namespace) -> int:
    from .checkpoint import CheckpointManager, safe_torch_load

    if args.checkpoint_command == "list":
        manager = CheckpointManager(args.directory)
        entries = []
        for path in manager._checkpoint_paths():
            entries.append(
                {
                    "step": int(path.stem.split("_")[-1]),
                    "file": str(path),
                    "size_bytes": path.stat().st_size,
                }
            )
        print(json.dumps(entries, indent=2))
        return 0
    state = safe_torch_load(args.path, map_location="cpu")
    if not isinstance(state, dict):
        raise ValueError("checkpoint does not contain a state dictionary")
    summary = {
        "path": str(Path(args.path)),
        "step": state.get("step"),
        "samples": state.get("samples"),
        "tokens": state.get("tokens"),
        "keys": sorted(state.keys()),
        "precision": state.get("precision"),
        "config": {
            key: value
            for key, value in (state.get("config") or {}).items()
            if key in {"run", "model", "optimizer", "precision"}
        },
    }
    print(json.dumps(summary, indent=2, default=str))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "init":
            return _run_init(args)
        if args.command == "schema":
            from .schema import config_json_schema

            rendered = json.dumps(config_json_schema(), indent=2) + "\n"
            if getattr(args, "output", None):
                Path(args.output).write_text(rendered, encoding="utf-8")
                print(f"wrote {args.output}")
            else:
                print(rendered, end="")
            return 0
        if args.command == "skill":
            from .skill_bundle import run_skill_command

            return run_skill_command(args)
        if args.command == "checkpoint":
            return _run_checkpoint(args)
        if args.command == "doctor":
            return _run_doctor(args)
        if args.command == "bench":
            from .bench import run_bench_command

            return run_bench_command(args)
        config = _load_config(args.config)
        if getattr(args, "set_overrides", None):
            config = _apply_set_overrides(config, args.set_overrides)
        _apply_overrides(config, args)
        if args.command == "validate":
            if args.check:
                for message in _preflight(config):
                    print(message, file=sys.stderr)
            rendered = (
                json.dumps(config.to_dict(redact_secrets=True), indent=2)
                if args.format == "json"
                else config.to_yaml(redact_secrets=True)
            )
            print(rendered)
            return 0
        if args.command == "plan":
            return _run_plan(config, args, check_artifacts=False)
        if args.command == "train":
            return _run_train(config, args)
        raise ConfigError(f"unknown command: {args.command}")
    except FileNotFoundError as exc:
        print(f"speedtronic: error: config file not found: {exc.filename or exc}", file=sys.stderr)
        return 2
    except (ConfigError, OSError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        message = str(exc).strip("'\"") if isinstance(exc, KeyError) else str(exc)
        print(f"speedtronic: error: {message}", file=sys.stderr)
        return 2


def _run_plan(config: SpeedtronicConfig, args: argparse.Namespace, *, check_artifacts: bool) -> int:
    from .plan import build_plan

    plan = build_plan(config)
    lines = plan.pop("_lines", [])
    if args.format == "json":
        print(json.dumps(plan, indent=2, default=str))
    else:
        for line in lines:
            print(line)
    return 0


def _run_doctor(args: argparse.Namespace) -> int:
    from .plan import run_doctor

    report = run_doctor(getattr(args, "config", None), device=getattr(args, "device", None))
    if args.format == "json":
        print(json.dumps(report, indent=2, default=str))
    else:
        for line in report["lines"]:
            print(line)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
