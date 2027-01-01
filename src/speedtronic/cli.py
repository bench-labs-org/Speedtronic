"""Command-line interface for Speedtronic."""

from __future__ import annotations

import argparse
import json
import sys
from importlib import resources
from pathlib import Path
from typing import Sequence

from . import __version__
from .config import ConfigError, SpeedtronicConfig


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="speedtronic", description="Efficient training with optional DumbDiLoCo"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init = subparsers.add_parser("init", help="write a starter configuration")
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

    train = subparsers.add_parser("train", help="run or resume a training job")
    train.add_argument("--config", required=True, help="YAML/JSON path, or - for stdin")
    train.add_argument("--resume", action="store_true", help="resume the latest local checkpoint")
    train.add_argument("--device", default=None, help="override run.device (auto, cpu, cuda, mps)")
    train.add_argument(
        "--max-steps", type=int, default=None, help="override the total local optimizer-step target"
    )
    train.add_argument("--output-dir", default=None, help="override run.output_dir")

    validate = subparsers.add_parser("validate", help="validate and print a configuration")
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
    return parser


def _load_config(path: str) -> SpeedtronicConfig:
    if path == "-":
        return SpeedtronicConfig.from_yaml_text(sys.stdin.read(), source="<stdin>")
    return SpeedtronicConfig.load(path)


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


def _preflight(config: SpeedtronicConfig) -> list[str]:
    from .precision import resolve_device, resolve_precision
    from .registry import build_model
    from .shapes import validate_startup_shapes

    data = config.data
    if data.text_path:
        path = Path(data.text_path)
        if not path.is_file():
            raise ConfigError(f"data.text_path: file not found: {path}")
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


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "init":
            return _run_init(args)
        config = _load_config(args.config)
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
        # Import runtime lazily so a simple validate remains useful in a
        # minimal environment and gives a focused error if torch is missing.
        from .runtime import train_from_config

        result = train_from_config(
            config,
            resume=bool(args.resume),
            device=args.device,
            max_steps=args.max_steps,
        )
        print(
            f"completed steps={result.steps} samples={result.samples} "
            f"tokens={result.tokens} loss={result.final_loss}"
        )
        return 0
    except FileNotFoundError as exc:
        print(f"speedtronic: error: config file not found: {exc.filename or exc}", file=sys.stderr)
        return 2
    except (ConfigError, OSError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        message = str(exc).strip("'\"") if isinstance(exc, KeyError) else str(exc)
        print(f"speedtronic: error: {message}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
