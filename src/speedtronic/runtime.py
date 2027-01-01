"""Composition helpers that turn one config into a runnable trainer."""

from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Any

import torch

from ._io import ensure_private_dir
from .checkpoint import CheckpointManager
from .config import SpeedtronicConfig
from .data import build_dataloader
from .distributed import DumbDiLoCoCoordinator
from .optimizers import build_v2_optimizer
from .precision import resolve_device, resolve_precision
from .profiling import MetricLogger
from .registry import build_model
from .shapes import ShapeReport, validate_startup_shapes
from .trainer import Trainer, TrainResult


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(model: torch.nn.Module, config: Any, device: Any) -> torch.optim.Optimizer:
    """Build the configured AdamW, hybrid Muon, or cautious optimizer."""

    return build_v2_optimizer(model, config, torch.device(device))


def build_scheduler(
    optimizer: torch.optim.Optimizer, config: SpeedtronicConfig
) -> torch.optim.lr_scheduler.LambdaLR:
    scheduler = config.scheduler
    warmup = max(0, int(scheduler.warmup_steps))
    total = max(1, int(scheduler.max_steps or 1))
    min_ratio = float(scheduler.min_lr_ratio)

    def factor(step: int) -> float:
        if warmup and step < warmup:
            return max(1e-8, float(step + 1) / float(warmup))
        if scheduler.name == "constant":
            return 1.0
        progress = min(1.0, max(0.0, float(step - warmup) / max(1, total - warmup)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def resolve_run_path(base: Path, value: str | os.PathLike[str]) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def build_hooks(logging_config: Any, *, base_dir: str | Path | None = None) -> list[Any]:
    """Instantiate configured tracker adapters; optional packages load lazily."""

    base = Path(base_dir) if base_dir is not None else Path.cwd()
    hooks: list[Any] = []
    tensorboard_dir = getattr(logging_config, "tensorboard_dir", None)
    if tensorboard_dir:
        from .integrations import TensorboardHook

        resolved = resolve_run_path(base, tensorboard_dir)
        hooks.append(TensorboardHook(log_dir=str(resolved)))
    wandb_project = getattr(logging_config, "wandb_project", None)
    if wandb_project:
        from .integrations import WandbHook

        hooks.append(
            WandbHook(
                project=wandb_project,
                name=getattr(logging_config, "wandb_run_name", None),
                mode=getattr(logging_config, "wandb_mode", None),
            )
        )
    csv_file = getattr(logging_config, "csv_file", None)
    if csv_file:
        from .integrations import CsvHook

        hooks.append(CsvHook(resolve_run_path(base, csv_file)))
    mlflow_experiment = getattr(logging_config, "mlflow_experiment", None)
    if mlflow_experiment:
        from .integrations import MlflowHook

        hooks.append(
            MlflowHook(
                experiment_name=mlflow_experiment,
                tracking_uri=getattr(logging_config, "mlflow_tracking_uri", None),
            )
        )
    return hooks


def build_logger(config: SpeedtronicConfig, *, base_dir: str | Path | None = None) -> MetricLogger:
    base = Path(base_dir) if base_dir is not None else Path(str(config.run.output_dir))
    file_name = config.logging.file
    json_name = config.logging.json_file
    return MetricLogger(
        level=config.logging.level,
        file=str(resolve_run_path(base, file_name)) if file_name else None,
        json_file=str(resolve_run_path(base, json_name)) if json_name else None,
        every_steps=config.logging.every_steps,
        hooks=build_hooks(config.logging, base_dir=base),
    )


def build_runtime(
    config: SpeedtronicConfig | dict[str, Any],
    *,
    resume: bool = False,
    device: str | torch.device | None = None,
    max_steps: int | None = None,
) -> tuple[Trainer, CheckpointManager]:
    """Build all v1 components from one configuration object."""

    if isinstance(config, dict):
        config = SpeedtronicConfig.from_dict(config).validate()
    else:
        config.validate()
    if max_steps is not None:
        if int(max_steps) <= 0:
            raise ValueError("max_steps must be positive")
        config.run.max_steps = int(max_steps)
        config.scheduler.max_steps = int(max_steps)
    output_dir = Path(str(config.run.output_dir))
    ensure_private_dir(output_dir)
    seed_everything(config.run.seed)
    resolved_device = resolve_device(device or config.run.device)
    precision = resolve_precision(config.precision, resolved_device)
    model = build_model(config.model)
    model.to(resolved_device)
    dataloader = build_dataloader(
        config.data,
        pin_memory_device=resolved_device.type == "cuda",
        vocab_size=config.model.vocab_size,
    )
    checkpoint_directory = resolve_run_path(output_dir, config.checkpoint.directory)
    checkpoint_manager = CheckpointManager(
        checkpoint_directory,
        every_steps=config.checkpoint.every_steps,
        keep_last=config.checkpoint.keep_last,
        enabled=config.checkpoint.enabled,
    )
    logger = build_logger(config, base_dir=output_dir)
    shape_report: ShapeReport = validate_startup_shapes(
        config, model, resolved_device, precision, logger=logger
    )
    optimizer = build_optimizer(model, config, resolved_device)
    scheduler = build_scheduler(optimizer, config)
    coordinator = None
    if config.distributed.enabled:
        state_directory = resolve_run_path(output_dir, config.distributed.state_dir)
        cache_directory = resolve_run_path(output_dir, config.distributed.cache_dir)
        coordinator = DumbDiLoCoCoordinator(
            config.distributed,
            model,
            state_dir=state_directory,
            cache_dir=cache_directory,
            logger=logger,
        )
    effective_max_steps = int(max_steps) if max_steps is not None else config.effective_max_steps
    trainer = Trainer(
        model,
        optimizer,
        dataloader,
        device=resolved_device,
        config=config,
        scheduler=scheduler,
        precision=precision,
        logger=logger,
        checkpoint_manager=checkpoint_manager,
        coordinator=coordinator,
        max_steps=effective_max_steps,
        shape_report=shape_report,
    )
    if resume or config.checkpoint.resume:
        state = checkpoint_manager.load_latest()
        if state is not None:
            trainer.resume(state)
        else:
            logger.warning("resume requested but no local checkpoint was found")
    return trainer, checkpoint_manager


def train_from_config(
    config: SpeedtronicConfig | dict[str, Any],
    *,
    resume: bool = False,
    device: str | torch.device | None = None,
    max_steps: int | None = None,
) -> TrainResult:
    trainer, _ = build_runtime(config, resume=resume, device=device, max_steps=max_steps)
    return trainer.fit()


run = train_from_config
train = train_from_config


__all__ = [
    "build_hooks",
    "build_logger",
    "build_optimizer",
    "build_runtime",
    "build_scheduler",
    "run",
    "seed_everything",
    "train",
    "train_from_config",
]
