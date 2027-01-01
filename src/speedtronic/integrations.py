"""Optional logging integrations loaded only when explicitly configured."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, TextIO


class WandbHook:
    def __init__(
        self,
        project: str | None = None,
        *,
        name: str | None = None,
        mode: str | None = None,
        **settings: Any,
    ) -> None:
        try:
            import wandb
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("install speedtronic[logging] to use the W&B hook") from exc
        self._wandb = wandb
        init_kwargs = dict(settings)
        if name:
            init_kwargs["name"] = name
        if mode:
            init_kwargs["mode"] = mode
        self._run = wandb.init(project=project, **init_kwargs)
        self._closed = False

    def on_event(self, event: str, payload: dict[str, Any]) -> None:
        self._wandb.log({**payload, "event": event})

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            finish = getattr(self._run, "finish", None)
            if callable(finish):
                finish()

    def finish(self) -> None:
        self.close()


class TensorboardHook:
    def __init__(self, log_dir: str = "runs") -> None:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("install speedtronic[logging] to use the TensorBoard hook") from exc
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=log_dir)
        self._closed = False

    def on_event(self, event: str, payload: dict[str, Any]) -> None:
        if self._closed:
            return
        for key, value in payload.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self.writer.add_scalar(f"{event}/{key}", value)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.writer.close()

    def finish(self) -> None:
        self.close()


class CsvHook:
    """Dependency-free CSV event log for spreadsheet-friendly run review."""

    def __init__(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        new_file = not destination.exists() or destination.stat().st_size == 0
        self._handle: TextIO = destination.open("a", encoding="utf-8", newline="")
        self._writer = csv.writer(self._handle)
        if new_file:
            self._writer.writerow(["event", "step", "loss", "lr", "elapsed_s", "payload_json"])
        self._closed = False

    def on_event(self, event: str, payload: dict[str, Any]) -> None:
        if self._closed:
            return
        self._writer.writerow(
            [
                event,
                payload.get("step", ""),
                payload.get("loss", ""),
                payload.get("lr", ""),
                payload.get("elapsed_s", ""),
                json.dumps(payload, default=str, sort_keys=True),
            ]
        )
        self._handle.flush()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._handle.close()

    def finish(self) -> None:
        self.close()


class MlflowHook:
    """Optional MLflow metrics adapter (requires the ``mlflow`` package)."""

    def __init__(
        self,
        experiment_name: str | None = None,
        tracking_uri: str | None = None,
    ) -> None:
        try:
            import mlflow
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("install mlflow to use the MLflow logging hook") from exc
        self._mlflow = mlflow
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        if experiment_name:
            mlflow.set_experiment(experiment_name)
        self._active = False

    def on_event(self, event: str, payload: dict[str, Any]) -> None:
        if not self._active:
            self._mlflow.start_run()
            self._active = True
        metrics = {
            f"{event}/{key}": float(value)
            for key, value in payload.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        if metrics:
            self._mlflow.log_metrics(metrics, step=int(payload.get("step", 0)))

    def close(self) -> None:
        if self._active:
            self._active = False
            self._mlflow.end_run()

    def finish(self) -> None:
        self.close()


__all__ = ["CsvHook", "MlflowHook", "TensorboardHook", "WandbHook"]
