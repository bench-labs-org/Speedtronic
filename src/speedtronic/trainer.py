"""Architecture-neutral training loop."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

import torch
from torch.nn import functional as F

from .checkpoint import CheckpointManager, capture_rng_state, restore_rng_state
from .data import infinite_batches
from .precision import PrecisionPlan, autocast_context, make_grad_scaler, resolve_precision
from .profiling import MetricLogger
from .scheduling import StageStreamScheduler
from .shapes import ShapeReport, validate_startup_shapes


class SyncCoordinator(Protocol):
    def start(self) -> None: ...

    def after_optimizer_step(self, model: Any, step: int) -> bool | None: ...

    def stop(self) -> None: ...

    def state_dict(self) -> dict[str, Any] | None: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...


@dataclass
class TrainResult:
    steps: int
    samples: int
    tokens: int
    final_loss: float | None
    elapsed_s: float
    metrics: list[dict[str, Any]]
    forward_time_s: float = 0.0
    backward_optim_time_s: float = 0.0
    sync_time_s: float = 0.0
    checkpoint_time_s: float = 0.0


class Trainer:
    """Train a user-provided module with optional local or DumbDiLoCo sync.

    The model receives a batch dictionary when the loader emits dictionaries;
    otherwise the first two tuple elements are passed as ``inputs, labels``.
    A model may return a loss directly, a mapping with ``loss``, or a tuple
    whose first element is the loss.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        dataloader: Iterable[dict[str, torch.Tensor]],
        *,
        device: torch.device | str,
        config: Any | None = None,
        scheduler: Any | None = None,
        precision: PrecisionPlan | None = None,
        logger: MetricLogger | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        coordinator: SyncCoordinator | None = None,
        max_steps: int | None = None,
        start_step: int = 0,
        shape_report: ShapeReport | None = None,
    ) -> None:
        if isinstance(config, dict):
            from .config import SpeedtronicConfig

            config = SpeedtronicConfig.from_dict(config)
        self.model = model
        self.optimizer = optimizer
        self.dataloader = dataloader
        self.device = torch.device(device)
        self.config = config
        self.scheduler = scheduler
        self.logger = logger or MetricLogger()
        self.checkpoint_manager = checkpoint_manager
        self.coordinator = coordinator
        self.precision = precision or resolve_precision(
            getattr(config, "precision", None) or _AutoPrecision(), self.device
        )
        self.max_steps = int(
            max_steps
            if max_steps is not None
            else getattr(getattr(config, "run", None), "max_steps", 1000)
        )
        self.step = int(start_step)
        self._micro_batches_consumed = self.step * self.accumulation_steps
        generator = getattr(self.dataloader, "generator", None)
        self._dataloader_initial_generator_state = None
        if generator is not None:
            try:
                self._dataloader_initial_generator_state = generator.get_state().clone()
            except Exception:
                self._dataloader_initial_generator_state = None
        self.samples = 0
        self.tokens = 0
        self._active_model: Any = self.model
        self._compiled = False
        self._started = False
        self._deferred_coordinator_state: dict[str, Any] | None = None
        self._deferred_scaler_state: dict[str, Any] | None = None
        self._last_checkpoint_step = -1
        self._last_skip_reason: str | None = None
        self.shape_report = shape_report
        self._shape_validated = shape_report is not None
        self._ooo_scheduler: StageStreamScheduler | None = None
        self._configure_features()

    @property
    def accumulation_steps(self) -> int:
        value = getattr(getattr(self.config, "data", None), "accumulation_steps", None)
        return max(1, int(value or 1))

    def _configure_features(self) -> None:
        checkpointing = bool(getattr(self.config, "gradient_checkpointing", False))
        if checkpointing:
            setter = getattr(self.model, "set_gradient_checkpointing", None)
            if callable(setter):
                try:
                    setter(True)
                except Exception as exc:
                    self.logger.warning(
                        "gradient checkpointing hook failed; continuing without it: %s",
                        exc,
                    )
            else:
                self.logger.warning(
                    "gradient checkpointing requested but model has no "
                    "set_gradient_checkpointing hook"
                )
        if bool(getattr(self.config, "compile", False)):
            self._enable_compile()
        self._setup_ooo_backprop()

    def _setup_ooo_backprop(self) -> None:
        if not bool(getattr(self.config, "ooo_backprop", False)):
            return
        if self._compiled:
            self.logger.warning(
                "ooo_backprop is disabled when compile is enabled; "
                "use one scheduling mode at a time"
            )
            self.logger.emit(
                "ooo_backprop",
                {"enabled": False, "reason": "compile is enabled"},
            )
            return
        if self._ooo_scheduler is not None:
            return
        self._ooo_scheduler = StageStreamScheduler(
            self.model,
            self.device,
            num_streams=int(getattr(self.config, "ooo_streams", 4)),
            logger=self.logger,
        )
        self.logger.emit("ooo_backprop", self._ooo_scheduler.as_dict())

    def _enable_compile(self) -> None:
        try:
            self._active_model = torch.compile(self.model)
            self._compiled = True
            self.logger.emit("compile", {"enabled": True})
        except Exception as exc:
            self._active_model = self.model
            self._compiled = False
            self.logger.emit(
                "compile",
                {"enabled": False, "reason": str(exc)},
            )

    def _move_batch(self, batch: Any) -> Any:
        def move(value: Any) -> Any:
            if isinstance(value, torch.Tensor):
                return value.to(self.device, non_blocking=True)
            if isinstance(value, dict):
                return {key: move(item) for key, item in value.items()}
            if isinstance(value, tuple):
                return tuple(move(item) for item in value)
            if isinstance(value, list):
                return [move(item) for item in value]
            return value

        return move(batch)

    @staticmethod
    def _batch_labels(batch: Any) -> torch.Tensor | None:
        if isinstance(batch, dict):
            labels = batch.get("labels")
            return labels if isinstance(labels, torch.Tensor) else None
        if isinstance(batch, (tuple, list)) and len(batch) > 1:
            return batch[1] if isinstance(batch[1], torch.Tensor) else None
        return None

    @staticmethod
    def _label_token_count(batch: Any) -> int | None:
        labels = Trainer._batch_labels(batch)
        if labels is None:
            return None
        return int((labels != -100).sum().item())

    def _grads_are_finite(self) -> bool:
        for parameter in self.model.parameters():
            if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
                return False
        return True

    @classmethod
    def _loss_from_logits(cls, output: Any, batch: Any) -> torch.Tensor | None:
        if isinstance(output, dict):
            logits = output.get("logits")
        elif isinstance(output, torch.Tensor):
            logits = output
        else:
            return None
        labels = cls._batch_labels(batch)
        if not isinstance(logits, torch.Tensor) or logits.ndim != 3 or labels is None:
            return None
        if labels.ndim != 2 or labels.shape[0] != logits.shape[0]:
            return None
        if labels.shape[1] == logits.shape[1]:
            aligned_logits = logits
        elif labels.shape[1] == logits.shape[1] - 1:
            aligned_logits = logits[:, :-1]
        else:
            return None
        if labels.numel() == 0:
            return logits.sum() * 0.0
        logits_flat = aligned_logits.reshape(-1, aligned_logits.shape[-1])
        labels_flat = labels.reshape(-1)
        loss_sum = F.cross_entropy(
            logits_flat,
            labels_flat,
            ignore_index=-100,
            reduction="sum",
        )
        valid_tokens = (labels_flat != -100).sum().clamp_min(1)
        return loss_sum / valid_tokens

    def _forward(self, batch: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        if isinstance(batch, dict):
            output = self._active_model(**batch)
        elif isinstance(batch, (tuple, list)):
            if len(batch) < 2:
                raise ValueError("tuple batches must contain inputs and labels")
            output = self._active_model(batch[0], batch[1])
        else:
            raise TypeError(f"unsupported batch type: {type(batch)!r}")
        if isinstance(output, dict):
            if "loss" in output:
                loss = output["loss"]
                if not isinstance(loss, torch.Tensor):
                    raise TypeError("model output 'loss' must be a torch.Tensor")
                return loss, output
            loss = self._loss_from_logits(output, batch)
            if loss is None:
                raise ValueError("model output mapping must contain 'loss' or causal 'logits'")
            return loss, {**output, "loss": loss}
        if isinstance(output, (tuple, list)) and output:
            if not isinstance(output[0], torch.Tensor):
                raise ValueError("model output tuple must start with a loss tensor")
            if output[0].ndim == 3:
                loss = self._loss_from_logits(output[0], batch)
                if loss is None:
                    raise ValueError(
                        "model returned 3-D logits without compatible labels; "
                        "return a scalar loss or provide labels for causal loss inference"
                    )
                return loss, {"logits": output[0], "loss": loss}
            return output[0], {"loss": output[0]}
        if not isinstance(output, torch.Tensor):
            raise TypeError("model must return a loss tensor or a mapping with loss")
        if output.ndim == 3:
            loss = self._loss_from_logits(output, batch)
            if loss is None:
                raise ValueError(
                    "model returned 3-D logits without compatible labels; "
                    "return a scalar loss or provide labels for causal loss inference"
                )
            return loss, {"logits": output, "loss": loss}
        return output, {"loss": output}

    def _forward_with_compile_fallback(self, batch: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        try:
            return self._forward(batch)
        except Exception as exc:
            if not self._compiled:
                raise
            self._compiled = False
            self._active_model = self.model
            self.logger.emit(
                "compile",
                {"enabled": False, "reason": f"runtime failure; disabled: {exc}"},
            )
            return self._forward(batch)

    @staticmethod
    def _batch_size_and_tokens(batch: Any) -> tuple[int, int]:
        candidate: Any = batch
        if isinstance(batch, dict):
            candidate = batch.get("input_ids", batch.get("inputs"))
        elif isinstance(batch, (tuple, list)) and batch:
            candidate = batch[0]
        if isinstance(candidate, torch.Tensor) and candidate.ndim > 0:
            tokens = candidate.numel()
            if isinstance(batch, dict) and candidate.ndim > 1 and "attention_mask" in batch:
                mask = batch["attention_mask"]
                tokens = int(mask.sum().item())
            return int(candidate.shape[0]), tokens
        return 1, 1

    def _optimizer_step(
        self,
        loss: torch.Tensor,
        final_microbatch: bool,
        loss_scale: float = 1.0,
    ) -> torch.Tensor:
        scaler = getattr(self, "_scaler", None)
        loss_value = loss.detach()
        backward_loss = loss if loss_scale == 1.0 else loss * loss_scale
        optimizer_config = getattr(self.config, "optimizer", None)
        finite_check = bool(getattr(optimizer_config, "finite_check", False))
        grad_clip = getattr(optimizer_config, "grad_clip", None)
        if final_microbatch:
            if scaler is not None:
                scaler.scale(backward_loss).backward()
                scaler.unscale_(self.optimizer)
                if finite_check and not self._grads_are_finite():
                    self._last_step_applied = False
                    self._last_skip_reason = "non_finite_gradient"
                    self.optimizer.zero_grad(set_to_none=True)
                    return loss_value
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                scale_before = scaler.get_scale()
                scaler.step(self.optimizer)
                scaler.update()
                self._last_step_applied = scaler.get_scale() >= scale_before
                self._last_skip_reason = None if self._last_step_applied else "grad_scaler_overflow"
            else:
                backward_loss.backward()
                if finite_check and not self._grads_are_finite():
                    self._last_step_applied = False
                    self._last_skip_reason = "non_finite_gradient"
                    self.optimizer.zero_grad(set_to_none=True)
                    return loss_value
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                self.optimizer.step()
                self._last_step_applied = True
                self._last_skip_reason = None
            self.optimizer.zero_grad(set_to_none=True)
            return loss_value
        if scaler is not None:
            scaler.scale(backward_loss).backward()
        else:
            backward_loss.backward()
        return loss_value

    def _reset_inner_optimizer_if_needed(self) -> None:
        reset = getattr(getattr(self.config, "distributed", None), "reset_inner_optimizer", False)
        if reset:
            self.optimizer.state.clear()

    def _checkpoint(self, *, force: bool = False) -> None:
        if self.checkpoint_manager is None or not self.checkpoint_manager.enabled:
            return
        if not force and not self.checkpoint_manager.should_save(self.step):
            return
        if self._last_checkpoint_step == self.step:
            return
        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self._scaler.state_dict()
            if getattr(self, "_scaler", None) is not None
            else None,
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "step": self.step,
            "samples": self.samples,
            "tokens": self.tokens,
            "data_progress": {
                "micro_batches": self._micro_batches_consumed,
                "accumulation_steps": self.accumulation_steps,
            },
            "config": _checkpoint_config(self.config),
            "rng": capture_rng_state(),
            "coordinator": self.coordinator.state_dict() if self.coordinator is not None else None,
            "precision": {
                "mode": self.precision.mode,
                "autocast_enabled": self.precision.autocast_enabled,
                "use_scaler": self.precision.use_scaler,
            },
        }
        path = self.checkpoint_manager.save(self.step, state)
        self._last_checkpoint_step = self.step
        self.logger.emit("checkpoint", {"step": self.step, "path": str(path)})

    def _warn_resume_config_mismatch(self, state: dict[str, Any]) -> None:
        saved = state.get("config")
        if not isinstance(saved, dict):
            return
        current = _checkpoint_config(self.config)
        if not isinstance(current, dict):
            return
        changed: list[str] = []
        for section in ("optimizer", "precision", "model"):
            if saved.get(section) != current.get(section):
                changed.append(section)
        if changed:
            message = (
                "resume config differs for section(s): "
                + ", ".join(changed)
                + "; optimizer/model state may be partially loaded"
            )
            self.logger.warning(message)
            if hasattr(self.logger, "emit"):
                self.logger.emit(
                    "resume_config_mismatch", {"sections": changed, "message": message}
                )

    def resume(self, state: dict[str, Any]) -> None:
        self._warn_resume_config_mismatch(state)
        self.model.load_state_dict(state["model"])
        if state.get("optimizer") is not None:
            self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None and state.get("scheduler") is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler") is not None:
            self._deferred_scaler_state = state["scaler"]
        self.step = int(state.get("step", self.step))
        self.samples = int(state.get("samples", self.samples))
        self.tokens = int(state.get("tokens", self.tokens))
        progress = state.get("data_progress")
        if isinstance(progress, dict) and "micro_batches" in progress:
            self._micro_batches_consumed = int(progress["micro_batches"])
        else:
            self._micro_batches_consumed = self.step * self.accumulation_steps
        if self.coordinator is not None and state.get("coordinator") is not None:
            # Stage coordinator state before startup performs any remote read.
            # v2 coordinators can then preserve the model/baseline pair.
            prepare = getattr(self.coordinator, "prepare_state", None)
            if callable(prepare):
                prepare(state["coordinator"])
                self._deferred_coordinator_state = None
            else:
                self._deferred_coordinator_state = state["coordinator"]
        restore_rng_state(state.get("rng"))

    def fit(self, max_steps: int | None = None) -> TrainResult:
        step_limit = self.max_steps if max_steps is None else int(max_steps)
        if step_limit <= 0:
            raise ValueError("max_steps must be positive")
        self.model.to(self.device)
        self.model.train()
        self._setup_ooo_backprop()
        if self.config is not None and not self._shape_validated:
            self.shape_report = validate_startup_shapes(
                self.config, self.model, self.device, self.precision, logger=self.logger
            )
            self._shape_validated = True
        self._active_model = self._compiled_model() if self._compiled else self.model
        self._scaler = make_grad_scaler(self.precision)
        self._last_step_applied = True
        if self._scaler is not None and self._deferred_scaler_state is not None:
            self._scaler.load_state_dict(self._deferred_scaler_state)
            self._deferred_scaler_state = None
        self.optimizer.zero_grad(set_to_none=True)
        started = time.perf_counter()
        start_step = self.step
        self._start_samples = self.samples
        self._start_tokens = self.tokens
        final_loss: float | None = None
        history_limit = int(
            getattr(getattr(self.config, "logging", None), "metric_history_limit", 1000) or 1000
        )
        metrics: deque[dict[str, Any]] = deque(maxlen=max(1, history_limit))
        # ``max_steps`` is a global optimizer-step target, which makes a
        # resumed run idempotent instead of accidentally adding a second full
        # schedule on every invocation.
        target_step = max(self.step, step_limit)
        generator = getattr(self.dataloader, "generator", None)
        if generator is not None and self._dataloader_initial_generator_state is not None:
            try:
                generator.set_state(self._dataloader_initial_generator_state)
            except Exception:
                pass
        batches = infinite_batches(self.dataloader)
        for _ in range(self._micro_batches_consumed):
            next(batches)
        if self.step < target_step and self.coordinator is not None and not self._started:
            self.coordinator.start()
            self._started = True
            if self._deferred_coordinator_state is not None:
                self.coordinator.load_state_dict(self._deferred_coordinator_state)
                self._deferred_coordinator_state = None
        self.logger.emit(
            "train_start",
            {
                "start_step": self.step,
                "target_step": target_step,
                "device": str(self.device),
                "precision": self.precision.mode,
                "accumulation_steps": self.accumulation_steps,
                "parameters": sum(p.numel() for p in self.model.parameters()),
                "shape_alignment": (
                    self.shape_report.profile.alignment if self.shape_report is not None else None
                ),
                "shape_warning_count": (
                    self.shape_report.warning_count if self.shape_report is not None else 0
                ),
                "ooo_backprop": (
                    self._ooo_scheduler.as_dict() if self._ooo_scheduler is not None else None
                ),
            },
        )
        token_weighted = bool(
            getattr(getattr(self.config, "data", None), "token_weighted_loss", False)
        )
        finite_check = bool(getattr(getattr(self.config, "optimizer", None), "finite_check", False))
        consecutive_skips = 0
        forward_time = 0.0
        backward_optim_time = 0.0
        sync_time = 0.0
        checkpoint_time = 0.0
        try:
            while self.step < target_step:
                loss_total: torch.Tensor | None = None
                batch_count = 0
                step_samples = 0
                step_tokens = 0
                skip_reason: str | None = None
                self._last_step_applied = True
                staged_batches: list[Any] | None = None
                loss_weights: list[float] | None = None
                if token_weighted:
                    staged_batches = []
                    for _ in range(self.accumulation_steps):
                        staged_batch = next(batches)
                        self._micro_batches_consumed += 1
                        size, tokens = self._batch_size_and_tokens(staged_batch)
                        step_samples += size
                        step_tokens += tokens
                        staged_batches.append(staged_batch)
                    batch_count = len(staged_batches)
                    counts = [self._label_token_count(item) for item in staged_batches]
                    total_count = sum(count for count in counts if count is not None)
                    if total_count <= 0:
                        loss_weights = [1.0 / len(staged_batches)] * len(staged_batches)
                    else:
                        loss_weights = [
                            (count if count is not None else 0) / total_count for count in counts
                        ]
                for micro_index in range(self.accumulation_steps):
                    if staged_batches is not None and loss_weights is not None:
                        batch = staged_batches[micro_index]
                        loss_scale = loss_weights[micro_index]
                    else:
                        batch = next(batches)
                        self._micro_batches_consumed += 1
                        size, tokens = self._batch_size_and_tokens(batch)
                        step_samples += size
                        step_tokens += tokens
                        batch_count += 1
                        loss_scale = 1.0 / self.accumulation_steps
                    if skip_reason is not None:
                        continue
                    batch = self._move_batch(batch)
                    if self._ooo_scheduler is not None:
                        self._ooo_scheduler.begin()
                    forward_started = time.perf_counter()
                    try:
                        with autocast_context(self.precision, self.device):
                            loss, _ = self._forward_with_compile_fallback(batch)
                    finally:
                        forward_time += time.perf_counter() - forward_started
                        if self._ooo_scheduler is not None:
                            self._ooo_scheduler.finish()
                    if loss.ndim != 0:
                        loss = loss.mean()
                    if finite_check and not bool(torch.isfinite(loss.detach()).all()):
                        skip_reason = "non_finite_loss"
                        continue
                    backward_started = time.perf_counter()
                    loss_value = self._optimizer_step(
                        loss,
                        micro_index == self.accumulation_steps - 1,
                        loss_scale=loss_scale,
                    )
                    backward_optim_time += time.perf_counter() - backward_started
                    weighted_loss = loss_value * loss_scale if token_weighted else loss_value
                    loss_total = weighted_loss if loss_total is None else loss_total + weighted_loss
                if skip_reason is not None or not self._last_step_applied:
                    reason = skip_reason or self._last_skip_reason or "grad_scaler_overflow"
                    if skip_reason is not None:
                        self.optimizer.zero_grad(set_to_none=True)
                    consecutive_skips += 1
                    self.logger.emit(
                        "optimizer_step_skipped",
                        {"step": self.step + 1, "reason": reason},
                    )
                    if consecutive_skips > 10:
                        raise RuntimeError(
                            f"optimizer step skipped {consecutive_skips} times in a row "
                            f"({reason}); aborting instead of looping forever"
                        )
                    continue
                consecutive_skips = 0
                self.samples += step_samples
                self.tokens += step_tokens
                self.step += 1
                if self.scheduler is not None:
                    self.scheduler.step()
                if self.coordinator is not None:
                    sync_started = time.perf_counter()
                    weights_replaced = self.coordinator.after_optimizer_step(self.model, self.step)
                    sync_time += time.perf_counter() - sync_started
                    if weights_replaced:
                        self._reset_inner_optimizer_if_needed()
                current_lr = self.optimizer.param_groups[0].get("lr", 0.0)
                if loss_total is None:
                    final_loss = None
                elif token_weighted:
                    final_loss = float(loss_total.item())
                else:
                    final_loss = float((loss_total / self.accumulation_steps).item())
                elapsed_now = max(time.perf_counter() - started, 1e-9)
                completed = self.step - start_step
                remaining = max(target_step - self.step, 0)
                metric = {
                    "step": self.step,
                    "target_step": target_step,
                    "progress": min(1.0, self.step / max(target_step, 1)),
                    "eta_s": elapsed_now * remaining / max(completed, 1),
                    "loss": final_loss,
                    "lr": float(current_lr),
                    "steps_per_sec": completed / elapsed_now,
                    "samples_per_sec": (self.samples - self._start_samples) / elapsed_now,
                    "tokens_per_sec": (self.tokens - self._start_tokens) / elapsed_now,
                    "samples": self.samples,
                    "tokens": self.tokens,
                    "micro_batches": batch_count,
                }
                self.logger.emit("train_step", metric)
                metrics.append(metric)
                checkpoint_started = time.perf_counter()
                self._checkpoint()
                checkpoint_time += time.perf_counter() - checkpoint_started
        finally:
            if self.coordinator is not None:
                self.coordinator.stop()
                self._started = False
            if self._ooo_scheduler is not None:
                self._ooo_scheduler.dispose()
                self._ooo_scheduler = None
        if self.step > 0:
            checkpoint_started = time.perf_counter()
            self._checkpoint(force=True)
            checkpoint_time += time.perf_counter() - checkpoint_started
        elapsed = time.perf_counter() - started
        result = TrainResult(
            steps=self.step,
            samples=self.samples,
            tokens=self.tokens,
            final_loss=final_loss,
            elapsed_s=elapsed,
            metrics=list(metrics),
            forward_time_s=forward_time,
            backward_optim_time_s=backward_optim_time,
            sync_time_s=sync_time,
            checkpoint_time_s=checkpoint_time,
        )
        logging_config = getattr(self.config, "logging", None)
        run_config = getattr(self.config, "run", None)
        report_paths: dict[str, Path] = {}
        if (
            self.checkpoint_manager is not None
            and run_config is not None
            and getattr(run_config, "output_dir", None)
            and bool(getattr(logging_config, "run_report", True))
        ):
            try:
                from .report import write_run_report

                latest_checkpoint = None
                latest = self.checkpoint_manager.latest_path()
                if latest is not None:
                    latest_checkpoint = str(latest)
                report_paths = write_run_report(
                    run_config.output_dir,
                    self.config,
                    self,
                    result,
                    checkpoint_path=latest_checkpoint,
                )
            except Exception as exc:
                self.logger.warning("could not write offline run report: %s", exc)
        end_payload: dict[str, Any] = {
            "steps": self.step,
            "elapsed_s": elapsed,
            "loss": final_loss,
        }
        if report_paths:
            end_payload["run_manifest"] = str(report_paths.get("manifest"))
            end_payload["report"] = str(report_paths.get("report"))
        self.logger.emit("train_end", end_payload)
        return result

    train = fit

    def _compiled_model(self) -> torch.nn.Module:
        return self._active_model


def _scrub_secrets(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned: dict[Any, Any] = {}
        for key, item in value.items():
            lower = str(key).lower()
            if (
                lower == "token"
                or lower.endswith("_token")
                or "secret" in lower
                or "password" in lower
            ):
                cleaned[key] = "<redacted>" if item else None
            else:
                cleaned[key] = _scrub_secrets(item)
        return cleaned
    if isinstance(value, list):
        return [_scrub_secrets(item) for item in value]
    return value


def _checkpoint_config(config: Any) -> Any:
    if not hasattr(config, "to_dict"):
        return None
    try:
        return _scrub_secrets(config.to_dict(redact_secrets=True))
    except TypeError:
        try:
            return _scrub_secrets(config.to_dict())
        except Exception:
            return None
    except Exception:
        return None


class _AutoPrecision:
    mode = "auto"
    dtype = None


TrainingEngine = Trainer
SpeedtronicTrainer = Trainer


__all__ = ["SpeedtronicTrainer", "SyncCoordinator", "TrainResult", "Trainer", "TrainingEngine"]
