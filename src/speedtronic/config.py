"""Configuration objects and loading helpers for Speedtronic.

The configuration is intentionally data-first: a run can be represented by a
YAML file or by constructing the same dataclasses in Python.  Unknown keys are
rejected early so a typo cannot silently disable an efficiency feature.
"""

from __future__ import annotations

import difflib
import json
import math
import os
import re
import types
from dataclasses import InitVar, asdict, dataclass, field, fields, is_dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping, TypeVar, Union, get_args, get_origin, get_type_hints

try:  # PyYAML is a runtime dependency, but keep import errors useful.
    import yaml
except ImportError:  # pragma: no cover - exercised only in broken installs
    yaml = None  # type: ignore[assignment]


class ConfigError(ValueError):
    """Raised when a run configuration is invalid."""


@dataclass
class ModelConfig:
    name: str = "reference_transformer"
    vocab_size: int = 512
    max_seq_len: int = 128
    n_layer: int = 4
    n_head: int = 8
    n_kv_head: int | None = None
    d_model: int = 256
    d_ff: int | None = None
    dropout: float = 0.0
    tie_weights: bool = True
    rope_base: float = 10_000.0
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.n_kv_head is None:
            self.n_kv_head = self.n_head
        if self.d_ff is None:
            self.d_ff = 4 * self.d_model
        if self.max_seq_len <= 0:
            raise ConfigError("model.max_seq_len must be positive")
        if self.vocab_size <= 0:
            raise ConfigError("model.vocab_size must be positive")
        if self.n_layer <= 0 or self.n_head <= 0 or self.n_kv_head <= 0:
            raise ConfigError("model layer/head counts must be positive")
        if self.d_model <= 0 or self.d_ff <= 0:
            raise ConfigError("model dimensions must be positive")
        if self.n_head % self.n_kv_head != 0:
            raise ConfigError("model.n_head must be divisible by model.n_kv_head")
        if self.d_model % self.n_head != 0:
            raise ConfigError("model.d_model must be divisible by model.n_head")
        if (self.d_model // self.n_head) % 2 != 0:
            raise ConfigError("model head dimension must be even for RoPE")
        if (
            not isinstance(self.rope_base, (int, float))
            or not math.isfinite(self.rope_base)
            or self.rope_base <= 0
        ):
            raise ConfigError("model.rope_base must be a positive finite number")
        if not 0 <= self.dropout < 1:
            raise ConfigError("model.dropout must be in [0, 1)")


@dataclass
class DataConfig:
    """Data and batching configuration.

    ``micro_batch_size`` is the batch size emitted by the loader.  The trainer
    accumulates that many batches to reach ``target_batch_size`` when the
    latter is larger.
    """

    text_path: str | None = None
    dataset: str | None = None
    synthetic: bool = True
    num_tokens: int = 100_000
    vocab_size: int | None = None
    block_size: int | None = None
    micro_batch_size: int = 1
    target_batch_size: int = 1
    num_workers: int = 0
    prefetch_factor: int | None = None
    pin_memory: bool | None = None
    shuffle: bool = False
    drop_last: bool = True
    seed: int | None = None
    max_steps: int | None = None
    token_weighted_loss: bool = False
    token_memmap_path: str | None = None
    token_memmap_dtype: str = "uint32"

    def __post_init__(self) -> None:
        if not isinstance(self.token_weighted_loss, bool):
            raise ConfigError("data.token_weighted_loss must be a boolean")
        if self.token_memmap_path is not None and not str(self.token_memmap_path).strip():
            raise ConfigError("data.token_memmap_path must be non-empty when set")
        self.token_memmap_dtype = str(self.token_memmap_dtype).lower()
        if self.token_memmap_dtype not in {"uint16", "uint32", "int32", "int64"}:
            raise ConfigError("data.token_memmap_dtype must be uint16, uint32, int32, or int64")
        if self.micro_batch_size <= 0 or self.target_batch_size <= 0:
            raise ConfigError("batch sizes must be positive")
        if self.target_batch_size < self.micro_batch_size:
            raise ConfigError("target_batch_size must be >= micro_batch_size")
        if self.target_batch_size % self.micro_batch_size != 0:
            raise ConfigError("target_batch_size must be divisible by micro_batch_size")
        if self.vocab_size is not None and self.vocab_size <= 0:
            raise ConfigError("data.vocab_size must be positive")
        if self.num_tokens <= 0:
            raise ConfigError("data.num_tokens must be positive")
        if self.num_workers < 0:
            raise ConfigError("data.num_workers cannot be negative")
        if self.prefetch_factor is not None and self.prefetch_factor <= 0:
            raise ConfigError("data.prefetch_factor must be positive")
        if self.max_steps is not None and self.max_steps <= 0:
            raise ConfigError("data.max_steps must be positive")

    @property
    def accumulation_steps(self) -> int:
        return self.target_batch_size // self.micro_batch_size


@dataclass
class OptimizerConfig:
    name: str = "adamw"
    lr: float = 3e-4
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1
    fused: bool | None = None
    grad_clip: float | None = None
    muon_plus: bool = False
    cautious: bool = False
    muon_lr: float | None = None
    adamw_lr: float | None = None
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    muon_norm_eps: float = 1e-8
    muon_eps: float = 1e-7
    finite_check: bool = False
    compile_newton_schulz: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.finite_check, bool):
            raise ConfigError("optimizer.finite_check must be a boolean")
        if not isinstance(self.compile_newton_schulz, bool):
            raise ConfigError("optimizer.compile_newton_schulz must be a boolean")
        self.name = str(self.name).strip().lower()
        if self.name not in {"adamw", "muon"}:
            raise ConfigError("optimizer.name must be 'adamw' or 'muon'")
        if self.lr <= 0:
            raise ConfigError("optimizer.lr must be positive")
        if self.muon_lr is not None and self.muon_lr <= 0:
            raise ConfigError("optimizer.muon_lr must be positive")
        if self.adamw_lr is not None and self.adamw_lr <= 0:
            raise ConfigError("optimizer.adamw_lr must be positive")
        if len(self.betas) != 2 or not all(0 <= b < 1 for b in self.betas):
            raise ConfigError("optimizer.betas must contain two values in [0, 1)")
        if self.eps <= 0 or self.weight_decay < 0:
            raise ConfigError("optimizer eps must be positive and weight_decay non-negative")
        if self.grad_clip is not None and self.grad_clip <= 0:
            raise ConfigError("optimizer.grad_clip must be positive")
        if not isinstance(self.muon_plus, bool) or not isinstance(self.cautious, bool):
            raise ConfigError("optimizer Muon/cautious flags must be booleans")
        if self.muon_plus and self.name != "muon":
            raise ConfigError("optimizer.muon_plus is only valid with optimizer.name=muon")
        if not 0 <= self.muon_momentum < 1:
            raise ConfigError("optimizer.muon_momentum must be in [0, 1)")
        if self.muon_ns_steps <= 0:
            raise ConfigError("optimizer.muon_ns_steps must be positive")
        if self.muon_norm_eps <= 0 or self.muon_eps <= 0:
            raise ConfigError("optimizer Muon epsilon values must be positive")


@dataclass
class SchedulerConfig:
    name: str = "cosine"
    warmup_steps: int = 100
    max_steps: int | None = None
    min_lr_ratio: float = 0.1

    def __post_init__(self) -> None:
        self.name = str(self.name).lower()
        if self.name not in {"cosine", "constant"}:
            raise ConfigError("scheduler.name must be 'cosine' or 'constant'")
        if self.warmup_steps < 0:
            raise ConfigError("scheduler.warmup_steps must be non-negative")
        if self.max_steps is not None and self.max_steps <= 0:
            raise ConfigError("scheduler.max_steps must be positive when set")
        if not 0 <= self.min_lr_ratio <= 1:
            raise ConfigError("scheduler.min_lr_ratio must be in [0, 1]")


@dataclass
class PrecisionConfig:
    mode: str = "auto"  # auto, bf16, fp16, fp32
    dtype: str | None = None

    def __post_init__(self) -> None:
        self.mode = str(self.mode).lower()
        if self.dtype is not None:
            self.dtype = str(self.dtype).lower()
        if self.mode not in {"auto", "bf16", "fp16", "fp32"}:
            raise ConfigError("precision.mode must be auto, bf16, fp16, or fp32")
        if self.dtype is not None and self.dtype not in {"bf16", "fp16", "fp32"}:
            raise ConfigError("precision.dtype must be bf16, fp16, or fp32")


@dataclass
class CheckpointConfig:
    enabled: bool = True
    directory: str = "checkpoints"
    every_steps: int = 500
    keep_last: int | None = 3
    resume: bool = False

    def __post_init__(self) -> None:
        if self.every_steps <= 0:
            raise ConfigError("checkpoint.every_steps must be positive")
        if self.keep_last is not None and self.keep_last <= 0:
            raise ConfigError("checkpoint.keep_last must be positive or null")


@dataclass
class LoggingConfig:
    level: str = "INFO"
    file: str | None = None
    every_steps: int = 1
    json_file: str | None = None
    metric_history_limit: int = 1000
    tensorboard_dir: str | None = None
    wandb_project: str | None = None
    wandb_run_name: str | None = None
    wandb_mode: str | None = None
    csv_file: str | None = None
    mlflow_experiment: str | None = None
    mlflow_tracking_uri: str | None = None
    run_report: bool = True

    def __post_init__(self) -> None:
        if self.every_steps <= 0:
            raise ConfigError("logging.every_steps must be positive")
        if self.metric_history_limit <= 0:
            raise ConfigError("logging.metric_history_limit must be positive")
        if not isinstance(self.run_report, bool):
            raise ConfigError("logging.run_report must be a boolean")
        self.level = self.level.upper()


@dataclass
class ShapeValidationConfig:
    enabled: bool = True
    alignment: int | str = "auto"
    check_batch: bool = True
    check_sequence: bool = True
    check_model: bool = True
    check_vocab: bool = False
    warn_on_cpu: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ConfigError("shape_validation.enabled must be a boolean")
        if isinstance(self.alignment, str):
            self.alignment = self.alignment.strip().lower()
            if self.alignment not in {"auto", "none"}:
                raise ConfigError(
                    "shape_validation.alignment must be 'auto', 'none', or a positive integer"
                )
        elif self.alignment is None:
            self.alignment = "auto"
        elif not isinstance(self.alignment, int) or isinstance(self.alignment, bool):
            raise ConfigError("shape_validation.alignment must be 'auto' or a positive integer")
        if isinstance(self.alignment, int) and self.alignment <= 0:
            raise ConfigError("shape_validation.alignment must be positive")
        for field_name in (
            "check_batch",
            "check_sequence",
            "check_model",
            "check_vocab",
            "warn_on_cpu",
        ):
            if not isinstance(getattr(self, field_name), bool):
                raise ConfigError(f"shape_validation.{field_name} must be a boolean")


@dataclass
class DistributedConfig:
    enabled: bool = False
    transport: str = "huggingface"
    mode: str = "dumb_diloco"
    role: str = "single"
    node_id: str | None = None
    collaborators: list[str] = field(default_factory=list)
    s3_region: str | None = None
    s3_endpoint_url: str | None = None
    inner_steps: int = 500
    poll_interval: float = 60.0
    outer_lr: float = 0.7
    outer_momentum: float = 0.9
    repo_id: str | None = None
    token: InitVar[str | None] = None
    cache_dir: str = ".speedtronic/hub"
    state_dir: str = ".speedtronic/diloco"
    retry_initial: float = 1.0
    retry_max: float = 60.0
    retry_attempts: int = 6
    reset_inner_optimizer: bool = True
    async_delta_upload: bool = True
    delta_upload_queue_size: int = 1
    delta_upload_overflow: str = "skip"
    delta_upload_shutdown_timeout: float = 5.0
    async_global_poll: bool = True
    delta_quantization: str = "none"

    def __post_init__(self, token: str | None = None) -> None:
        if token is not None:
            if not isinstance(token, str):
                raise ConfigError("distributed.token must be a string or null")
            if not token.strip():
                raise ConfigError("distributed.token must be non-empty when set")
        self._token = token
        self.transport = str(self.transport).strip().lower()
        self.mode = str(self.mode).lower()
        self.role = str(self.role).lower()
        if self.transport not in {"huggingface", "filesystem", "s3", "custom"}:
            raise ConfigError(
                "distributed.transport must be huggingface, filesystem, s3, or custom"
            )
        if self.mode not in {"dumb_diloco", "single"}:
            raise ConfigError("distributed.mode must be 'dumb_diloco' or 'single'")
        if self.enabled and self.mode != "dumb_diloco":
            raise ConfigError("distributed.mode must be 'dumb_diloco' when enabled")
        if self.role not in {"single", "master", "worker"}:
            raise ConfigError("distributed.role must be single, master, or worker")
        if self.enabled:
            if self.role not in {"master", "worker"}:
                raise ConfigError(
                    "distributed.role must be explicitly master or worker when enabled"
                )
            if not self.node_id:
                raise ConfigError("distributed.node_id is required when distributed is enabled")
        if self.node_id is not None:
            node_id = str(self.node_id).strip()
            if not node_id or node_id in {".", ".."} or "/" in node_id or "\\" in node_id:
                raise ConfigError("distributed.node_id must be a non-empty path-safe identifier")
        if not isinstance(self.collaborators, list) or any(
            not isinstance(item, str) or not item.strip() for item in self.collaborators
        ):
            raise ConfigError("distributed.collaborators must be a list of usernames")
        if self.inner_steps <= 0:
            raise ConfigError("distributed.inner_steps must be positive")
        if self.poll_interval <= 0:
            raise ConfigError("distributed.poll_interval must be positive")
        if self.outer_lr <= 0 or not 0 <= self.outer_momentum < 1:
            raise ConfigError("outer learning rate/momentum values are invalid")
        if self.retry_initial <= 0 or self.retry_max < self.retry_initial:
            raise ConfigError("distributed retry bounds are invalid")
        if self.retry_attempts < 1:
            raise ConfigError("distributed.retry_attempts must be positive")
        for field_name in (
            "reset_inner_optimizer",
            "async_delta_upload",
            "async_global_poll",
        ):
            if not isinstance(getattr(self, field_name), bool):
                raise ConfigError(f"distributed.{field_name} must be a boolean")
        if self.delta_upload_queue_size != 1:
            raise ConfigError("distributed.delta_upload_queue_size must be 1 in v2")
        self.delta_upload_overflow = str(self.delta_upload_overflow).lower()
        if self.delta_upload_overflow != "skip":
            raise ConfigError("distributed.delta_upload_overflow must be 'skip'")
        if self.delta_upload_shutdown_timeout <= 0:
            raise ConfigError("distributed.delta_upload_shutdown_timeout must be positive")
        self.delta_quantization = str(self.delta_quantization).lower()
        if self.delta_quantization not in {"none", "fp16", "bf16"}:
            raise ConfigError("distributed.delta_quantization must be none, fp16, or bf16")
        if self.enabled and not self.repo_id:
            raise ConfigError("distributed.repo_id is required for DumbDiLoCo")


# Keep the token out of dataclass fields so repr(), asdict(), and accidental
# serialization never expose a credential.
DistributedConfig.token = property(  # type: ignore[attr-defined]
    lambda self: self._token,
    lambda self, value: setattr(self, "_token", value),
)


@dataclass
class RunConfig:
    name: str = "speedtronic-run"
    seed: int = 1234
    device: str = "auto"
    max_steps: int = 1000
    output_dir: str | None = None
    log_every: int | None = None
    allow_external_paths: bool = False

    def __post_init__(self) -> None:
        if self.max_steps <= 0:
            raise ConfigError("run.max_steps must be positive")
        if self.log_every is not None and self.log_every <= 0:
            raise ConfigError("run.log_every must be positive")
        if not isinstance(self.allow_external_paths, bool):
            raise ConfigError("run.allow_external_paths must be a boolean")
        if self.output_dir is not None and not str(self.output_dir).strip():
            raise ConfigError("run.output_dir must be a non-empty path when set")


def _output_dir_for(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", str(name).strip()).strip("-.") or "run"
    return f"runs/{slug}"


def _validate_relative_output_path(value: str, label: str) -> None:
    text = str(value)
    if not text.strip() or "\x00" in text:
        raise ConfigError(f"{label} must be a non-empty path")
    if (
        text.startswith(("/", "\\"))
        or PureWindowsPath(text).is_absolute()
        or PureWindowsPath(text).drive
    ):
        raise ConfigError(
            f"{label} must be relative to run.output_dir unless run.allow_external_paths is true"
        )
    parts = PurePosixPath(text.replace("\\", "/")).parts
    if ".." in parts:
        raise ConfigError(f"{label} must not contain '..' unless run.allow_external_paths is true")


@dataclass
class SpeedtronicConfig:
    run: RunConfig = field(default_factory=RunConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    precision: PrecisionConfig = field(default_factory=PrecisionConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    shape_validation: ShapeValidationConfig = field(default_factory=ShapeValidationConfig)
    gradient_checkpointing: bool = False
    compile: bool = False
    ooo_backprop: bool = False
    ooo_streams: int = 4

    def __post_init__(self) -> None:
        _validate_instance_types(self, type(self), "")
        if self.run.max_steps <= 0:
            raise ConfigError("run.max_steps must be positive")
        if not isinstance(self.ooo_backprop, bool):
            raise ConfigError("ooo_backprop must be a boolean")
        if not 1 <= self.ooo_streams <= 8:
            raise ConfigError("ooo_streams must be between 1 and 8")
        if self.data.block_size is None:
            self.data.block_size = self.model.max_seq_len
        if self.data.vocab_size is None:
            self.data.vocab_size = self.model.vocab_size
        if self.data.seed is None:
            self.data.seed = self.run.seed
        if self.run.output_dir is None:
            self.run.output_dir = _output_dir_for(self.run.name)
        if not self.run.allow_external_paths:
            for label, value in (
                ("checkpoint.directory", self.checkpoint.directory),
                ("logging.file", self.logging.file),
                ("logging.json_file", self.logging.json_file),
                ("logging.tensorboard_dir", self.logging.tensorboard_dir),
                ("logging.csv_file", self.logging.csv_file),
                ("distributed.cache_dir", self.distributed.cache_dir),
                ("distributed.state_dir", self.distributed.state_dir),
            ):
                if value is not None:
                    _validate_relative_output_path(str(value), label)
        if self.run.log_every is not None and self.logging.every_steps == 1:
            self.logging.every_steps = self.run.log_every
        if self.scheduler.max_steps is None:
            self.scheduler.max_steps = self.effective_max_steps
        # A top-level value is authoritative when explicitly supplied.  The
        # nested model value remains useful for model construction.
        if self.gradient_checkpointing or self.model.gradient_checkpointing:
            self.gradient_checkpointing = True
            self.model.gradient_checkpointing = True

    @property
    def effective_max_steps(self) -> int:
        return self.data.max_steps if self.data.max_steps is not None else self.run.max_steps

    @property
    def accumulation_steps(self) -> int:
        return self.data.accumulation_steps

    def validate(self) -> "SpeedtronicConfig":
        """Validate cross-section constraints and return ``self``."""
        if self.data.block_size is None or self.data.block_size <= 0:
            raise ConfigError("data.block_size must be positive")
        if self.data.block_size > self.model.max_seq_len:
            raise ConfigError(
                f"data.block_size={self.data.block_size} exceeds "
                f"model.max_seq_len={self.model.max_seq_len}"
            )
        if self.data.vocab_size != self.model.vocab_size:
            raise ConfigError(
                f"data.vocab_size={self.data.vocab_size} must match "
                f"model.vocab_size={self.model.vocab_size}"
            )
        if (
            self.scheduler.max_steps is not None
            and self.scheduler.max_steps > 0
            and self.run.max_steps > 0
        ):
            # A scheduler longer than the run is valid; it simply keeps the
            # final schedule point beyond this invocation.
            pass
        if self.distributed.enabled and not self.distributed.repo_id:
            raise ConfigError("distributed.repo_id is required")
        return self

    def to_dict(self, *, redact_secrets: bool = True) -> dict[str, Any]:
        result = _jsonable(asdict(self))
        distributed = result.get("distributed")
        if distributed is not None:
            token = getattr(self.distributed, "token", None)
            if redact_secrets:
                distributed["token"] = "<redacted>" if token else None
            else:
                distributed["token"] = token
        return result

    def to_yaml(self, *, redact_secrets: bool = True) -> str:
        if yaml is None:  # pragma: no cover
            raise RuntimeError("PyYAML is required to serialize YAML")
        return yaml.safe_dump(self.to_dict(redact_secrets=redact_secrets), sort_keys=False)

    def save(self, path: str | os.PathLike[str]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Config files are intended to be version-controlled; never persist a
        # Hub token or a redaction placeholder.  Use HF_TOKEN or inject the
        # token at runtime.
        data = self.to_dict(redact_secrets=False)
        if isinstance(data.get("distributed"), dict):
            data["distributed"]["token"] = None
        if path.suffix.lower() in {".yaml", ".yml"}:
            if yaml is None:  # pragma: no cover
                raise RuntimeError("PyYAML is required to serialize YAML")
            path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        else:
            path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def from_dict(cls, values: Mapping[str, Any] | None = None) -> "SpeedtronicConfig":
        if values is None:
            values = {}
        if not isinstance(values, Mapping):
            raise ConfigError("configuration root must be a mapping")
        values = dict(values)
        # Accept convenient run-level aliases used in the example files.  Do
        # this before unknown-key validation so ``name: ...`` is not confused
        # with a model field.
        run_aliases = {
            "name": "name",
            "seed": "seed",
            "device": "device",
            "output_dir": "output_dir",
            "max_steps": "max_steps",
            "log_every": "log_every",
        }
        run_raw = values.get("run", {})
        if run_raw is None:
            run_raw = {}
        if is_dataclass(run_raw) and not isinstance(run_raw, Mapping):
            run_raw = asdict(run_raw)  # type: ignore[arg-type]
        if not isinstance(run_raw, Mapping):
            raise ConfigError("run must be a mapping")
        run_values = dict(run_raw)
        for alias, target in run_aliases.items():
            if alias in values:
                alias_value = values.pop(alias)
                if target in run_values and run_values[target] != alias_value:
                    raise ConfigError(f"conflicting run.{target} and top-level {alias} values")
                run_values[target] = alias_value
        if run_values:
            values["run"] = run_values
        if "hub" in values and "distributed" not in values:
            values["distributed"] = values.pop("hub")
        if "diloco" in values and "distributed" not in values:
            values["distributed"] = values.pop("diloco")
        optimizer_value = values.get("optimizer")
        if isinstance(optimizer_value, str):
            optimizer_value = {"name": optimizer_value}
            values["optimizer"] = optimizer_value
        optimizer_aliases = ("muon_plus", "cautious")
        for alias in optimizer_aliases:
            if alias not in values:
                continue
            if optimizer_value is None:
                optimizer_value = {}
            elif is_dataclass(optimizer_value) and not isinstance(optimizer_value, Mapping):
                optimizer_value = asdict(optimizer_value)  # type: ignore[arg-type]
            if not isinstance(optimizer_value, Mapping):
                raise ConfigError("optimizer must be a mapping or optimizer name string")
            optimizer_value = dict(optimizer_value)
            if alias in optimizer_value and optimizer_value[alias] != values[alias]:
                raise ConfigError(f"conflicting optimizer.{alias} values")
            optimizer_value[alias] = values.pop(alias)
            values["optimizer"] = optimizer_value
        _reject_unknown(values, cls, "")
        gradient_value = values.pop("gradient_checkpointing", False)
        ooo_value = values.pop("ooo_backprop", False)
        ooo_streams = values.pop("ooo_streams", 4)
        compile_value = values.pop("compile", False)
        if isinstance(compile_value, Mapping):
            _reject_unknown(compile_value, _CompileSection, "compile")
            compile_value = compile_value.get("enabled", False)
        for label, item in (
            ("gradient_checkpointing", gradient_value),
            ("compile", compile_value),
            ("ooo_backprop", ooo_value),
        ):
            if not isinstance(item, bool):
                raise ConfigError(f"{label} must be a boolean (got {item!r})")
        if not isinstance(ooo_streams, int) or isinstance(ooo_streams, bool):
            raise ConfigError(f"ooo_streams must be an integer (got {ooo_streams!r})")

        config_types = {
            "run": RunConfig,
            "model": ModelConfig,
            "data": DataConfig,
            "optimizer": OptimizerConfig,
            "scheduler": SchedulerConfig,
            "precision": PrecisionConfig,
            "checkpoint": CheckpointConfig,
            "logging": LoggingConfig,
            "distributed": DistributedConfig,
            "shape_validation": ShapeValidationConfig,
        }
        kwargs: dict[str, Any] = {
            "gradient_checkpointing": gradient_value,
            "compile": bool(compile_value),
            "ooo_backprop": ooo_value,
            "ooo_streams": ooo_streams,
        }
        for name, config_type in config_types.items():
            if name in values:
                kwargs[name] = _build_dataclass(config_type, values.pop(name), name)
        if values:
            unknown = ", ".join(sorted(values))
            raise ConfigError(f"unknown configuration keys: {unknown}")
        result = cls(**kwargs)
        result.validate()
        return result

    @classmethod
    def from_yaml_text(cls, text: str, *, source: str = "<yaml>") -> "SpeedtronicConfig":
        if yaml is None:  # pragma: no cover
            raise RuntimeError("PyYAML is required to load YAML")
        try:
            raw = yaml.safe_load(text) or {}
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            where = f"{source}:{mark.line + 1}:{mark.column + 1}" if mark else source
            problem = getattr(exc, "problem", None) or str(exc)
            raise ConfigError(f"invalid YAML at {where}: {problem}") from exc
        if not isinstance(raw, Mapping):
            raise ConfigError("configuration root must be a mapping")
        return cls.from_dict(raw)

    @classmethod
    def from_yaml(cls, path: str | os.PathLike[str]) -> "SpeedtronicConfig":
        return cls.from_yaml_text(Path(path).read_text(encoding="utf-8"), source=str(path))

    @classmethod
    def load(cls, source: str | os.PathLike[str] | Mapping[str, Any]) -> "SpeedtronicConfig":
        if isinstance(source, Mapping):
            return cls.from_dict(source)
        if isinstance(source, str) and ("\n" in source or source.lstrip().startswith(("{", "["))):
            return cls.from_yaml_text(source)
        path = Path(source)
        if path.suffix.lower() in {".yaml", ".yml"}:
            return cls.from_yaml(path)
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError as exc:
            raise ConfigError(
                f"invalid JSON at {path}:{exc.lineno}:{exc.colno}: {exc.msg}"
            ) from exc


Config = SpeedtronicConfig


def load_config(source: str | os.PathLike[str] | Mapping[str, Any]) -> SpeedtronicConfig:
    return SpeedtronicConfig.load(source)


def load_yaml_config(path: str | os.PathLike[str]) -> SpeedtronicConfig:
    return SpeedtronicConfig.from_yaml(path)


T = TypeVar("T")


def _config_field_names(cls: type[Any]) -> set[str]:
    names = {item.name for item in fields(cls)}
    for name, annotation in get_type_hints(cls).items():
        if isinstance(annotation, InitVar):
            names.add(name)
    return names


def _validate_instance_types(instance: Any, cls: type[Any], path: str) -> None:
    """Reject wrong scalar types instead of truthy string coercion."""
    hints = get_type_hints(cls)
    for item in fields(cls):
        if not hasattr(instance, item.name):
            continue
        value = getattr(instance, item.name)
        label = f"{path}.{item.name}" if path else item.name
        _validate_value(value, hints.get(item.name, Any), label)


def _validate_value(value: Any, annotation: Any, path: str) -> None:
    if annotation is Any:
        return
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, types.UnionType):
        if value is None and type(None) in args:
            return
        errors = []
        for candidate in [item for item in args if item is not type(None)]:
            try:
                _validate_value(value, candidate, path)
                return
            except ConfigError as exc:
                errors.append(str(exc))
        detail = errors[0] if errors else "does not match the declared type"
        raise ConfigError(f"{path} has invalid type: {detail}")
    if origin in (list,):
        if not isinstance(value, list):
            raise ConfigError(f"{path} must be a list (got {value!r})")
        if args:
            for index, item in enumerate(value):
                _validate_value(item, args[0], f"{path}[{index}]")
        return
    if origin in (tuple,):
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path} must be a list/tuple (got {value!r})")
        if len(args) > 1 and args[-1] is not Ellipsis and len(value) != len(args):
            raise ConfigError(f"{path} must contain {len(args)} values")
        for index, item in enumerate(value):
            expected = args[min(index, len(args) - 1)] if args else Any
            if expected is Ellipsis:
                break
            _validate_value(item, expected, f"{path}[{index}]")
        return
    if origin in (dict,):
        if not isinstance(value, Mapping):
            raise ConfigError(f"{path} must be a mapping (got {value!r})")
        if len(args) == 2:
            for key, item in value.items():
                _validate_value(key, args[0], f"{path}.key")
                _validate_value(item, args[1], f"{path}.{key}")
        return
    if is_dataclass(annotation):
        annotation_type = annotation if isinstance(annotation, type) else type(annotation)
        if not isinstance(value, annotation_type):
            raise ConfigError(f"{path} must be a {annotation_type.__name__} mapping")
        _validate_instance_types(value, annotation_type, path)
        return
    if annotation is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{path} must be a boolean (got {value!r})")
        return
    if annotation is int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise ConfigError(f"{path} must be an integer (got {value!r})")
        return
    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path} must be a number (got {value!r})")
        return
    if annotation is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path} must be a string (got {value!r})")
        return


@dataclass
class _CompileSection:
    enabled: bool = False


def _build_dataclass(cls: type[T], value: Any, path: str) -> T:
    if is_dataclass(value) and isinstance(value, cls):
        _validate_instance_types(value, cls, path)
        return value  # type: ignore[return-value]
    if value is None:
        return cls()
    if cls is PrecisionConfig and isinstance(value, str):
        value = {"mode": value}
    if not isinstance(value, Mapping):
        raise ConfigError(f"{path} must be a mapping")
    _reject_unknown(value, cls, path)
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name in _config_field_names(cls):
        if name not in value:
            continue
        item = value[name]
        annotation = hints.get(name, Any)
        if isinstance(annotation, InitVar):
            annotation = annotation.type
        if is_dataclass(annotation) and isinstance(item, Mapping):
            annotation_type = annotation if isinstance(annotation, type) else type(annotation)
            kwargs[name] = _build_dataclass(annotation_type, item, f"{path}.{name}")
        else:
            _validate_value(item, annotation, f"{path}.{name}")
            kwargs[name] = item
    result = cls(**kwargs)
    _validate_instance_types(result, cls, path)
    return result


def _reject_unknown(value: Mapping[str, Any], cls: type[Any], path: str) -> None:
    allowed = _config_field_names(cls)
    unknown = set(value) - allowed
    if unknown:
        prefix = f"{path}: " if path else ""
        details = []
        for key in sorted(unknown):
            close = difflib.get_close_matches(str(key), sorted(allowed), n=1, cutoff=0.6)
            if close:
                details.append(f"{key} (did you mean {close[0]}?)")
            else:
                details.append(str(key))
        raise ConfigError(f"{prefix}unknown configuration keys: {', '.join(details)}")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


__all__ = [
    "CheckpointConfig",
    "Config",
    "ConfigError",
    "DataConfig",
    "DistributedConfig",
    "LoggingConfig",
    "ModelConfig",
    "OptimizerConfig",
    "PrecisionConfig",
    "RunConfig",
    "SchedulerConfig",
    "ShapeValidationConfig",
    "SpeedtronicConfig",
    "load_config",
    "load_yaml_config",
]
