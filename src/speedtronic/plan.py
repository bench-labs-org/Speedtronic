"""Dry-run planning and environment diagnostics for Speedtronic."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import __version__
from .config import ConfigError, SpeedtronicConfig


def _routing_summary(config: SpeedtronicConfig, model: Any) -> dict[str, Any]:
    from .optimizers import route_parameters

    trainable = [p for p in model.parameters() if p.requires_grad]
    if config.optimizer.name == "muon":
        routing = route_parameters(model)
        muon_params = routing.muon
        adamw_params = routing.adamw
    else:
        muon_params = []
        adamw_params = [(f"param_{index}", p) for index, p in enumerate(trainable)]
    return {
        "optimizer": config.optimizer.name,
        "cautious": config.optimizer.cautious,
        "muon_tensors": len(muon_params),
        "muon_parameters": sum(p.numel() for _, p in muon_params),
        "muon_names": [name for name, _ in muon_params],
        "adamw_tensors": len(adamw_params),
        "adamw_parameters": sum(p.numel() for _, p in adamw_params),
        "trainable_parameters": sum(p.numel() for p in trainable),
    }


def _data_checks(config: SpeedtronicConfig) -> list[str]:
    warnings: list[str] = []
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
    if data.shuffle and (data.text_path or data.dataset):
        warnings.append(
            "data.shuffle has no effect for iterable/streaming text datasets; "
            "implement shuffling in the stream or use a map-style dataset"
        )
    return warnings


def _hub_checks(config: SpeedtronicConfig) -> dict[str, Any]:
    distributed = config.distributed
    info: dict[str, Any] = {
        "enabled": distributed.enabled,
        "transport": distributed.transport,
        "role": distributed.role,
        "node_id": distributed.node_id,
        "repo_id": distributed.repo_id,
    }
    warnings: list[str] = []
    if distributed.enabled:
        if distributed.repo_id in {"your-org/your-run", "org/run"}:
            raise ConfigError("distributed.repo_id is still a placeholder")
        if distributed.transport == "huggingface":
            token = getattr(distributed, "token", None)
            info["auth"] = "token configured" if token else "SDK environment auth"
        elif distributed.transport == "filesystem":
            shared = Path(str(distributed.repo_id)).expanduser().resolve()
            info["repo_path"] = str(shared)
            if distributed.role == "worker" and not shared.exists():
                warnings.append(
                    f"filesystem shared repository does not exist yet: {shared}; "
                    "the master must create it or it must be shared between nodes"
                )
        elif distributed.transport == "s3":
            info["bucket"] = str(distributed.repo_id).split("/", 1)[0]
            warnings.append(
                "S3 transport requires boto3 and credentials; connectivity is checked at run time"
            )
        elif distributed.transport == "custom":
            warnings.append(
                "distributed.transport=custom requires passing a transport object to "
                "DumbDiLoCoCoordinator(..., hub=...) in Python"
            )
        warnings.append(
            "remote connectivity and repository privacy are verified only at training startup"
        )
    info["warnings"] = warnings
    return info


def build_plan(config: SpeedtronicConfig) -> dict[str, Any]:
    """Resolve configuration/model/device and return a structured preflight plan."""

    from .precision import parameter_count, resolve_device, resolve_precision
    from .registry import build_model
    from .shapes import validate_startup_shapes

    config.validate()
    data_warnings = _data_checks(config)
    device = resolve_device(config.run.device)
    precision = resolve_precision(config.precision, device)
    model = build_model(config.model)
    shape_report = validate_startup_shapes(config, model, device, precision, logger=None)
    routing = _routing_summary(config, model)
    hub = _hub_checks(config)

    parameters = parameter_count(model)
    trainable = routing["trainable_parameters"]
    micro_batch = config.data.micro_batch_size
    block = int(config.data.block_size or config.model.max_seq_len)
    layer_count = int(getattr(config.model, "n_layer", 0) or 0)
    hidden = int(getattr(config.model, "d_model", 0) or 0)
    dtype_bytes = 4 if precision.mode == "fp32" else 2
    parameter_bytes = parameters * dtype_bytes
    gradient_bytes = trainable * dtype_bytes
    # AdamW keeps two FP32 moment tensors; Muon keeps one FP32 momentum and
    # routed matrices additionally use AdamW states.
    optimizer_bytes = routing["adamw_parameters"] * 8 + routing["muon_parameters"] * 4
    rough_activation_bytes = (
        micro_batch * block * max(hidden, 1) * max(layer_count, 1) * 16 * dtype_bytes
    )
    target_batch = config.data.target_batch_size
    steps = config.effective_max_steps
    tokens_per_step = target_batch * block
    estimates = {
        "parameters": parameters,
        "trainable_parameters": trainable,
        "parameter_bytes": parameter_bytes,
        "gradient_bytes": gradient_bytes,
        "optimizer_state_bytes": optimizer_bytes,
        "rough_peak_state_bytes": parameter_bytes + gradient_bytes + optimizer_bytes,
        "rough_activation_bytes": rough_activation_bytes,
        "target_batch_size": target_batch,
        "accumulation_steps": config.accumulation_steps,
        "tokens_per_step": tokens_per_step,
        "planned_tokens": tokens_per_step * steps,
        "planned_steps": steps,
    }
    shape_warnings = [
        {
            "field": item.field,
            "value": item.value,
            "alignment": item.alignment,
            "suggested": item.suggested,
            "reason": item.reason,
        }
        for item in shape_report.warnings
    ]
    warnings = data_warnings + hub["warnings"]
    if precision.fallback_reason:
        warnings.append(
            f"precision {config.precision.mode!r} will fall back to "
            f"{precision.mode!r}: {precision.fallback_reason}"
        )

    plan: dict[str, Any] = {
        "ok": True,
        "version": __version__,
        "run": {
            "name": config.run.name,
            "output_dir": str(config.run.output_dir),
            "max_steps": steps,
            "seed": config.run.seed,
        },
        "device": str(device),
        "precision": precision.mode,
        "model": {
            "name": config.model.name,
            "parameters": parameters,
            "vocab_size": config.model.vocab_size,
            "max_seq_len": config.model.max_seq_len,
        },
        "data": {
            "source": (
                "token_memmap"
                if config.data.token_memmap_path
                else "text_path"
                if config.data.text_path
                else "dataset"
                if config.data.dataset
                else "synthetic"
                if config.data.synthetic
                else "unknown"
            ),
            "micro_batch_size": config.data.micro_batch_size,
            "block_size": block,
            "token_weighted_loss": config.data.token_weighted_loss,
        },
        "optimizer": routing,
        "estimates": estimates,
        "shape_profile": {
            "alignment": shape_report.profile.alignment,
            "source": shape_report.profile.source,
        },
        "shape_warnings": shape_warnings,
        "hub": hub,
        "warnings": warnings,
    }
    lines = [
        f"plan ok: version={__version__} model={config.model.name} device={device} "
        f"precision={precision.mode}",
        f"run: name={config.run.name} output_dir={config.run.output_dir} "
        f"steps={steps} seed={config.run.seed}",
        "optimizer: "
        + (
            f"muon tensors={routing['muon_tensors']} params={routing['muon_parameters']}; "
            f"adamw tensors={routing['adamw_tensors']} params={routing['adamw_parameters']}"
            if config.optimizer.name == "muon"
            else f"adamw params={routing['adamw_parameters']}"
        )
        + (f" cautious={routing['cautious']}" if routing["cautious"] else ""),
        "estimates: "
        f"parameters={parameters} tokens_per_step={tokens_per_step} "
        f"planned_tokens={estimates['planned_tokens']} "
        f"state_bytes~{estimates['rough_peak_state_bytes']} "
        f"activation_bytes~{rough_activation_bytes}",
    ]
    for item in shape_warnings:
        suggestion = f"; consider {item['suggested']}" if item["suggested"] is not None else ""
        lines.append(
            f"shape warning: {item['field']}={item['value']} is not a multiple of "
            f"{item['alignment']}{suggestion} ({item['reason']})"
        )
    for warning in warnings:
        lines.append(f"warning: {warning}")
    plan["_lines"] = lines
    return plan


def run_doctor(config_path: str | None = None, *, device: str | None = None) -> dict[str, Any]:
    """Check the Python environment and optionally preflight one configuration."""

    import importlib.metadata

    checks: dict[str, Any] = {"version": __version__, "ok": True}
    lines: list[str] = [f"speedtronic {__version__}"]
    try:
        import torch

        checks["torch"] = torch.__version__
        checks["cuda_available"] = bool(torch.cuda.is_available())
        mps = getattr(torch.backends, "mps", None)
        checks["mps_available"] = bool(mps is not None and mps.is_available())
        checks["device_count"] = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        lines.append(
            f"torch={torch.__version__} cuda={checks['cuda_available']} "
            f"mps={checks['mps_available']} device_count={checks['device_count']}"
        )
    except Exception as exc:  # pragma: no cover - broken install
        checks["torch_error"] = str(exc)
        checks["ok"] = False
        lines.append(f"torch: unavailable ({exc})")
    for label, package in (
        ("safetensors", "safetensors"),
        ("yaml", "PyYAML"),
        ("numpy", "numpy"),
        ("huggingface_hub", "huggingface-hub"),
    ):
        try:
            checks[label] = importlib.metadata.version(package)
            lines.append(f"{label}={checks[label]}")
        except Exception:
            checks[label] = None
            lines.append(f"{label}: not installed")
    try:
        import boto3  # noqa: F401

        checks["boto3"] = True
    except Exception:
        checks["boto3"] = False
    for optional in ("wandb", "tensorboard"):
        try:
            __import__(optional)
            checks[optional] = True
        except Exception:
            checks[optional] = False
    checks["env_hf_token_present"] = bool(
        __import__("os").environ.get("HF_TOKEN")
        or __import__("os").environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    lines.append(f"HF env token present: {checks['env_hf_token_present']}")

    if config_path is not None:
        try:
            config = SpeedtronicConfig.load(config_path)
            if device:
                config.run.device = device
            plan = build_plan(config)
            checks["config_plan"] = {k: v for k, v in plan.items() if k != "_lines"}
            lines.extend(plan.get("_lines", []))
        except Exception as exc:
            checks["config_error"] = str(exc)
            checks["ok"] = False
            lines.append(f"config: FAILED ({exc})")
    checks["lines"] = lines
    return checks
