"""v2 optimizers: pure-PyTorch Muon, Muon+, cautious wrapping, and hybrid routing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import nn
from torch.optim import Optimizer


@dataclass(frozen=True)
class ParameterRouting:
    """Deterministic parameter ownership for the hybrid optimizer."""

    muon: list[tuple[str, nn.Parameter]]
    adamw: list[tuple[str, nn.Parameter]]
    skipped: list[tuple[str, nn.Parameter]]


def _work_dtype(value: torch.Tensor) -> torch.dtype:
    if value.dtype == torch.float64:
        return torch.float64
    if value.device.type == "cuda" and value.dtype in {torch.float16, torch.bfloat16}:
        try:
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
        except Exception:
            pass
    return torch.float32


def newton_schulz(
    matrix: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Approximate the orthogonal polar factor with a quintic iteration.

    The implementation intentionally uses only PyTorch matrix operations.  It
    does not require a custom CUDA extension, SVD, or a device-specific package.
    """

    if matrix.ndim < 2:
        raise ValueError("Newton-Schulz orthogonalization requires matrices (2-D or batched)")
    if not matrix.is_floating_point():
        raise TypeError("Newton-Schulz orthogonalization requires floating-point values")
    if steps < 1:
        raise ValueError("Newton-Schulz steps must be positive")
    if eps <= 0:
        raise ValueError("Newton-Schulz eps must be positive")

    dtype = _work_dtype(matrix)

    def iterate(value: torch.Tensor) -> torch.Tensor:
        transposed = value.shape[-2] > value.shape[-1]
        x = value.transpose(-2, -1) if transposed else value
        norm = torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True)
        x = x / (norm + eps)
        a, b, c = 3.4445, -4.7750, 2.0315
        for _ in range(steps):
            gram = x @ x.transpose(-2, -1)
            correction = b * gram + c * (gram @ gram)
            x = a * x + correction @ x
        return x.transpose(-2, -1) if transposed else x

    x = matrix.detach().to(dtype=dtype)
    try:
        result = iterate(x)
    except torch.cuda.OutOfMemoryError:
        # Do not hide genuine allocation pressure with a second large matrix.
        raise
    except (RuntimeError, TypeError):
        # Some older CUDA devices do not implement every low-precision matmul.
        # Float32 is the portable fallback and does not change the API.
        if dtype == torch.float32:
            raise
        result = iterate(x.to(dtype=torch.float32))
    return result


def post_polar_normalize(
    update: torch.Tensor,
    *,
    mode: str = "row_col",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Apply Muon+'s inexpensive post-orthogonalization normalization."""

    if update.ndim < 2:
        raise ValueError("Muon+ normalization requires matrices (2-D or batched)")
    if eps <= 0:
        raise ValueError("Muon+ normalization eps must be positive")
    mode = str(mode).lower()
    if mode not in {"none", "row", "col", "row_col", "col_row"}:
        raise ValueError("Muon+ normalization mode is invalid")

    if mode == "none":
        return update

    work = update.float() if update.dtype in {torch.float16, torch.bfloat16} else update

    def normalize_rows(tensor: torch.Tensor) -> torch.Tensor:
        return tensor / torch.sqrt(tensor.square().sum(dim=-1, keepdim=True) + eps)

    def normalize_columns(tensor: torch.Tensor) -> torch.Tensor:
        return tensor / torch.sqrt(tensor.square().sum(dim=-2, keepdim=True) + eps)

    if mode == "row":
        work = normalize_rows(work)
    elif mode == "col":
        work = normalize_columns(work)
    elif mode == "row_col":
        work = normalize_columns(normalize_rows(work))
    elif mode == "col_row":
        work = normalize_rows(normalize_columns(work))
    return work.to(dtype=update.dtype)


def _parameter_owners(model: nn.Module) -> Mapping[int, tuple[str, nn.Module, str]]:
    owners: dict[int, tuple[str, nn.Module, str]] = {}
    for module_name, module in model.named_modules():
        prefix = f"{module_name}." if module_name else ""
        for local_name, parameter in module.named_parameters(recurse=False):
            owners.setdefault(id(parameter), (prefix + local_name, module, local_name))
    return owners


def _is_embedding_or_head(name: str, module: nn.Module) -> bool:
    lowered = name.lower()
    module_name = type(module).__name__.lower()
    if "embedding" in module_name or "norm" in module_name:
        return True
    parts = lowered.split(".")
    leaf_name = parts[-1]
    excluded = {
        "embed",
        "embedding",
        "wte",
        "wpe",
        "lm_head",
        "classifier",
        "output",
        "output_proj",
        "score",
        "score_proj",
        "head",
    }
    return leaf_name in excluded or any(part in excluded for part in parts[:-1])


def route_parameters(model: nn.Module) -> ParameterRouting:
    """Route trainable parameters to Muon or AdamW by role and dimensionality.

    Hidden ``nn.Linear`` matrices are eligible for Muon. Embeddings, heads,
    normalization parameters, biases, non-2D tensors, and frozen parameters are
    sent to AdamW or omitted.  A module can opt into a route with
    ``_speedtronic_optimizer_role = "muon"`` or ``"adamw"``.
    """

    owners = _parameter_owners(model)
    muon: list[tuple[str, nn.Parameter]] = []
    adamw: list[tuple[str, nn.Parameter]] = []
    skipped: list[tuple[str, nn.Parameter]] = []
    seen: set[int] = set()

    for name, parameter in model.named_parameters(remove_duplicate=False):
        identity = id(parameter)
        if identity in seen:
            continue
        seen.add(identity)
        if not parameter.requires_grad:
            skipped.append((name, parameter))
            continue
        owner_name, owner_module, local_name = owners.get(
            identity, (name, model, name.rsplit(".", 1)[-1])
        )
        explicit = getattr(owner_module, "_speedtronic_optimizer_role", None)
        if explicit not in {None, "muon", "adamw"}:
            raise ValueError(f"invalid _speedtronic_optimizer_role on {owner_name!r}: {explicit!r}")
        if explicit == "adamw":
            adamw.append((name, parameter))
            continue
        if explicit == "muon":
            if (
                local_name.endswith("bias")
                or parameter.ndim != 2
                or not parameter.is_floating_point()
            ):
                adamw.append((name, parameter))
                continue
            muon.append((name, parameter))
            continue
        if (
            not isinstance(owner_module, nn.Linear)
            or parameter.ndim != 2
            or not parameter.is_floating_point()
            or local_name.endswith("bias")
            or _is_embedding_or_head(owner_name, owner_module)
        ):
            adamw.append((name, parameter))
            continue
        muon.append((name, parameter))

    return ParameterRouting(muon=muon, adamw=adamw, skipped=skipped)


def _cautious_adamw_parameter_update(
    parameter: torch.Tensor,
    state: dict[str, Any],
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
) -> None:
    """Apply one native canonical-cautious AdamW update without snapshots."""

    grad = parameter.grad
    if grad is None:
        return
    if grad.is_sparse:
        raise RuntimeError("cautious AdamW does not support sparse gradients")
    if not state:
        state["step"] = torch.tensor(0.0, dtype=torch.float32)
        state["exp_avg"] = torch.zeros_like(parameter, memory_format=torch.preserve_format)
        state["exp_avg_sq"] = torch.zeros_like(parameter, memory_format=torch.preserve_format)
    beta1, beta2 = betas
    step_tensor = state["step"]
    if isinstance(step_tensor, torch.Tensor):
        step_tensor.add_(1)
        step = float(step_tensor.item())
    else:
        step = float(step_tensor) + 1.0
        state["step"] = torch.tensor(step, dtype=torch.float32)
    exp_avg = state["exp_avg"]
    exp_avg_sq = state["exp_avg_sq"]
    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
    bias_correction1 = 1.0 - beta1**step
    bias_correction2 = 1.0 - beta2**step
    denom = exp_avg_sq.sqrt().div_(math.sqrt(bias_correction2)).add_(eps)
    update = exp_avg.div(denom)
    mask = ((update * grad) > 0).to(dtype=update.dtype)
    scale = mask / mask.mean().clamp(min=1e-3)
    if weight_decay:
        parameter.mul_(1.0 - lr * weight_decay)
    parameter.add_(update * scale, alpha=-lr / bias_correction1)


def _cautious_muon_parameter_update(
    parameter: torch.Tensor,
    state: dict[str, Any],
    *,
    group: Mapping[str, Any],
) -> None:
    if parameter.grad is None:
        return
    if parameter.ndim != 2:
        raise ValueError("Muon only accepts 2-D parameters")
    if parameter.grad.is_sparse:
        raise RuntimeError("Muon does not support sparse gradients")
    if parameter.grad.is_complex():
        raise TypeError("Muon does not support complex parameters")
    lr = float(group["lr"])
    momentum = float(group["momentum"])
    nesterov = bool(group.get("nesterov", True))
    gradient = parameter.grad
    if "momentum_buffer" not in state:
        state["momentum_buffer"] = torch.zeros_like(parameter, dtype=torch.float32)
    state["step"] = int(state.get("step", 0)) + 1
    buffer = state["momentum_buffer"]
    buffer.mul_(momentum).add_(gradient.float(), alpha=1.0 - momentum)
    if nesterov:
        direction = torch.lerp(gradient.float(), buffer, momentum)
    else:
        direction = buffer
    update = newton_schulz(direction, steps=int(group["ns_steps"]), eps=float(group["eps"]))
    if bool(group.get("muon_plus")):
        update = post_polar_normalize(update, eps=float(group["norm_eps"]))
    scale = max(1.0, parameter.shape[0] / parameter.shape[1]) ** 0.5
    mask = ((update.float() * gradient.float()) > 0).to(dtype=update.dtype)
    rescaled = mask / mask.mean().clamp(min=1e-3)
    weight_decay = float(group.get("weight_decay", 0.0))
    if weight_decay:
        parameter.mul_(1.0 - lr * weight_decay)
    parameter.add_(update.to(dtype=parameter.dtype) * rescaled, alpha=-lr * scale)


class Muon(Optimizer):
    """A pure-PyTorch Muon optimizer for routed 2-D parameter groups."""

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        eps: float = 1e-7,
        norm_eps: float = 1e-8,
        muon_plus: bool = False,
        compile_newton_schulz: bool = False,
    ) -> None:
        if lr <= 0:
            raise ValueError("Muon learning rate must be positive")
        if not 0 <= momentum < 1:
            raise ValueError("Muon momentum must be in [0, 1)")
        if int(ns_steps) <= 0:
            raise ValueError("Muon Newton-Schulz steps must be positive")
        if weight_decay < 0:
            raise ValueError("Muon weight decay must be non-negative")
        if eps <= 0 or norm_eps <= 0:
            raise ValueError("Muon epsilon values must be positive")
        defaults = {
            "lr": float(lr),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "ns_steps": int(ns_steps),
            "weight_decay": float(weight_decay),
            "eps": float(eps),
            "norm_eps": float(norm_eps),
            "muon_plus": bool(muon_plus),
        }
        self._compile_ns = bool(compile_newton_schulz)
        self._compiled_ns: Any | None = None
        super().__init__(params, defaults)

    def _newton_schulz(self, matrix: torch.Tensor, *, steps: int, eps: float) -> torch.Tensor:
        if not self._compile_ns:
            return newton_schulz(matrix, steps=steps, eps=eps)
        if self._compiled_ns is None:
            try:
                self._compiled_ns = torch.compile(newton_schulz)
            except Exception:
                self._compiled_ns = newton_schulz
        try:
            return self._compiled_ns(matrix, steps=steps, eps=eps)
        except Exception:
            return newton_schulz(matrix, steps=steps, eps=eps)

    @torch.no_grad()
    def step(self, closure: Any | None = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])
            weight_decay = float(group["weight_decay"])
            norm_eps = float(group["norm_eps"])
            batched: dict[torch.Size, list[tuple[torch.Tensor, torch.Tensor]]] = {}
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                if parameter.ndim != 2:
                    raise ValueError("Muon only accepts 2-D parameters")
                gradient = parameter.grad
                if gradient.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients")
                if gradient.is_complex():
                    raise TypeError("Muon does not support complex parameters")
                state = self.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(parameter, dtype=torch.float32)
                state["step"] = int(state.get("step", 0)) + 1
                buffer = state["momentum_buffer"]
                buffer.mul_(momentum).add_(gradient.float(), alpha=1.0 - momentum)
                if nesterov:
                    direction = torch.lerp(gradient.float(), buffer, momentum)
                else:
                    direction = buffer
                batched.setdefault(parameter.shape, []).append((parameter, direction))
            for shape, entries in batched.items():
                stacked = torch.stack([direction for _, direction in entries], dim=0)
                updates = self._newton_schulz(stacked, steps=ns_steps, eps=float(group["eps"]))
                if bool(group["muon_plus"]):
                    updates = post_polar_normalize(updates, eps=norm_eps)
                for index, (parameter, _) in enumerate(entries):
                    update = updates[index]
                    scale = max(1.0, shape[0] / shape[1]) ** 0.5
                    if weight_decay:
                        parameter.mul_(1.0 - lr * weight_decay)
                    parameter.add_(update.to(dtype=parameter.dtype), alpha=-lr * scale)
        return loss

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        for state in self.state.values():
            buffer = state.get("momentum_buffer")
            if isinstance(buffer, torch.Tensor):
                state["momentum_buffer"] = buffer.float()


class HybridOptimizer(Optimizer):
    """One optimizer facade combining Muon matrices and AdamW parameters."""

    def __init__(
        self,
        muon_params: Sequence[torch.Tensor],
        adamw_params: Sequence[torch.Tensor],
        *,
        muon_lr: float,
        adamw_lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
        fused: bool = False,
        muon_momentum: float = 0.95,
        muon_ns_steps: int = 5,
        muon_norm_eps: float = 1e-8,
        muon_eps: float = 1e-7,
        muon_plus: bool = False,
        compile_newton_schulz: bool = False,
    ) -> None:
        if not muon_params and not adamw_params:
            raise ValueError("hybrid optimizer requires at least one trainable parameter")
        groups: list[dict[str, Any]] = []
        if muon_params:
            groups.append(
                {
                    "params": list(muon_params),
                    "algorithm": "muon",
                    "lr": float(muon_lr),
                    "momentum": float(muon_momentum),
                    "ns_steps": int(muon_ns_steps),
                    "norm_eps": float(muon_norm_eps),
                    "eps": float(muon_eps),
                    "muon_plus": bool(muon_plus),
                    "weight_decay": float(weight_decay),
                }
            )
        if adamw_params:
            groups.append(
                {
                    "params": list(adamw_params),
                    "algorithm": "adamw",
                    "lr": float(adamw_lr),
                    "betas": tuple(betas),
                    "eps": float(eps),
                    "weight_decay": float(weight_decay),
                    "fused": bool(fused),
                }
            )
        super().__init__(groups, {"algorithm": "hybrid"})
        self._muon = (
            Muon(
                list(muon_params),
                lr=muon_lr,
                momentum=muon_momentum,
                ns_steps=muon_ns_steps,
                norm_eps=muon_norm_eps,
                eps=muon_eps,
                muon_plus=muon_plus,
                weight_decay=weight_decay,
                compile_newton_schulz=compile_newton_schulz,
            )
            if muon_params
            else None
        )
        adam_kwargs: dict[str, Any] = {
            "lr": float(adamw_lr),
            "betas": tuple(betas),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
        }
        if fused and adamw_params:
            adam_kwargs["fused"] = True
        try:
            self._adam = (
                torch.optim.AdamW(list(adamw_params), **adam_kwargs) if adamw_params else None
            )
        except (TypeError, RuntimeError, ValueError, NotImplementedError):
            adam_kwargs.pop("fused", None)
            self._adam = (
                torch.optim.AdamW(list(adamw_params), **adam_kwargs) if adamw_params else None
            )
        self._bind_children()

    def _bind_children(self) -> None:
        if self._muon is not None:
            self._muon.state = self.state
        if self._adam is not None:
            self._adam.state = self.state

    def _sync_children(self) -> None:
        if self._muon is not None:
            for outer, inner in zip(self.param_groups, self._muon.param_groups):
                for key in (
                    "lr",
                    "weight_decay",
                    "momentum",
                    "ns_steps",
                    "norm_eps",
                    "eps",
                    "muon_plus",
                ):
                    inner[key] = outer[key]
        if self._adam is not None:
            adam_group = next(
                (group for group in self.param_groups if group["algorithm"] == "adamw"),
                None,
            )
            if adam_group is not None:
                inner = self._adam.param_groups[0]
                for key in ("lr", "betas", "eps", "weight_decay"):
                    inner[key] = adam_group[key]

    def step(self, closure: Any | None = None) -> Any:
        self._sync_children()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self._muon is not None:
            self._muon.step()
        if self._adam is not None:
            self._adam.step()
        return loss

    @torch.no_grad()
    def cautious_step(self) -> None:
        """Native canonical-cautious step over both algorithm branches."""
        for group in self.param_groups:
            if group.get("algorithm") == "muon":
                for parameter in group["params"]:
                    _cautious_muon_parameter_update(parameter, self.state[parameter], group=group)
            elif group.get("algorithm") == "adamw":
                for parameter in group["params"]:
                    state = self.state.setdefault(parameter, {})
                    _cautious_adamw_parameter_update(
                        parameter,
                        state,
                        lr=float(group["lr"]),
                        betas=tuple(group["betas"]),
                        eps=float(group["eps"]),
                        weight_decay=float(group.get("weight_decay", 0.0)),
                    )

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            if group.get("algorithm") != "muon":
                continue
            for parameter in group["params"]:
                state = self.state.get(parameter, {})
                buffer = state.get("momentum_buffer")
                if isinstance(buffer, torch.Tensor):
                    state["momentum_buffer"] = buffer.float()
        self._bind_children()
        self._sync_children()


class CautiousOptimizer(Optimizer):
    """Composable cautious wrapper around a Speedtronic/native optimizer.

    The wrapper snapshots parameters, lets the base optimizer calculate its
    update, and masks entries whose observed update does not align with the
    current gradient.  It intentionally supports arbitrary base optimizers;
    native AdamW and Muon remain available for exact direction-specific
    integrations.
    """

    def __init__(self, base: Optimizer) -> None:
        # Initialize the facade so generic optimizer tooling (schedulers,
        # GradScaler, repr, and step hooks) sees a complete Optimizer object.
        self.base = base
        self._cautious_initializing = True
        super().__init__(base.param_groups, base.defaults)
        self._cautious_initializing = False
        self.param_groups = base.param_groups
        self.defaults = base.defaults
        self.state = base.state
        # GradScaler must unscale this facade before the base step is called.
        self._step_supports_amp_scaling = False

    @staticmethod
    def _native_adamw_supported(base: torch.optim.AdamW) -> bool:
        if base.defaults.get("amsgrad") or base.defaults.get("maximize"):
            return False
        for group in base.param_groups:
            if group.get("amsgrad") or group.get("maximize"):
                return False
            if group.get("capturable") or group.get("differentiable"):
                return False
        return True

    @torch.no_grad()
    def step(self, closure: Any | None = None) -> Any:
        # Run the closure once up front so gradients are available before any
        # snapshot or native update.  This also fixes arbitrary base
        # optimizers whose closure only computes gradients during step().
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        base = self.base
        if isinstance(base, torch.optim.AdamW) and self._native_adamw_supported(base):
            for group in base.param_groups:
                for parameter in group["params"]:
                    state = base.state.setdefault(parameter, {})
                    _cautious_adamw_parameter_update(
                        parameter,
                        state,
                        lr=float(group["lr"]),
                        betas=tuple(group["betas"]),
                        eps=float(group["eps"]),
                        weight_decay=float(group.get("weight_decay", 0.0)),
                    )
            return loss
        if isinstance(base, HybridOptimizer):
            base.cautious_step()
            return loss
        before: dict[torch.Tensor, tuple[torch.Tensor, dict[str, Any]]] = {}
        original_weight_decay: dict[int, float] = {}
        for group in self.param_groups:
            if "weight_decay" in group:
                original_weight_decay[id(group)] = float(group["weight_decay"])
                group["weight_decay"] = 0.0
            for parameter in group["params"]:
                if parameter.grad is not None:
                    before[parameter] = (parameter.detach().clone(), group)
        try:
            base_loss = base.step(None)
        finally:
            for group in self.param_groups:
                if id(group) in original_weight_decay:
                    group["weight_decay"] = original_weight_decay[id(group)]
        for parameter, (old_value, group) in before.items():
            direction = old_value - parameter
            gradient = parameter.grad
            if gradient is None:
                continue
            mask = ((direction * gradient) > 0).to(dtype=direction.dtype)
            scale = mask / mask.mean().clamp(min=1e-3)
            lr = float(group.get("lr", 0.0))
            weight_decay = original_weight_decay.get(id(group), 0.0)
            decayed = old_value * (1.0 - lr * weight_decay) if weight_decay else old_value
            parameter.copy_(decayed - direction * scale)
        return loss if closure is not None else base_loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, Any]:
        return self.base.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.base.load_state_dict(state_dict)
        self.param_groups = self.base.param_groups
        self.defaults = self.base.defaults
        self.state = self.base.state
        self._step_supports_amp_scaling = False

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        if getattr(self, "_cautious_initializing", False):
            Optimizer.add_param_group(self, param_group)
            return
        self.base.add_param_group(param_group)
        self.param_groups = self.base.param_groups


def build_v2_optimizer(
    model: nn.Module,
    config: Any,
    device: torch.device,
) -> Optimizer:
    """Build AdamW, hybrid Muon/AdamW, and cautious variants from config."""

    optimizer_config = config.optimizer
    name = str(getattr(optimizer_config, "name", "adamw")).lower()
    trainable = [
        parameter
        for _, parameter in model.named_parameters(remove_duplicate=False)
        if parameter.requires_grad
    ]
    trainable = list({id(parameter): parameter for parameter in trainable}.values())
    if not trainable:
        raise ValueError("model has no trainable parameters")
    if name == "adamw":
        # Plain AdamW is the v1-compatible path and must own the complete
        # parameter set.  Hybrid routing exists only for the GLOBAL Muon mode.
        muon_params: list[torch.Tensor] = []
        adamw_params: list[torch.Tensor] = list(trainable)
    else:
        routing = route_parameters(model)
        muon_params = [parameter for _, parameter in routing.muon]
        adamw_params = [parameter for _, parameter in routing.adamw]  # type: ignore[assignment]
        # Remove duplicate IDs that can arise from aliases and role heuristics.
        if muon_params:
            muon_params = list({id(parameter): parameter for parameter in muon_params}.values())
        if adamw_params:
            adamw_params = list({id(parameter): parameter for parameter in adamw_params}.values())

    lr = float(optimizer_config.lr)
    muon_lr = float(getattr(optimizer_config, "muon_lr", None) or lr)
    adamw_lr = float(getattr(optimizer_config, "adamw_lr", None) or lr)
    raw_betas = tuple(float(value) for value in optimizer_config.betas)
    betas: tuple[float, float] = (raw_betas[0], raw_betas[1])
    eps = float(optimizer_config.eps)
    weight_decay = float(optimizer_config.weight_decay)
    fused_requested = optimizer_config.fused
    cautious = bool(getattr(optimizer_config, "cautious", False))
    if fused_requested is None:
        from .precision import supports_fused_adamw

        fused = bool(adamw_params) and supports_fused_adamw(device)
    else:
        fused = bool(fused_requested) and bool(adamw_params)
    # Cautious needs an observable base update; keep the portable non-fused
    # path so the wrapper can mask it consistently across devices.
    if cautious:
        fused = False

    if name == "adamw":
        kwargs: dict[str, Any] = {
            "lr": adamw_lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        if fused:
            try:
                optimizer: Optimizer = torch.optim.AdamW(adamw_params, fused=True, **kwargs)
            except (TypeError, RuntimeError, ValueError, NotImplementedError):
                optimizer = torch.optim.AdamW(adamw_params, **kwargs)
        else:
            optimizer = torch.optim.AdamW(adamw_params, **kwargs)
    else:
        optimizer = HybridOptimizer(
            muon_params,
            adamw_params,
            muon_lr=muon_lr,
            adamw_lr=adamw_lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            fused=bool(fused),
            muon_momentum=float(getattr(optimizer_config, "muon_momentum", 0.95)),
            muon_ns_steps=int(getattr(optimizer_config, "muon_ns_steps", 5)),
            muon_norm_eps=float(getattr(optimizer_config, "muon_norm_eps", 1e-8)),
            muon_eps=float(getattr(optimizer_config, "muon_eps", 1e-7)),
            muon_plus=bool(getattr(optimizer_config, "muon_plus", False)),
            compile_newton_schulz=bool(getattr(optimizer_config, "compile_newton_schulz", False)),
        )

    if cautious:
        optimizer = CautiousOptimizer(optimizer)
    return optimizer


__all__ = [
    "CautiousOptimizer",
    "HybridOptimizer",
    "Muon",
    "ParameterRouting",
    "build_v2_optimizer",
    "newton_schulz",
    "post_polar_normalize",
    "route_parameters",
]
