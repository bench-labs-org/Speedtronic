import math

import pytest
import torch
from torch import nn

from speedtronic.config import ConfigError, SpeedtronicConfig
from speedtronic.model import ReferenceTransformer
from speedtronic.optimizers import (
    CautiousOptimizer,
    HybridOptimizer,
    Muon,
    newton_schulz,
    post_polar_normalize,
    route_parameters,
)
from speedtronic.runtime import build_optimizer, build_scheduler


def test_v2_config_accepts_scalar_optimizer_and_root_flags():
    config = SpeedtronicConfig.from_dict(
        {
            "optimizer": "muon",
            "muon_plus": True,
            "cautious": True,
            "ooo_backprop": True,
            "ooo_streams": 2,
        }
    )
    assert config.optimizer.name == "muon"
    assert config.optimizer.muon_plus is True
    assert config.optimizer.cautious is True
    assert config.ooo_backprop is True
    assert config.ooo_streams == 2


def test_muon_plus_requires_muon():
    with pytest.raises(ConfigError):
        SpeedtronicConfig.from_dict({"optimizer": {"name": "adamw", "muon_plus": True}})


def test_v2_config_rejects_invalid_systems_values():
    with pytest.raises(ConfigError):
        SpeedtronicConfig.from_dict({"ooo_streams": 0})
    with pytest.raises(ConfigError):
        SpeedtronicConfig.from_dict({"shape_validation": {"alignment": 0}})


def test_newton_schulz_is_pure_and_finite():
    original = torch.randn(5, 3)
    snapshot = original.clone()
    result = newton_schulz(original, steps=5)
    assert result.shape == original.shape
    assert torch.isfinite(result).all()
    assert torch.equal(original, snapshot)
    assert torch.isfinite(newton_schulz(torch.zeros(3, 4))).all()


def test_newton_schulz_handles_rectangular_matrices():
    for shape in ((3, 8), (8, 3), (1, 5), (5, 1)):
        result = newton_schulz(torch.randn(shape), steps=4)
        assert result.shape == shape
        assert torch.isfinite(result).all()


def test_post_polar_normalization_produces_unit_rows_and_columns():
    update = torch.randn(4, 3) * 10
    result = post_polar_normalize(update)
    assert torch.allclose(result.square().sum(dim=0).sqrt(), torch.ones(3), atol=1e-4)
    assert torch.isfinite(result).all()


def test_reference_parameter_routing_is_role_aware_and_tied_safe():
    model = ReferenceTransformer(
        vocab_size=32,
        block_size=8,
        n_layer=1,
        n_head=4,
        n_kv_head=2,
        d_model=32,
        d_ff=64,
    )
    routing = route_parameters(model)
    assert len(routing.muon) == 7
    assert len(routing.adamw) == 4
    assert all(parameter.ndim == 2 for _, parameter in routing.muon)
    assert model.lm_head.weight is model.transformer["wte"].weight
    assert sum(parameter is model.transformer["wte"].weight for _, parameter in routing.adamw) == 1


def test_hybrid_optimizer_updates_both_branches_and_scheduler():
    model = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
    config = SpeedtronicConfig.from_dict(
        {"optimizer": {"name": "muon", "muon_plus": True}, "model": {"d_model": 4, "n_head": 1}}
    )
    optimizer = build_optimizer(model, config, torch.device("cpu"))
    assert isinstance(optimizer, HybridOptimizer)
    scheduler = build_scheduler(optimizer, config)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    model(torch.randn(2, 4)).sum().backward()
    optimizer.step()
    scheduler.step()
    assert any(not torch.equal(old, new) for old, new in zip(before, model.parameters()))
    assert len(optimizer.state) >= 2


def test_adamw_owns_every_trainable_parameter():
    model = ReferenceTransformer(
        vocab_size=64, block_size=8, n_layer=1, n_head=4, n_kv_head=2, d_model=32, d_ff=64
    )
    config = SpeedtronicConfig.from_dict({"optimizer": {"name": "adamw"}})
    optimizer = build_optimizer(model, config, torch.device("cpu"))
    owned = {id(p) for group in optimizer.param_groups for p in group["params"]}
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert owned == trainable


def test_adamw_never_builds_an_empty_optimizer_for_all_linear_model():
    model = nn.Linear(4, 3, bias=False)
    config = SpeedtronicConfig.from_dict({"optimizer": {"name": "adamw"}})
    optimizer = build_optimizer(model, config, torch.device("cpu"))
    assert sum(len(group["params"]) for group in optimizer.param_groups) == 1


def test_non_linear_custom_matrix_defaults_to_adamw():
    class Custom(nn.Module):
        def __init__(self):
            super().__init__()
            self.matrix = nn.Parameter(torch.zeros(3, 2))

    routing = route_parameters(Custom())
    assert len(routing.muon) == 0
    assert len(routing.adamw) == 1


def test_muon_uses_separate_learning_rates():
    model = nn.Linear(4, 4)
    config = SpeedtronicConfig.from_dict(
        {"optimizer": {"name": "muon", "muon_lr": 0.02, "adamw_lr": 0.0003}}
    )
    optimizer = build_optimizer(model, config, torch.device("cpu"))
    by_algorithm = {group["algorithm"]: group["lr"] for group in optimizer.param_groups}
    assert by_algorithm["muon"] == 0.02
    assert by_algorithm["adamw"] == 0.0003


def test_cautious_weight_decay_is_unconditional_and_mask_is_rescaled():
    class FixedUpdate(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {"lr": 0.1, "weight_decay": 0.0})

        def step(self, closure=None):
            loss = closure() if closure is not None else None
            with torch.no_grad():
                for group in self.param_groups:
                    for parameter in group["params"]:
                        parameter.sub_(torch.tensor([0.1, 0.1, -0.1, -0.1]))

            return loss

    parameter = nn.Parameter(torch.zeros(4))
    optimizer = CautiousOptimizer(FixedUpdate([parameter]))
    parameter.grad = torch.ones(4)
    loss = optimizer.step()
    assert loss is None
    # The two aligned entries keep their update, rescaled from 50% density to
    # 2x; misaligned entries are reverted.
    assert torch.allclose(parameter, torch.tensor([-0.2, -0.2, 0.0, 0.0]))

    decay = nn.Parameter(torch.tensor([-1.0]))
    adamw = CautiousOptimizer(torch.optim.AdamW([decay], lr=0.1, weight_decay=10.0))
    decay.grad = torch.zeros(1)
    adamw.step()
    assert torch.allclose(decay, torch.tensor([0.0]))


def test_cautious_forwards_closure_to_base():
    model = nn.Linear(2, 2)
    calls = []
    optimizer = CautiousOptimizer(torch.optim.SGD(model.parameters(), lr=0.1))

    def closure():
        calls.append(True)
        return torch.tensor(1.0)

    loss = optimizer.step(closure)
    assert calls == [True]
    assert loss == torch.tensor(1.0)


def test_muon_momentum_stays_fp32_after_load():
    parameter = nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
    optimizer = Muon([parameter], lr=0.1)
    parameter.grad = torch.randn_like(parameter)
    optimizer.step()
    state = optimizer.state_dict()
    restored_param = nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
    restored = Muon([restored_param], lr=0.1)
    restored.load_state_dict(state)
    assert restored.state[restored_param]["momentum_buffer"].dtype == torch.float32


def test_col_row_normalization_is_not_col_only():
    update = torch.randn(4, 3)
    col = post_polar_normalize(update, mode="col")
    col_row = post_polar_normalize(update, mode="col_row")
    assert not torch.allclose(col, col_row)
    assert torch.allclose(col_row.square().sum(dim=1).sqrt(), torch.ones(4), atol=1e-4)


def test_hybrid_optimizer_forwards_closure_once():
    model = nn.Linear(2, 2)
    config = SpeedtronicConfig.from_dict({"optimizer": {"name": "muon"}})
    optimizer = build_optimizer(model, config, torch.device("cpu"))
    calls = []

    def closure():
        calls.append(True)
        return torch.tensor(0.0)

    optimizer.step(closure)
    assert calls == [True]


def test_cautious_wrapper_is_composable_and_finite():
    model = nn.Linear(4, 3)
    base = torch.optim.AdamW(model.parameters(), lr=0.1)
    optimizer = CautiousOptimizer(base)
    model(torch.randn(5, 4)).sum().backward()
    optimizer.step()
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    assert optimizer.state_dict().keys() == {"state", "param_groups"}


def test_muon_rejects_non_matrix_parameters():
    parameter = nn.Parameter(torch.zeros(3))
    optimizer = Muon([parameter], lr=0.1)
    parameter.grad = torch.ones(3)
    with pytest.raises(ValueError):
        optimizer.step()


def test_muon_sparse_gradient_is_rejected():
    parameter = nn.Parameter(torch.zeros(3, 3))
    optimizer = Muon([parameter], lr=0.1)
    parameter.grad = torch.sparse_coo_tensor(
        torch.tensor([[0], [0]]),
        torch.tensor([1.0]),
        (3, 3),
        check_invariants=False,
    )
    with pytest.raises(RuntimeError):
        optimizer.step()


def test_v2_muon_runtime_smoke(tmp_path):
    config = SpeedtronicConfig.from_dict(
        {
            "run": {"max_steps": 1, "device": "cpu", "output_dir": str(tmp_path)},
            "model": {
                "name": "reference_transformer",
                "vocab_size": 32,
                "max_seq_len": 8,
                "n_layer": 1,
                "n_head": 4,
                "n_kv_head": 2,
                "d_model": 32,
                "d_ff": 64,
            },
            "optimizer": {"name": "muon", "muon_plus": True},
            "data": {"block_size": 8, "micro_batch_size": 1, "target_batch_size": 2},
            "precision": {"mode": "fp32"},
            "scheduler": {"warmup_steps": 1, "max_steps": 1},
        }
    )
    optimizer = build_optimizer(
        ReferenceTransformer(
            vocab_size=32, block_size=8, n_layer=1, n_head=4, n_kv_head=2, d_model=32, d_ff=64
        ),
        config,
        torch.device("cpu"),
    )
    assert isinstance(optimizer, HybridOptimizer)
    assert math.isfinite(float(next(iter(optimizer.param_groups))["lr"]))


def test_cautious_closure_gradients_are_visible_to_base_optimizer():
    model = nn.Linear(2, 2)
    before = model.weight.detach().clone()
    optimizer = CautiousOptimizer(torch.optim.SGD(model.parameters(), lr=0.1))

    def closure():
        optimizer.zero_grad()
        loss = (model(torch.ones(1, 2)) ** 2).sum()
        loss.backward()
        return loss

    loss = optimizer.step(closure)
    assert loss is not None and torch.isfinite(loss)
    assert not torch.equal(model.weight, before)


def test_cautious_native_adamw_keeps_standard_state_and_finite_updates():
    torch.manual_seed(0)
    parameter = nn.Parameter(torch.randn(4, 4))
    optimizer = CautiousOptimizer(torch.optim.AdamW([parameter], lr=0.05, weight_decay=0.1))
    for _ in range(3):
        parameter.grad = torch.randn_like(parameter)
        optimizer.step()
    state = optimizer.state[parameter]
    assert {"step", "exp_avg", "exp_avg_sq"} <= set(state)
    assert torch.isfinite(parameter).all()


def test_cautious_hybrid_muon_updates_both_branches():
    model = ReferenceTransformer(
        vocab_size=16,
        block_size=8,
        n_layer=1,
        n_head=4,
        n_kv_head=2,
        d_model=16,
        d_ff=32,
    )
    config = SpeedtronicConfig.from_dict(
        {"optimizer": {"name": "muon", "cautious": True, "muon_plus": True}}
    )
    optimizer = build_optimizer(model, config, torch.device("cpu"))
    assert isinstance(optimizer, CautiousOptimizer)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    batch = torch.randint(0, 16, (2, 8))
    loss = model(batch, labels=batch)["loss"]
    loss.backward()
    optimizer.step()
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    assert any(not torch.equal(old, new) for old, new in zip(before, model.parameters()))


def test_muon_validates_bounds_and_forwards_eps():
    parameter = nn.Parameter(torch.randn(3, 3))
    with pytest.raises(ValueError):
        Muon([parameter], lr=0)
    with pytest.raises(ValueError):
        Muon([parameter], momentum=1.0)
    with pytest.raises(ValueError):
        Muon([parameter], eps=0)
    with pytest.raises(ValueError):
        Muon([parameter], norm_eps=0)
    with pytest.raises(ConfigError):
        SpeedtronicConfig.from_dict({"optimizer": {"name": "muon", "muon_eps": 0.0}})
    config = SpeedtronicConfig.from_dict({"optimizer": {"name": "muon", "muon_eps": 0.001}})
    hybrid = build_optimizer(nn.Linear(4, 4), config, torch.device("cpu"))
    muon_group = next(group for group in hybrid.param_groups if group["algorithm"] == "muon")
    assert muon_group["eps"] == 0.001
