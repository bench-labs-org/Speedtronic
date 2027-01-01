import pytest
import torch
from torch import nn

from speedtronic.checkpoint import CheckpointManager
from speedtronic.config import SpeedtronicConfig
from speedtronic.data import build_dataloader
from speedtronic.runtime import build_optimizer, build_runtime, build_scheduler
from speedtronic.trainer import Trainer


class TinyLM(nn.Module):
    def __init__(self, vocab=32, dim=16):
        super().__init__()
        self.embedding = nn.Embedding(vocab, dim)
        self.output = nn.Linear(dim, vocab)

    def forward(self, input_ids, labels=None, attention_mask=None):
        logits = self.output(self.embedding(input_ids))
        if labels is None:
            return logits
        return {
            "logits": logits,
            "loss": nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1)
            ),
        }


def _loader(config):
    data = config.data
    data.num_tokens = 64
    return build_dataloader(data, pin_memory_device=False)


def test_trainer_runs_with_accumulation_and_checkpoint(tmp_path):
    config = SpeedtronicConfig.from_dict(
        {
            "run": {"max_steps": 3, "device": "cpu", "output_dir": str(tmp_path)},
            "model": {
                "name": "unused",
                "vocab_size": 32,
                "d_model": 16,
                "n_head": 4,
                "max_seq_len": 8,
            },
            "data": {
                "block_size": 8,
                "micro_batch_size": 1,
                "target_batch_size": 2,
                "num_tokens": 64,
            },
            "precision": {"mode": "fp32"},
            "checkpoint": {"enabled": True, "directory": "checkpoints", "every_steps": 2},
        }
    )
    # A custom model is supplied directly; the config name is not used here.
    model = TinyLM()
    optimizer = build_optimizer(model, config, torch.device("cpu"))
    trainer = Trainer(
        model,
        optimizer,
        _loader(config),
        device="cpu",
        config=config,
        scheduler=build_scheduler(optimizer, config),
        checkpoint_manager=CheckpointManager(tmp_path / "checkpoints", every_steps=2),
        max_steps=3,
    )
    result = trainer.fit()
    assert result.steps == 3
    assert len(result.metrics) == 3
    assert (tmp_path / "checkpoints" / "latest.json").exists()


def test_accumulation_scales_gradients_and_reports_mean_loss():
    class ScalarModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.value = nn.Parameter(torch.zeros(()))

        def forward(self, input_ids, labels=None, attention_mask=None):
            target = labels.float().mean()
            return (self.value - target) ** 2

    config = SpeedtronicConfig.from_dict(
        {
            "data": {"micro_batch_size": 1, "target_batch_size": 2},
            "precision": {"mode": "fp32"},
        }
    )
    model = ScalarModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    batches = [
        {"input_ids": torch.tensor([0]), "labels": torch.tensor([0])},
        {"input_ids": torch.tensor([1]), "labels": torch.tensor([2])},
    ]
    result = Trainer(
        model,
        optimizer,
        batches,
        device="cpu",
        config=config,
        max_steps=1,
    ).fit()
    assert torch.allclose(model.value, torch.tensor(0.2))
    assert result.final_loss == 2.0


class CountingCoordinator:
    def __init__(self):
        self.starts = 0
        self.stops = 0

    def start(self):
        self.starts += 1

    def after_optimizer_step(self, model, step):
        return False

    def stop(self):
        self.stops += 1

    def state_dict(self):
        return None

    def load_state_dict(self, state):
        return None


def test_repeated_fit_restarts_coordinator_lifecycle(tmp_path):
    config = SpeedtronicConfig.from_dict(
        {"run": {"max_steps": 1, "device": "cpu", "output_dir": str(tmp_path)}}
    )
    model = TinyLM()
    optimizer = build_optimizer(model, config, torch.device("cpu"))
    batches = [
        {"input_ids": torch.randint(0, 32, (1, 4)), "labels": torch.randint(0, 32, (1, 4))}
        for _ in range(4)
    ]
    coordinator = CountingCoordinator()
    trainer = Trainer(
        model,
        optimizer,
        batches,
        device="cpu",
        config=config,
        coordinator=coordinator,
        max_steps=1,
    )
    trainer.fit()
    trainer.fit(max_steps=2)
    assert coordinator.starts == 2
    assert coordinator.stops == 2


def test_trainer_rejects_unlabeled_raw_logits_as_loss():
    class RawLogits(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.zeros(2, 3, 4))

        def forward(self, input_ids, labels=None, attention_mask=None):
            return self.logits + 1.0

    config = SpeedtronicConfig.from_dict(
        {"data": {"micro_batch_size": 1, "target_batch_size": 1}, "precision": {"mode": "fp32"}}
    )
    model = RawLogits()
    batches = [{"input_ids": torch.zeros(1, 3, dtype=torch.long)}]
    with pytest.raises(ValueError, match="3-D logits"):
        Trainer(
            model,
            torch.optim.SGD(model.parameters(), lr=0.1),
            batches,
            device="cpu",
            config=config,
            max_steps=1,
        ).fit()


def test_resume_skips_already_consumed_microbatches(tmp_path):
    class ObservedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.value = nn.Parameter(torch.tensor(0.0))

        def forward(self, input_ids, labels=None, attention_mask=None):
            self.seen = getattr(self, "seen", [])
            self.seen.append(int(labels.item()))
            return (self.value - labels.float().mean()) ** 2

    config = SpeedtronicConfig.from_dict(
        {
            "run": {"max_steps": 2, "output_dir": str(tmp_path)},
            "data": {"micro_batch_size": 1, "target_batch_size": 1},
            "precision": {"mode": "fp32"},
        }
    )
    batches = [
        {"input_ids": torch.tensor([[index]]), "labels": torch.tensor([[index]])}
        for index in range(4)
    ]
    manager = CheckpointManager(tmp_path / "checkpoints", every_steps=1, keep_last=10)
    model = ObservedModel()
    trainer = Trainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.01),
        batches,
        device="cpu",
        config=config,
        checkpoint_manager=manager,
        max_steps=1,
    )
    trainer.fit()
    state = manager.load_latest()
    assert state is not None
    assert state["data_progress"]["micro_batches"] == 1

    resumed_model = ObservedModel()
    resumed = Trainer(
        resumed_model,
        torch.optim.SGD(resumed_model.parameters(), lr=0.01),
        batches,
        device="cpu",
        config=config,
        checkpoint_manager=manager,
        max_steps=2,
    )
    resumed.resume(state)
    resumed.fit()
    assert resumed_model.seen == [1]


def test_runtime_builds_reference_model(tmp_path):
    config = SpeedtronicConfig.from_dict(
        {
            "run": {"max_steps": 1, "device": "cpu", "output_dir": str(tmp_path)},
            "model": {"vocab_size": 32, "max_seq_len": 8, "n_layer": 1, "n_head": 4, "d_model": 32},
            "data": {"block_size": 8, "num_tokens": 32},
        }
    )
    trainer, _ = build_runtime(config)
    assert isinstance(trainer.model, nn.Module)
    result = trainer.fit()
    assert result.steps == 1


def test_resume_matches_uninterrupted_training(tmp_path):
    config = SpeedtronicConfig.from_dict(
        {
            "run": {"max_steps": 4, "device": "cpu", "output_dir": str(tmp_path)},
            "model": {"vocab_size": 32, "max_seq_len": 8, "d_model": 16, "n_head": 4},
            "data": {
                "block_size": 8,
                "micro_batch_size": 1,
                "target_batch_size": 1,
                "num_tokens": 64,
                "shuffle": True,
                "seed": 77,
            },
            "precision": {"mode": "fp32"},
        }
    )

    def fresh_trainer(max_steps, manager=None):
        torch.manual_seed(1234)
        model = TinyLM()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 - step * 0.05)
        trainer = Trainer(
            model,
            optimizer,
            build_dataloader(config.data, pin_memory_device=False),
            device="cpu",
            config=config,
            scheduler=scheduler,
            checkpoint_manager=manager,
            max_steps=max_steps,
        )
        return model, trainer

    continuous_model, continuous = fresh_trainer(4)
    continuous_result = continuous.fit()

    manager = CheckpointManager(tmp_path / "checkpoints", every_steps=2)
    first_model, first = fresh_trainer(2, manager)
    first.fit()
    state = manager.load_latest()
    assert state is not None
    resumed_model, resumed = fresh_trainer(4, manager)
    resumed.resume(state)
    resumed_result = resumed.fit()
    assert resumed_result.steps == 4
    assert resumed_result.final_loss == pytest.approx(
        continuous_result.final_loss, rel=1e-6, abs=1e-7
    )
    for key, value in continuous_model.state_dict().items():
        assert torch.allclose(resumed_model.state_dict()[key], value, atol=1e-7), key


def test_finite_check_skips_non_finite_loss_and_recovers(capsys):
    class Flaky(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.tensor(1.0))
            self.calls = 0

        def forward(self, input_ids, labels=None, attention_mask=None):
            self.calls += 1
            if self.calls == 1:
                return self.value * float("inf")
            return (self.value - 2.0) ** 2

    config = SpeedtronicConfig.from_dict(
        {
            "optimizer": {"finite_check": True},
            "data": {"micro_batch_size": 1, "target_batch_size": 1},
            "precision": {"mode": "fp32"},
        }
    )
    model = Flaky()
    trainer = Trainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        [{"input_ids": torch.zeros(1, dtype=torch.long)} for _ in range(4)],
        device="cpu",
        config=config,
        max_steps=1,
    )
    result = trainer.fit()
    assert result.steps == 1
    assert model.calls == 2
    assert torch.isfinite(model.value)
    output = capsys.readouterr()
    assert "non_finite_loss" in output.out + output.err


def test_finite_check_skips_non_finite_gradient():
    class BadGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, fail):
            ctx.fail = fail
            return value * 0.0 + 1.0

        @staticmethod
        def backward(ctx, grad_output):
            if ctx.fail:
                return grad_output * float("inf"), None
            return grad_output, None

    class OnceBad(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.tensor(1.0))
            self.calls = 0

        def forward(self, input_ids, labels=None, attention_mask=None):
            self.calls += 1
            return BadGrad.apply(self.value, self.calls == 1)

    config = SpeedtronicConfig.from_dict(
        {
            "optimizer": {"finite_check": True},
            "data": {"micro_batch_size": 1, "target_batch_size": 1},
            "precision": {"mode": "fp32"},
        }
    )
    model = OnceBad()
    result = Trainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        [{"input_ids": torch.zeros(1, dtype=torch.long)} for _ in range(3)],
        device="cpu",
        config=config,
        max_steps=1,
    ).fit()
    assert result.steps == 1
    assert model.calls == 2


@pytest.mark.parametrize("weighted", [False, True])
def test_token_weighted_accumulation_uses_valid_token_counts(weighted):
    class MeanLabelModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, input_ids, labels=None, attention_mask=None):
            valid = labels[labels != -100]
            target = valid.float().mean()
            return (self.value - target) ** 2

    config = SpeedtronicConfig.from_dict(
        {
            "data": {
                "micro_batch_size": 1,
                "target_batch_size": 2,
                "token_weighted_loss": weighted,
            },
            "precision": {"mode": "fp32"},
        }
    )
    batches = [
        {
            "input_ids": torch.zeros(1, 1, dtype=torch.long),
            "labels": torch.tensor([[1.0]]),
        },
        {
            "input_ids": torch.zeros(1, 3, dtype=torch.long),
            "labels": torch.tensor([[3.0, 3.0, 3.0]]),
        },
    ]
    model = MeanLabelModel()
    result = Trainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        batches,
        device="cpu",
        config=config,
        max_steps=1,
    ).fit()
    if weighted:
        assert model.value.item() == pytest.approx(0.5)
        assert result.final_loss == pytest.approx(7.0)
    else:
        assert model.value.item() == pytest.approx(0.4)
        assert result.final_loss == pytest.approx(5.0)
