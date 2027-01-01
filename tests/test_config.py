from pathlib import Path

import pytest

from speedtronic.config import ConfigError, SpeedtronicConfig


def test_config_yaml_aliases_and_accumulation():
    config = SpeedtronicConfig.from_dict(
        {
            "name": "unit",
            "max_steps": 7,
            "model": {"vocab_size": 128, "max_seq_len": 16, "d_model": 32, "n_head": 4},
            "data": {"micro_batch_size": 2, "target_batch_size": 6},
            "compile": {"enabled": True},
        }
    )
    assert config.run.name == "unit"
    assert config.run.max_steps == 7
    assert config.accumulation_steps == 3
    assert config.compile is True
    assert config.model.n_kv_head == 4


def test_config_round_trip(tmp_path: Path):
    config = SpeedtronicConfig.from_dict({"max_steps": 2, "precision": {"mode": "fp32"}})
    path = tmp_path / "config.yaml"
    config.save(path)
    loaded = SpeedtronicConfig.load(path)
    assert loaded.to_dict() == config.to_dict()


def test_unknown_keys_and_invalid_batch():
    with pytest.raises(ConfigError):
        SpeedtronicConfig.from_dict({"not_a_key": 1})
    with pytest.raises(ConfigError):
        SpeedtronicConfig.from_dict({"data": {"micro_batch_size": 3, "target_batch_size": 4}})


def test_distributed_role_and_node_id_are_required():
    with pytest.raises(ConfigError, match="role"):
        SpeedtronicConfig.from_dict({"distributed": {"enabled": True, "repo_id": "org/run"}})
    with pytest.raises(ConfigError, match="node_id"):
        SpeedtronicConfig.from_dict(
            {"distributed": {"enabled": True, "repo_id": "org/run", "role": "master"}}
        )
    config = SpeedtronicConfig.from_dict(
        {
            "distributed": {
                "enabled": True,
                "repo_id": "org/run",
                "role": "master",
                "node_id": "master-1",
            }
        }
    )
    assert config.distributed.role == "master"


def test_secret_can_be_redacted_for_serialization(tmp_path: Path):
    from dataclasses import asdict

    config = SpeedtronicConfig.from_dict({"distributed": {"token": "secret", "repo_id": "org/run"}})
    assert "secret" not in repr(config)
    assert "secret" not in repr(asdict(config))
    assert config.to_dict()["distributed"]["token"] == "<redacted>"
    assert config.to_dict(redact_secrets=False)["distributed"]["token"] == "secret"
    path = tmp_path / "redacted.yaml"
    config.save(path)
    saved = path.read_text(encoding="utf-8")
    assert "secret" not in saved
    assert "<redacted>" not in saved
    assert SpeedtronicConfig.load(path).distributed.token is None


def test_explicit_scheduler_horizon_is_preserved_and_data_target_syncs():
    config = SpeedtronicConfig.from_dict(
        {"run": {"max_steps": 10}, "scheduler": {"max_steps": 1000}}
    )
    assert config.scheduler.max_steps == 1000
    defaulted = SpeedtronicConfig.from_dict({"run": {"max_steps": 500}, "data": {"max_steps": 100}})
    assert defaulted.effective_max_steps == 100
    assert defaulted.scheduler.max_steps == 100


def test_conflicting_run_alias_and_nested_value_are_rejected():
    with pytest.raises(ConfigError, match="conflicting"):
        SpeedtronicConfig.from_dict({"name": "top", "run": {"name": "nested", "max_steps": 4}})


def test_default_output_dir_uses_run_name():
    config = SpeedtronicConfig.from_dict({"run": {"name": "my run", "max_steps": 1}})
    assert config.run.output_dir == "runs/my-run"


def test_dimension_fallbacks_are_rejected_early():
    with pytest.raises(ConfigError, match="rope_base"):
        SpeedtronicConfig.from_dict({"model": {"rope_base": 0}})
    with pytest.raises(ConfigError, match="block_size"):
        SpeedtronicConfig.from_dict({"model": {"max_seq_len": 4}, "data": {"block_size": 8}})
    with pytest.raises(ConfigError, match="vocab_size"):
        SpeedtronicConfig.from_dict({"model": {"vocab_size": 32}, "data": {"vocab_size": 16}})
    with pytest.raises(ConfigError, match="token_weighted_loss"):
        SpeedtronicConfig.from_dict({"data": {"token_weighted_loss": "yes"}})
    with pytest.raises(ConfigError, match="finite_check"):
        SpeedtronicConfig.from_dict({"optimizer": {"finite_check": "yes"}})
