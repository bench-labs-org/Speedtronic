import json

import pytest
import torch

from speedtronic.checkpoint import CheckpointError, CheckpointManager, safe_torch_load
from speedtronic.config import SpeedtronicConfig


class _PicklePayload:
    def __reduce__(self):
        return (eval, ("1 + 1",))


def test_safe_torch_load_rejects_pickle_payloads(tmp_path):
    path = tmp_path / "evil.pt"
    torch.save({"payload": _PicklePayload()}, path)
    with pytest.raises(CheckpointError):
        safe_torch_load(path)


def test_latest_pointer_cannot_escape_checkpoint_directory(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    outside = tmp_path / "outside.pt"
    torch.save({"model": {}, "step": 99}, outside)
    torch.save({"model": {}, "step": 1}, checkpoints / "step_000000000001.pt")
    (checkpoints / "latest.json").write_text(
        json.dumps({"step": 99, "file": "../outside.pt"}), encoding="utf-8"
    )
    manager = CheckpointManager(checkpoints)
    assert manager.latest_path().resolve() == (checkpoints / "step_000000000001.pt").resolve()
    assert manager.load_latest()["step"] == 1


def test_checkpoint_retention_and_pointer_edge_cases(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    manager = CheckpointManager(checkpoints, every_steps=1, keep_last=2)
    manager.save(1, {"step": 1})
    manager.save(2, {"step": 2})
    manager.save(3, {"step": 3})
    assert not (checkpoints / "step_000000000001.pt").exists()
    assert (checkpoints / "step_000000000003.pt").exists()

    # A stale pointer never beats the highest valid checkpoint.
    (checkpoints / "latest.json").write_text(
        json.dumps({"step": 2, "file": "step_000000000002.pt"}), encoding="utf-8"
    )
    assert manager.latest_path().name == "step_000000000003.pt"

    # A corrupt newest file falls back to the next valid checkpoint.
    (checkpoints / "step_000000000004.pt").write_bytes(b"corrupt four")
    (checkpoints / "step_000000000003.pt").write_bytes(b"corrupt three")
    assert manager.load_latest()["step"] == 2

    with pytest.raises(ValueError):
        CheckpointManager(tmp_path / "bad", keep_last=0)


def test_checkpoint_round_trip_uses_safe_loader(tmp_path):
    manager = CheckpointManager(tmp_path / "checkpoints")
    path = manager.save(1, {"model": {}, "step": 1, "optimizer": {"state": {}}})
    assert path.exists()
    assert manager.load_latest()["step"] == 1


def test_output_paths_must_stay_within_output_dir(tmp_path):
    from speedtronic.config import ConfigError, SpeedtronicConfig

    bad_sections = [
        {"checkpoint": {"directory": "../escape"}},
        {"checkpoint": {"directory": str(tmp_path / "absolute")}},
        {"logging": {"file": "/tmp/escape.log"}},
        {"logging": {"json_file": "logs/../../escape.jsonl"}},
        {"distributed": {"cache_dir": "../cache"}},
        {"distributed": {"state_dir": "state/../escape"}},
    ]
    for payload in bad_sections:
        with pytest.raises(ConfigError):
            SpeedtronicConfig.from_dict(payload)
        allowed = dict(payload)
        allowed["run"] = {"allow_external_paths": True}
        configured = SpeedtronicConfig.from_dict(allowed)
        assert configured is not None


def test_private_permissions_on_state_and_logs(tmp_path):
    import os
    import stat

    from speedtronic.profiling import MetricLogger

    if os.name != "posix":
        pytest.skip("POSIX permissions are platform-specific")
    manager = CheckpointManager(tmp_path / "checkpoints")
    checkpoint = manager.save(1, {"model": {}, "step": 1})
    assert stat.S_IMODE((tmp_path / "checkpoints").stat().st_mode) == 0o700
    assert stat.S_IMODE(checkpoint.stat().st_mode) == 0o600
    assert stat.S_IMODE((tmp_path / "checkpoints" / "latest.json").stat().st_mode) == 0o600

    logger = MetricLogger(
        file=str(tmp_path / "logs" / "run.log"),
        json_file=str(tmp_path / "logs" / "metrics.jsonl"),
    )
    logger.emit("train_end", {"steps": 1})
    logger.close()
    assert stat.S_IMODE((tmp_path / "logs" / "run.log").stat().st_mode) == 0o600
    assert stat.S_IMODE((tmp_path / "logs" / "metrics.jsonl").stat().st_mode) == 0o600


def test_runtime_resolves_outputs_under_output_dir(tmp_path):
    from speedtronic.runtime import build_runtime

    run_dir = tmp_path / "run"
    config = SpeedtronicConfig.from_dict(
        {
            "run": {"max_steps": 1, "device": "cpu", "output_dir": str(run_dir)},
            "model": {
                "vocab_size": 16,
                "max_seq_len": 8,
                "d_model": 16,
                "n_head": 2,
                "n_layer": 1,
            },
            "data": {"micro_batch_size": 1, "target_batch_size": 1, "block_size": 8},
            "precision": {"mode": "fp32"},
            "checkpoint": {"directory": "state/checkpoints", "every_steps": 1},
            "logging": {"file": "logs/train.log", "json_file": "logs/metrics.jsonl"},
            "shape_validation": {"enabled": False},
        }
    )
    trainer, manager = build_runtime(config)
    trainer.fit(max_steps=1)
    assert manager.directory == run_dir / "state" / "checkpoints"
    assert (run_dir / "logs" / "train.log").is_file()
    assert (run_dir / "logs" / "metrics.jsonl").is_file()


def test_hub_remote_path_validation_and_cache_directory(tmp_path):
    from speedtronic.distributed.hub import HubClient, HubError, _safe_remote_path

    for bad in ("", "/absolute", "../escape", "a/../b", "a//b", "a\\b", "C:\\x", "a/./b"):
        with pytest.raises(HubError):
            _safe_remote_path(bad)
    assert _safe_remote_path("nodes/node-a/delta_1.safetensors") == (
        "nodes/node-a/delta_1.safetensors"
    )
    hub = HubClient("org/run", api=object(), cache_dir=tmp_path / "cache")
    assert hub.cache_dir.parent == tmp_path / "cache"


def test_checkpoint_config_scrubs_tokens_even_without_redact_keyword():
    from speedtronic.trainer import _checkpoint_config

    config = SpeedtronicConfig.from_dict({"distributed": {"repo_id": "org/run", "token": "secret"}})
    payload = _checkpoint_config(config)
    assert "secret" not in repr(payload)
    assert payload["distributed"]["token"] == "<redacted>"

    class LegacyConfig:
        def to_dict(self):
            return {"distributed": {"token": "legacy-secret", "password": "pw"}}

    legacy = _checkpoint_config(LegacyConfig())
    assert "legacy-secret" not in repr(legacy)
    assert "pw" not in repr(legacy)
