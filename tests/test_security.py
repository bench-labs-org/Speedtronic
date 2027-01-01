import json

import pytest
import torch

from speedtronic.checkpoint import CheckpointError, CheckpointManager, safe_torch_load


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
