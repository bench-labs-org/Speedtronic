import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from speedtronic.distributed.hub import (
    GlobalMetadata,
    HubClient,
    HubError,
    HubPrivacyError,
)
from speedtronic.distributed.outer import MasterOuterLoop
from speedtronic.distributed.tensors import load_safetensors


class FakeApi:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.repo_private = True

    def create_repo(self, *args, **kwargs):
        return None

    def repo_info(self, *args, **kwargs):
        return SimpleNamespace(private=self.repo_private)

    def list_repo_files(self, *args, **kwargs):
        return list(self.files)

    def upload_file(self, path, path_in_repo, **kwargs):
        self.files[path_in_repo] = Path(path).read_bytes()

    def hf_hub_download(self, repo_id, filename, local_dir, **kwargs):
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.files[filename])
        return path


def test_hub_transport_round_trip(tmp_path: Path):
    api = FakeApi()
    hub = HubClient("org/run", api=api, cache_dir=tmp_path / "cache", retry_attempts=1)
    hub.create_repo()
    with pytest.raises(HubError):
        hub.add_collaborator("alice")
    state = {"weight": torch.tensor([1.0, 2.0])}
    hub.publish_global(state, outer_step=0, work_dir=tmp_path / "outgoing")
    assert hub.global_metadata().outer_step == 0
    downloaded = hub.download_global(tmp_path / "global.safetensors")
    assert torch.equal(load_safetensors(downloaded)["weight"], state["weight"])
    hub.upload_delta(
        state,
        node_id="node-a",
        local_step=1,
        base_outer_step=0,
        work_dir=tmp_path / "outgoing",
    )
    assert hub.delta_paths() == ["nodes/node-a/delta_1.safetensors"]


def test_hub_refuses_existing_public_repository(tmp_path: Path):
    api = FakeApi()
    api.repo_private = False
    hub = HubClient("org/run", api=api, cache_dir=tmp_path / "cache", retry_attempts=1)
    with pytest.raises(HubPrivacyError):
        hub.create_repo()


def test_master_skips_corrupt_delta_and_persists_processed_set(tmp_path: Path):
    api = FakeApi()
    api.files["nodes/node-a/delta_1.safetensors"] = b"not safetensors"
    hub = HubClient("org/run", api=api, cache_dir=tmp_path / "cache", retry_attempts=1)
    loop = MasterOuterLoop(
        hub,
        {"weight": torch.zeros(1)},
        node_state_dir=tmp_path / "state",
        poll_interval=60,
    )
    assert loop.sync_once() == 0
    assert (tmp_path / "state" / "outer_state.pt").exists() is False


def test_hub_cache_is_scoped_per_repository(tmp_path: Path):
    api_a = FakeApi()
    hub_a = HubClient("org/run-a", api=api_a, cache_dir=tmp_path / "cache", retry_attempts=1)
    hub_a.publish_global({"weight": torch.ones(1)}, outer_step=7, work_dir=tmp_path / "out-a")
    api_b = FakeApi()
    hub_b = HubClient("org/run-b", api=api_b, cache_dir=tmp_path / "cache", retry_attempts=1)
    assert hub_b.global_metadata() is None


def test_master_ignores_stale_and_duplicate_node_deltas(tmp_path: Path):
    api = FakeApi()
    hub = HubClient("org/run", api=api, cache_dir=tmp_path / "cache", retry_attempts=1)
    hub.publish_global({"w": torch.zeros(2)}, outer_step=1, work_dir=tmp_path / "out")
    hub.upload_delta(
        {"w": torch.tensor([1.0, 1.0])},
        node_id="a",
        local_step=1,
        base_outer_step=0,
        work_dir=tmp_path / "out",
    )
    loop = MasterOuterLoop(
        hub,
        {"w": torch.zeros(2)},
        node_state_dir=tmp_path / "state",
        outer_lr=0.1,
        outer_momentum=0.9,
    )
    loop.outer_step = 1
    assert loop.sync_once() == 1
    assert torch.equal(loop.global_state["w"], torch.zeros(2))


def test_hub_rejects_model_file_outside_global_prefix(tmp_path: Path):
    api = FakeApi()
    hub = HubClient("org/run", api=api, cache_dir=tmp_path / "cache", retry_attempts=1)
    metadata = GlobalMetadata(outer_step=1, updated_at="now", model_file="../escape.safetensors")
    with pytest.raises(HubError):
        hub.download_global(tmp_path / "out.safetensors", metadata)


def test_master_rejects_non_finite_delta(tmp_path: Path):
    api = FakeApi()
    hub = HubClient("org/run", api=api, cache_dir=tmp_path / "cache", retry_attempts=1)
    hub.publish_global({"w": torch.zeros(2)}, outer_step=0, work_dir=tmp_path / "out")
    hub.upload_delta(
        {"w": torch.tensor([float("nan"), 1.0])},
        node_id="a",
        local_step=1,
        base_outer_step=0,
        work_dir=tmp_path / "out",
    )
    loop = MasterOuterLoop(
        hub,
        {"w": torch.zeros(2)},
        node_state_dir=tmp_path / "state",
        outer_lr=0.1,
        outer_momentum=0.9,
    )
    assert loop.sync_once() == 0
    assert torch.equal(loop.global_state["w"], torch.zeros(2))


def test_master_commits_after_publish_and_retries_cleanly(tmp_path: Path, monkeypatch):
    api = FakeApi()
    hub = HubClient("org/run", api=api, cache_dir=tmp_path / "cache", retry_attempts=1)
    hub.publish_global({"w": torch.zeros(2)}, outer_step=0, work_dir=tmp_path / "out")
    hub.upload_delta(
        {"w": torch.tensor([1.0, 2.0])},
        node_id="a",
        local_step=1,
        base_outer_step=0,
        work_dir=tmp_path / "out",
    )
    loop = MasterOuterLoop(
        hub,
        {"w": torch.zeros(2)},
        node_state_dir=tmp_path / "state",
        outer_lr=0.1,
        outer_momentum=0.9,
    )
    real_publish = hub.publish_global
    entered = threading.Event()
    release = threading.Event()
    state = {"fail": True}

    def blocking_publish(*args, **kwargs):
        entered.set()
        release.wait(timeout=5)
        if state["fail"]:
            raise RuntimeError("publish failed")
        return real_publish(*args, **kwargs)

    monkeypatch.setattr(hub, "publish_global", blocking_publish)
    errors = []

    def run():
        try:
            loop.sync_once()
        except Exception as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    assert entered.wait(timeout=2)
    # A checkpoint taken while publication is in flight must not see the round.
    assert loop.state_dict()["outer_step"] == 0
    release.set()
    thread.join(timeout=5)
    assert errors and "publish failed" in str(errors[0])
    assert loop.outer_step == 0
    assert loop.processed_deltas == set()
    assert torch.equal(loop.global_state["w"], torch.zeros(2))

    state["fail"] = False
    assert loop.sync_once() == 1
    assert loop.outer_step == 1
    assert len(loop.processed_deltas) == 1


def test_hub_retry_uses_deterministic_backoff_and_skips_permanent_errors(tmp_path: Path):
    from speedtronic.distributed.hub import HubUnavailable

    delays: list[float] = []
    attempts = {"count": 0}

    class TransientApi:
        def repo_info(self, *args, **kwargs):
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise OSError("temporary")
            return SimpleNamespace(private=True)

    hub = HubClient(
        "org/run",
        api=TransientApi(),
        cache_dir=tmp_path / "cache",
        retry_initial=0.5,
        retry_max=1.5,
        retry_attempts=5,
        sleeper=delays.append,
    )
    hub.verify_private_repo()
    assert attempts["count"] == 3
    assert delays == [0.5, 1.0]

    class PermanentError(Exception):
        status_code = 403

    permanent_delays: list[float] = []

    class PermanentApi:
        calls = 0

        def repo_info(self, *args, **kwargs):
            PermanentApi.calls += 1
            raise PermanentError("forbidden")

    hub_permanent = HubClient(
        "org/run",
        api=PermanentApi(),
        cache_dir=tmp_path / "cache2",
        retry_initial=0.5,
        retry_attempts=5,
        sleeper=permanent_delays.append,
    )
    with pytest.raises(HubUnavailable) as exc:
        hub_permanent.verify_private_repo()
    assert exc.value.permanent is True
    assert PermanentApi.calls == 1
    assert permanent_delays == []


def test_hub_transient_retry_exhaustion_raises_unavailable(tmp_path: Path):
    from speedtronic.distributed.hub import HubUnavailable

    delays: list[float] = []

    class AlwaysDownApi:
        def repo_info(self, *args, **kwargs):
            raise OSError("down")

    hub = HubClient(
        "org/run",
        api=AlwaysDownApi(),
        cache_dir=tmp_path / "cache",
        retry_initial=1.0,
        retry_max=2.0,
        retry_attempts=3,
        sleeper=delays.append,
    )
    with pytest.raises(HubUnavailable) as exc:
        hub.verify_private_repo()
    assert exc.value.permanent is False
    assert delays == [1.0, 2.0]


def test_publish_uses_immutable_protocol_v3_metadata(tmp_path: Path):
    import json

    api = FakeApi()
    hub = HubClient("org/run", api=api, cache_dir=tmp_path / "cache", retry_attempts=1)
    metadata = hub.publish_global(
        {"weight": torch.ones(1)},
        outer_step=5,
        work_dir=tmp_path / "out",
        metadata_extra={"processed_delta_count": "2", "ledger_sha256": "abc"},
    )
    assert metadata.protocol_version == 3
    assert metadata.model_file == "global/step_000000000005.safetensors"
    assert "global/step_000000000005.safetensors" in api.files
    payload = json.loads(api.files["global/step_count.json"])
    assert payload["protocol_version"] == 3
    assert payload["processed_delta_count"] == "2"
    assert payload["ledger_sha256"] == "abc"
    with pytest.raises(HubError):
        GlobalMetadata.from_dict({"outer_step": 1, "protocol_version": 99})
    legacy = GlobalMetadata.from_dict({"outer_step": 1, "model_file": "global/latest.safetensors"})
    assert legacy.protocol_version == 2
