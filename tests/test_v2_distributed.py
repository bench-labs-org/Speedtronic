import threading
import time

import pytest
import torch
from torch import nn

from speedtronic.config import DistributedConfig
from speedtronic.distributed.diloco import DumbDiLoCoCoordinator, GlobalCandidate
from speedtronic.distributed.hub import GlobalMetadata
from speedtronic.distributed.tensors import save_safetensors


class BlockingHub:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.uploaded = threading.Event()
        self.uploads = []
        self.fail = False

    def global_metadata(self):
        return None

    def upload_delta(self, state, *, node_id, local_step, base_outer_step, **kwargs):
        self.uploads.append((local_step, dict(state)))
        self.started.set()
        assert self.release.wait(timeout=5)
        if self.fail:
            raise RuntimeError("synthetic upload failure")
        self.uploaded.set()

    def download_global(self, local_path, metadata=None):
        raise FileNotFoundError("no global")


class PollHub:
    def __init__(self, state):
        self.state = state
        self.metadata_available = False
        self.uploaded = threading.Event()

    def global_metadata(self):
        if not self.metadata_available:
            return None
        return GlobalMetadata(1, "now", "global/latest.safetensors")

    def upload_delta(self, *args, **kwargs):
        self.uploaded.set()

    def download_global(self, local_path, metadata=None):
        save_safetensors(self.state, local_path)
        return local_path


def test_async_global_poll_installs_on_training_thread(tmp_path):
    model = nn.Linear(2, 2)
    replacement = {key: torch.full_like(value, 9.0) for key, value in model.state_dict().items()}
    hub = PollHub(replacement)
    coordinator = DumbDiLoCoCoordinator(
        DistributedConfig(
            enabled=True,
            node_id="node-a",
            role="worker",
            repo_id="org/run",
            inner_steps=1,
            async_delta_upload=True,
            async_global_poll=True,
            poll_interval=0.01,
        ),
        model,
        hub=hub,
        state_dir=tmp_path,
    )
    coordinator.start()
    try:
        assert coordinator.after_optimizer_step(model, 1) is True
        hub.metadata_available = True
        coordinator.after_optimizer_step(model, 2)
        deadline = time.time() + 2
        while coordinator._last_global_step < 1 and time.time() < deadline:
            coordinator.after_optimizer_step(model, 3)
            time.sleep(0.01)
        assert coordinator._last_global_step == 1
        assert torch.equal(model.weight, replacement["weight"])
    finally:
        coordinator.stop()


def test_coordinator_can_restart_after_stop(tmp_path):
    model = nn.Linear(2, 2)
    hub = PollHub({key: torch.full_like(value, 9.0) for key, value in model.state_dict().items()})
    coordinator = DumbDiLoCoCoordinator(
        DistributedConfig(
            enabled=True,
            node_id="node-a",
            role="worker",
            repo_id="org/run",
            inner_steps=1,
            async_delta_upload=True,
            async_global_poll=True,
        ),
        model,
        hub=hub,
        state_dir=tmp_path,
    )
    coordinator.start()
    coordinator.after_optimizer_step(model, 1)
    coordinator.stop()
    coordinator.start()
    try:
        assert coordinator._poll_thread is not None
        coordinator.after_optimizer_step(model, 2)
    finally:
        coordinator.stop()


def test_async_delta_dispatch_does_not_block_training(tmp_path):
    model = nn.Linear(2, 2)
    hub = BlockingHub()
    coordinator = DumbDiLoCoCoordinator(
        DistributedConfig(
            enabled=True,
            node_id="node-a",
            role="worker",
            repo_id="org/run",
            inner_steps=1,
            async_delta_upload=True,
            async_global_poll=False,
        ),
        model,
        hub=hub,
        state_dir=tmp_path,
    )
    coordinator.start()
    try:
        started = time.perf_counter()
        assert coordinator.after_optimizer_step(model, 1) is True
        elapsed = time.perf_counter() - started
        assert elapsed < 0.5
        assert hub.started.wait(timeout=1)

        # The next boundary must skip rather than wait for the first upload.
        started = time.perf_counter()
        assert coordinator.after_optimizer_step(model, 2) is False
        assert time.perf_counter() - started < 0.5
        state = coordinator.state_dict()
        assert state["pending_upload"] is not None
        assert state["pending_upload"]["step"] == 1

        hub.release.set()
        assert hub.uploaded.wait(timeout=2)
    finally:
        hub.release.set()
        coordinator.stop()


def test_prepared_resume_restores_pending_upload(tmp_path):
    model = nn.Linear(2, 2)
    hub = BlockingHub()
    config = DistributedConfig(
        enabled=True,
        node_id="node-a",
        role="worker",
        repo_id="org/run",
        inner_steps=1,
        async_delta_upload=True,
        async_global_poll=False,
    )
    first = DumbDiLoCoCoordinator(config, model, hub=hub, state_dir=tmp_path)
    first.start()
    assert first.after_optimizer_step(model, 1) is True
    assert hub.started.wait(timeout=1)
    state = first.state_dict()
    assert state["pending_upload"] is not None

    hub2 = BlockingHub()
    second = DumbDiLoCoCoordinator(config, model, hub=hub2, state_dir=tmp_path)
    second.prepare_state(state)
    second.start()
    try:
        assert hub2.started.wait(timeout=1)
        assert hub2.uploads[0][0] == 1
    finally:
        hub.release.set()
        hub2.release.set()
        first.stop()
        second.stop()


class FailingMetadataHub:
    def create_repo(self, *args, **kwargs):
        return None

    def global_metadata(self):
        raise RuntimeError("metadata unavailable")

    def add_collaborator(self, *args, **kwargs):
        return None


def test_master_refuses_bootstrap_after_metadata_read_failure(tmp_path):
    model = nn.Linear(2, 2)
    coordinator = DumbDiLoCoCoordinator(
        DistributedConfig(
            enabled=True,
            node_id="node-a",
            role="master",
            repo_id="org/run",
            inner_steps=1,
            async_delta_upload=False,
            async_global_poll=False,
        ),
        model,
        hub=FailingMetadataHub(),
        state_dir=tmp_path,
    )
    with pytest.raises(RuntimeError, match="verify the remote global state"):
        coordinator.start()


def test_synchronous_delta_mode_remains_available(tmp_path):
    model = nn.Linear(2, 2)
    hub = BlockingHub()
    hub.release.set()
    coordinator = DumbDiLoCoCoordinator(
        DistributedConfig(
            enabled=True,
            node_id="node-a",
            role="worker",
            repo_id="org/run",
            inner_steps=1,
            async_delta_upload=False,
            async_global_poll=False,
        ),
        model,
        hub=hub,
        state_dir=tmp_path,
    )
    coordinator.start()
    try:
        assert coordinator.after_optimizer_step(model, 1) is True
        assert hub.uploaded.is_set()
        assert coordinator._last_uploaded_step == 1
    finally:
        coordinator.stop()


def test_boundary_upload_precedes_global_candidate_install(tmp_path):
    model = nn.Linear(2, 2)
    hub = BlockingHub()
    hub.release.set()
    coordinator = DumbDiLoCoCoordinator(
        DistributedConfig(
            enabled=True,
            node_id="node-a",
            role="worker",
            repo_id="org/run",
            inner_steps=1,
            async_delta_upload=True,
            async_global_poll=False,
        ),
        model,
        hub=hub,
        state_dir=tmp_path,
    )
    coordinator.start()
    try:
        candidate = {key: torch.full_like(value, 9.0) for key, value in model.state_dict().items()}
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(5.0)
        coordinator._global_candidate = GlobalCandidate(1, candidate)
        assert coordinator.after_optimizer_step(model, 1) is True
        assert hub.uploaded.wait(timeout=2)
        uploaded_delta = hub.uploads[0][1]
        assert max(float(value.abs().max()) for value in uploaded_delta.values()) > 0
        assert torch.equal(model.weight, candidate["weight"])
    finally:
        coordinator.stop()


def test_restart_does_not_duplicate_upload_while_old_worker_alive(tmp_path):
    model = nn.Linear(2, 2)
    hub = BlockingHub()
    coordinator = DumbDiLoCoCoordinator(
        DistributedConfig(
            enabled=True,
            node_id="node-a",
            role="worker",
            repo_id="org/run",
            inner_steps=1,
            async_delta_upload=True,
            async_global_poll=False,
            delta_upload_shutdown_timeout=0.05,
        ),
        model,
        hub=hub,
        state_dir=tmp_path,
    )
    coordinator.start()
    try:
        assert coordinator.after_optimizer_step(model, 1) is True
        assert hub.started.wait(timeout=1)
        coordinator.stop()
        coordinator.start()
        assert len([t for t in threading.enumerate() if t.name == "speedtronic-diloco-upload"]) == 1
        hub.release.set()
        assert hub.uploaded.wait(timeout=2)
        assert len(hub.uploads) == 1
    finally:
        hub.release.set()
        coordinator.stop()


def test_async_delta_failure_keeps_baseline_for_cumulative_retry(tmp_path):
    model = nn.Linear(2, 2)
    hub = BlockingHub()
    hub.release.set()
    hub.fail = True
    coordinator = DumbDiLoCoCoordinator(
        DistributedConfig(
            enabled=True,
            node_id="node-a",
            role="worker",
            repo_id="org/run",
            inner_steps=1,
            async_delta_upload=False,
            async_global_poll=False,
        ),
        model,
        hub=hub,
        state_dir=tmp_path,
    )
    coordinator.start()
    try:
        before = {key: value.clone() for key, value in coordinator._baseline.items()}
        assert coordinator.after_optimizer_step(model, 1) is False
        assert all(torch.equal(before[key], value) for key, value in coordinator._baseline.items())
    finally:
        coordinator.stop()


def test_poll_interval_uses_fake_clock_without_sleep(tmp_path, monkeypatch):
    import speedtronic.distributed.diloco as diloco_module

    clock = {"now": 100.0}
    monkeypatch.setattr(diloco_module.time, "monotonic", lambda: clock["now"])

    class CountingHub:
        def __init__(self):
            self.metadata_calls = 0

        def global_metadata(self):
            self.metadata_calls += 1
            return None

    hub = CountingHub()
    model = nn.Linear(2, 2)
    coordinator = DumbDiLoCoCoordinator(
        DistributedConfig(
            enabled=True,
            node_id="node-a",
            role="worker",
            repo_id="org/run",
            inner_steps=4,
            async_delta_upload=False,
            async_global_poll=False,
            poll_interval=10.0,
        ),
        model,
        hub=hub,
        state_dir=tmp_path,
    )
    coordinator.start()
    try:
        hub.metadata_calls = 0
        coordinator._last_poll = clock["now"]
        assert coordinator._maybe_poll_global(force=False) is False
        assert hub.metadata_calls == 0
        clock["now"] += 9.9
        assert coordinator._maybe_poll_global(force=False) is False
        assert hub.metadata_calls == 0
        clock["now"] += 0.2
        assert coordinator._maybe_poll_global(force=False) is False
        assert hub.metadata_calls == 1
        # A forced boundary poll ignores the interval without waiting.
        clock["now"] += 0.01
        assert coordinator._maybe_poll_global(force=True) is False
        assert hub.metadata_calls == 2
    finally:
        coordinator.stop()


def test_candidate_install_is_deterministic_without_background_thread(tmp_path):
    model = nn.Linear(2, 2)
    replacement = {key: torch.full_like(value, 7.0) for key, value in model.state_dict().items()}
    hub = PollHub(replacement)
    coordinator = DumbDiLoCoCoordinator(
        DistributedConfig(
            enabled=True,
            node_id="node-a",
            role="worker",
            repo_id="org/run",
            inner_steps=4,
            async_delta_upload=False,
            async_global_poll=False,
        ),
        model,
        hub=hub,
        state_dir=tmp_path,
    )
    coordinator.start()
    try:
        coordinator._global_candidate = GlobalCandidate(1, replacement)
        assert coordinator.after_optimizer_step(model, 1) is True
        assert coordinator._last_global_step == 1
        assert torch.equal(model.weight, replacement["weight"])
        assert coordinator.after_optimizer_step(model, 2) is False
    finally:
        coordinator.stop()


def test_async_upload_failure_is_reported_in_events(tmp_path):
    class RecordingLogger:
        def __init__(self):
            self.events = []

        def emit(self, event, payload):
            self.events.append((event, dict(payload)))

        def info(self, *args, **kwargs):
            return None

        def warning(self, *args, **kwargs):
            return None

    model = nn.Linear(2, 2)
    hub = BlockingHub()
    hub.release.set()
    hub.fail = True
    logger = RecordingLogger()
    coordinator = DumbDiLoCoCoordinator(
        DistributedConfig(
            enabled=True,
            node_id="node-a",
            role="worker",
            repo_id="org/run",
            inner_steps=1,
            async_delta_upload=True,
            async_global_poll=False,
        ),
        model,
        hub=hub,
        state_dir=tmp_path,
        logger=logger,
    )
    coordinator.start()
    try:
        assert coordinator.after_optimizer_step(model, 1) is True
        deadline = time.time() + 2
        while time.time() < deadline:
            events = [event for event, _ in logger.events]
            if "delta_upload_failed" in events:
                break
            time.sleep(0.01)
        failed = [payload for event, payload in logger.events if event == "delta_upload_failed"]
        assert failed and "synthetic upload failure" in failed[0]["error"]
        assert coordinator._last_error is not None
    finally:
        coordinator.stop()


def test_optional_delta_quantization_is_applied_before_upload(tmp_path):
    model = nn.Linear(2, 2)
    hub = BlockingHub()
    hub.release.set()
    coordinator = DumbDiLoCoCoordinator(
        DistributedConfig(
            enabled=True,
            node_id="node-a",
            role="worker",
            repo_id="org/run",
            inner_steps=1,
            async_delta_upload=False,
            async_global_poll=False,
            delta_quantization="fp16",
        ),
        model,
        hub=hub,
        state_dir=tmp_path,
    )
    coordinator.start()
    try:
        with torch.no_grad():
            model.weight.add_(1.0)
        assert coordinator.after_optimizer_step(model, 1) is True
        uploaded = hub.uploads[0][1]
        assert all(value.dtype == torch.float16 for value in uploaded.values())
    finally:
        coordinator.stop()
