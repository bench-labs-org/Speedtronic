import torch

from speedtronic.config import DistributedConfig, SpeedtronicConfig
from speedtronic.distributed.diloco import DumbDiLoCoCoordinator
from speedtronic.distributed.tensors import load_safetensors
from speedtronic.distributed.transport import (
    FilesystemTransport,
    S3Transport,
    build_transport,
)


class FakeS3Error(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class FakePaginator:
    def __init__(self, client):
        self.client = client

    def paginate(self, *, Bucket, Prefix):
        contents = [
            {"Key": key}
            for bucket, key in sorted(self.client.files)
            if bucket == Bucket and key.startswith(Prefix) and key[len(Prefix) :]
        ]
        return [{"Contents": contents}]


class FakeS3Client:
    def __init__(self, buckets=("bucket",)):
        self.buckets = set(buckets)
        self.files = {}

    def head_bucket(self, *, Bucket):
        if Bucket not in self.buckets:
            raise FakeS3Error("404")

    def create_bucket(self, *, Bucket):
        self.buckets.add(Bucket)

    def head_object(self, *, Bucket, Key):
        if (Bucket, Key) not in self.files:
            raise FakeS3Error("404")
        return {}

    def upload_file(self, filename, bucket, key):
        self.files[(bucket, key)] = open(filename, "rb").read()

    def download_file(self, bucket, key, filename):
        if (bucket, key) not in self.files:
            raise FakeS3Error("404")
        open(filename, "wb").write(self.files[(bucket, key)])

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        return FakePaginator(self)


def _roundtrip(transport, tmp_path):
    transport.create_repo()
    state = {"weight": torch.tensor([1.0, 2.0, 3.0])}
    metadata = transport.publish_global(state, outer_step=0, work_dir=tmp_path / "out")
    assert transport.global_metadata().outer_step == 0
    downloaded = transport.download_global(tmp_path / "global.safetensors", metadata)
    assert torch.equal(load_safetensors(downloaded)["weight"], state["weight"])
    transport.upload_delta(
        {"weight": torch.tensor([0.5, 0.5, 0.5])},
        node_id="node-a",
        local_step=1,
        base_outer_step=0,
        work_dir=tmp_path / "out",
    )
    paths = transport.delta_paths()
    assert paths == ["nodes/node-a/delta_1.safetensors"]
    delta_path = transport.download(paths[0], tmp_path / "delta.safetensors")
    assert torch.equal(load_safetensors(delta_path)["weight"], torch.tensor([0.5, 0.5, 0.5]))


def test_filesystem_transport_roundtrip(tmp_path):
    transport = build_transport(
        DistributedConfig(
            enabled=True,
            node_id="node-a",
            repo_id=str(tmp_path / "shared"),
            role="worker",
            transport="filesystem",
            cache_dir=str(tmp_path / "cache"),
        )
    )
    assert isinstance(transport, FilesystemTransport)
    _roundtrip(transport, tmp_path)


def test_s3_transport_roundtrip(tmp_path):
    client = FakeS3Client()
    transport = S3Transport(
        "bucket/speedtronic/run-a",
        cache_dir=tmp_path / "cache",
        client=client,
    )
    assert transport.create_repo() == "bucket"
    _roundtrip(transport, tmp_path)
    assert all(key.startswith("speedtronic/run-a/") for _bucket, key in client.files)


def test_coordinator_selects_configured_transport(tmp_path):
    config = SpeedtronicConfig.from_dict(
        {
            "distributed": {
                "enabled": True,
                "transport": "filesystem",
                "role": "worker",
                "repo_id": str(tmp_path / "shared"),
                "node_id": "node-a",
                "cache_dir": "cache",
                "inner_steps": 1,
                "async_delta_upload": False,
                "async_global_poll": False,
            }
        }
    )
    model = torch.nn.Linear(2, 2)
    coordinator = DumbDiLoCoCoordinator(
        config, model, state_dir=tmp_path / "state", cache_dir=tmp_path / "cache"
    )
    assert isinstance(coordinator.hub, FilesystemTransport)


def test_unknown_transport_rejected():
    try:
        SpeedtronicConfig.from_dict({"distributed": {"enabled": False, "transport": "ftp"}})
    except ValueError as exc:
        assert "transport" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("invalid transport accepted")
