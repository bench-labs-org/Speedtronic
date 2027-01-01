"""Pluggable repository transports for DumbDiLoCo.

``HubClient`` (Hugging Face Hub) is the default.  The shared repository
operations live in :class:`RepositoryTransport` so local filesystem and S3
backends expose exactly the same contract to the coordinator and outer loop.
Custom transports can be passed directly as the ``hub=`` argument.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Protocol

from .hub import (
    GlobalMetadata,
    HubClient,
    HubError,
    HubUnavailable,
    _check_global_model_file,
    _repo_cache_key,
    _safe_remote_path,
    _utc_now,
)
from .tensors import save_safetensors


class SyncTransport(Protocol):
    """Methods DumbDiLoCo needs from a repository transport."""

    def create_repo(self, *, private: bool = True) -> Any: ...
    def global_metadata(self) -> GlobalMetadata | None: ...
    def download_global(self, local_path: Any, metadata: GlobalMetadata | None = None) -> Path: ...
    def publish_global(
        self, state: dict[str, Any], *, outer_step: int, **kwargs: Any
    ) -> GlobalMetadata: ...
    def upload_delta(
        self,
        state: dict[str, Any],
        *,
        node_id: str,
        local_step: int,
        base_outer_step: int,
        **kwargs: Any,
    ) -> str: ...
    def delta_paths(self) -> list[str]: ...
    def download(self, remote_path: str, local_path: Any = None) -> Path: ...
    def list_files(self) -> list[str]: ...


class RepositoryTransport:
    """Common metadata/delta operations over a simple file repository."""

    def __init__(
        self,
        repo_id: str,
        *,
        cache_dir: str | os.PathLike[str] | None = None,
        token: str | None = None,
    ) -> None:
        if not repo_id:
            raise ValueError("repo_id is required")
        self.repo_id = str(repo_id)
        self.token = token
        cache_root = Path(cache_dir or Path.home() / ".cache" / "speedtronic" / "hub")
        self.cache_dir = cache_root / _repo_cache_key(self.repo_id)
        self.cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    def create_repo(self, *, private: bool = True) -> Any:
        raise NotImplementedError

    def verify_private_repo(self) -> None:
        return None

    def add_collaborator(self, username: str, permission: str = "write") -> Any:
        raise HubError(
            f"{type(self).__name__} does not manage collaborator access; "
            "configure permissions externally"
        )

    def list_files(self) -> list[str]:
        raise NotImplementedError

    def upload(self, local_path: str | os.PathLike[str], remote_path: str) -> Any:
        raise NotImplementedError

    def download(self, remote_path: str, local_path: str | os.PathLike[str] | None = None) -> Path:
        raise NotImplementedError

    def file_exists(self, remote_path: str) -> bool:
        return _safe_remote_path(remote_path) in set(self.list_files())

    def read_json(self, remote_path: str, *, default: Any = None) -> Any:
        remote_path = _safe_remote_path(remote_path)
        if not self.file_exists(remote_path):
            return default
        local = self.cache_dir / "json" / remote_path
        self.download(remote_path, local)
        return json.loads(local.read_text(encoding="utf-8"))

    def write_json(self, remote_path: str, value: Any) -> None:
        remote_path = _safe_remote_path(remote_path)
        local = self.cache_dir / "outgoing" / remote_path
        local.parent.mkdir(parents=True, exist_ok=True)
        temporary = local.with_name(f".{local.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
        try:
            temporary.write_text(
                json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            os.replace(temporary, local)
        finally:
            temporary.unlink(missing_ok=True)
        self.upload(local, remote_path)
        cached = self.cache_dir / "json" / remote_path
        cached.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local, cached)

    def global_metadata(self) -> GlobalMetadata | None:
        try:
            value = self.read_json("global/step_count.json", default=None)
        except HubUnavailable:
            cached = self.cache_dir / "json" / "global" / "step_count.json"
            if not cached.exists():
                raise
            value = json.loads(cached.read_text(encoding="utf-8"))
        if value is None:
            return None
        return GlobalMetadata.from_dict(value)

    def download_global(
        self, local_path: str | os.PathLike[str], metadata: GlobalMetadata | None = None
    ) -> Path:
        metadata = metadata or self.global_metadata()
        remote = metadata.model_file if metadata else "global/latest.safetensors"
        _check_global_model_file(remote)
        return self.download(remote, local_path)

    def publish_global(
        self,
        state: dict[str, Any],
        *,
        outer_step: int,
        work_dir: str | os.PathLike[str] | None = None,
        updated_at: str | None = None,
        metadata_extra: dict[str, str] | None = None,
    ) -> GlobalMetadata:
        work_dir = Path(work_dir or self.cache_dir / "outgoing")
        work_dir.mkdir(parents=True, exist_ok=True)
        remote_model = "global/latest.safetensors"
        local_model = work_dir / "latest.safetensors"
        save_safetensors(state, local_model)
        self.upload(local_model, remote_model)
        metadata = GlobalMetadata(
            outer_step=int(outer_step),
            updated_at=updated_at or _utc_now(),
            model_file=remote_model,
        )
        value = metadata.to_dict()
        if metadata_extra:
            value.update({str(k): str(v) for k, v in metadata_extra.items()})
        self.write_json("global/step_count.json", value)
        return metadata

    def upload_delta(
        self,
        state: dict[str, Any],
        *,
        node_id: str,
        local_step: int,
        base_outer_step: int,
        work_dir: str | os.PathLike[str] | None = None,
        metadata: dict[str, str] | None = None,
    ) -> str:
        work_dir = Path(work_dir or self.cache_dir / "outgoing")
        work_dir.mkdir(parents=True, exist_ok=True)
        remote = f"nodes/{node_id}/delta_{int(local_step)}.safetensors"
        local = work_dir / f"{node_id}_delta_{int(local_step)}.safetensors"
        all_metadata = {
            "node_id": str(node_id),
            "local_step": str(int(local_step)),
            "base_outer_step": str(int(base_outer_step)),
        }
        if metadata:
            all_metadata.update({str(k): str(v) for k, v in metadata.items()})
        save_safetensors(state, local, metadata=all_metadata)
        self.upload(local, remote)
        return remote

    def delta_paths(self) -> list[str]:
        return [
            path
            for path in self.list_files()
            if path.startswith("nodes/") and path.endswith(".safetensors")
        ]


class FilesystemTransport(RepositoryTransport):
    """Use a local/shared filesystem directory as the DumbDiLoCo repository."""

    def __init__(
        self,
        repo_id: str | os.PathLike[str],
        *,
        cache_dir: str | os.PathLike[str] | None = None,
        token: str | None = None,
    ) -> None:
        self.root = Path(repo_id).expanduser().resolve()
        super().__init__(str(self.root), cache_dir=cache_dir, token=token)

    def create_repo(self, *, private: bool = True) -> Path:
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        return self.root

    def _destination(self, remote_path: str) -> Path:
        remote = _safe_remote_path(remote_path)
        destination = (self.root / remote).resolve()
        if self.root != destination and self.root not in destination.parents:
            raise HubError(f"remote path escapes filesystem repository: {remote_path!r}")
        return destination

    def list_files(self) -> list[str]:
        if not self.root.exists():
            return []
        files = []
        for path in self.root.rglob("*"):
            if path.is_file():
                files.append(path.relative_to(self.root).as_posix())
        return sorted(files)

    def file_exists(self, remote_path: str) -> bool:
        try:
            return self._destination(remote_path).is_file()
        except HubError:
            return False

    def upload(self, local_path: str | os.PathLike[str], remote_path: str) -> Path:
        local_path = Path(local_path)
        if not local_path.exists():
            raise FileNotFoundError(local_path)
        destination = self._destination(remote_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp-{uuid.uuid4().hex}")
        try:
            shutil.copy2(local_path, temporary)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination

    def download(self, remote_path: str, local_path: str | os.PathLike[str] | None = None) -> Path:
        source = self._destination(remote_path)
        if not source.is_file():
            raise HubUnavailable(f"filesystem repository has no file: {remote_path}")
        destination = (
            Path(local_path)
            if local_path is not None
            else self.cache_dir / "downloads" / _safe_remote_path(remote_path)
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp-{uuid.uuid4().hex}")
        try:
            shutil.copy2(source, temporary)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination


class S3Transport(RepositoryTransport):
    """Use an S3 bucket/prefix with the optional ``boto3`` dependency."""

    def __init__(
        self,
        repo_id: str,
        *,
        cache_dir: str | os.PathLike[str] | None = None,
        token: str | None = None,
        region: str | None = None,
        endpoint_url: str | None = None,
        client: Any | None = None,
    ) -> None:
        bucket, _, prefix = str(repo_id).strip("/").partition("/")
        if not bucket:
            raise ValueError("S3 repo_id must be 'bucket' or 'bucket/prefix'")
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        if client is None:
            try:
                import boto3
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise HubUnavailable(
                    "S3 DumbDiLoCo transport requires boto3; install speedtronic[s3] or boto3"
                ) from exc
            client = boto3.client("s3", region_name=region, endpoint_url=endpoint_url)
        self.client = client
        super().__init__(repo_id, cache_dir=cache_dir, token=token)

    def _key(self, remote_path: str) -> str:
        remote = _safe_remote_path(remote_path)
        return f"{self.prefix}/{remote}" if self.prefix else remote

    @staticmethod
    def _is_not_found(exc: Exception) -> bool:
        response = getattr(exc, "response", {}) or {}
        code = str(response.get("Error", {}).get("Code", ""))
        return code in {"404", "NoSuchKey", "NotFound", "NoSuchBucket"}

    def create_repo(self, *, private: bool = True) -> Any:
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except Exception as exc:
            if self._is_not_found(exc) and hasattr(self.client, "create_bucket"):
                try:
                    self.client.create_bucket(Bucket=self.bucket)
                except Exception as create_exc:
                    raise HubUnavailable(
                        f"could not create S3 bucket {self.bucket!r}: {create_exc}"
                    ) from create_exc
            else:
                raise HubUnavailable(f"S3 bucket {self.bucket!r} is unavailable: {exc}") from exc
        return self.bucket

    def list_files(self) -> list[str]:
        prefix = f"{self.prefix}/" if self.prefix else ""
        if not hasattr(self.client, "get_paginator"):
            raise HubUnavailable("S3 client cannot paginate bucket listings")
        paginator = self.client.get_paginator("list_objects_v2")
        files: list[str] = []
        try:
            for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
                for item in page.get("Contents", []) or []:
                    key = str(item["Key"])
                    remote = key[len(prefix) :] if prefix and key.startswith(prefix) else key
                    if remote:
                        files.append(remote)
        except Exception as exc:
            raise HubUnavailable(f"S3 list failed: {exc}") from exc
        return sorted(files)

    def file_exists(self, remote_path: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=self._key(remote_path))
            return True
        except Exception as exc:
            if self._is_not_found(exc):
                return False
            raise HubUnavailable(f"S3 head failed: {exc}") from exc

    def upload(self, local_path: str | os.PathLike[str], remote_path: str) -> Any:
        local_path = Path(local_path)
        if not local_path.exists():
            raise FileNotFoundError(local_path)
        try:
            return self.client.upload_file(str(local_path), self.bucket, self._key(remote_path))
        except Exception as exc:
            raise HubUnavailable(f"S3 upload failed: {exc}") from exc

    def download(self, remote_path: str, local_path: str | os.PathLike[str] | None = None) -> Path:
        destination = (
            Path(local_path)
            if local_path is not None
            else self.cache_dir / "downloads" / _safe_remote_path(remote_path)
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.client.download_file(self.bucket, self._key(remote_path), str(destination))
        except Exception as exc:
            if self._is_not_found(exc):
                raise HubUnavailable(f"S3 repository has no file: {remote_path}") from exc
            raise HubUnavailable(f"S3 download failed: {exc}") from exc
        return destination


def build_transport(config: Any) -> SyncTransport:
    """Build the configured DumbDiLoCo transport."""

    transport = str(getattr(config, "transport", "huggingface")).lower()
    repo_id = getattr(config, "repo_id", None)
    if not repo_id:
        raise ValueError("distributed.repo_id is required for the selected transport")
    cache_dir = getattr(config, "cache_dir", None)
    token = getattr(config, "token", None)
    if transport == "huggingface":
        return HubClient(
            repo_id,
            token=token,
            cache_dir=cache_dir,
            retry_initial=getattr(config, "retry_initial", 1.0),
            retry_max=getattr(config, "retry_max", 60.0),
            retry_attempts=getattr(config, "retry_attempts", 6),
        )
    if transport == "filesystem":
        return FilesystemTransport(repo_id, cache_dir=cache_dir, token=token)
    if transport == "s3":
        return S3Transport(
            repo_id,
            cache_dir=cache_dir,
            token=token,
            region=getattr(config, "s3_region", None),
            endpoint_url=getattr(config, "s3_endpoint_url", None),
        )
    if transport == "custom":
        raise ValueError(
            "distributed.transport=custom requires injecting a transport object via "
            "DumbDiLoCoCoordinator(..., hub=...)"
        )
    raise ValueError(f"unknown distributed.transport: {transport!r}")


__all__ = [
    "FilesystemTransport",
    "RepositoryTransport",
    "S3Transport",
    "SyncTransport",
    "build_transport",
]
