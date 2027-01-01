"""Hugging Face Hub transport used as the DumbDiLoCo synchronization bus."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable

from .._io import atomic_write_text, ensure_private_dir, secure_copy
from .tensors import save_safetensors


class HubError(RuntimeError):
    pass


class HubUnavailable(HubError):
    def __init__(self, message: str, *, permanent: bool = False) -> None:
        super().__init__(message)
        self.permanent = bool(permanent)


class HubPrivacyError(HubError):
    pass


def _is_permanent_hub_error(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status is None:
        status = getattr(exc, "status_code", None)
    if status in {400, 401, 403, 404, 422}:
        return True
    return type(exc).__name__ in {
        "BadRequestError",
        "EntryNotFoundError",
        "RepositoryNotFoundError",
        "GatedRepoError",
        "RevisionNotFoundError",
    }


@dataclass(frozen=True)
class GlobalMetadata:
    outer_step: int
    updated_at: str
    model_file: str = "global/latest.safetensors"
    protocol_version: int = 3

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "GlobalMetadata":
        protocol_version = int(value.get("protocol_version", 2))
        if protocol_version not in {2, 3}:
            raise HubError(
                f"unsupported DumbDiLoCo protocol_version {protocol_version}; expected 2 or 3"
            )
        return cls(
            outer_step=int(value.get("outer_step", value.get("step", 0))),
            updated_at=str(value.get("updated_at", "")),
            model_file=str(value.get("model_file", "global/latest.safetensors")),
            protocol_version=protocol_version,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "outer_step": self.outer_step,
            "updated_at": self.updated_at,
            "model_file": self.model_file,
            "protocol_version": self.protocol_version,
        }


def _repo_cache_key(repo_id: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", repo_id).strip("._-")[:80] or "repo"
    digest = hashlib.sha256(repo_id.encode("utf-8")).hexdigest()[:12]
    return f"{slug}-{digest}"


def _safe_remote_path(remote_path: str) -> str:
    raw = str(remote_path)
    if (
        not raw
        or "\x00" in raw
        or "\\" in raw
        or raw.startswith("/")
        or PureWindowsPath(raw).is_absolute()
        or PureWindowsPath(raw).drive
    ):
        raise HubError(f"unsafe remote path: {remote_path!r}")
    parts = raw.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise HubError(f"unsafe remote path: {remote_path!r}")
    return PurePosixPath(*parts).as_posix()


def _check_global_model_file(remote_path: str) -> None:
    normalized = _safe_remote_path(remote_path)
    if not re.fullmatch(r"global/(?:latest|step_\d+)\.safetensors", normalized):
        raise HubError(f"global metadata points outside allowed model files: {remote_path!r}")


class HubClient:
    """A small retrying wrapper around ``huggingface_hub``.

    The wrapper intentionally exposes only repository-file operations.  It is
    easy to replace with a fake object in tests and keeps the distributed code
    independent of Hub SDK version details.
    """

    def __init__(
        self,
        repo_id: str,
        *,
        token: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        api: Any | None = None,
        retry_initial: float = 1.0,
        retry_max: float = 60.0,
        retry_attempts: int = 6,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if not repo_id:
            raise ValueError("repo_id is required")
        self.repo_id = repo_id
        self.token = token
        cache_root = Path(cache_dir or Path.home() / ".cache" / "speedtronic" / "hub")
        self.cache_dir = ensure_private_dir(cache_root / _repo_cache_key(repo_id))
        self.retry_initial = retry_initial
        self.retry_max = retry_max
        self.retry_attempts = retry_attempts
        self.sleeper = sleeper
        self._api = api
        self._hf_hub_download: Any | None = None

    def _cache_path(self, *parts: str) -> Path:
        candidate = self.cache_dir.joinpath(*parts).resolve()
        root = self.cache_dir.resolve()
        if candidate != root and root not in candidate.parents:
            raise HubError(f"cache path escapes cache directory: {parts!r}")
        return candidate

    @property
    def api(self) -> Any:
        if self._api is None:
            try:
                from huggingface_hub import HfApi
            except ImportError as exc:  # pragma: no cover - installation issue
                raise HubUnavailable("huggingface_hub is required for DumbDiLoCo") from exc
            self._api = HfApi(token=self.token)
        return self._api

    def _retry(self, operation: str, callback: Callable[[], Any]) -> Any:
        delay = self.retry_initial
        last_error: Exception | None = None
        permanent = False
        for attempt in range(self.retry_attempts):
            try:
                return callback()
            except Exception as exc:  # Hub SDK uses several exception classes.
                last_error = exc
                permanent = _is_permanent_hub_error(exc)
                if permanent or attempt + 1 >= self.retry_attempts:
                    break
                self.sleeper(delay)
                delay = min(self.retry_max, delay * 2)
        raise HubUnavailable(
            f"{operation} failed after {self.retry_attempts} attempts: {last_error}",
            permanent=permanent,
        ) from last_error

    def create_repo(self, *, private: bool = True) -> Any:
        result = self._retry(
            "create repository",
            lambda: self.api.create_repo(
                self.repo_id, repo_type="model", private=private, exist_ok=True
            ),
        )
        if private:
            self.verify_private_repo()
        return result

    def verify_private_repo(self) -> None:
        """Refuse to publish weights to an existing public repository."""

        if not hasattr(self.api, "repo_info"):
            return
        info = self._retry(
            "verify repository privacy",
            lambda: self.api.repo_info(self.repo_id, repo_type="model"),
        )
        private = getattr(info, "private", None)
        if private is not True:
            raise HubPrivacyError(
                f"repository {self.repo_id!r} is not private; refusing to publish model weights"
            )

    def add_collaborator(self, username: str, permission: str = "write") -> Any:
        if permission not in {"read", "write", "admin"}:
            raise ValueError("permission must be read, write, or admin")
        if not hasattr(self.api, "add_collaborator"):
            raise HubError("the installed Hugging Face Hub SDK cannot add collaborators")

        def operation() -> Any:
            try:
                return self.api.add_collaborator(
                    username,
                    repo_id=self.repo_id,
                    repo_type="model",
                    permission=permission,
                )
            except TypeError as keyword_error:
                try:
                    return self.api.add_collaborator(username, self.repo_id, permission)
                except TypeError:
                    raise keyword_error

        return self._retry(f"grant {permission} access to {username}", operation)

    def list_files(self) -> list[str]:
        result = self._retry(
            "list repository files",
            lambda: self.api.list_repo_files(self.repo_id, repo_type="model"),
        )
        return sorted(str(getattr(item, "rfilename", item)) for item in (result or []))

    def file_exists(self, remote_path: str) -> bool:
        remote_path = _safe_remote_path(remote_path)
        checker = getattr(self.api, "file_exists", None)
        if callable(checker):
            try:
                return bool(
                    self._retry(
                        f"check file {remote_path}",
                        lambda: checker(
                            repo_id=self.repo_id,
                            filename=remote_path,
                            repo_type="model",
                        ),
                    )
                )
            except (TypeError, HubUnavailable):
                pass
        return remote_path in set(self.list_files())

    def upload(self, local_path: str | os.PathLike[str], remote_path: str) -> Any:
        remote_path = _safe_remote_path(remote_path)
        local_path = Path(local_path)
        if not local_path.exists():
            raise FileNotFoundError(local_path)

        def operation() -> Any:
            kwargs = {
                "path_in_repo": remote_path,
                "repo_id": self.repo_id,
                "repo_type": "model",
            }
            try:
                return self.api.upload_file(path_or_fileobj=str(local_path), **kwargs)
            except TypeError as keyword_error:
                # Older HfApi releases used ``path_or_fileobj`` under the
                # positional name; keep compatibility with those versions and
                # lightweight test doubles.
                try:
                    return self.api.upload_file(str(local_path), **kwargs)
                except TypeError:
                    raise keyword_error

        return self._retry(f"upload {remote_path}", operation)

    def download(self, remote_path: str, local_path: str | os.PathLike[str] | None = None) -> Path:
        remote_path = _safe_remote_path(remote_path)
        destination = (
            Path(local_path)
            if local_path is not None
            else self._cache_path("downloads", remote_path)
        )
        ensure_private_dir(destination.parent)
        temp_dir = Path(tempfile.mkdtemp(prefix="speedtronic-download-", dir=self.cache_dir))
        try:

            def operation() -> Path:
                # Newer SDKs expose this through HfApi; fall back to the
                # top-level helper for older supported versions.
                if hasattr(self.api, "hf_hub_download"):
                    result = self.api.hf_hub_download(
                        repo_id=self.repo_id,
                        filename=remote_path,
                        local_dir=temp_dir,
                        repo_type="model",
                        token=self.token,
                    )
                elif hasattr(self.api, "download_file"):
                    result = self.api.download_file(
                        repo_id=self.repo_id,
                        filename=remote_path,
                        local_dir=temp_dir,
                        repo_type="model",
                        token=self.token,
                    )
                else:
                    if self._hf_hub_download is None:
                        from huggingface_hub import hf_hub_download

                        self._hf_hub_download = hf_hub_download
                    result = self._hf_hub_download(
                        repo_id=self.repo_id,
                        filename=remote_path,
                        local_dir=temp_dir,
                        repo_type="model",
                        token=self.token,
                    )
                return Path(result)

            downloaded = self._retry(f"download {remote_path}", operation)
            secure_copy(downloaded, destination)
            return destination
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def read_json(self, remote_path: str, *, default: Any = None) -> Any:
        remote_path = _safe_remote_path(remote_path)
        if not self.file_exists(remote_path):
            return default
        local = self._cache_path("json", remote_path)
        self.download(remote_path, local)
        return json.loads(local.read_text(encoding="utf-8"))

    def write_json(self, remote_path: str, value: Any) -> None:
        remote_path = _safe_remote_path(remote_path)
        local = self._cache_path("outgoing", remote_path)
        atomic_write_text(local, json.dumps(value, indent=2, sort_keys=True) + "\n")
        self.upload(local, remote_path)
        cached = self._cache_path("json", remote_path)
        atomic_write_text(cached, local.read_text(encoding="utf-8"))

    def global_metadata(self) -> GlobalMetadata | None:
        try:
            value = self.read_json("global/step_count.json", default=None)
        except HubUnavailable:
            cached = self._cache_path("json", "global", "step_count.json")
            if not cached.exists():
                raise
            value = json.loads(cached.read_text(encoding="utf-8"))
        if value is None:
            # A successful remote lookup that found no metadata must not fall
            # back to a stale local file from an earlier run/repo.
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
        work_dir = ensure_private_dir(work_dir or self.cache_dir / "outgoing")
        remote_model = f"global/step_{int(outer_step):012d}.safetensors"
        local_model = work_dir / f"step_{int(outer_step):012d}.safetensors"
        save_safetensors(state, local_model)
        # Weights must exist before the metadata that advertises them.  A failed
        # metadata upload is safe: the next publication retries and overwrites.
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


HubTransport = HubClient


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


__all__ = [
    "GlobalMetadata",
    "HubClient",
    "HubError",
    "HubPrivacyError",
    "HubTransport",
    "HubUnavailable",
]
