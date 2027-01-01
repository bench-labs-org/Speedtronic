"""Small filesystem helpers for private state and exclusive atomic writes."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, BinaryIO, Callable


def ensure_private_dir(path: str | os.PathLike[str]) -> Path:
    """Create a directory (and parents) and restrict it to the owner."""

    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(directory, 0o700)
    except OSError:  # pragma: no cover - platform/permission edge case
        pass
    return directory


def atomic_write_with(path: str | os.PathLike[str], writer: Callable[[BinaryIO], Any]) -> Path:
    """Write through an exclusive private temp file, fsync, then replace."""

    destination = Path(path)
    ensure_private_dir(destination.parent)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.tmp-", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(descriptor, 0o600)
            else:  # pragma: no cover - Windows has no fchmod
                os.chmod(temporary, 0o600)
        except OSError:  # pragma: no cover - platform edge case
            pass
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        try:
            os.chmod(destination, 0o600)
        except OSError:  # pragma: no cover
            pass
        return destination
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)


def atomic_write_bytes(path: str | os.PathLike[str], payload: bytes) -> Path:
    return atomic_write_with(path, lambda handle: handle.write(payload))


def atomic_write_text(path: str | os.PathLike[str], text: str) -> Path:
    return atomic_write_bytes(path, text.encode("utf-8"))


def secure_copy(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> Path:
    """Copy file content atomically with owner-only permissions."""

    source_path = Path(source)
    return atomic_write_with(destination, lambda handle: handle.write(source_path.read_bytes()))


__all__ = [
    "atomic_write_bytes",
    "atomic_write_text",
    "atomic_write_with",
    "ensure_private_dir",
    "secure_copy",
]
