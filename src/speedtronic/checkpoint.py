"""Atomic local checkpoint storage and discovery."""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

import torch


class CheckpointError(RuntimeError):
    pass


def safe_torch_load(path: str | os.PathLike[str], *, map_location: Any = "cpu") -> Any:
    """Load a tensor/primitive checkpoint without executing pickle payloads.

    Speedtronic checkpoints intentionally contain only tensors, primitives,
    and built-in containers.  Any object requiring arbitrary class
    constructors is rejected instead of being trusted.
    """

    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:
        raise CheckpointError(f"safe checkpoint load failed for {path}: {exc}") from exc


def atomic_torch_save(state: dict[str, Any], path: str | os.PathLike[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink(missing_ok=True)


def atomic_json_dump(value: Any, path: str | os.PathLike[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    try:
        temporary.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink(missing_ok=True)


class CheckpointManager:
    """Manage local ``step_<n>.pt`` checkpoints and a latest pointer."""

    def __init__(
        self,
        directory: str | os.PathLike[str],
        *,
        every_steps: int = 500,
        keep_last: int | None = 3,
        enabled: bool = True,
    ) -> None:
        self.directory = Path(directory)
        self.every_steps = int(every_steps)
        self.keep_last = keep_last
        self.enabled = enabled
        if self.every_steps <= 0:
            raise ValueError("every_steps must be positive")
        if self.keep_last is not None and int(self.keep_last) <= 0:
            raise ValueError("keep_last must be positive or None")

    def should_save(self, step: int) -> bool:
        return self.enabled and step > 0 and step % self.every_steps == 0

    def path_for(self, step: int) -> Path:
        return self.directory / f"step_{int(step):012d}.pt"

    def save(self, step: int, state: dict[str, Any]) -> Path:
        path = self.path_for(step)
        atomic_torch_save(state, path)
        atomic_json_dump({"step": int(step), "file": path.name}, self.directory / "latest.json")
        self.prune()
        return path

    def load_latest(self) -> dict[str, Any] | None:
        candidates = list(reversed(self._checkpoint_paths()))
        latest = self.latest_path()
        if latest is not None and latest not in candidates:
            candidates.insert(0, latest)
        if not candidates:
            return None
        last_error: Exception | None = None
        for path in candidates:
            try:
                state = safe_torch_load(path, map_location="cpu")
            except Exception as exc:
                last_error = exc
                continue
            if isinstance(state, dict):
                return state
            last_error = CheckpointError(f"checkpoint {path} does not contain a state dictionary")
        if last_error is not None:
            raise last_error
        return None

    def latest_path(self) -> Path | None:
        candidates = self._checkpoint_paths()
        pointer = self.directory / "latest.json"
        if pointer.exists():
            try:
                value = json.loads(pointer.read_text(encoding="utf-8"))
                filename = str(value["file"])
                if re.fullmatch(r"step_\d+\.pt", filename):
                    candidate = (self.directory / filename).resolve()
                    root = self.directory.resolve()
                    if candidate.parent == root and candidate.is_file():
                        candidates.append(candidate)
            except (OSError, KeyError, ValueError, TypeError):
                pass
        if not candidates:
            return None

        def step_of(path: Path) -> int:
            match = re.fullmatch(r"step_(\d+)\.pt", path.name)
            return int(match.group(1)) if match else -1

        # Prefer the highest valid step even if the pointer is stale.
        return max(candidates, key=lambda path: (step_of(path), str(path)))

    def _checkpoint_paths(self) -> list[Path]:
        if not self.directory.exists():
            return []
        paths = []
        for path in self.directory.glob("step_*.pt"):
            match = re.fullmatch(r"step_(\d+)\.pt", path.name)
            if match:
                paths.append((int(match.group(1)), path))
        return [path for _, path in sorted(paths)]

    def prune(self) -> None:
        if self.keep_last is None:
            return
        paths = self._checkpoint_paths()
        for path in paths[: -self.keep_last]:
            try:
                path.unlink()
            except OSError:
                pass

    def copy_to(self, destination: str | os.PathLike[str]) -> Path:
        source = self.latest_path()
        if source is None:
            raise CheckpointError("no checkpoint is available to copy")
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        return destination


def capture_rng_state() -> dict[str, Any]:
    import random

    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": None,
        "torch": torch.get_rng_state(),
    }
    try:  # NumPy is optional and commonly present in training environments.
        import numpy as np

        name, keys, pos, has_gauss, cached = np.random.get_state()
        state["numpy"] = {
            "name": str(name),
            "keys": [int(value) for value in np.asarray(keys).reshape(-1).tolist()],
            "pos": int(pos),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached),
        }
    except Exception:
        pass
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    import random

    try:
        python_state = state["python"]
        random.setstate(
            (int(python_state[0]), tuple(int(x) for x in python_state[1]), python_state[2])
        )
    except Exception:
        pass
    try:
        torch.set_rng_state(state["torch"])
    except Exception:
        pass
    try:
        import numpy as np

        numpy_state = state.get("numpy")
        if isinstance(numpy_state, dict):
            np.random.set_state(
                (
                    str(numpy_state["name"]),
                    np.asarray(numpy_state["keys"], dtype=np.uint32),
                    int(numpy_state["pos"]),
                    int(numpy_state["has_gauss"]),
                    float(numpy_state["cached_gaussian"]),
                )
            )
    except Exception:
        pass
    try:
        if torch.cuda.is_available() and state.get("cuda") is not None:
            torch.cuda.set_rng_state_all(state["cuda"])
    except Exception:
        pass


__all__ = [
    "CheckpointError",
    "CheckpointManager",
    "atomic_json_dump",
    "atomic_torch_save",
    "capture_rng_state",
    "restore_rng_state",
]
