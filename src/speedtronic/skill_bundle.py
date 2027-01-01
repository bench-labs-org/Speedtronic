"""Install the bundled training-operator Agent Skill into a project."""

from __future__ import annotations

import os
from importlib import resources
from pathlib import Path
from typing import Any

from .config import ConfigError


def _bundled_root() -> Any:
    return resources.files("speedtronic").joinpath("skill")


def skill_path() -> str:
    root = _bundled_root()
    try:
        return str(Path(str(root)).resolve())
    except Exception:
        return str(root)


def _copy_bundle(destination: Path, *, force: bool) -> None:
    if destination.exists() and not force:
        raise ConfigError(f"{destination} already exists; use --force to overwrite")
    root = _bundled_root()
    for item in root.rglob("*"):
        if not item.is_file():
            continue
        relative = item.relative_to(root)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(item.read_bytes())
        if target.suffix == ".py":
            try:
                os.chmod(target, 0o755)
            except OSError:  # pragma: no cover
                pass


def install_skill(*, target: str = "both", directory: str = ".", force: bool = False) -> list[Path]:
    if target not in {"agents", "claude", "both"}:
        raise ConfigError("skill target must be agents, claude, or both")
    base = Path(directory).expanduser().resolve()
    destinations: list[Path] = []
    if target in {"agents", "both"}:
        destinations.append(base / ".agents" / "skills" / "speedtronic")
    if target in {"claude", "both"}:
        destinations.append(base / ".claude" / "skills" / "speedtronic")
    for destination in destinations:
        _copy_bundle(destination, force=force)
    return destinations


def run_skill_command(args: Any) -> int:
    if args.skill_command == "path":
        print(skill_path())
        return 0
    if args.skill_command == "install":
        installed = install_skill(target=args.target, directory=args.directory, force=args.force)
        for path in installed:
            print(f"installed {path}")
        return 0
    raise ConfigError(f"unknown skill command: {args.skill_command}")


__all__ = ["install_skill", "run_skill_command", "skill_path"]
