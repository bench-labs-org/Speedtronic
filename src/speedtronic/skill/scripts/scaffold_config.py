#!/usr/bin/env python3
"""Write a starter Speedtronic configuration template."""

from __future__ import annotations

import argparse
from importlib import resources
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", choices=("smoke", "v2_smoke", "diloco"), default="smoke")
    parser.add_argument(
        "--output", "-o", default=None, help="destination (default: <template>.yaml)"
    )
    parser.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = parser.parse_args()
    destination = Path(args.output or f"{args.template}.yaml")
    if destination.exists() and not args.force:
        print(f"refusing to overwrite {destination}; use --force", file=__import__("sys").stderr)
        return 2
    template = resources.files("speedtronic.templates").joinpath(f"{args.template}.yaml")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(template.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
