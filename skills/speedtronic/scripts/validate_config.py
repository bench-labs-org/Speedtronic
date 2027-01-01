#!/usr/bin/env python3
"""Validate a Speedtronic YAML/JSON configuration with strict types."""

from __future__ import annotations

import argparse
import json
import sys

from speedtronic.config import ConfigError, SpeedtronicConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", default="-", help="config path or - for stdin")
    parser.add_argument("--json", action="store_true", help="print a JSON summary")
    args = parser.parse_args()
    try:
        if args.config == "-":
            config = SpeedtronicConfig.from_yaml_text(sys.stdin.read(), source="<stdin>")
        else:
            config = SpeedtronicConfig.load(args.config)
    except (ConfigError, OSError, ValueError) as exc:
        print(f"invalid config: {exc}", file=sys.stderr)
        return 2
    summary = {
        "ok": True,
        "name": config.run.name,
        "output_dir": config.run.output_dir,
        "max_steps": config.effective_max_steps,
        "optimizer": config.optimizer.name,
        "distributed": config.distributed.enabled,
        "transport": config.distributed.transport,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"ok: name={summary['name']} max_steps={summary['max_steps']} "
            f"optimizer={summary['optimizer']} output_dir={summary['output_dir']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
