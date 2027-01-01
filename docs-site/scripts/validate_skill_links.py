#!/usr/bin/env python3
"""Validate Agent Skill size budget and relative Markdown links per file."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / "skills" / "speedtronic"
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")


def main() -> int:
    skill_file = SKILL / "SKILL.md"
    if not skill_file.exists():
        print("skills/speedtronic/SKILL.md is missing", file=sys.stderr)
        return 1
    lines = skill_file.read_text(encoding="utf-8").splitlines()
    if len(lines) > 500:
        print(f"SKILL.md is {len(lines)} lines (budget 500)", file=sys.stderr)
        return 1

    problems: list[str] = []
    checked = 0
    for markdown in sorted(SKILL.rglob("*.md")):
        text = markdown.read_text(encoding="utf-8")
        for raw_target in LINK.findall(text):
            target = raw_target.strip()
            if target.startswith(("<", "http://", "https://", "mailto:", "tel:", "data:", "#")):
                continue
            path_part = target.split("#", 1)[0]
            if not path_part:
                continue
            checked += 1
            resolved = (markdown.parent / path_part).resolve()
            if not resolved.exists():
                problems.append(
                    f"{markdown.relative_to(SKILL)}: missing link target {raw_target!r}"
                )
            elif SKILL.resolve() not in resolved.parents:
                problems.append(
                    f"{markdown.relative_to(SKILL)}: link escapes skill root: {raw_target!r}"
                )
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        print(f"skill link validation failed ({len(problems)} problems)", file=sys.stderr)
        return 1
    print(f"skill validation passed: {len(lines)} SKILL.md lines, {checked} relative links")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
