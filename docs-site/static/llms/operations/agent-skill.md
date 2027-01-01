---
id: agent-skill
title: Training Agent Skill
sidebar_label: Agent Skill
description: Install and use the bundled Speedtronic training-operator Agent Skill and its helper scripts.
---

# Training Agent Skill

Speedtronic ships an [Agent Skill](https://agentskills.io) aimed at agents that
configure, run, monitor, resume, and troubleshoot training jobs. The skill
focuses on operating Speedtronic rather than developing the framework itself.

## Install

The skill is bundled inside the Python package. Install it into the skill
directories used by common coding agents:

```bash
pip install speedtronic
speedtronic skill install --target both
```

This writes `.agents/skills/speedtronic/` and `.claude/skills/speedtronic/` in
the current project. Use `--target agents` or `--target claude` for one
location, `--directory PATH` to install into another project, and `--force` to
overwrite an existing copy. `speedtronic skill path` prints the bundled skill
directory.

From a source checkout you can also install with:

```bash
python docs-site/scripts/build_skill.py
cp -r skills/speedtronic .agents/skills/speedtronic
```

## Contents

`SKILL.md` is the entry point and routes to 16 topic-oriented references
generated from the canonical documentation. The bundled skill also includes
executable helper scripts:

- `scripts/validate_config.py CONFIG` validates strict configuration types and
  prints a compact summary (`--json` is supported).
- `scripts/scaffold_config.py --template smoke -o smoke.yaml` writes a starter
  template without needing the repository's `configs/` directory.

Reference files and the wheel-bundled copy are checked for drift in CI with
`python docs-site/scripts/build_skill.py --check`. Link checks run with:

```bash
python docs-site/scripts/validate_skill_links.py
```

## Updating the skill

References are generated from the Markdown pages listed in
`docs-site/scripts/build_skill.py`; do not edit `references/*.md` or the
bundled `src/speedtronic/skill/` copy by hand. Edit `SKILL.md` or the docs, then
regenerate:

```bash
python docs-site/scripts/build_skill.py
```
