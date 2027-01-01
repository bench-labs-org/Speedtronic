import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from speedtronic.cli import main
from speedtronic.config import SpeedtronicConfig

ROOT = Path(__file__).resolve().parents[1]


def test_skill_bundle_is_current_and_links_valid():
    result = subprocess.run(
        [sys.executable, "docs-site/scripts/build_skill.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    links = subprocess.run(
        [sys.executable, "docs-site/scripts/validate_skill_links.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert links.returncode == 0, links.stderr
    assert (ROOT / "src/speedtronic/skill/SKILL.md").is_file()
    assert (ROOT / "src/speedtronic/skill/scripts/validate_config.py").is_file()


def test_cli_skill_install_and_helper_scripts(tmp_path, capsys):
    assert (
        main(
            [
                "skill",
                "install",
                "--target",
                "both",
                "--directory",
                str(tmp_path),
            ]
        )
        == 0
    )
    installed_agents = tmp_path / ".agents/skills/speedtronic"
    installed_claude = tmp_path / ".claude/skills/speedtronic"
    assert (installed_agents / "SKILL.md").is_file()
    assert (installed_claude / "references/getting-started.md").is_file()
    if os.name == "posix":
        assert os.access(installed_agents / "scripts/validate_config.py", os.X_OK)
    assert main(["skill", "install", "--directory", str(tmp_path)]) == 2
    assert main(["skill", "install", "--directory", str(tmp_path), "--force"]) == 0
    assert main(["skill", "path"]) == 0
    assert "skill" in capsys.readouterr().out

    config_path = tmp_path / "tiny.yaml"
    scaffold = subprocess.run(
        [
            sys.executable,
            str(installed_agents / "scripts/scaffold_config.py"),
            "--template",
            "smoke",
            "-o",
            str(config_path),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert scaffold.returncode == 0, scaffold.stderr
    validate = subprocess.run(
        [
            sys.executable,
            str(installed_agents / "scripts/validate_config.py"),
            str(config_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert validate.returncode == 0, validate.stderr
    payload = json.loads(validate.stdout)
    assert payload["ok"] is True
    assert payload["optimizer"] == "adamw"


def test_resume_config_mismatch_warning(tmp_path, capsys):
    from speedtronic.checkpoint import CheckpointManager
    from speedtronic.trainer import Trainer

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, input_ids, labels=None, attention_mask=None):
            return self.value**2

    base = {
        "run": {"max_steps": 1, "device": "cpu", "output_dir": str(tmp_path)},
        "data": {"micro_batch_size": 1, "target_batch_size": 1},
        "precision": {"mode": "fp32"},
    }
    config = SpeedtronicConfig.from_dict(base)
    manager = CheckpointManager(tmp_path / "checkpoints", every_steps=1)
    trainer = Trainer(
        Toy(),
        torch.optim.SGD([torch.nn.Parameter(torch.tensor(0.0))], lr=0.1),
        [{"input_ids": torch.zeros(1, dtype=torch.long)}],
        device="cpu",
        config=config,
        checkpoint_manager=manager,
        max_steps=1,
    )
    # Replace optimizer with one owning the model parameter.
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.1)
    trainer.fit()
    state = manager.load_latest()
    assert state is not None
    changed = dict(base)
    changed["optimizer"] = {"name": "adamw", "lr": 0.5}
    config_two = SpeedtronicConfig.from_dict(changed)
    resumed = Trainer(
        Toy(),
        torch.optim.SGD([torch.nn.Parameter(torch.tensor(0.0))], lr=0.1),
        [{"input_ids": torch.zeros(1, dtype=torch.long)}],
        device="cpu",
        config=config_two,
        checkpoint_manager=manager,
        max_steps=1,
    )
    resumed.optimizer = torch.optim.SGD(resumed.model.parameters(), lr=0.1)
    resumed.resume(state)
    captured = capsys.readouterr()
    assert "resume config differs" in captured.out + captured.err
