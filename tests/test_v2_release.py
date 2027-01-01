import io
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 test environment
    import tomli as tomllib

import pytest

from speedtronic import SpeedtronicConfig, __version__
from speedtronic.cli import main


def test_version_is_synchronized():
    import json

    root = Path(__file__).resolve().parents[1]
    metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert __version__ == "3.0.0"
    assert "version" in metadata["project"]["dynamic"]
    assert metadata["tool"]["setuptools"]["dynamic"]["version"] == {
        "attr": "speedtronic._version.__version__"
    }
    package = json.loads((root / "docs-site" / "package.json").read_text(encoding="utf-8"))
    lock = json.loads((root / "docs-site" / "package-lock.json").read_text(encoding="utf-8"))
    assert package["version"] == __version__
    assert lock["version"] == __version__
    assert lock["packages"][""]["version"] == __version__


def test_cli_init_writes_bundled_template(tmp_path):
    destination = tmp_path / "smoke.yaml"
    assert main(["init", "--template", "smoke", "--output", str(destination)]) == 0
    assert destination.read_text(encoding="utf-8") == (
        Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"
    ).read_text(encoding="utf-8")
    assert main(["init", "--template", "smoke", "--output", str(destination)]) == 2
    assert main(["init", "--template", "smoke", "--output", str(destination), "--force"]) == 0


def test_cli_version_and_stdin_validation(capsys, monkeypatch):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "3.0.0" in capsys.readouterr().out

    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(
            "run:\n  max_steps: 1\n  output_dir: /tmp/cli-stdin\n"
            "model:\n  vocab_size: 16\n  max_seq_len: 8\n  d_model: 16\n  n_head: 2\n"
            "data:\n  micro_batch_size: 1\n  target_batch_size: 1\n"
        ),
    )
    assert main(["validate", "--config", "-", "--format", "json"]) == 0
    assert '"max_steps": 1' in capsys.readouterr().out


def test_cli_reports_invalid_yaml_without_traceback(tmp_path, capsys):
    path = tmp_path / "bad.yaml"
    path.write_text("model: [broken\n", encoding="utf-8")
    assert main(["validate", "--config", str(path)]) == 2
    err = capsys.readouterr().err
    assert "invalid YAML" in err
    assert "Traceback" not in err


def test_cli_validate_check_and_unknown_key_suggestion(tmp_path, capsys):
    root = Path(__file__).resolve().parents[1]
    assert main(["validate", "--config", str(root / "configs" / "smoke.yaml"), "--check"]) == 0
    assert "preflight ok" in capsys.readouterr().err
    with pytest.raises(ValueError, match="did you mean max_steps"):
        SpeedtronicConfig.from_dict({"run": {"max_step": 1}})


def test_cli_validate_redacts_configured_token(capsys, tmp_path):
    config = tmp_path / "secret.yaml"
    config.write_text(
        "distributed:\n  enabled: false\n  repo_id: org/run\n  token: super-secret\n",
        encoding="utf-8",
    )
    assert main(["validate", "--config", str(config)]) == 0
    output = capsys.readouterr().out
    assert "super-secret" not in output
    assert "<redacted>" in output


@pytest.mark.parametrize(
    "payload",
    [
        {"compile": "false"},
        {"gradient_checkpointing": "false"},
        {"ooo_backprop": "false"},
        {"data": {"shuffle": "false"}},
        {"checkpoint": {"resume": "false"}},
        {"distributed": {"enabled": "false", "repo_id": "org/run"}},
        {"optimizer": {"name": "muon", "muon_plus": "false"}},
    ],
)
def test_quoted_boolean_config_values_are_rejected(payload):
    with pytest.raises(ValueError, match="boolean"):
        SpeedtronicConfig.from_dict(payload)


def test_v2_config_serializes_all_new_sections():
    config = SpeedtronicConfig.from_dict(
        {
            "optimizer": {"name": "muon", "muon_plus": True, "cautious": True},
            "shape_validation": {"alignment": 8},
            "ooo_backprop": True,
            "distributed": {
                "enabled": True,
                "repo_id": "org/run",
                "role": "master",
                "node_id": "master-1",
                "async_delta_upload": True,
            },
        }
    )
    value = config.to_dict()
    assert value["optimizer"]["muon_plus"] is True
    assert value["shape_validation"]["alignment"] == 8
    assert value["ooo_backprop"] is True
    assert value["distributed"]["async_delta_upload"] is True
