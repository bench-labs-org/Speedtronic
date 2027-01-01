import csv
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from speedtronic.cli import main
from speedtronic.config import SpeedtronicConfig
from speedtronic.integrations import CsvHook
from speedtronic.profiling import MetricLogger
from speedtronic.report import write_run_report
from speedtronic.trainer import Trainer


def _tiny_config(output_dir: Path, *, max_steps: int = 1) -> dict:
    return {
        "run": {"max_steps": max_steps, "device": "cpu", "output_dir": str(output_dir)},
        "model": {
            "vocab_size": 32,
            "max_seq_len": 8,
            "d_model": 16,
            "n_head": 2,
            "n_layer": 1,
        },
        "data": {"micro_batch_size": 1, "target_batch_size": 2, "block_size": 8},
        "precision": {"mode": "fp32"},
    }


def test_cli_plan_doctor_schema_and_set(tmp_path, capsys):
    config_path = tmp_path / "tiny.yaml"
    SpeedtronicConfig.from_dict(_tiny_config(tmp_path / "run")).save(config_path)

    schema_path = tmp_path / "schema.json"
    assert main(["schema", "--output", str(schema_path)]) == 0
    capsys.readouterr()
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["title"] == "SpeedtronicConfig"
    assert schema["properties"]["optimizer"]["$ref"].endswith("/OptimizerConfig")
    assert "DistributedConfig" in schema["$defs"]

    assert main(["plan", "--config", str(config_path), "--format", "json"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["ok"] is True
    assert "_lines" not in plan
    assert plan["optimizer"]["optimizer"] == "adamw"
    assert plan["estimates"]["parameters"] > 0
    assert plan["estimates"]["planned_tokens"] > 0
    capsys.readouterr()

    assert main(["plan", "--config", str(config_path)]) == 0
    text = capsys.readouterr().out
    assert "plan ok:" in text and "estimates:" in text
    capsys.readouterr()

    assert main(["doctor", "--format", "json"]) == 0
    doctor = json.loads(capsys.readouterr().out)
    assert doctor["ok"] is True
    assert doctor["torch"]
    capsys.readouterr()

    assert (
        main(
            [
                "validate",
                "--config",
                str(config_path),
                "--set",
                "optimizer.name=muon",
                "--set",
                "run.name=override",
                "--format",
                "json",
            ]
        )
        == 0
    )
    validated = json.loads(capsys.readouterr().out)
    assert validated["optimizer"]["name"] == "muon"
    assert validated["run"]["name"] == "override"
    assert main(["validate", "--config", str(config_path), "--set", "run.max_steps=0"]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_train_writes_summary_manifest_and_report(tmp_path, capsys):
    config_path = tmp_path / "tiny.yaml"
    SpeedtronicConfig.from_dict(_tiny_config(tmp_path / "run")).save(config_path)
    summary_path = tmp_path / "summary.json"
    assert (
        main(
            [
                "train",
                "--config",
                str(config_path),
                "--device",
                "cpu",
                "--max-steps",
                "1",
                "--quiet",
                "--log-every",
                "1",
                "--summary-json",
                str(summary_path),
                "--csv-log",
                "events.csv",
            ]
        )
        == 0
    )
    output = capsys.readouterr()
    assert "completed steps=1" in output.out
    assert "artifacts:" in output.out
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["steps"] == 1
    assert Path(summary["run_manifest"]).is_file()
    assert Path(summary["report"]).is_file()
    assert (tmp_path / "run" / "events.csv").is_file()
    manifest = json.loads(Path(summary["run_manifest"]).read_text(encoding="utf-8"))
    assert manifest["package_version"] == "3.0.0"
    assert manifest["device"] == "cpu"
    report = Path(summary["report"]).read_text(encoding="utf-8")
    assert "Speedtronic run report" in report
    assert 'role="img"' in report
    assert 'href="http' not in report and 'src="http' not in report
    # quiet suppresses per-step console output but not files.
    assert "train_step" not in output.out


def test_cli_bench_reports_paired_runs(tmp_path, capsys):
    config_a = tmp_path / "a.yaml"
    config_b = tmp_path / "b.yaml"
    SpeedtronicConfig.from_dict(_tiny_config(tmp_path / "run-a")).save(config_a)
    data = _tiny_config(tmp_path / "run-b")
    data["optimizer"] = {"name": "adamw", "lr": 0.001}
    SpeedtronicConfig.from_dict(data).save(config_b)
    output_path = tmp_path / "bench.json"
    assert (
        main(
            [
                "bench",
                "--config-a",
                str(config_a),
                "--config-b",
                str(config_b),
                "--steps",
                "1",
                "--seeds",
                "1,2",
                "--output",
                str(output_path),
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "bench A:" in printed and "bench B:" in printed and "note:" in printed
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert len(report["runs_a"]) == 2 and len(report["runs_b"]) == 2
    assert report["summary"]["speedup_b_over_a"] is not None
    assert report["summary"]["mfu"] if "mfu" in report["summary"] else True


def test_cli_checkpoint_list_and_inspect(tmp_path, capsys):
    from speedtronic.checkpoint import CheckpointManager

    manager = CheckpointManager(tmp_path / "checkpoints", every_steps=1)
    path = manager.save(3, {"step": 3, "model": {}, "config": {"run": {"name": "x"}}})
    assert main(["checkpoint", "list", "--directory", str(tmp_path / "checkpoints")]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed[0]["step"] == 3
    assert main(["checkpoint", "inspect", str(path)]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["step"] == 3
    assert "model" in inspected["keys"]


def test_csv_hook_and_hook_lifecycle(tmp_path):
    path = tmp_path / "events.csv"
    hook = CsvHook(path)
    closed = {"count": 0}

    class Closable:
        def on_event(self, event, payload):
            return None

        def close(self):
            closed["count"] += 1

    logger = MetricLogger(hooks=[hook, Closable()])
    logger.emit("train_end", {"steps": 1, "loss": 0.5})
    logger.close()
    logger.close()
    assert closed["count"] == 1
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["event"] == "train_end"
    assert '"steps": 1' in rows[0]["payload_json"]


def test_runtime_builds_configured_csv_hook(tmp_path):
    from speedtronic.runtime import build_runtime

    data = _tiny_config(tmp_path / "run")
    data["logging"] = {"csv_file": "events.csv", "run_report": False}
    config = SpeedtronicConfig.from_dict(data)
    trainer, _ = build_runtime(config)
    result = trainer.fit()
    assert result.steps == 1
    csv_path = tmp_path / "run" / "events.csv"
    assert csv_path.is_file()
    assert "train_step" in csv_path.read_text(encoding="utf-8")


def test_run_report_html_and_manifest(tmp_path):
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.value = nn.Parameter(torch.tensor(0.0))

        def forward(self, input_ids, labels=None, attention_mask=None):
            return (self.value - 1.0) ** 2

    config = SpeedtronicConfig.from_dict(_tiny_config(tmp_path / "run", max_steps=2))
    model = Toy()
    trainer = Trainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        [{"input_ids": torch.zeros(1, dtype=torch.long)} for _ in range(4)],
        device="cpu",
        config=config,
        max_steps=2,
    )
    result = trainer.fit()
    assert result.forward_time_s >= 0
    paths = write_run_report(tmp_path / "run", config, trainer, result, checkpoint_path="ckpt.pt")
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert manifest["steps"] == 2
    assert manifest["checkpoint"] == "ckpt.pt"
    html = paths["report"].read_text(encoding="utf-8")
    assert "recent steps" in html.lower() or "Recent steps" in html
    assert 'href="http' not in html and 'src="http' not in html


def test_precision_fallback_is_reported_in_plan(tmp_path, capsys):
    data = _tiny_config(tmp_path / "run")
    data["precision"] = {"mode": "fp16"}
    config_path = tmp_path / "tiny.yaml"
    SpeedtronicConfig.from_dict(data).save(config_path)
    assert main(["plan", "--config", str(config_path), "--format", "json"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["precision"] == "fp32"
    assert any("fall back" in warning for warning in plan["warnings"])


def test_pre_tokenized_memmap_dataset_and_config(tmp_path):
    import numpy as np

    from speedtronic.data import PreTokenizedMemmapDataset, build_dataloader

    tokens = np.arange(32, dtype=np.uint16)
    path = tmp_path / "tokens.bin"
    tokens.tofile(path)
    dataset = PreTokenizedMemmapDataset(path, block_size=3, dtype="uint16")
    assert len(dataset) == 8
    item = dataset[2]
    assert item["input_ids"].tolist() == [8, 9, 10]
    assert item["labels"].tolist() == [9, 10, 11]
    with pytest.raises(IndexError):
        dataset[99]

    config = SpeedtronicConfig.from_dict(
        {
            "data": {
                "micro_batch_size": 2,
                "target_batch_size": 2,
                "block_size": 3,
                "token_memmap_path": str(path),
                "token_memmap_dtype": "uint16",
                "synthetic": False,
            }
        }
    )
    loader = build_dataloader(config.data, vocab_size=32)
    batch = next(iter(loader))
    assert batch["input_ids"].shape == (2, 3)


def test_batched_newton_schulz_and_multi_matrix_muon():
    from speedtronic.optimizers import Muon, newton_schulz, post_polar_normalize

    torch.manual_seed(1)
    matrices = torch.randn(3, 4, 5)
    stacked = newton_schulz(matrices, steps=3)
    for index in range(3):
        assert torch.allclose(stacked[index], newton_schulz(matrices[index], steps=3), atol=1e-5)
    normalized = post_polar_normalize(matrices)
    assert torch.allclose(normalized.square().sum(dim=-2).sqrt(), torch.ones(3, 5), atol=1e-4)

    params = [nn.Parameter(torch.randn(4, 4)) for _ in range(2)]
    optimizer = Muon(params, lr=0.05, ns_steps=2)
    for parameter in params:
        parameter.grad = torch.randn_like(parameter)
    before = [parameter.detach().clone() for parameter in params]
    optimizer.step()
    assert all(not torch.equal(old, new) for old, new in zip(before, params))
