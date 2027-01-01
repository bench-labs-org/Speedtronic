from pathlib import Path

import pytest
import torch

from speedtronic.data import TextFileTokenDataset, collate_batch
from speedtronic.precision import resolve_precision


def test_cpu_precision_defaults_to_fp32():
    plan = resolve_precision(
        type("Precision", (), {"mode": "auto", "dtype": None})(), torch.device("cpu")
    )
    assert plan.mode == "fp32"
    assert not plan.use_scaler
    assert plan.fallback_reason is None
    with pytest.warns(RuntimeWarning, match="fell back"):
        explicit_fp16 = resolve_precision(
            type("Precision", (), {"mode": "fp16", "dtype": None})(), torch.device("cpu")
        )
    assert explicit_fp16.mode == "fp32"
    assert explicit_fp16.fallback_reason


def test_streaming_text_dataset_and_tuple_collate(tmp_path: Path):
    path = tmp_path / "train.txt"
    path.write_text("abcdefghijklmnopqrstuvwxyz", encoding="utf-8")
    dataset = TextFileTokenDataset(path, block_size=4, vocab_size=32)
    blocks = list(dataset)
    assert blocks and blocks[0]["input_ids"].shape == (4,)
    batch = collate_batch([(torch.ones(2), torch.zeros(2)), (torch.ones(2), torch.zeros(2))])
    assert isinstance(batch, tuple)
    assert batch[0].shape == (2, 2)


def test_text_dataset_shards_byte_ranges_across_workers(tmp_path: Path, monkeypatch):
    import speedtronic.data as data_module

    path = tmp_path / "lines.txt"
    lines = [f"line-{index:04d}-abcdefghij\n" for index in range(200)]
    path.write_text("".join(lines), encoding="utf-8")
    calls: list[int] = []

    class CountingTokenizer:
        def encode(self, text: str) -> list[int]:
            calls.append(len(text))
            return [ord(char) % 256 for char in text]

    all_tokens: list[int] = []
    for worker_id in range(4):
        monkeypatch.setattr(
            data_module,
            "get_worker_info",
            lambda worker_id=worker_id: type("Info", (), {"id": worker_id, "num_workers": 4})(),
        )
        calls.clear()
        dataset = TextFileTokenDataset(
            path, block_size=8, tokenizer=CountingTokenizer(), vocab_size=256
        )
        blocks = list(dataset)
        assert sum(calls) < len(path.read_text(encoding="utf-8"))
        # Each worker only encodes about a quarter of the file.
        assert sum(calls) >= len(path.read_text(encoding="utf-8")) // 5 - 8
        for block in blocks:
            all_tokens.extend(int(token) for token in block["input_ids"])
            all_tokens.append(int(block["labels"][-1]))
    total_chars = len(lines) * len(lines[0])
    assert total_chars - 4 <= len(all_tokens) <= total_chars


def test_dataloader_uses_seeded_generator_for_workers(tmp_path: Path):
    from itertools import islice
    from types import SimpleNamespace

    from speedtronic.data import build_dataloader

    class SeedDataset(torch.utils.data.IterableDataset):
        def __iter__(self):
            info = torch.utils.data.get_worker_info()
            for index in range(100):
                yield {
                    "input_ids": torch.tensor([index], dtype=torch.long),
                    "labels": torch.tensor([info.seed % 1000003 if info else 0]),
                }

    config = SimpleNamespace(
        micro_batch_size=2,
        block_size=4,
        num_workers=1,
        pin_memory=False,
        shuffle=False,
        drop_last=True,
        seed=11,
    )
    batches_one = list(
        islice(
            build_dataloader(config, dataset=SeedDataset(), vocab_size=8),
            2,
        )
    )
    batches_two = list(
        islice(
            build_dataloader(config, dataset=SeedDataset(), vocab_size=8),
            2,
        )
    )
    for first, second in zip(batches_one, batches_two):
        assert torch.equal(first["labels"], second["labels"])


def test_dataloader_shuffle_is_reproducible():
    from itertools import islice
    from types import SimpleNamespace

    from speedtronic.data import SyntheticTokenDataset, build_dataloader

    config = SimpleNamespace(
        micro_batch_size=2,
        block_size=4,
        num_workers=0,
        pin_memory=False,
        shuffle=True,
        drop_last=True,
        seed=123,
    )
    dataset = SyntheticTokenDataset(num_samples=20, block_size=4, vocab_size=32, seed=5)
    first = list(islice(build_dataloader(config, dataset=dataset, vocab_size=32), 3))
    second = list(islice(build_dataloader(config, dataset=dataset, vocab_size=32), 3))
    for left, right in zip(first, second):
        assert torch.equal(left["input_ids"], right["input_ids"])


def test_bf16_probe_is_cached(monkeypatch):
    import speedtronic.precision as precision

    calls = {"count": 0}
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda: calls.__setitem__("count", calls["count"] + 1) or False,
    )
    precision._cuda_bf16_supported.cache_clear()
    try:
        assert precision._cuda_bf16_supported() is False
        assert precision._cuda_bf16_supported() is False
        assert calls["count"] == 1
    finally:
        precision._cuda_bf16_supported.cache_clear()


def test_iterable_dataset_shuffle_warns():
    class Stream(torch.utils.data.IterableDataset):
        def __iter__(self):
            yield {
                "input_ids": torch.zeros(2, dtype=torch.long),
                "labels": torch.zeros(2, dtype=torch.long),
            }

    from types import SimpleNamespace

    config = SimpleNamespace(
        micro_batch_size=1,
        block_size=2,
        num_workers=0,
        pin_memory=False,
        shuffle=True,
        drop_last=False,
        seed=1,
    )
    with pytest.warns(RuntimeWarning, match="shuffle"):
        from speedtronic.data import build_dataloader

        build_dataloader(config, dataset=Stream(), vocab_size=4)
