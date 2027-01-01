---
id: custom-data
title: Bring Your Own Data
sidebar_label: Custom Data
description: Configure synthetic, text, serialized, and custom datasets while respecting the built-in collator contract.
---

# Bring your own data

Speedtronic supports several data paths, but the built-in collator is intentionally small. Choose the path that matches the model's batch contract.

## Synthetic data

Synthetic data is the default and requires no download:

```yaml
data:
  synthetic: true
  num_tokens: 128
  block_size: 32
  micro_batch_size: 2
  target_batch_size: 8
```

Each sample contains `block_size` input IDs and `block_size` next-token labels. The field `num_tokens` is passed as the sample count in the current implementation.

## Text file

```yaml
data:
  text_path: /absolute/path/to/train.txt
  block_size: 128
  micro_batch_size: 1
  target_batch_size: 8
  num_workers: 0
```

The bundled reader:

- reads UTF-8 incrementally;
- shards byte ranges across DataLoader workers (aligned to newline boundaries),
  so each worker tokenizes only its slice;
- uses a deterministic byte tokenizer by default;
- emits full blocks and one optional short final block;
- pads shorter final samples to the longest sample in a batch.

For large corpora, prefer a pre-tokenized memory-mapped file:

```yaml
data:
  token_memmap_path: /absolute/path/to/tokens.bin
  token_memmap_dtype: uint32
  block_size: 128
  synthetic: false
  shuffle: true
  micro_batch_size: 2
  target_batch_size: 8
```

The file is a flat sequence of integer token IDs (`uint16`, `uint32`, `int32`,
or `int64`). `PreTokenizedMemmapDataset` gives map-style O(1) random access and
supports DataLoader shuffling without text tokenization.

## Custom tokenizer

Programmatic only:

```python
class Tokenizer:
    def encode(self, text: str):
        return my_integer_ids(text)


loader = build_dataloader(
    config.data,
    tokenizer=Tokenizer(),
    vocab_size=config.model.vocab_size,
)
```

A tokenizer should support boundary-safe behavior. The stream carries token IDs
across chunk boundaries rather than re-encoding raw text, which can split
context-sensitive BPE/SentencePiece tokens. Pre-tokenize if that matters.

## Injected Dataset

```python
from torch.utils.data import Dataset

from speedtronic.data import build_dataloader


class MyDataset(Dataset):
    def __len__(self):
        return 1000

    def __getitem__(self, index):
        return {
            "input_ids": input_ids_tensor,
            "labels": labels_tensor,
        }


loader = build_dataloader(
    config.data,
    dataset=MyDataset(),
    vocab_size=config.model.vocab_size,
)
```

An explicit Dataset takes precedence over `text_path` and synthetic fallback.

## Built-in collator support

`collate_batch()` currently handles:

| Dataset item | Collation |
|---|---|
| Causal dictionary | Pads `input_ids`, `labels`, and `attention_mask` |
| Equal-width tuple/list | Stacks equal-shaped tensor fields |
| Tensor | Stacks into a batch |
| Other | Returns the list unchanged |

For arbitrary dictionaries, build the DataLoader with a custom `collate_fn` and inject the resulting loader into `Trainer`.

## Custom task example

```python
from torch.utils.data import DataLoader, Dataset


class PixelDataset(Dataset):
    def __getitem__(self, index):
        return pixels[index], targets[index]


def pixel_collate(items):
    inputs = torch.stack([item[0] for item in items])
    targets = torch.stack([item[1] for item in items])
    return inputs, targets


loader = DataLoader(
    PixelDataset(),
    batch_size=8,
    collate_fn=pixel_collate,
)
```

The model and loss can then be task-specific.

## Serialized Dataset

YAML can name an existing file:

```yaml
data:
  synthetic: false
  dataset: /trusted/path/dataset.pt
```

The file loads with `weights_only=True`, so it can contain only safe tensors and primitives. Custom `Dataset` classes require Python pickle and are rejected; pass those as Python objects instead of a YAML path.

## Source-selection order

```text
explicit dataset argument
→ token_memmap_path
→ text_path
→ Dataset object in config.dataset
→ serialized dataset path
→ synthetic fallback
→ error
```

## Workers, prefetch, and pinning

```yaml
data:
  num_workers: 2
  prefetch_factor: 4
  pin_memory: true
```

When workers are enabled, the loader uses persistent workers and deterministic
worker base seeds via a seeded `torch.Generator`. `shuffle` applies to map-style
datasets (synthetic, memmap, serialized); iterable datasets such as text streams
emit a `RuntimeWarning` and ignore shuffling—implement stream-local shuffling or
use a memmap instead.

## Infinite batching

A finite loader is cycled forever. An entirely empty pass raises:

```text
RuntimeError: data loader produced no batches
```

## Runtime vocabulary behavior

`data.vocab_size` defaults to `model.vocab_size`; an explicit mismatch is
rejected during config validation. `data.block_size` must also be no larger than
`model.max_seq_len`. Keep model and data vocabularies aligned.

## Checkpoint position

The trainer persists cumulative microbatch progress (`data_progress`) and, on
resume, rewinds the seeded DataLoader generator to its initial state and skips
already-consumed microbatches before continuing. This makes deterministic
map-style/shuffled loaders resume at the same next batch. Custom stateful
IterableDatasets must manage their own replay; exact persistent-worker internal
state is not stored.

## Token-weighted accumulation

For padded batches with different valid label counts, set
`data.token_weighted_loss: true` so accumulation weights each microbatch by its
valid non-`-100` token count rather than equally.

## Checklist

- [ ] Dataset returns batches the model accepts.
- [ ] Labels are differentiable-loss compatible.
- [ ] Custom collator handles variable shapes.
- [ ] Iterable datasets shard work across workers or use a memmap.
- [ ] Tokenizer is safe at stream boundaries.
- [ ] Dataset files and checkpoints come from trusted sources.
- [ ] Model/data vocabulary is consistent.

Related: [Data API](../reference/data), [Custom Model](./custom-model), and [Checkpoint Resume](./checkpoint-resume).
