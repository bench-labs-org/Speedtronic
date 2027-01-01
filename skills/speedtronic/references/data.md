# Data

## Data Pipeline API

_Speedtronic tokenizers, synthetic/text/memory-mapped datasets, collators, deterministic workers, and DataLoader construction._
### Source-selection order

`build_dataloader()` selects the first available source in this order:

1. Explicit `dataset=` argument.
2. `data.token_memmap_path` (pre-tokenized memory-mapped token IDs).
3. `data.text_path` (streamed UTF-8 text).
4. A live `Dataset` object stored in `data.dataset` programmatically.
5. Serialized `data.dataset` path (safe `weights_only=True` load).
6. Synthetic data when `data.synthetic=true`.
7. Error when synthetic data is disabled and no source exists.

`data.block_size` and `data.vocab_size` are validated against the model:
block size must not exceed `model.max_seq_len`, and vocabulary size must match
`model.vocab_size`.

### `CharTokenizer`

```python
CharTokenizer(vocab_size: int = 256)
```

UTF-8 byte tokenizer mapping each byte to `byte % vocab_size`. Deterministic and
stream-friendly but not reversible when `vocab_size < 256`.

### `SyntheticTokenDataset`

```python
SyntheticTokenDataset(num_samples=10_000, block_size=128, vocab_size=512, seed=1234)
```

Returns `{"input_ids": tokens[:-1], "labels": tokens[1:]}`. Each index uses a
generator seeded from the dataset seed plus the index, making contents independent
of access order. For small/medium totals (`num_samples * (block_size + 1) <=
1_000_000`) tokens are materialized once at construction for fast repeated
epochs; larger datasets generate per item with the same deterministic sequence.

`DataConfig.num_tokens` is passed as `num_samples` by the runtime.

### `TextFileTokenDataset`

```python
TextFileTokenDataset(path, block_size, tokenizer=None, vocab_size=256)
```

An `IterableDataset` streaming UTF-8 in chunks. Workers shard by byte ranges
(aligned to newline boundaries) and each worker incrementally decodes and
tokenizes only its slice instead of reading the whole file. Blocks contain
`block_size + 1` tokens (one for input/target shift); a final short carry of at
least two tokens is emitted as a padded block.

> **Caution** — Boundary-sensitive tokenizers
>
>
> The stream carries token IDs, not raw text. This is safe for the bundled byte
> tokenizer but can split merges or normalization-sensitive BPE/SentencePiece
> tokens at read boundaries.
>

### `PreTokenizedMemmapDataset`

```python
PreTokenizedMemmapDataset(path, block_size, *, dtype="uint32")
```

Reads a flat pre-tokenized token file via `numpy.memmap` with supported dtypes
`uint16`, `uint32`, `int32`, `int64`. It is map-style with O(1) random access,
supports DataLoader shuffling, shares page cache across workers, and avoids text
tokenization and whole-file loading.

```yaml
data:
  token_memmap_path: /data/tokens.uint32.bin
  token_memmap_dtype: uint32
  block_size: 128
  synthetic: false
```

### `collate_causal(batch)`

Returns stacked `input_ids`/`labels` tensors. When all items share the same
length it uses a direct stack fast path with no padding and no attention mask.
When lengths differ it pads `input_ids` with 0, `labels` with `-100`, and returns
a boolean `attention_mask` marking valid positions.

### `collate_batch(batch)`

| First item | Result |
|---|---|
| `dict` | Delegate to `collate_causal` |
| `tuple` or `list` | Transpose equal-width items; stack equal-shape tensor columns |
| `torch.Tensor` | Stack tensors |
| Other | Return the original list |

Empty batches raise `ValueError`. Tuple/list item widths must match.

### `infinite_batches(loader)`

Repeatedly traverses a loader so global-step training is independent of finite
dataset length. Raises `RuntimeError` if an entire pass yields no batches.

### `build_dataloader(...)`

```python
build_dataloader(
    config,
    *,
    dataset=None,
    tokenizer=None,
    pin_memory_device=False,
    vocab_size=None,
) -> DataLoader
```

- Serialized dataset paths load through `safe_torch_load` (`weights_only=True`)
  and must contain a safe `Dataset` using primitives/tensors only. Pass custom
  Dataset classes programmatically.
- A deterministic `torch.Generator` seeded from `data.seed` is always passed to
  `DataLoader`: it controls map-style shuffling and makes worker base seeds/RNG
  deterministic across runs.
- `num_workers`, `prefetch_factor` (default 2), `pin_memory`, `drop_last`, and
  persistent workers (enabled when workers > 0) are configurable.
- `shuffle` is ignored with a `RuntimeWarning` for `IterableDataset` streams such
  as text files; implement shuffling in the stream or use a memmap/map-style
  dataset.
- `vocab_size` resolves from runtime model vocabulary; config validation rejects
  mismatched explicit `data.vocab_size`.

### Token and sample accounting

Trainer token counts use input tensor shapes (mask sum when `attention_mask` is
present). For explicit pre-tokenized memmaps, tokens are counted directly from
block shape.

### Custom dataset and tokenizer

```python
from speedtronic.data import build_dataloader

loader = build_dataloader(
    config.data,
    dataset=my_dataset,
    tokenizer=my_tokenizer,
    pin_memory_device=False,
    vocab_size=config.model.vocab_size,
)
```

`build_runtime()` does not expose dataset/tokenizer override parameters; inject
custom loaders by constructing `Trainer` directly or using the runtime overrides
in Python.

### Text and memmap configuration examples

```yaml
data:
  text_path: /absolute/path/to/train.txt
  block_size: 128
  micro_batch_size: 2
  target_batch_size: 8
  num_workers: 2
  token_weighted_loss: false
```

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

For trainer-facing contracts, continue with [Runtime and Trainer](training-api.md) and [Custom data](data.md).


---

## Bring Your Own Data

_Configure synthetic, text, serialized, and custom datasets while respecting the built-in collator contract._
Speedtronic supports several data paths, but the built-in collator is intentionally small. Choose the path that matches the model's batch contract.

### Synthetic data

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

### Text file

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

### Custom tokenizer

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

### Injected Dataset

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

### Built-in collator support

`collate_batch()` currently handles:

| Dataset item | Collation |
|---|---|
| Causal dictionary | Pads `input_ids`, `labels`, and `attention_mask` |
| Equal-width tuple/list | Stacks equal-shaped tensor fields |
| Tensor | Stacks into a batch |
| Other | Returns the list unchanged |

For arbitrary dictionaries, build the DataLoader with a custom `collate_fn` and inject the resulting loader into `Trainer`.

### Custom task example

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

### Serialized Dataset

YAML can name an existing file:

```yaml
data:
  synthetic: false
  dataset: /trusted/path/dataset.pt
```

The file loads with `weights_only=True`, so it can contain only safe tensors and primitives. Custom `Dataset` classes require Python pickle and are rejected; pass those as Python objects instead of a YAML path.

### Source-selection order

```text
explicit dataset argument
→ token_memmap_path
→ text_path
→ Dataset object in config.dataset
→ serialized dataset path
→ synthetic fallback
→ error
```

### Workers, prefetch, and pinning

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

### Infinite batching

A finite loader is cycled forever. An entirely empty pass raises:

```text
RuntimeError: data loader produced no batches
```

### Runtime vocabulary behavior

`data.vocab_size` defaults to `model.vocab_size`; an explicit mismatch is
rejected during config validation. `data.block_size` must also be no larger than
`model.max_seq_len`. Keep model and data vocabularies aligned.

### Checkpoint position

The trainer persists cumulative microbatch progress (`data_progress`) and, on
resume, rewinds the seeded DataLoader generator to its initial state and skips
already-consumed microbatches before continuing. This makes deterministic
map-style/shuffled loaders resume at the same next batch. Custom stateful
IterableDatasets must manage their own replay; exact persistent-worker internal
state is not stored.

### Token-weighted accumulation

For padded batches with different valid label counts, set
`data.token_weighted_loss: true` so accumulation weights each microbatch by its
valid non-`-100` token count rather than equally.

### Checklist

- [ ] Dataset returns batches the model accepts.
- [ ] Labels are differentiable-loss compatible.
- [ ] Custom collator handles variable shapes.
- [ ] Iterable datasets shard work across workers or use a memmap.
- [ ] Tokenizer is safe at stream boundaries.
- [ ] Dataset files and checkpoints come from trusted sources.
- [ ] Model/data vocabulary is consistent.

Related: [Data API](data.md), [Custom Model](models.md), and [Checkpoint Resume](checkpoints.md).
