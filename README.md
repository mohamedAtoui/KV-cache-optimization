# KV Cache Optimization

Research code for comparing attention architectures and KV-cache compression.
The central experiment asks how compression changes language-model perplexity.

## What the results mean

A recorded Llama-3.2-1B-Instruct run on WikiText-2 reports **+0.04 perplexity**
for Stratigraphic compression and an **estimated 2.2× storage reduction**.
The quality experiment applies quantise/dequantise noise in floating-point
attention; its compression ratio is analytical. It does **not** establish a
2.2× reduction in allocated GPU memory or faster decoding.

| Experiment | Measures | Does not establish |
|---|---|---|
| `python -m kv_bench` | Perplexity under simulated compression; analytical KV bytes | Packed-cache memory savings or decode speed |
| `python -m kv_bench.packed_benchmark` | Actual packed storage, decode time, CUDA peak allocation | Fused low-bit attention performance |
| `AttentionHeads/` | Small MHA, MQA, GQA and MLA model comparisons | Large-model generalisation |

Historical tables, plots, and the post-RoPE quantisation correction are in
[experiment notes](docs/experiment-notes.md) and the [research diary](docs/DIARY.md).
Historical figures have not been re-run as part of the packed-cache benchmark.

## Run locally

Python 3.11 and [uv](https://docs.astral.sh/uv/) are recommended.

```bash
uv sync --locked
uv run pytest

# Offline random-weight model; checks the measurement pipeline, not quality.
uv run python -m kv_bench.packed_benchmark --tiny --output results/tiny.json
```

The packed benchmark stores INT8 or two INT4 values per byte, including scales.
It unpacks before ordinary model attention and repacks afterward. That overhead
is included in decode timing, and transient full-precision buffers count toward
CUDA peak memory. This is a reference implementation, not an optimised kernel.

For a real model and a context-length grid:

```bash
uv run python -m kv_bench.packed_benchmark \
  --models meta-llama/Llama-3.2-1B-Instruct \
  --revision main --contexts 512 2048 --steps 32 --repeats 3 \
  --device cuda --output results/packed.json
```

Model access/downloads require the relevant provider permissions. The output
records resolved model revision, model config, device, software versions,
input hashes, raw per-token times, and measured tensor storage. See
[measurement protocol](docs/packed-benchmark.md) before comparing runs.

## Layout

- `kv_bench/` — quality strategies, packed-cache reference, and report writers.
- `streaming_attention/` — recurrent-state, tiering, and quantisation experiments.
- `AttentionHeads/` — toy attention models and their training notebooks.
- `tests/` — CPU checks; no model download or GPU required.
- `docs/` — methodology, historical results, and design notes.

Package-specific usage: [KV benchmark](kv_bench/README.md),
[attention models](AttentionHeads/README.md).
