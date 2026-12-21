# Magnitude pruning experiment: Qwen2-0.5B-Instruct Q8_0 (2026-12-21)

Question: if each transformer layer's weights are sorted by `|w|` and the
smallest 10/20/30% are zeroed, what happens to the response and speed for
`What is the capital of America`?

## Setup

- Model: `C:\Users\tarra\SharpMind\Models\qwen2-0_5b-instruct-q8_0.gguf`
  (Qwen2-0.5B-Instruct, 24 layers, hidden 896, FFN 4864, 14 Q heads / 2 KV
  heads, head dim 64, Q8_0 block linears).
- Pruned weight set: the 168 Q8_0 projections in the 24 transformer blocks
  (`q`, `k`, `v`, `o`, `gate`, `up`, `down`), **357,826,560 weights** total.
  Embedding and output head were left untouched.
- Method: raw Q8_0 quant bytes (`q`, per-block `d` f16 scale) are zeroed where
  `|q * d|` is below the threshold for the requested percentage. The dense
  Q8_0 layout and block scales stay in place.
- Scopes:
  - `layer`: one threshold for all 7 projections in a block (closest to
    "sort each layer's weights").
  - `tensor`: one threshold per projection matrix.
  - `row`: each output neuron keeps its own top weights (uniform per-row
    sparsity).
- Response path: `ChatSession` chat template, `Temperature = 0`, `TopK = 40`,
  `TopP = 0.95`, max 32 new tokens.

## Responses

| Scope | Pruned | Actual zeros | Dead output cols | Response |
|---|---:|---:|---:|---|
| none | 0% | 0.81% (2,890,955) | 0 | `The capital of the United States is Washington, D.C.` (12 tokens) |
| layer | 10% | 10.00% | 0 | same exact answer |
| layer | 20% | 20.00% | 0 | same exact answer |
| layer | 30% | 30.00% | 1 | starts correctly, then rambles; with no cap generated 256 tokens of repetitive `It was founded in 1776... French... 1607...` |
| tensor | 10% | 10.00% | 0 | same exact answer |
| tensor | 20% | 20.00% | 0 | same exact answer |
| tensor | 30% | 30.00% | 0 | starts correctly, then wrong continuation (`It was founded as the British Capital of 1776...`) |
| row | 10% | 9.93% | 0 | same exact answer |
| row | 20% | 19.98% | 0 | same exact answer |
| row | 30% | 29.91% | 0 | same exact answer and normal EOS stop (12 tokens) |
| row | 40% | 39.96% | 0 | wrong answer (`The United States is divided into three different states...`) |

### Per-projection effect at layer-wide 30%

The shared layer threshold prunes the projections unevenly because their
weight distributions differ:

| Projection | Final zeros | Dead output cols |
|---|---:|---:|
| `q` | 30.1% | 1 (block 20) |
| `k` | 25.8% | 0 |
| `v` | 33.1% | 0 |
| `o` | 36.0% | 0 |
| `gate` | 26.8% | 0 |
| `up` | 29.9% | 0 |
| `down` | 32.2% | 0 |

There are 304,128 output columns across the 168 matrices. Even at layer-wide
30% only one output column became completely zero, so this threshold does not
reveal whole dead output neurons/pathways at 10-30%. The 0.81% exact zeros
already in the Q8_0 projections are also not concentrated into dead rows.

## Speed

Fixed-length generation timing (`PRUNE_IGNORE_EOS=1`, 32 new tokens, median of
5 runs in one loaded model):

| Setting | Median generation time | Notes |
|---|---:|---|
| none (0%) | 1.676 s | 30 callback tokens observed |
| layer 10% | 1.604 s | 30 tokens |
| layer 20% | 1.630 s | 30 tokens |
| layer 30% | 1.646 s | 32 tokens |
| row 30% | 1.691 s | 30 tokens |

The times are within roughly +/-5% noise; there is **no speedup**. Zeroing
quantized bytes does not skip work: the dense Q8_0 kernels still load every
block byte and execute every multiply. Memory is also unchanged because the
pruned values remain in the dense block layout. A real speed experiment needs
a sparse/compacted per-row representation plus a kernel that skips the pruned
tail (and a per-row activation gather), which is a separate prototype.

## Sparse per-row kernel prototype

A second mode (`scope=sparse`) keeps the source Q8_0 bytes untouched and builds
a per-output-row sparse representation at the first forward:

- For each output row, keep the top `1 - p` weights by `|q * d|`.
- Store each kept weight as `(ushort inputIndex, float value)` = **6 bytes per
  kept weight** (indices are 2 bytes because the largest K is 4864).
- Kernel: parallel over output columns, AVX2 `GatherVector256` for the input
  activation `x[index[t]]` + FMA against the compact float values, with a
  scalar remainder. It handles both decode (`M=1`) and prefill (`M>1`).
- FFN gate+up is a fused `WGated` matrix in SharpMind's layer path, so the
  sparse path reports 144 matrices for the same 357,826,560 weights.

Measured on the same model/prompt:

| Pruned | Response | Kept | Dense block bytes | Sparse bytes | Ratio | Build time | Speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10% | exact same answer | 90.0% | 362.6 MiB | 1843.8 MiB | 5.09x | 8.5 s | 9.47 s for the 12-token response (single warmed run) |
| 20% | exact same answer | 80.0% | 362.6 MiB | 1638.4 MiB | 4.52x | 8.1 s | 10.58 s for the 12-token response |
| 30% | exact same answer | 70.1% | 362.6 MiB | 1434.6 MiB | 3.96x | 6.9 s | 10.09 s for the 12-token response |

Fair fixed-length timing with `PRUNE_IGNORE_EOS=1`, `PRUNE_WARMUP=1`,
`PRUNE_REPS=3`, 32 new tokens:

| Path | Median generation time |
|---|---:|
| dense Q8_0 (0% prune) | 1.880 s |
| sparse per-row Q8_0 (30% prune) | 18.735 s |

The sparse path is **about 10x slower** and uses **~4x the memory** at 30%
pruning. Two factors compound:

1. 6 bytes/kept weight is ~5.65x the dense Q8_0 block cost (1.0625 bytes/weight),
   and indices remain even at 30% zeros; remote memory traffic grows rather
   than shrinks.
2. Every kept weight needs an indexed gather of `x` and a less efficient
   accumulation than the dense block kernels, which read contiguous 34-byte
   blocks and use `vpmaddubsw`-style integer paths.

So a sorted per-row sparse kernel only pays when sparsity is high enough that
`bytes/kept * keptFraction` drops below the dense byte count (roughly >80%
pruning for a 6-byte entry, lower with more compact encodings), and even then
gather overhead must be amortized. At 10-30% pruning, per-row sorted sparsity
is not a speed or memory win.

## Takeaways

- Up to 20% layer-wide magnitude pruning (and 30% uniform per-row pruning)
  left this short answer identical; 30% layer/tensor-wide and 40% per-row
  changed it.
- Uniform per-row pruning was more robust than one threshold per layer or
  tensor, and preserved EOS behavior at 30%.
- No large "doing nothing" whole pathway surfaced from weight magnitudes in
  the 10-30% range; only one dead output neuron appeared at layer-wide 30%.
- The dense-model speed cost is unchanged by zero values; compute savings need
  sparse storage and skipping, not thresholded dense arrays.
- The first per-row sparse kernel prototype is correct at 10/20/30% but ~10x
  slower and ~4x larger in memory at 30%, because per-weight indices and gather
  traffic outweigh the skipped multiplies at moderate sparsity.

## Reproduce

```powershell
# dense per-row zeroing + response
dotnet run --project tools/PruningProbe -c Release -- `
  "C:\Users\tarra\SharpMind\Models\qwen2-0_5b-instruct-q8_0.gguf" 30 row `
  "What is the capital of America" 32

# sparse per-row kernel + response/speed
$env:PRUNE_IGNORE_EOS = '1'; $env:PRUNE_WARMUP = '1'; $env:PRUNE_REPS = '3'
dotnet run --project tools/PruningProbe -c Release -- `
  "C:\Users\tarra\SharpMind\Models\qwen2-0_5b-instruct-q8_0.gguf" 30 sparse `
  "What is the capital of America" 32
```
