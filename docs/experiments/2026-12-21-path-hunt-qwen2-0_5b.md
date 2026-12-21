# Idle-path hunt: Qwen2-0.5B-Instruct Q8_0 (2026-12-21)

Goal: look for whole attention heads, FFN neurons, layers or branches that are
effectively doing nothing while still costing compute and memory.

Model: `C:\Users\tarra\SharpMind\Models\qwen2-0_5b-instruct-q8_0.gguf`
(24 layers, 14 heads / 2 KV heads, hidden 896, FFN width 4864, Q8_0 block
linears).

Calibration sequence (24 tokens unless noted):
`The capital of France is Paris. The capital of Germany is Berlin. The capital of America is Washington, D.C.`

Evaluation sequence: `SharpMind is a managed C# inference engine for GGUF language models. It loads quantized weights and generates text.`

Chat check: `What is the capital of America`.

## 1. Activation census: is anything silent?

`tools/PathHunt rms` captured per-head attention output RMS (before `Wo`) and
per-gated-FFN-neuron activation RMS over the calibration pass.

- Heads: every head is active; the lowest RMS is `L00H08 = 0.0137` and the
  highest `L23H11 = 0.928`. Layer 0 heads are small by design (early residual
  scale ~0.014-0.023), not zero.
- FFN: every one of 4,864 neurons per layer is active. No layer had any neuron
  below 1% of its own median RMS; minima were around 0.0059-0.046 depending on
  layer versus medians 0.05-0.23. There are no dead neurons or dead heads in
  the activation sense.

## 2. Whole-layer removal

`tools/PruningProbe scope=layerscan` skips one layer at a time through
`Transformer.SetSkipLayers`:

- Exact baseline answer retained for single skips: layers **2, 4, 5, 7, 8, 9,
  11, 12, 15, 16, 18**.
- Still answers correctly but with wording/length changes: 3, 6, 10, 13, 17,
  19, 21; some continue without stopping.
- Clearly damaged: layer 0 (punctuation gibberish), layer 1 (apology/wrong
  continuation); rambling/hallucination: 14, 20, 22, 23.
- Skipping multiple mid layers breaks the answer completely: `{10,11,12,13,15}`
  produced `The United States has been in existence for 50 years...`;
  `{7,10,11,12,13,15,18}` rambled; `{2,3,5,6,7,9,10,11,12,13,14,15,18}` produced
  gibberish.

Layer-importance loss analysis over two longer calibration texts (nats/token
next-token CE) puts layer 0 first (~+6.6 to +9.5) and layers 22/23 near the top
(+0.8 to +1.7) as most important. Fall-back candidates are layer 11/12 (-0.017
and -0.007 on one text, but +0.10/+0.12 on the other) and layers 10/13/15/18
(small ~+0.03 to +0.12). None is a consistent no-op; their low effect is
prompt/position-dependent.

## 3. Attention heads

`tools/PathHunt heads` zero-ablated all 336 heads one at a time on the 16-token
calibration sequence:

- Lowest loss deltas were mostly layer-0 heads (`L00H08 -0.171`, `L00H13
  -0.149`, `L00H02 -0.148`, `L01H03 -0.142`, etc.).
- Highest: `L00H04 +1.331`, `L23H00 +0.302`, `L01H11 +0.092`.

Single-head ablations can be masked without changing the simple chat answer
for many heads (`L00H08` removed still gives the exact answer; removing `L00H04`
also still gives the exact answer on chat while it matters for the calibration
loss). But removing groups is not free: masking 12/14 layer-0 heads changed
the answer language (`The capital of America is华盛顿。`), masking 7 layer-1 heads
produced a rambling non-answer, and ranking-based per-layer head drops jump the
loss quickly (drop 1/14 heads/layer gave `+1.97` nats on calibration; 2/14 was
misleadingly `-0.09` but held-out `+0.10`; 3/14 gave `+1.92` and held-out
`+3.62`). No head or head group is a consistently idle pathway.

## 4. FFN neurons: the one real structured redundancy

`tools/PathHunt neurons` disabled the lowest activation-RMS FFN neurons per
layer and compared against the same number of random neurons per layer:

| Disabled per layer | Calibration loss delta (ranked / random) | Held-out loss delta (ranked / random) | Chat response (ranked) |
|---:|---:|---:|---|
| 5% (243) | +0.0142 / +0.2800 | +0.0520 / +0.5478 | not run |
| 10% (486) | +0.0262 / +0.2987 | +0.2862 / +1.2105 | exact baseline |
| 20% (973) | +0.0559 / +3.1310 | +0.9325 / +4.7177 | exact baseline |
| 30% (1459) | +0.0807 / +2.0695 | +1.2967 / +2.2387 | exact baseline |

Ranking by activation magnitude clearly separates weak from active neurons:
random selection at the same count is far worse. The chat answer is robust to
removing 10-30% of the lowest-activation neurons, but held-out loss grows
noticeably by 20-30%, so this is real redundancy rather than free capacity.
Per-neuron removal would also require compacting the gate/up/down matrices
(or retraining) to convert it into actual speed.

`tools/PathHunt blocks` tried the hardware-friendly 32-neuron-block version
(lowest activation energy blocks per layer):

| Disabled blocks/layer | Calibration delta | Held-out delta | Chat |
|---:|---:|---:|---|
| 15/152 (~9.9% neurons) | 0 | +0.4443 | correct + wrong `which is located in the state of Maryland` |
| 30/152 (~19.7%) | +0.2409 | +1.4208 | correct fact then repetitive Washington, D.C. |
| 46/152 (~30.3%) | +0.4750 | +1.5030 | rambling/wrong continuation |

32-neuron granularity is noticeably coarser than per-neuron selection; the
10% block variant preserves the core answer but already adds a false detail.
If structured FFN pruning is pursued, per-neuron compaction with retraining or
a learned importance metric is more promising than fixed 32-block removal.

## Conclusion

- No genuinely silent whole pathway was found: no dead layer, no dead attention
  head, and no dead FFN neuron by activation RMS.
- Many individual layers/heads look removable for one short prompt, but they
  are redundancy rather than no-ops: groups break, and longer-sequence loss
  shows real contributions.
- The strongest structured candidate is **low-activation FFN neurons**: the
  bottom ~10% are nearly neutral on calibration and modest on held-out text
  (+0.29 nats), while random equal-count drops are much worse. This is a path
  to real dense speedups (shrink FFN gate/up/down width) but needs calibration
  on more text, a safer multi-prompt importance score, and retraining or
  careful compaction; it is not zero-cost at 20-30%.

## Reproduce

```powershell
$model = 'C:\Users\tarra\SharpMind\Models\qwen2-0_5b-instruct-q8_0.gguf'
dotnet run --project tools/PathHunt -c Release -- rms $model
dotnet run --project tools/PathHunt -c Release -- neurons $model
dotnet run --project tools/PathHunt -c Release -- blocks $model
dotnet run --project tools/PathHunt -c Release -- headbudget $model
dotnet run --project tools/PathHunt -c Release -- heads $model
dotnet run --project tools/PruningProbe -c Release -- $model 0 layerscan 'What is the capital of America' 32
```
