# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.1.6.0] - 2026-12-29

### Added

- **Continuous batching for hybrid/recurrent models** - `BatchedGenerator`
  no longer rejects recurrent or short-conv layers. It allocates per-row
  `DeltaNetCache` / `ShortConvCache` state alongside attention KV caches;
  `DeltaNetCache` and `ShortConvCache` now track per-row lengths and implement
  `AdvanceRow`, `MoveRow`, and `ClearRow` (snapshots require uniform lengths),
  while `DeltaNetLayer` and `ShortConvLayer` map `KVCacheRowView` rows into
  per-row state and the short-conv kernels accept a row map. Prompt lookup and
  MTP drafting stay disabled when a non-truncatable cache is present. This
  makes Qwen3.5 hybrid and LFM2 short-conv models usable through the default
  batched server paths; verified by synthetic hybrid/short-conv batching
  tests against `StandardGenerator` and a `Qwen3.5-0.8B` batchbench run. The
  batcher also budgets `ComputeMaxCacheLength` for `MaxBatch` rows when
  `MaxSeqLen` is unset, matching the server's pre-divided per-row budget.
- **Opt-in f16 KV cache** - `F16KVCache` stores keys and values as IEEE-754
  half precision with the float cache's `[batch, kvHead, position, headDim]`
  layout, ragged-row operations for `BatchedGenerator`, and a dedicated snapshot
  tag. `AttentionLayer` widens each shared KV head into float scratch once (so
  GQA groups and prefill rows reuse one conversion) and runs the existing float
  flash-attention kernels; `F16KVCacherBuilder` is exposed through
  `CacheStrategy.F16`, `HostedKvCache.F16` (`--kv-cache f16`), and
  `GgufSmokeProbe` (`genbench` `standard+f16`, `bench ... f16kv`). f32 remains
  the default: on the 4-thread 2200U host, decode was ~14% faster than f32 on
  Llama-3.2-1B Q8_0 but slightly slower on Qwen2-0.5B Q8_0 and
  Qwen2.5-3B Q4_K_M, and f16 rounding can flip greedy output at logit ties.
- **Server/API prompt-lookup drafting** - `SharpMindServerOptions.PromptLookupDraft`
  (`--prompt-lookup`, `--prompt-lookup-draft <n>`, 1-16, default 6 when enabled)
  and the per-request `prompt_lookup` / `prompt_lookup_draft` extensions now
  propagate to `/v1/completions`, batched `/v1/chat/completions`, and
  non-batched chat sessions. `BatchedGenerator` now supports prompt-lookup
  drafting per row: enabled rows propose their own draft lengths, rows with
  lookup off or nothing to propose still decode one token in the same
  `[count, 1+maxDrafts]` verification forward, and each row truncates its
  unverified/padded cache columns after accepting the verified prefix. Output
  stays identical to drafting off, `BatchedSequence.PromptLookupStats` reports
  per-sequence forwards/drafted/accepted counts, and the server default remains
  off.

### Changed

- **CPU decode: fused Q/K/V wide projection and low-allocation parallel dispatch** -
  `AttentionLayer` now runs the attention input's Q/K/V projections in one fused
  wide matmul (`FusedQkvWide`), quantizing the activation row once and issuing
  one parallel dispatch across the three layouts (Q8_0, Q4_K, Q6_K and
  WideByte) instead of three separate calls. Decode-hot wide matmuls and the
  generic `DecodeParallel` path now use a small persistent worker pool
  (`ParallelWork`) instead of allocating `Parallel.For` state per projection.
  On Qwen2-0.5B Q8_0, `GgufSmokeProbe` decode allocation fell from ~386 KB/token
  to ~95 KB/token (gen0 collections 12 -> 3 per 64 tokens) and the `stages`
  matmul call count fell from 144 to 96 per token, with identical greedy output.
  GPU paths are unchanged.
- **Adaptive prefill chunking** - `Prefill.ForwardLastLogitsChunked` now resolves
  its chunk length from the model's per-token workspace estimate and the
  workspace's actual capacity (75% safety budget, capped at 128 tokens) instead
  of a fixed 64. `BatchedGeneratorOptions.MaxChunkLength` defaults to 0 (adaptive;
  a positive value remains an upper cap) and the batcher uses the same resolver.
  Small and medium models prefill longer prompts in fewer chunks; non-contiguous
  KV caches keep the conservative 64-token cap, and tight/custom workspaces
  resolve smaller chunks rather than overflowing.
- **DeltaNetLayer reuses per-token scratch** - Qwen3.5's hybrid Gated DeltaNet
  layers allocated a fresh conv row (`2 * SsmKeyDim + SsmValueDim` floats), a
  residual row and an output tensor on every decode step. The two scratch rows
  are now per-layer buffers and the output is rented from the workspace. On
  `Qwen3.5-2B-Q4_K_M`, decode allocation fell from ~588 KB/token to ~105 KB/token
  (gen0 collections 10 -> 1 per 32 tokens), with identical greedy output.
- **DeltaNet QKV+gate fusion** - `DeltaNetLayer` now runs its `attn_qkv` and
  `attn_gate` projections through a shared `FusedWidePair` dispatch even when
  their quant layouts differ (e.g. Q6_K qkv with Q4_K gate), quantizing the shared
  input per layout and using one parallel dispatch. On `Qwen3.5-2B-Q4_K_M`, the
  `stages` matmul count fell from 154 to 136 calls/token (one saved per recurrent
  layer) and decode allocation dropped to ~90 KB/token with unchanged greedy output.
- **Configurable CPU thread budget** - `ParallelWork.MaxThreads` (or the
  `SHARPMIND_THREADS` environment variable) caps compute threads from 1 to
  `Environment.ProcessorCount` without recreating the worker pool; chunk heuristics
  and attention parallelism use the same budget, and concurrent fallback calls pass
  it to `ParallelOptions`. Useful when inference shares a host with training.
- **WideByte AVX2 activation quantization** - `WideByteWeights.QuantizeRow`
  now uses the same AVX2 abs/max/convert/pack path as Q8_0/Q4_K/Q6_K (with a
  scalar fallback), and small standalone WideByte matmuls keep their scratch on
  the stack instead of renting `ArrayPool`. Helps Q4_0, Q2_K, Q3_K and IQ-format
  models; the `Q8_0WideWeights.UsePairKernelForLargeOutput` diagnostic A/B knob
  was measured slower on the Q8_0 vocabulary head and stays off by default.
- **DeltaNet recurrence profiling** - `DecodeStage.DeltaNet` now separates the
  Gated DeltaNet conv/state/gating recurrence from its projections in
  `DecodeProfiler`/`GgufSmokeProbe stages`. On `Qwen3.5-2B Q4_K_M` the
  recurrence measured ~6.6% of decode (~21 ms/token), with matmuls still ~61%;
  parallelising the 16 value heads gave no measurable gain and was not kept.

### Fixed

- **Training loop safety** - `TrainLoop` rejects a non-finite loss or gradient
  norm before the optimizer can persist NaN into the weights, logs failed
  validation callbacks and best-checkpoint saves instead of swallowing them,
  computes the gradient norm through the selected `TrainingOps` SIMD/scalar
  kernels even when clipping is off, and keeps a cancelled partial accumulation
  window out of the committed data cursor so resume replays it.
- **Strict checkpoint and optimizer loading** - `Checkpoint.Load` and warm
  restart now reject checkpoints that omit any model parameter, and
  `AdamW.LoadState` reads the moment tensors with `ReadExactly` so a truncated
  `optimizer.bin` fails with `InvalidDataException` instead of loading partial
  state.

## [1.1.5.0] - 2026-12-23

### Added

- **Full from-scratch pretraining in the GPU engine (#92)** - `GpuBackpropEngine`
  now trains every parameter of a dense RMSNorm + RoPE/NoPE + gated-FFN model,
  not just LoRA adapters: base weight/bias gradients on `GpuLinear`, trainable
  RMSNorm weights and gradients (blocks and final norm), tied embedding/head
  weight gradients and embedding scatter-add, with new `SumRows`,
  `EmbeddingGradScatter` and `RmsNormWeightGrad` kernels. The plugin's
  LoRA-only validation gate is removed. Full-model forward/backward parity
  against the CPU engine is covered for both SwiGLU and GeGLU, and all 250 GPU
  tests pass on the OpenCL test device. Also fixed the tiled GEMM's stream
  handoff on OpenCL/AMD gfx902 (a following kernel writing a separate buffer
  could read stale GEMM output; the tiled path now finishes the stream around
  the launch, cuBLAS stays asynchronous).

### Fixed

- **BPE trainer scaling and duplicate-merge handling (#91)** - `BpeTrainer`
  keeps incremental pair counts, an inverted pair-to-words index and a lazy
  priority queue instead of rescanning every unique word on every merge, and
  applies only the touched words; `AnalyseAsync` shares the same engine.
  `RunBpe` now loops on actual `vocab.Size` and resolves a pair whose merged
  token already exists without adding a duplicate token or burning a target
  slot (matching `GrowAsync`). The Razor pilot corpus (54 MB, 22,955 docs)
  trains to the 16,384-token vocabulary in 42.3 s on the Ryzen 3 2200U laptop
  (previously timed out at >30 min), and parity with a brute-force reference is
  covered on small corpora.

## [1.1.4.0] - 2026-12-19

### Added

- **Looped transformers (Ouro and Nanbeige)** - `ModelConfig.NumLoops` /
  `SkipLoopFinalNorm` unroll the physical decoder stack across `{arch}.num_loops`
  repetitions while sharing every physical block's weights and giving each
  loop/layer pair its own KV-cache slot. Ouro's post-attention and post-FFN
  sandwich norms map onto the existing post-norm blocks; both architectures
  apply the shared final norm between loops, and Nanbeige's
  `skip_loop_final_norm` suppresses the intermediate norm. All runtime cache
  allocations (standard, batched, Medusa, server sessions and warm-up) size by
  `NumLogicalLayers`. The decoder rewinds workspace scratch after each logical
  layer and the generators/server warm-up size the workspace for one layer, so
  looped models no longer multiply workspace memory by the loop count (Ouro's
  workspace is ~100 MB instead of 2.5 GB and no longer trips the
  `BigWorkspace` > `int.MaxValue` guard). Verified against llama.cpp (patched
  Ouro build and upstream Nanbeige support) on `Ouro-1.4B-Q4_K_M`
  (`ouro.num_loops=4`, argmax identical, mean logit delta `0.11`) and
  `Nanbeige4.2-3B-Q4_K_M` (`num_loops=2`, argmax identical, mean delta `0.17`,
  expected Q4_K activation-quantization difference); both now generate text
  through `StandardGenerator` in the production CPU path. Streaming weight
  loading, GPU inference and training reject looped models with a clear
  message.

- **SenseNova-Loop (`sensenova_loop`)** - Added CPU inference support for
  SenseNova-Loop's partial loop schedule, two-stream mHC residual routing, and
  fused Qwen3.5 Gated DeltaNet tensors. `ModelConfig` gains `LoopStart` /
  `LoopEnd` plus mHC settings; logical slots execute physical layers
  `0..LoopStart-1`, the interval `[LoopStart, LoopEnd)` `NumLoops` times, then
  the post-loop layers, while `MapStoredLayerIndexToPhysical` maps the GGUF's
  execution-slot post-loop names (`blk.52..55` on the 9B model) to physical
  blocks 28-31. On `SenseNova-Loop-9B-Q4_K_M.gguf` this yields 32 stored layers
  and 56 executions (42 DeltaNet + 14 full-attention cache slots), with the
  release file's `attn_qkv_gate` and `ssm_beta_alpha` split into the existing
  QKV/gate and beta/alpha weights. `MhcRouter` / `MhcTransformerBlock` implement
  the FP32 residual-stream routers, sigmoid pre/post branch gates, log-space
  Sinkhorn stream mixing and enter/leave stream expansion/reduction; the
  optional MTP block is ignored for looped trunk inference (`NextnPredictLayers`
  stays 0) because looped MTP remains unsupported. GGUF GPU/streaming/training
  restrictions and Studio handoff docs were updated; SMM -> GGUF export now
  refuses partial-loop/mHC configs instead of writing an invalid file.
  Validated by metadata/schedule/loader/mHC unit tests and a real
  `StandardGenerator` smoke on `SenseNova-Loop-9B-Q4_K_M.gguf`
  (`resident` Full load): the model loaded 32 physical layers, ran all
  56 executions, and generated coherent text for the raw continuation prompt.

- **Looped GGUF-to-SMM conversion verified** - Direct `GgufToSmmConverter`
  conversion was validated on real `Ouro-1.4B-Q4_K_M.gguf`,
  `Nanbeige4.2-3B-Q4_K_M.gguf` and `SenseNova-Loop-9B-Q4_K_M.gguf`. The
  resulting `.smm` files preserve architecture/loop/mHC configuration, tokenizer
  JSON, tensor index and prompt logits bit-for-bit against the source GGUFs
  (max abs logit diff `0`) and generate identical greedy tokens. Whole-stack
  Ouro/Nanbeige also round-trip `GGUF -> SMM -> GGUF` with exact logit parity;
  SenseNova-Loop's partial-loop/mHC `SMM -> GGUF` export remains explicitly
  refused, so keep its source GGUF for export. Covered by
  `LoopedSmmConversionTests` (direct GGUF->SMM, whole-stack round-trip and
  SenseNova metadata/guard) plus real-model smoke.

- **GPU device kernels for 1-bit/ternary formats** - Added on-device
  `DequantMatmul1Bit`/`DequantGather1Bit` kernels covering `Q1_0`, `Q2_0`,
  `PTQ1_0`, `IQ1_S`, `IQ1_M`, `TQ1_0` and `TQ2_0`. The kernels reproduce the
  CPU scalar block layouts (per-output-row block addressing with padded tail
  support; the signed IQ1_S codebook is uploaded once as a device table and
  shared by IQ1_S/IQ1_M) and include `GpuInferenceEngine.SupportedDtypes` so
  non-looped low-bit models stay on the GPU instead of falling back per tensor
  to the host path. Added GPU parity tests for matmul against
  `VecDot*_Scalar`, gather against the CPU `Read*_Scalar` decoders, and
  fallback reporting; remaining host-routed examples are `IQ4_NL`/`Q8_1`.
  Looped models remain CPU-only as before.

- **Practical IQ quantization encoders** - `TensorQuantizer` can now encode
  `IQ4_NL`, `IQ4_XS`, `IQ3_S` and `IQ3_XXS` in addition to F16/F32, Q4_0/Q8_0
  and the K-quants (`Q2_K..Q8_K`), so `SmmQuantizer`, `GgufQuantizer`,
  `SmmWriter` and QAT export can write practical low-bit sizes without dropping
  to experimental 1-bit. IQ4 blocks use the 16-entry `iq4nl` lattice with a
  least-squares scale and nearest-code refinement; IQ3 blocks use a
  precomputed nearest-grid lookup over the canonical 4-value grids, sign
  planes, and coordinate descent on the shared sub-block scale. Encoded bytes
  are layout-compatible with the existing scalar/AVX2/FMA/GPU decode paths.
  Uniform-weight round-trip RMS error: 6.6% IQ4_NL, 7.0% IQ4_XS, 12.1% IQ3_S,
  18.1% IQ3_XXS (Q4_K/Q3_K/Q2_K encoders measured 12%/25%/35% under the same
  style of test). `GgufSmokeProbe quantize` accepts
  `iq4nl`/`iq4xs`/`iq3s`/`iq3xxs`, and the CUI model quantizer exposes the
  same targets. Validated by quantizing `Tiny-LLM.Q8_0.gguf` to all four
  formats: every emitted tensor decodes bit-exact (`maxAbs=0`) against
  `ggml`'s `to_float` and scalar/AVX2/FMA vec-dot, and all four files load and
  generate in SharpMind. 1-bit/ternary and IQ2 formats remain decode-only.

- **Sub-1-bit and ternary quantization kernels** - Q1_0 now follows the
  canonical 128-element sign block (`d[2]+qs[16]=18B`), and Q2_0 (`d[2]+qs[16]=18B`,
  64 elements) and PTQ1_0 (`qs[24]+qh[2]+d[2]=28B`, 128 elements, group-128
  ternary) are supported by the GGUF type map, loader, row-size accounting,
  scalar decoders and AVX2/FMA vec-dot/matmul kernels. Fixed the IQ1_M, TQ1_0
  and TQ2_0 block decoders to the canonical ggml layouts (IQ1_M's 8-byte scale
  word and per-subblock scales/deltas, TQ1_0's wrapped base-3 digits, TQ2_0's
  trailing scale); all 1-bit/ternary decoders now match `ggml_get_type_traits`
  bit-for-bit and their AVX2/FMA kernels match decoded float dot products.
  Verified on real Unsloth UD-IQ1_S/IQ1_M and Qwen3.5-Q1_0 GGUFs: every tensor
  of the UD-IQ1_S file decodes bit-for-bit against `ggml`, Qwen3.5-Q1_0 greedy
  tokens match llama.cpp, and the low-bit files load and generate through
  `StandardGenerator`. Chat-templated smoke tests show Qwen3 UD-IQ3_XXS answers
  coherently (`The capital of France is **Paris**.`), while UD-IQ1_S/IQ1_M and
  Qwen3.5-Q1_0 produce garbled text at 1-bit (Q1_0 and IQ1 are read-only
  experimental quality); isolated
  `M=1` matmul improves ~7.8x (Q1_0), ~3.7x (Q2_0), ~1.5x
  (IQ1_S/IQ1_M/TQ2_0/PTQ1_0) and ~1.3x (TQ1_0) over scalar.

- **GPU accuracy harness and model-scale kernel tests** - `tools/GpuAccuracy`
  compares CPU and GPU logits on real GGUFs in separate processes, with
  `device`, `dtypes`, `cpu` and `gpu` modes, binary logits and JSON reports;
  `GpuDevice` gains `SHARPMIND_GPU_NO_CUBLAS` (force the tiled GEMM) and
  `SHARPMIND_GPU_BACKEND` (force OpenCL) diagnostics. On a CUDA A16,
  Qwen2.5-0.5B Q8_0/Q5_0/Q6_K/Q4_K_M and Llama-3.2-1B Q8_0 matched the exact CPU
  kernels (top-1 identical, max logit difference around `1e-4`) with cuBLAS and
  the tiled GEMM; model-scale Q8_0/Q5_0/K-quant tests cover K=896 and N up to
  151936. The CPU wide repacks remain the faster approximate path.

- **Host-supplied tool secrets** - `[ToolSecret("vault.key")]` on a tool's
  `string`/`string?` parameter hides it from the model schema and resolves it at
  call time through `IAgentBuilder.ToolSecretResolver`. No resolver means the
  declared default or `null`; the value never appears in the tool definition,
  prompt, arguments or logs. A model-supplied value for the parameter is
  ignored, a non-nullable secret without a default gets a registration warning,
  and a non-string or keyless annotation rejects the tool.

- **Unified speech facade** - `SharpMind.Model.Speech` adds `SpeechModel`
  with `Inspect`/`Open`, capability discovery (kind, sample rate, languages,
  streaming, word timestamps, language detection, bias context, voices),
  `AsrOptions` and `TranscriptionResult` (text, words, segments, resolved
  language, no-speech). It routes conformer ASR, LFM3-Audio ASR,
  Qwen3-ASR, ZONOS3 and LFM3-Audio TTS through one type while every existing
  `string` API keeps its signature. `IAsrRuntime` gains
  `TranscriptionResult` overloads (taking `AsrOptions`, since C# cannot overload
  on return type), with default implementations and overrides in the conformer,
  LFM3-Audio and Qwen3-ASR runtimes.

- **Silero VAD v6.2** - `SileroVad` runs the checkpoint straight from its 1.2 MB
  GGUF: the STFT basis, four stride-2 conv blocks, the 128-wide LSTM cell and
  the sigmoid head produce one speech probability per 32 ms frame.
  `VadOptions`/`VadSegment` and `DetectSpeech` expose padded, de-noised runs.
  The structured transcription path trims leading/trailing silence, decodes only
  windows that overlap speech, and returns an empty speechless result for a
  silent clip. Streaming sessions gate their decoder on silence and reset the
  RNNT predictor after two seconds without speech so a pause cannot seed
  hallucinated words. On by default (`AsrOptions.Vad`, `AsrStreamingSession.VadEnabled`);
  set it false to reproduce the previous batch output exactly.

- **Parakeet CTC-only checkpoints** - the conformer runtime now loads pure CTC
  heads (`stt.parakeet.head_kind=ctc`, `head.ctc.weight`/`head.ctc.bias`) with
  no predictor or joint network, picking the CTC path automatically. Verified
  on `parakeet-ctc-0.6b` and `parakeet-ctc-1.1b`, alongside the existing
  `parakeet-rnnt-0.6b`/`-1.1b` transducers.

- **Qwen3-ASR 0.6B** - `Qwen3AsrRuntime` pairs the `qwen3vl` text decoder with
  the Qwen3-ASR `mmproj` encoder: Whisper-style 128-bin log-mel, three conv
  subsamplers, sinusoidal positions, 18 bidirectional attention blocks and the
  two-layer projector. The encoder rows replace the `<|audio_pad|>` embeddings,
  then the decoder generates the transcript. Supports the 30 advertised
  languages plus auto detection, and puts `AsrOptions.Context` in the system
  message. No word timestamps or streaming (the checkpoint has neither).
  Verified against llama.cpp on the 2.8 s clip ("Hello, hello from the new
  texts."), JFK and a German clip.

- **Local model smoke harness** - `tools/ModelSmoke` reads a manifest of ASR,
  streaming, audio-LLM, TTS round-trip, VAD and text cases, prints per-case
  wall time/real-time factor/working set, and writes bench JSON. The same ASR
  paths are covered by opt-in xUnit tests (`SHARPMIND_SMOKE=1`) and
  `scripts/model-smoke.ps1`, so real-model regressions are caught without
  making CI depend on model downloads.

- **Nemotron ASR (cache-aware FastConformer-RNNT)** - `ConformerAsrRuntime`
  implements `IAsrRuntime` for NVIDIA's `asr` GGUF checkpoints in managed code:
  the checkpoint's own 128-bin mel filterbank with NeMo's `log(x + 2^-24)`
  scaling and pre-emphasis, the causal 8x conv pre-encode, 24 conformer blocks
  with relative-position chunked-limited attention using the `[left, right]`
  context stored in the file (`[56, 3]`), the 2-layer LSTM RNNT predictor, the
  640-wide joint network and the 128-way language prompt MLP. Greedy RNNT
  decoding returns the transcript directly, with no external runtime or
  projector. `ConformerAsrConfig`, `AsrMel` and `AsrMelOptions` expose
  the metadata and frontend to hosts and tests, and
  `GgufSmokeProbe conformer-asr <model> <wav>[,<seconds>]` transcribes one or
  more clips against a single load. Encoder weights stay in their Q8_0 blocks
  and stream through the same block matmul kernels the text engine uses
  (~760 MB resident instead of a 2.4 GB float copy); LayerNorm and the float
  fallback are SIMD-vectorised and fanned out across cores. Audio longer than
  the checkpoint's positional table is transcribed in overlapping 240 s windows
  and merged, so long recordings no longer hit a hard length limit. Verified end
  to end with "Hello World." and "Hello from the new text to speech runtime." on
  the 0.6B Q8_0 checkpoint (5 s of audio in ~4.6 s).

- **Nemotron cache-aware streaming** - `ConformerAsrRuntime.StartStreaming`
  returns a `AsrStreamingSession` that encodes 320 ms chunks against
  per-layer 56-frame K/V and 8-frame conv caches, carries the RNNT predictor
  state, and returns the growing transcript after every feed. The frontend
  re-windows a trimmed PCM buffer with the checkpoint's 9-frame pre-encode
  history (dropping the 2 regenerated frames), trims the first chunk's edge
  frame so the chunk grid matches the offline path, and replays the tail with
  the model's trained right-context silence at `Complete`. Verified against the
  batch path: the 2.7 s and 5 s clips transcribe identically (the 2.2 s clip
  loses only the final period), with incremental text from about one second of
  audio. `groupChunks` (1-4) trades latency for throughput, and
  `GgufSmokeProbe conformer-stream` prints each update with its wall-clock time.

- **Parakeet TDT (token-and-duration transducer)** - `ConformerAsrRuntime` now
  reads offline NeMo `asr` checkpoints as well as Nemotron: TDT heads
  (`asr.tdt.durations`, with the joint logits split into token and duration bins
  and frames advanced by the predicted duration), full (regular) attention,
  symmetric conv-module padding with the batch-norm running stats fused at load,
  the non-causal pre-encode geometry (16-bin flatten), and per-feature mel
  normalisation. Type names are family-neutral now - `ConformerAsrRuntime`,
  `ConformerAsrConfig`, `AsrMel`, `AsrWeight`, `AsrStreamingSession`, `AsrWord` -
  and `StartStreaming` refuses offline checkpoints. Verified with
  `parakeet-tdt-0.6b-v3` Q8_0 ("Hello world." and "Hello from the new
  text-to-speech runtime." on the shared samples) with the Nemotron transcripts
  unchanged. The predictor now starts from NeMo's zero embedding rather than the
  blank token.

- **Parakeet TDT-CTC and the `parakeet` GGUF convention** - the runtime also
  reads transcribe.cpp / CrispASR checkpoints (`stt.parakeet.*` and
  `parakeet.*` keys): 512- or 1024-wide encoders, 80-bin frontends with a
  generated Slaney filterbank, generated sinusoidal positions, per-layer
  attention/FFN/conv biases, one- and two-layer predictors, a single fused LSTM
  bias, and the `[1, in, out]` CTC tensor layout. `AsrDecodeMode.Ctc` greedily
  decodes the auxiliary CTC head on hybrid checkpoints (the default stays TDT),
  and `AsrTensorNames` resolves the three naming conventions
  (`self_attn.linear_q` / `attn.linear_q` / `attn.q`, ...). Verified with
  `parakeet-tdt_ctc-110m` (both handy-computer and CrispASR Q8_0) and
  `parakeet-tdt_ctc-1.1b`: "Hello world." and "Hello from the new text to
  speech runtime." on the shared clips, with TDT and CTC heads agreeing.
  Sessions expose append-only `Words` spans plus `CommittedSeconds` for caption
  UIs, and the batch path gained `TranscribeWithWords` for the same spans over a
  whole file. Timestamps come from the encoder frame that emitted each token, so
  a checkpoint that defers its last tokens (the short "Hello World." sample emits
  at the final frame) reports them late.

- **Common ASR runtime surface** - `IAsrRuntime` gives hosts one transcript
  contract for native speech-to-text, and `Lfm3AudioRuntime` implements it at
  16 kHz. It mirrors the existing `ITtsRuntime` surface so a host can hold
  either speech direction behind one field.

- **ZONOS3 voice metadata** - `Zonos3VoiceInfo` parses the projector's
  predefined voice keys into name, language, variant, gender and index, and
  `Zonos3TtsRuntime.ListVoiceInfo` / `VoiceInfo` expose them without loading
  weights. `HasVoice` and `TrySetVoice` let a host validate a selection before
  synthesis.

- **GPU BF16 dequant matmul** - `GpuInferenceEngine` now runs BF16 block
  linears, the embedding gather and the weight-tied LM head on the device
  instead of falling back per-tensor to the CPU. The kernel widens BF16
  arithmetically (ILGPU has no bit-reinterpret intrinsic) and matches
  `VecDotBF16_Scalar` on identical raw bytes. Rows that are not a multiple of
  32 still use the host path.

- **GPU Q8_K dequant matmul** - Q8_K block linears, the embedding gather and
  the weight-tied LM head now run on the device. The 292-byte super-block's
  F32 scale is widened arithmetically, so the kernel matches
  `VecDotQ8K_Scalar` on identical raw bytes. Rows that are not a multiple of
  256 still use the host path.

- **GPU MXFP4 dequant matmul** - MXFP4 block linears, the embedding gather and
  the weight-tied LM head now run on the device. The 17-byte block's E8M0
  exponent and E2M1 nibbles are decoded with the same lattice as
  `VecDotMXFP4_Scalar`. Rows that are not a multiple of 32 still use the host
  path.

- **GPU IQ4_XS dequant matmul** - IQ4_XS block linears, the embedding gather
  and the weight-tied LM head now run on the device. The 136-byte super-block's
  fp16 super-scale, eight 6-bit sub-scales and the 16-entry `iq4nl` lattice are
  decoded in the kernel, matching `VecDotIQ4_XS_Scalar`. Rows that are not a
  multiple of 256 still use the host path.

- **GPU F16 dequant matmul** - F16 block linears, the embedding gather and the
  weight-tied LM head now run on the device using the existing IEEE-half
  widening. Rows that are not a multiple of 32 still use the host path.

- **GPU IQ2/IQ3 dequant matmul** - IQ2_XXS, IQ2_XS, IQ3_XXS, IQ2_S and IQ3_S
  block linears, the embedding gather and the weight-tied LM head now run on
  the device. Their grid and sign tables are uploaded once per accelerator and
  passed to the K-quant kernel; the decode matches the matching `VecDot*` and
  `Read*` CPU oracles. Rows that are not a multiple of 256 still use the host
  path.

### Fixed

- **SMM-to-GGUF kept SentencePiece tokenizer scores** - `SmmToGufConverter`
  now carries `tokenizer.ggml.scores` from the embedded tokenizer JSON.
  Without it, SentencePiece-style (`tokenizer.ggml.model = "llama"`) models such
  as Nanbeige lost score-ranked merges on `SMM -> GGUF`, changing tokenization
  even though tokens and tensor bytes matched. Pinned by a score-preserving
  tokenizer round-trip test.

- **Looped-model workspace overflow** - `StandardGenerator`, `BatchedGenerator`,
  `MedusaGenerator` and server warm-up no longer request a workspace sized for
  every logical layer of a looped model. `DecoderArch` rewinds the bump
  allocator to a per-layer checkpoint (`IWorkspace.Restore`, with a default
  method for custom workspaces), so Ouro's 24 x 4 logical stack reuses one
  layer's scratch instead of allocating 2.5 GB and throwing
  `OutOfMemoryException: BigWorkspace ... exceeds int.MaxValue`.

- **Qwen3-VL rotary convention** - `qwen3vl`/`qwen3vlmoe` now use the NeoX
  `(d, d + ropeDim/2)` pairing instead of the adjacent default. The previous
  convention left the model locally fluent but unable to use position, which
  surfaced as repeated tokens; Qwen3-ASR transcribed correctly only after the
  fix.

## [1.1.3.0] - 2026-12-05

### Added

- **ZONOS3-Mini native text-to-speech** - `Zonos3TtsRuntime` drives the ZONOS3
  backbone and the ZAC codec in-process and writes a 44.1 kHz WAV, with no
  sidecar runtime. `ZacCodecDecoder` implements the ConvNeXt upsampler, the
  per-codebook residual bias and the 44.1 kHz inverse STFT; the text path uses
  the exact SuperBPE tokenizer. The runtime loads the official F32 `mmproj`
  layout, including multi-row voices, and prefers an F32 projector over a
  quantized one. `TtsProjector` and `ITtsRuntime` give hosts one
  architecture-aware way to find the speech projector and list its voices, and
  Studio now shows the resolved runtime, sample rate and projector before
  synthesizing. The ZONOS3 backbone adds the hybrid DeltaNet/MoE loader, a Full
  AttnRes forward, per-head Q scaling and softmax-weight routing. Verified end
  to end: greedy "Hello world." and a Thaddeus sample transcribe exactly, and
  decoding the Imogen reference codes matches the reference transcript.
  `ZacCodecDecoderTests` and `SuperBpePreTokeniserTests` cover the codec and
  tokenizer.

- **Medusa head calibration** - `MedusaGeneratorBuilder` can self-calibrate its
  draft heads on the model's own greedy continuation before decoding. Set
  `CalibrationSamples`, `CalibrationSteps`, `CalibrationLearningRate`, and
  optionally `CalibrationPrompt`; `LastCalibration` / `MedusaGenerator.Calibration`
  report the final loss. Calibration now collects pre-norm hidden states and
  applies the final norm once, matching the state the heads see while drafting,
  and trains head i against offset i+2 because the LM head already supplies
  token0. `MedusaGenerator.Stats` reports rounds, draft acceptance, bonus tokens,
  trunk forwards, and forwards per token. Output remains identical to plain
  greedy decoding; only throughput changes.

- **Medusa head persistence** - set `MedusaGeneratorBuilder.MedusaHeadsPath` to
  load calibrated heads from a sidecar file, or to calibrate once and save the
  result there. The format is a small binary container with a JSON header, so a
  session no longer retrains heads on every `CreateGenerator` call. Dims and an
  optional `CalibrationFingerprint` are checked on load; a stale file is
  recalibrated when samples are configured and otherwise fails loudly.
  `LastHeadLoad` reports `Loaded`, `Calibrated`, or `Skipped`.

- **Q4_K wide integer matmul** - `Q4KWideWeights` repacks eight output rows per
  group and dots packed 4-bit weights against int8 activations:
  `scale * Σ(v*q) - bias * Σq` per 32-value sub-block. It reuses the Q8 wide
  layout, so decode gets the same integer `vpmaddubsw`/`vpmaddwd` path without
  requantizing the file; the scale/min metadata is stored as `Half` and grows the
  tensor about 1.11x.
  On `Qwen3.5-2B-Q4_K_M` decode moved 1.24 -> 1.69 tok/s and the isolated kernel
  0.77 -> 2.73 GMAC/s. The LM head on that model is Q6_K and stays on the old
  path. `GgufSmokeProbe q4kwidebench` measures the kernel against the Q4_K FMA
  baseline.

- **Q6_K wide integer matmul** - `Q6KWideWeights` widens the 6-bit values to
  bytes in the same eight-row group layout and evaluates each 16-value sub-block
  as `scale * (Σ(q6*q) - 32*Σq)` against int8 activations. This targets the
  vocabulary head, which is Q6_K on many quantised files. On
  `Qwen3.5-2B-Q4_K_M` the LM head fell from ~32% of decode to ~8%, and the model
  moved from 1.69 to 4.23 tok/s, matching its all-Q8_0 file (4.32) at Q4_K's
  smaller footprint. The isolated kernel measures 0.98 -> 4.04 GMAC/s; the
  repack is about 1.37x the raw tensor. `GgufSmokeProbe q6kwidebench` measures it
  against the Q6_K FMA baseline.

- **Wide-byte matmul for the remaining block formats** - `WideByteWeights`
  normalises Q4_0, Q4_1, Q5_0, Q5_1, Q5_K, Q2_K, Q3_K, IQ4_NL, IQ4_XS,
  IQ2_XXS/IQ2_XS/IQ2_S, IQ3_XXS/IQ3_S and MXFP4 into eight-row groups with a
  half scale/bias per sub-block and signed int8 values. `WideByteOps` is
  assembled by JigSawDotNet once per mapping, so the hot loop has no ISA check,
  format branch, or sub-block-size branch. On `Qwen3-0.6B`: Q4_0 0.70 -> 8.63,
  Q4_1 0.93 -> 8.21, Q2_K 1.82 -> 8.47, Q5_K_M 2.66 -> 9.01, Q3_K_M 3.42 ->
  7.2-9.3, IQ2_XXS 0.46 -> 4.35 and IQ3_XXS 0.39 -> 4.35 tok/s. The byte repack
  costs about 1.5-2x for the 32-value formats (Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL) and
  2.9-3.8x for Q2_K/Q3_K, less for the IQ formats. All wide kernels draw
  from one process-wide budget (see the next entry), so a repack is refused only
  when the aggregate would exceed it. Q4_K and Q6_K keep their dedicated kernels.

- **Process-wide wide-repack budget and raw-free layers** - `WideRepackBudget`
  now accounts for every live Q8_0, Q4_K, Q6_K and byte repack, making
  `WideByteWeights.MaxRepackBytes` (4 GB default) a real aggregate limit instead
  of a per-layer cap. A layer whose repack would exceed the remaining budget
  keeps its old kernel, and disposing the layer, clearing a cache, or replacing
  its raw tensor returns the bytes. When a repack covers every row (`N % 8 == 0`
  with a block-aligned `K`), the layer drops its own raw reference and runs from
  the repacked copy alone; tail rows keep the raw tensor. `LogitOps` and
  `Transformer` release their wide caches on disposal. Pinned by
  `WideRepackBudgetTests`.

- **Opt-in raw eviction after a complete wide repack** - set
  `TransformerWeights.ReleaseRawAfterRepack = true` before building the
  transformer and a fully repacked attention, FFN, short-conv, DeltaNet or MoE
  tensor drops the block's raw bytes as well, so the resident peak becomes the
  repack instead of raw + repack (about 1.24 GB on `Qwen3.5-2B-Q4_K_M` and
  4.5 GB on Gemma-4-E4B Q4_0). The eviction is irreversible: building a second
  transformer from the same weights throws and the weights must be reloaded.
  Streaming is unaffected because its raw buffers are pooled across unloads, and
  the LM head/embedding stay raw because GPU and Medusa read them. Pinned by
  `ReleaseRawAfterRepack_DropsBlockRawAndKeepsWorking` and the
  `ReleaseRawSource` tests in `WideRepackBudgetTests`.

- **Half-precision scale/bias in the wide repacks** - every repack now stores
  its per-row scale (and bias, where used) as `Half` instead of `float32` and
  widens eight at a time with `QuantizationKernels.WidenHalf8` in the assembled
  kernel. Q4_K drops from ~1.33x to ~1.11x raw, Q6_K from ~1.52x to ~1.37x, and
  Q8_0 from ~1.06x to parity with its raw tensor. The byte repack drops from 1.25
  to 1.125 B/value for the 32-value formats and from 1.5 to 1.25 B/value for the
  16-value K/IQ formats. Formats whose scale is the raw fp16 value (Q4_0/Q4_1/
  Q5_0/Q5_1/IQ4_NL/MXFP4) are bit-exact; product-based K/IQ scales round at
  ~1e-3 relative, which the random-block reference tests account for. The
  process-wide budget and raw-eviction peaks shrink with the repack.

- **Pair-group microkernel for the generic byte repack** - the 16- and 32-value
  `WideByteKernels` now process two eight-row groups against one activation
  block, sharing the activation decode and `d`/sum lookups. Measured with the new
  `GgufSmokeProbe widebytebench` on the 2200U (`chunks=1`), Q2_K moved about
  3.42 -> 3.82 GMAC/s (~12%) and Q4_0 about 3.76 -> 4.00 (~6%). The same pairing
  was tried for the packed Q4_K/Q6_K kernels and reverted: the extra live
  registers spilled and measured about 30-45% slower (Q6_K ~7.75 -> 5.20, Q4_K
  ~8.25 -> 4.69 GMAC/s). `widebytebench ... nopair` keeps the A/B switch.

- **Opt-in byte kernel for Q4_K** - `WideByteWeights.UseForQ4K = true` routes
  Q4_K/Q4_K_S/Q4_K_M through the generic byte kernel; Q4_K was added to the
  byte repack's format table (256-value blocks, 32-value sub-blocks, the same
  `scale * dot - bias * sum` arithmetic). The byte copy is about 2.0x raw
  versus the packed ~1.11x, so this is opt-in and the process-wide budget can
  refuse it, falling back to the packed copy. `InferenceLinearLayer` and
  `LogitOps` both honor the flag, and the two paths agree within the wide-kernel
  reference tolerance. `GgufSmokeProbe bench ... q4kbyte` on the 2200U measured
  `Qwen3.5-2B-Q4_K_M` at ~3.62 tok/s packed versus ~4.3-5.1 tok/s byte, while
  `Qwen3-0.6B-Q4_K_M` (7.96 vs 7.63) and a 3B Q4_K file (3.79 vs 3.79) were
  neutral, so it stays opt-in per model.

- **Quickselect top-p sampler** - `Sampler.ApplyTopP` no longer sorts the whole
  candidate list per token. A three-way quickselect finds the nucleus threshold
  in expected O(V) and zeroes only tokens below it, keeping the threshold's ties.
  Chat's default `TopK=0, TopP=0.9` path was the one paying the full sort;
  greedy and top-k-bounded sampling are unchanged. The extra per-call index
  rental was removed. Pinned by the large-vocabulary
  `TopP_ExcludesEverythingBelowTheReferenceThreshold` test.

- **Wide-repack prebuild for TTFT** - `Transformer.PrebuildWideRepacks(progress)`
  builds every layer's wide repack and the LM head's before the first token, so
  prefill no longer pays the lazy repack cost. With
  `TransformerWeights.ReleaseRawAfterRepack` set first, the raw copies are
  dropped during prebuild rather than during the first forward. Tail rows and
  budget-refused layers keep their existing lazy/old-path behavior. Progress is
  reported per block and once for the head. `GgufSmokeProbe ttft <model>
  [prompt] prebuild` measures the prebuild and remaining first-token time; on
  `Qwen3.5-2B-Q4_K_M` the 2200U moved ~23.5 s of lazy repack work into prebuild
  and left an ~11.0 s first token (the lazy total was ~33.2 s).

- **Host builder configuration** - `ChatSession` and `ChatSessionFactory` accept
  an `IGeneratorBuilderConfigurator` that runs before the builder creates a
  generator, for both the main and sub-agent paths. Studio uses it to pass Medusa
  head count, calibration settings and sidecar path without coupling the session
  to a specific builder type.

- **Generator/cache benchmark** - `GgufSmokeProbe genbench` compares
  `Standard`, `Standard+MTP`, `Speculative` and calibrated `Medusa` across the
  float and int8 KV caches on one model load. It reports wall-clock tokens per
  second after a warmed measurement window, drafts accepted, forwards per token,
  and whether each run's ids match the standard baseline.

- **Medusa calibration progress and cancellation** - `SelfCalibrate` and
  `Calibrate` accept a `CancellationToken` and an
  `IProgress<MedusaCalibrationProgress>`, and the builder exposes
  `CalibrationCancellationToken` / `CalibrationProgress`. Progress reports the
  greedy-collection phase and then one update per training epoch with its loss,
  so a host UI can show movement and cancel cleanly.

### Fixed

- **ZONOS3/ZAC correctness** - the ZAC ConvNeXt depthwise weight is indexed
  `c*K+k`, the `attn_q_norm` tensor is resolved after the loader's remap, and
  the attention Q scale, K-cache and qtensor paths are corrected for the hybrid
  backbone.

- **Speculative decoding silently forced greedy output** - `SpeculativeGenerator`
  sampled its draft from the same logits as the trunk and accepted it only when
  it matched the greedy token, emitting the greedy token otherwise. Under
  greedy sampling that was standard decoding plus snapshot overhead; under
  temperature/top-p it ignored the sampler entirely. The type now delegates to
  `StandardGenerator`, so sampling, MTP drafting, prompt-lookup drafting and
  cache bookkeeping all behave like the standard path. Kept as a compatibility
  alias for existing builders, samples and saved profiles.

## [1.1.2.0] - 2026-11-15

### Added

- **YaRN rotary scaling** - DeepSeek-V2/V3 write
  `{FAMILY}.rope.scaling.type = yarn` with `factor = 40` and
  `yarn_log_multiplier = 0.0707`, and without it every rotary angle is wrong:
  the model stays fluent but cannot use position at all. `RoPE` now blends the
  interpolated and extrapolated angle per frequency across the correction band
  (ggml's `rope_yarn` / `ggml_rope_yarn_corr_dims`) and folds the YaRN attention
  factor into the cos/sin tables. That factor is the `get_mscale(f, mscale) /
  get_mscale(f, mscale_all)` ratio and nothing else: llama.cpp divides by
  `1 + 0.1 ln f` and ggml's `rope_yarn` multiplies it straight back, so the
  tables carry the plain ratio (1 for DeepSeek-V2, where both mscale values are
  0.707). The `mscale²` temperature of the YaRN paper lives in MLA's `kq_scale`
  pre-scale instead, exactly as llama.cpp's deepseek2 graph applies it.
  `YarnRopeTests` rebuilds ggml's loop verbatim and matches the tables to 1e-5,
  pins that the extrapolated band is untouched, and that the interpolated band
  is compressed by exactly 1/factor. This is a prerequisite for MLA:
  `DeepSeek-V2-Lite` was readable but not runnable without it.

- **MXFP4 decode (GGML type 39)** - the OCP micro-scaling format gpt-oss ships:
  32 values in 17 bytes, one E8M0 exponent and sixteen E2M1 nibble pairs, with
  nibble `j` holding element `j` in its low half and element `j + 16` in its
  high half. `QuantDType.MXFP4` and the block size/byte-count helpers land with
  the reader, so an MXFP4 file loads and dequantizes instead of throwing at the
  type map, and `ReadMXFP4_Scalar` decodes E8M0 as `2^(e - 127)` with the
  reserved 255 as NaN. Encoding to MXFP4 is deliberately absent: the nibbles need
  a grid search, and `TensorQuantizer`'s allowlist is unchanged.
- **MXFP4 vec-dot and matmul on x86 and Arm64** - scalar, AVX2 and FMA kernels
  built like the IQ4_NL ones (two eight-lane permutes plus a blend stand in for
  the nibble gather, the E8M0 scale broadcast once per block), plus a NEON
  kernel that builds the E2M1 float from its bit pattern rather than looking it
  up, with the sub-8-value tail scalar. `kbench mxfp4` reports the row on all
  three ladders: on a 4-core AVX2 host, best of three at K=2048/N=1408, FMA 1.63
  and AVX2 1.62 GMAC/s against scalar 0.63 (2.6x) - level with IQ4_NL's 1.78 and
  behind Q8_0's 3.04, matching the 4.25-vs-8.5 bits per weight. The Arm64 row is
  measured through the manual Bench workflow.
- **`kbench` gains `mxfp4`** - and the kind pins every block's E8M0 byte to 2^0
  after the generic fill: the 0x11/0x22 pattern in the scale byte is 2^-110,
  which makes every product subnormal and measures the CPU's denormal handling
  rather than the kernel.
- **IQ4_XS decode (GGML type 23)** - 256 values in 136 bytes: an fp16
  super-scale, eight 6-bit sub-block scales split across a 16-bit high half and
  four low-nibble bytes, and 128 nibble bytes that index the same `iq4nl`
  codebook the 32-value IQ4_NL block uses. Read, vec-dot and matmul for scalar,
  AVX2, FMA and Arm64; the NEON kernel looks the codebook up with a byte table
  (every value fits in int8) instead of the two permutes AVX2 needs, then widens
  to float. `kbench iq4xs` on the same 4-core host, best of three: scalar 0.66,
  AVX2 1.53, FMA 1.56 GMAC/s (2.4x over scalar).
- **The grid formats: IQ2_XXS, IQ2_XS, IQ3_XXS, IQ2_S and IQ3_S** (GGML ids 16,
  17, 18, 22 and 21) - the 2- and 3-bit lattice formats Unsloth's "UD" quants
  are built from. A 256-value super-block is eight 32-value sub-blocks of four
  grid lookups (IQ2) or eight half-width ones (IQ3), one packed scale nibble and
  four 7-bit sign patterns; the S variants add a byte of high index bits and
  move the signs into their own array. All five decode, vec-dot and matmul
  (scalar kernels: the grid lookup is a gather, so there is no vector form yet).
  The codebooks are generated from ggml's `ggml-common.h` tables rather than
  typed in - 256x8, 512x8, 1024x8, 256x4 and 512x4 bytes - and the layouts are
  pinned by hand-computed fixtures for the scale nibble, the sign table and the
  `qh` high bits.
- **The grid formats are wired into the layer dispatch, as are IQ1_S, IQ1_M and
  TQ1_0** - `QuantHelper.DtypeToCompound` used to fall through to `"f32"` for
  any dtype it did not list, so a linear layer holding one of those raw block
  formats ran its bytes through `QuantizedMatMulF32`: fluent garbage rather
  than an error. Every GGUF weight dtype now has its own compound, and
  `kbench` grew `iq2xxs`, `iq2xs`, `iq3xxs`, `iq2s` and `iq3s`. On the same
  4-core host, best of three at K=2048/N=1408: 0.43, 0.45, 0.48, 0.40 and
  0.42 GMAC/s - about a third of IQ4_XS's FMA rate, which is what
  `ggml_vec_dot_iq2_xxs_q8_K` exists for and this port does not have yet.

- **Arm64 CI runner and `HardwareTier.Arm64`** - the test matrix also runs on
  `ubuntu-24.04-arm` (Neoverse N2), so the engine is now exercised on AdvSimd
  hardware. The new tier is detected after AVX2 and before SSE; it started as a
  no-op that resolved every quant key to its `_scalar` target, and Q8_0 was the
  first kernel on it, followed by Q4_K and Q6_K. `Arm64` is appended to the enum
  (`= 5`) rather than inserted, because saved sessions and presets persist the
  tier as a number.
- **Q8_0 vec-dot and matmul on Arm64 NEON** - the first Arm64 NEON kernels, so
  Q8_0 decode no longer resolves to scalar on NEON hardware. Eight int8 weights
  are widened to two `Vector128<float>` (sbyte -> short -> int -> float) and
  accumulated four lanes at a time, with the block scale folded into the widened
  weights and a scalar tail for the last, possibly short block. Serial matmul is
  a row loop of vec-dots - there is no blocked prefill microkernel yet - and
  parallel decode splits columns through the same `DecodeParallel` heuristic as
  the FMA and AVX2 variants. Quant keys without a NEON target still resolve to
  scalar on Arm64: JigSaw treats an unregistered option as an error rather than
  falling back, so `MappingBuilder` switches keys over one at a time, and
  `HardwareTierTests` pins the current set. Correctness is covered by
  `Q8BlockTailTests` (which includes the Arm64 tier, so the partial-block tails
  are exercised) plus the agreement tests, which run every Q8_0 op against the
  scalar reference on the ARM runner.
- **Q4_K and Q6_K vec-dot and matmul on Arm64 NEON** - the two formats a real
  `Q4_K_M`/`Q5_K_M` file is made of, so a typical GGUF now runs NEON on Arm64
  instead of falling back to scalar. Q4_K decodes the 4-bit codes eight at a time
  from the contiguous 32-byte run of each 32-value sub-block (low nibbles for the
  first half of a 64-value chunk, high for the second) with the 6-bit scale and
  min folded in as `scale*d_super*v - min*d_min`; Q6_K runs the four interleaved
  32-value streams of each 128-value half - low nibbles of `ql` plus two bits of
  `qh` at offsets 0, 2, 4 and 6 - so one `qh` load feeds all four. Both keep the
  scalar tail for the last, possibly partial sub-block and for columns whose
  first sub-block starts off a 32-value boundary. `KQuantUnpackTests` now runs on
  the Arm64 tier too, so the odd column offsets (K = 8, 137, 288, 320, 384, 896,
  4864) are compared against scalar on the ARM runner.
- **KV snapshots record the prompt tokens they hold** - `KVCacheSnapshot` gained
  `PromptTokens` and `IsPrefixOf`. Its `PromptHash` can only prove an exact
  prompt match, which is why a multi-turn chat never reused its cache: every turn
  grows the prompt, so the hash stops matching and the whole conversation is
  prefilled again. Storing the tokens lets a session verify that a prompt starts
  with what the cache holds. Saved sessions written before this still load; they
  simply cannot be used as a prefix.
- **Server admission control: a concurrency cap and a bounded queue** - the
  OpenAI endpoint admits `--max-concurrent` generations (default 1: decode already
  uses every core, and each admitted request owns a KV cache and a native
  workspace) and lets `--max-queued` wait behind them (default 32). Beyond that
  the server answers 429 with `Retry-After` immediately instead of parking the
  caller until it times out, and `/v1/health` reports `generating`/`queued`
  against the caps. The gate is taken before the model load, so an overloaded
  server does not start loads it cannot serve; a queued request keeps its place
  until its turn or its cancellation, and a cancelled waiter releases its place.
- **Linux coverage in CI** - the `CI` workflow now runs the full test suite on
  `ubuntu-latest` alongside `windows-latest`, with per-OS/arch NuGet cache keys
  and per-OS test-result artifact names. The suite is now green on Linux, which
  is the prerequisite for adding an arm64 runner.
- **A manual `Bench` workflow** - `workflow_dispatch` runs `kbench` on
  `ubuntu-latest` (`fma`/`avx2`/`scalar`) and `ubuntu-24.04-arm`
  (`arm64`/`scalar`) with identical shapes and writes the table to the run
  summary. Hosted runners are different CPUs, so the useful reading is the
  vector-over-scalar ratio within one runner, which is how a NEON kernel is
  compared against the AVX2 ladder.
- **Delegation keeps the parent cache** - one-shot sub-agents run on a
  dedicated, prompt-bounded generator, so a `delegate` call no longer resets
  the parent conversation's KV cache and the next turn extends it instead of
  re-prefilling. Engine-backed sessions export the parent cache before the
  sub-agent and restore it in a `finally`.
- **Multi-head Latent Attention (DeepSeek V2/V3, Moonlight)** - MLA keeps
  one compressed latent per token instead of a key and a value per head: 576
  floats per position per layer against 2 × 16 heads × 192/128 for the expanded
  form. `AttentionLayer` gains an MLA forward that projects `q` directly (both
  local files are the V2-Lite geometry, with no `q_lora_rank`), compresses
  through `attn_kv_a_mqa` → `attn_kv_a_norm` → the 512-wide latent plus its
  64-wide shared rope key, rotates only that 64-wide slice with a dedicated
  YaRN encoder, and caches the latent in a new `MlaKvCache`. Prefill expands the
  latent through the fused `attn_kv_b` once per position and shares it across
  the query rows; decode absorbs `attn_kv_b` into the query, so a step costs one
  512-dot per cached position instead of expanding 4096 values from it — the
  difference between ~65k and ~2M multiply-adds per layer per token.
  `MlaAttentionTests` pins the two forms against each other and against a
  pointer-free reference implementation. `MlaKvCache`'s slot accessors validate
  the batch, position and head they address: they hand out pointers from
  caller-supplied indices, and an out-of-range pair used to read past the latent
  buffer instead of failing. Verified end to end: `DeepSeek-V2-Lite`
  (27 layers, 64 experts, YaRN 40) reproduces a float reference over the whole
  12-token prompt `User: The capital of France is\n\nAssistant:` to the last
  printed digit (Paris 33.71, According 30.17, The 29.93, There 29.53, You
  29.47), and llama.cpp's own top-5 ordering for the same prompt — its logits
  differ by up to 1.1 on the runner-ups because it multiplies a Q2_K file's
  weights by activations requantised to q8_K, which the reference does not.
  `attn_kv_b` is stored head-major (`[head][kvLora][nope | vDim]`) instead of
  as the plain `[kvLora, heads × (nope + vDim)]` matrix: every MLA kernel walks
  one head at a time, and in the plain layout a head's 256 columns are 4096
  floats from the next row, so each dot is a handful of cache lines at a 16 KB
  stride. Same element count, no extra memory. The loops are hand-vectorised
  with `Vector<float>` (8 lanes on AVX2, 4 on NEON, one source) because the JIT
  will not vectorise a floating-point reduction: isolated, the absorbed-decode
  loop goes from 0.22 to 1.29 GMAC/s (0.9 to 5.2 GB/s), and in situ
  `AttnBranch` falls from 32.3 to 13.8 ms per layer-step (5-token context,
  back-to-back runs; the FFN term, 84-92% of decode, moved 14% the other way on
  machine noise alone). Peak memory is unchanged and `stages` now reports the
  MLA kernel separately from the projections.
- **DeepSeek V3 routing knobs** - `{arch}.expert_gating_func` (1 = softmax,
  2 = sigmoid), `{arch}.expert_weights_scale` (Moonlight 2.446) and the
  `ffn_exp_probs_b` selection bias. All three are metadata-only: a missed key
  does not crash, it routes every token by the V2 rule and quietly answers
  wrong. The order matches llama.cpp's `build_moe_ffn` — gate, gating function,
  top-k on `probs + bias`, weight from the *unbiased* probability, renormalise
  (`expert_weights_norm`), then scale. `MoeGatingTests` pins each step, and an
  unrecognised `expert_gating_func` now fails loudly instead of falling back to
  softmax. Validated on `Moonlight-16B-A3B-Instruct-Q4_K_M`, whose top-5 (327,
  318, 220, 16, 46207) matches llama.cpp exactly in order — the fifth entry only
  appears once the selection bias is loaded.
- **A dense leading block in a routed file** - DeepSeek V2/V3 keep block 0 as an
  ordinary SwiGLU FFN and route every later block
  (`{arch}.leading_dense_block_count`). The loader assumed "MoE file ⇒ every
  `ffn_gate` is the router", so block 0's 10944-wide gate was dequantized into
  the 64-wide router and the load died with an IndexOutOfRangeException.
  `ModelConfig.IsDenseFfnLayer` routes those blocks to the dense path.
- **Shared experts counted from the file** - DeepSeek writes
  `expert_shared_count` and converts the shared experts *fused* (`ffn_gate_shexp`
  is [hidden, 2816] for V2-Lite's two 1408-wide experts). `SharedExpertFfnDim`
  is now derived as `expert_shared_count × expert_feed_forward_length`, so the
  existing single-shared-expert FFN runs them without a second layer.

### Changed

- **Mapping overrides now replace preset values** - `ActivationFactory`,
  `GradientMappingFactory`, `ModelFactory.BuildBlock` and `NormOpsFactory`
  apply caller overrides on top of the config mapping through
  `SharpMindConfig.ToJigSawMapping(overrides)`. This restores the CUI's
  `UseParallelKernels` option and any caller-selected kernel tier.
- **A forced hardware tier this CPU cannot run now fails with a clear message** -
  `HardwareTierHelpers.EnsureUsable` rejects it in `MappingBuilder`, so an Arm64
  preset opened on x86 (or an AVX2 preset on Arm64) raises
  `PlatformNotSupportedException` naming the tier and the process architecture
  instead of faulting in the first kernel. The options screen only offers tiers
  the host actually supports, and a preset that names another architecture's
  tier opens as `Auto`.
- **The FFN kind follows the file, not the architecture string** -
  `ModelConfig.HasRoutedExperts` is set by `GgufLoader` from the tensor directory
  through the detector the streaming loaders already use
  (`TransformerWeights.IsMoEGguf`), and `ModelFactory.ResolveFfnKind` lifts a
  dense or gated preset to MoE when the file carries routed experts. That is what
  made an arch-preset mistake a load failure rather than a cosmetic one, and it
  covers families whose preset is simply missing. The override is one-way: an
  architecture listed as MoE without expert tensors still fails loudly on the
  missing tensors instead of quietly building a dense FFN.
- **A linear layer's kernel suffix follows the mapping's tier, not the host
  ISA** - `QuantHelper.GetCompound` used to pick `_fma`/`_avx2`/`_sse`/`_scalar`
  by asking `Fma.IsSupported` and friends. Every one of those is false on Arm64,
  so every quantized linear layer and LM head selected the `_scalar` kernel:
  the NEON Q4_K/Q6_K/Q8_0 matmuls from 1.1.2.0 were reachable from `kbench`
  alone and a real model decoded on the single-threaded scalar path. The suffix
  now comes out of the mapping's own `qmatmul_<dtype>` entry, which is where the
  tier decision already lives, and the layer dispatch tables grew the `_arm64`
  rows that makes reachable. `QuantCompoundSelectionTests` pins the mapping as
  the source of truth and checks that every dtype/tier/parallelism combination
  resolves to a registered kernel.
- Version bumped to **1.1.2.0**.

### Fixed

- **An MLA file no longer loads as plain attention** - DeepSeek V2/V3, Kimi and
  the MLA GLM variants store attention as
  `attn_q_a`/`attn_q_b`/`attn_kv_a_mqa`/`attn_kv_b`, and every one of those names
  contains the plain `attn_q`/`attn_k` substring the attention layer unpacks
  weights by. Such a file therefore loaded "successfully" with its
  sub-projections written into the wrong tensors and answered from garbage. The
  loader now binds the supported MLA geometry (`attn_kv_a_mqa`, `attn_kv_a_norm`
  and a fused `attn_kv_b`, which is what the V2-Lite/Moonlight files carry) and
  names the offending tensor for the two layouts it cannot bind: the split
  `attn_k_b`/`attn_v_b` pair and a `q_lora_rank` model's
  `attn_q_a`/`attn_q_b`. The check is by tensor, not by architecture name, so no
  real architecture is denylisted.
- **An ungated shared expert was halved** - `FfnLayer` created a
  `shared_expert_gate_inp` layer for every model with a shared expert, but only
  Qwen1.5-MoE stores one. DeepSeek's shared experts are added at full strength,
  and its file has no such tensor, so the placeholder's all-zero row gave
  `sigmoid(0) = 0.5`: every one of the 26 MoE layers contributed half of its
  shared branch. The layer is now created only when the file carries
  `gate_inp_shexp` (`ModelConfig.HasSharedExpertGate`).
- **YaRN's rope tables lost 27% of every rotated dimension** - the tables
  divided by `1 + 0.1 ln f`, undoing ggml's matching multiply inside
  `rope_yarn`, so each rope dimension entered the score at `0.7305² = 0.53` of
  its weight against the non-rotary dimensions. At one token this is invisible
  (a single key softmaxes to 1 however it is scored); from a handful of
  positions on it corrupts the answer, which is why every short prompt looked
  fine and `User: The capital of France is\n\nAssistant:` produced "The capital
  of France is a collection of" instead of "Paris". `YarnRopeTests` now computes
  the factor the way llama.cpp builds it — context ratio, then the
  `1/(1 + 0.1 ln f)` cancellation, then ggml's multiply back — instead of
  reproducing the single-sided version.
- **`gemma3n`, `qwen35moe` and `llama4` resolve to their real presets** - `gemma3n`
  fell through to the SiLU/SwiGLU fallback although, like `gemma2`/`gemma3`, it is
  a GELU/GeGLU model; the two routed-expert families resolved to `FfnKind.Gated`,
  and `FfnKind` is what tells `ModelFactory` which FFN layer to build, so a MoE
  file was assembled as a dense gated FFN and could not bind its expert tensors.
  `UnsupportedArchitectureTests` pins all three.
- **`PermissionPathPolicy` case sensitivity follows the platform** - root
  containment now compares ordinally on Unix and case-insensitively on Windows,
  as documented, instead of always ignoring case. On a case-sensitive file
  system the old behavior over-permitted: `/home/u/Models` counted as inside
  `/home/u/models`.
- **Model loads retry a Unix sharing conflict** - `ModelFileIo.OpenRead` only
  treated the Windows sharing/lock codes (32/33) as transient. Unix emulates
  `FileShare` with `flock()`, so a second opener gets `EWOULDBLOCK` instead and
  the retry never ran. Both errnos are now recognized, so the antivirus/indexer
  tolerance Windows already had also applies on Linux and macOS.
- **`SummarizingCompactor` keeps system prompts and the current turn** - every
  System message is now excluded from the summary and preserved, not just the
  first one. Only messages before the latest user message are summarized, so the
  active question, its tool calls and their results are never marked ignored.
  A previous summary is folded into the new one instead of accumulating another
  pinned system message. Pinned messages keep their existing behavior.
- **IQ1_S, IQ1_M and TQ1_0 tensors no longer decode through the F32 kernel** -
  `QuantHelper.DtypeToCompound` fell back to `"f32"` for any dtype it did not
  list, so a linear layer holding one of those raw block formats ran its bytes
  through `QuantizedMatMulF32` and produced fluent garbage. Each now has its own
  compound wired to the scalar kernel it already had, and
  `LinearDispatchMatchesTheQuantizationOpsTable` pins that a layer and the
  standalone ops path always name the same implementation.
- **Q4_0, Q4_1, IQ4_NL and Q8_K now use their FMA/SSE kernel in a real model** -
  the linear-layer and LM-head dispatch tables still pointed `q4_0_*_fma`,
  `q4_1_*_fma` and `q4_nl_*_fma` at the AVX2 kernels and `q8k_*_sse` at the
  scalar one, so those projections ran a tier behind the hardware on every FMA
  host. `kbench iq4nl 2048 1408` measures the gap the tables were giving away:
  1.45 GMAC/s through the AVX2 kernel against 1.62 through the FMA one (best of
  three, same 4-core host).

## [1.1.1.0] - 2026-11-08

### Added

- **LFM3 tri-hybrid support** - parse the bool sliding-window array, retain
  per-layer conv/SWA/global types in `ModelConfig`, and apply the separate
  per-head `attn_gate` sigmoid. LFM3-1.7B reports the expected 13 conv /
  5 SWA / 6 global layers and loads for text smoke tests.
- **`DataRecord.GroupId`** - stable source-document identity for grouped
  train/validation/exam splits.
- **Per-layer operator output** in `GgufSmokeProbe meta`.
- **Audio primitives** - arbitrary-size FFT (Bluestein), RIFF/WAVE read and write for
  PCM and float, linear resampling, and the LFM3-Audio 128-bin Slaney log-mel
  frontend (16 kHz, 25 ms window, 10 ms hop, affine normalization).
- **GGUF tensor reader** - dequantizes individual F32/F16/BF16/Q8_0 tensors to
  float32 for multimodal components, plus a `tensor` mode in `GgufSmokeProbe`.
- **LFM3-Audio encoder** - native `mmproj` path: stride-2 conv downsampler,
  17-layer causal LFM2 stack with NEOX RoPE (theta 1e6, 32-frame window),
  RMSNorm, SwiGLU and the LayerNorm/GELU projector to 2048. The
  `GgufSmokeProbe audio-encoder` mode runs it on a WAV.
- **Multimodal embedding forward** - `Transformer.ForwardLastLogitsEmbedding`
  runs the decoder over precomputed embeddings, so audio rows can replace the
  `<|audio|>` placeholder. The probe's `asr` mode decodes a WAV end to end.
  Short clips transcribe correctly; long clips currently start near the end of
  the audio and need a chunked or long-context fix.
- **`Lfm3AudioRuntime`** - the reusable speech-to-text path used by Studio:
  finds the `mmproj` next to a backbone, encodes 16 kHz audio and decodes a
  transcript. WAV reading now also accepts a stream.
- **Prompt-lookup drafting** - opt-in `GenerationConfig.PromptLookupDraft`
  (0 off, capped at 16) in `StandardGenerator`. It drafts tokens that repeat
  earlier context and verifies them in one batched forward with cache rollback,
  so output is token-identical; a pause gate keeps prose from paying for failed
  guesses. The CUI exposes it; ShortConv and DeltaNet caches disable it.
- **Long-audio ASR** - `Lfm3AudioRuntime` transcribes recordings longer than four
  seconds in four-second windows with a two-second overlap, joins lowercase
  continuations and drops repeated boundary sentences. Short clips stay
  single-shot.
- **Native LFM3-Audio TTS** - `Lfm3TtsRuntime` prefills the `<|audio_start|>`
  prompt, samples one 80 ms frame per backbone step with the three-layer MaskGIT
  depth decoder (`[4,4,4]`, temperature 1.0, top-k 128, repetition penalty 1.1),
  feeds each frame embedding back into the backbone and decodes the codes with
  the LiquidCodec decoder and inverse STFT to 24 kHz WAV. The depth decoder and
  codec load from the same `mmproj`; no sidecar process is involved. The
  checkpoint's trained voice is female, so the runtime defaults to it.
- **`GgufSmokeProbe tts-runtime`** - synthesizes text to WAV and prints every
  sampled frame, and `asr-runtime` transcribes the result, so the TTS loop can
  be checked without the UI. The "Draw me a cat." round trip returns the same
  sentence through the native encoder.
- **Layer importance lab** - `LayerImportanceAnalyzer` uses the generic
  `IActivationHook` surface to record each block's attention and feed-forward
  activation RMS, then ablates one branch or the whole block per layer and
  reports the next-token cross-entropy delta. It is model-agnostic and works for
  both hooked and unhooked block builds; `GgufSmokeProbe layer-importance` runs
  it from the CLI.
- **Latent projection** - `LatentSpaceAnalyzer` projects one prompt's final
  hidden states to two dimensions with classical MDS (the dual of PCA), so a
  2048-wide model never allocates a d x d covariance. `GgufSmokeProbe latent`
  prints the points; the Studio latent lab draws the scatter.
- **Activation map** - `ActivationMapAnalyzer` runs one prompt through the generic
  `IActivationHook` and records the attention and feed-forward branch RMS per
  layer and token. `GgufSmokeProbe activation-map` prints a log-scaled grid; the
  Studio visualizer renders the same map as a heatmap.
- **Skip-layer surgery** - `Transformer.SetSkipLayers` skips selected blocks while
  the residual stream passes through, and `LayerImportanceAnalyzer` can append a
  surgery curve: it ranks the layers by ablation delta, skips the least
  important prefixes and re-measures the calibration loss. The
  `layer-importance` probe mode prints the curve. `ModelSurgeryExporter` turns a
  chosen row into a real pruned GGUF: the selected block tensors are dropped, the
  rest are renumbered, per-layer metadata arrays are filtered and
  `{arch}.block_count` is updated, so the file loads as an ordinary smaller
  model. `GgufSmokeProbe prune` runs the export from the CLI.
- **Quantization comparison** - `QuantizationAnalyzer` dequantizes a reference
  and a candidate GGUF tensor by tensor and reports relative L2, cosine and the
  worst tensors, so a smaller file can be judged on evidence. It handles the
  llama.cpp mixed quant recipes through the same kernels and needs no forward
  pass; `GgufSmokeProbe quant-compare` runs it from the CLI. The report also
  checks whether both files are the same model (architecture, tensor names and
  shapes), so a pruned or fine-tuned file is not mistaken for a quantization.
  `LayerImportanceAnalyzer.MeasureLoss` and `GgufSmokeProbe quant-loss` add the
  forward side: the same calibration text measured sequentially on both files,
  so they never have to be resident together.
- **GGUF quantization** - `GgufQuantizer` re-encodes a GGUF without loading the
  model. It reads each row through the engine's dequantizers and writes fixed
  targets (Q2_K-Q8_K, Q8_0, Q4_0, F16), per-role plans (embedding/LM head can
  stay finer) or a byte budget that picks the coarsest fitting K-quant.
  `GgufQuantizer.CompatibleTarget` writes K-quants row-padded even when a row is
  not 256-aligned; the loader and kernels now handle that layout, so the output
  is a normal Q4_K model rather than a Q8_0 fallback. `GgufSmokeProbe quantize`
  runs all three modes.
- **Row-padded K-quant inference** - GGUF K-quant tensors whose row length is not
  256-aligned (for example Qwen2-0.5B's 896-wide hidden state) are now read
  correctly. `InferenceLinearLayer` and `LogitOps` pad each input row to the
  block boundary and pass the padded K to the existing kernels, and
  `ModelLoaderBase`/`GgufTensorReader` dequantize row by row. Validated on
  Qwen2-0.5B Q8_0 -> Q4_K: 169 Q4_K tensors, loss `4.1791 -> 4.9034`.
- **Native LFM3-VL vision** - `Lfm3VlVisionEncoder` reads the vision `mmproj`
  (linear patchifier, fourteen pre-norm blocks alternating gated depthwise 2D
  convolution and bidirectional grouped-query attention with axial 2D RoPE, and
  the 2x2 merge projector). `Lfm3VlRuntime` scatters the projected features into
  the expanded `<|image|>` placeholders and runs the ordinary LFM3 decoder;
  `GgufSmokeProbe vl` captions an image end to end.
- **llama.cpp tokenizer parity** - the pre-tokeniser is chosen from
  `tokenizer.ggml.pre` (with the architecture as fallback) using llama.cpp's
  tiktoken variants for Qwen2/Qwen3, Qwen3.5, Llama 3 `ignore_merges` and
  cl100k, and both merge loops now break ties leftmost-first. Token ids match
  llama.cpp on its own qwen2, llama-bpe, gpt-2 and phi-3 fixtures.

### Changed

- Version bumped to **1.1.1.0**.
- Added the encoding CI guard and `CONTRIBUTING.md`.

### Fixed

- LFM3 per-head `attn_gate` weights now load in every mode. Streaming and
  quantized-resident loads allocated a one-column placeholder instead of the
  `[hidden, heads]` gate, so the first forward threw
  "RawQuantizedData is null and no float fallback available".
- Selecting an `asr` encoder-decoder model (Nemotron ASR) or a `clip` `mmproj`
  as a chat model now fails with a clear message instead of a loader error.
- Equal-rank BPE and equal-score SentencePiece merges no longer split runs of
  spaces or punctuation out of order.
- LFM2/LFM3 GGUFs (`tokenizer.ggml.pre = lfm2`) are no longer tokenised with
  the GPT-2 pattern. LFM3-1.7B now answers a templated `2+2` prompt with `4`.
- Existing `.smm` tokenizers that store `gguf_pre` migrate to the correct
  variant; ones converted from `tokenizer.json` before this change need a
  re-conversion to gain llama.cpp-identical ids.
- Remaining mojibake in source comments and samples.
- UTF-8 text is accepted as ASCII punctuation throughout the tree.

## [1.1.0.0]

### Added

- **Record-aware training batch source** — new `ITrainingBatchSource`; `DataLoader` implements it, and `RecordDataLoader` streams batches from an `IRecordSource` through an `IRecordBatchStrategy` (the SFT batcher) with the same `maxBatches`/`skipBatches` semantics. This makes checkpoint cursors and step budgets work for record-shaped data.
- **`TrainLoop` record-aware overload** — the loop now accepts any `ITrainingBatchSource`. The existing `DataLoader` constructor is retained unchanged and delegates to the new overload, so no existing call site or binary contract changes.
- **SFT integration path** — `SftBatcher`, `TokenizedExample`, `ConversationTokenizer`, `DataRecord` and the record adapters can now feed `TrainLoop` through `RecordDataLoader`.
- **GPU inference: LayerNorm + dense GELU FFN** — `GpuInferenceEngine` now runs GPT-2/BERT-style models (LayerNorm final/block norms plus a dense `W1 → GELU → W2` FFN) on CUDA/OpenCL instead of falling back to the CPU. Adds a LayerNorm forward kernel, a dense-FFN path in `GpuBlock`, a GELU pointwise kernel, and accepts `FfnKind.Dense` with GELU in `CheckSupported`/`ValidateSupported`. RMSNorm/gated inference is unchanged, and GPU **training** still requires RMSNorm + gated FFN. Verified by new kernel/engine tests and a real TinyStories `.smm` on the OpenCL backend (`Inference on ilgpu`); the model/inference suite is 3150 green.

### Notes

- Additive only: no existing public type, method or constructor signature was removed or changed.
- Pinned by `RecordDataLoaderTests` alongside the existing `ConversationTokenizerTests` and `SftBatcherTests`.

## [1.0.9.0]

### Added

- **Tool-call recovery with a Loose tier (`ToolCallRecoveryMode`)** — `ChatSession.ToolCallRecovery` (exposed on `IChatSession`) is `Lenient` by default, `Strict` restores native-format-only parsing, and `Loose` adds unique-best fuzzy matching. The strict per-format parser still runs first; only when it fails does recovery scan up to eight balanced JSON objects (and fenced code blocks), tolerate trailing commas and missing closing braces, normalize OpenAI-style `function`/`tool_call`/`call` envelopes, parse stringified `arguments`/`args`/`parameters`, and resolve the tool name by exact match, separator-insensitive alias, or an argument shape that fits exactly one registered tool. The choice payload keeps its historical `present_choices` preference but also recognizes any registered tool whose name contains "choice" or whose schema declares a `choices` property. Argument names match across case and separators in every mode (`action_type` binds to `actionType`); `Loose` additionally repairs near-miss spellings with Damerau-Levenshtein distance (one edit for short names, two for longer ones, unique best only) and refuses to guess when an argument looks like a filesystem path. Tool names that differ only by case or separators are refused at registration, parameters that differ the same way are reported, and ambiguous matches at any stage stay unresolved. Free-form prose is never mined for a call and arguments are never invented. Pinned by `ToolCallRecoveryTests`, `ToolIdentifierTests`, and `ArgumentBindingTests`.

- **Format-correct retry advice after a tool-call error** — a reflection tool's missing/invalid argument, or an unknown tool name, now returns an `invalid_arguments`/`unknown_tool` result containing a `Did you mean:` example in the session's active format (SharpMind tags, Qwen JSON, QwenXml, Mistral, Llama 3, or Gemma including its `args` key). The example keeps the arguments the model supplied and fills only the missing required ones with sample values; the model sees it as the tool result and retries in the same turn (the agentic loop already feeds every result back). Unknown tool names also carry the closest registered name for the suggestion, never for dispatch. The prompt's example builder moved to `ToolCallExample` so the taught shape and the advice cannot drift.

- **`GgufSmokeProbe toolprobe` temperature, repetition, and recovery sweeps** — `toolprobe <file> [maxTokens] [prompt] [temp=T | temps=A,B,C] [reps=N] [mode=strict|lenient|loose]` loads a model once and reports how many runs produced a parsable tool call per temperature, so prompt, format, and recovery decisions can be measured instead of guessed.

- **Qwen3.5 hybrid Gated DeltaNet support (`qwen35`)** — Qwen3.5-0.8B and the MiniCPM-V 4.6 text backbone now load and run end to end. Adds Gated DeltaNet linear-attention layers (causal depthwise conv, L2-normalized Q/K, gated delta recurrence, SiLU-gated RMSNorm), the 3:1 linear/full-attention schedule derived from `full_attention_interval`, gated full attention with a fused query+gate `attn_q` projection, Qwen3.5's `post_attention_norm`-as-pre-FFN mapping, SSM metadata parsing, `DeltaNetCache` in the standard/speculative/Medusa/server cache paths, and the associated weight mapping and streaming support. Verified on `Qwen3.5-0.8B_Q8_0`, `Qwen3.5-0.8B_Q4_K_S`, and `MiniCPM-V-4_6-Q8_0` (text-only GGUF). The model/inference test suite remains green (454 tests).

- **Training: vocabulary suggestion, automatic append-only tokenizer growth, and warm restart** - **Suggest vocab…** analyses the job's *full* corpus (no sampling) and reports the smallest BPE vocabulary that meaningfully compresses it, applying it as the Vocab target only when growth is worthwhile ("no growth needed" otherwise). Growth is automatic: when a training run finds the Vocab target above the cached tokenizer's size, it grows the tokenizer append-only (`BpeTrainer.GrowAsync`) over the full corpus and saves it beside the job - existing specials, byte tokens and merge rules are replayed in rank order and only new merges are appended, so every old token ID keeps its exact meaning. Because the embedding widens, that run switches from a strict resume to a warm restart: `Checkpoint.LoadForWarmRestart` copies the overlapping rows (the head is weight-tied, so only one `[V, H]` tensor changes), `WeightInitializer.InitializeNewEmbeddingRows` fills the new rows with normal draws scaled to the reused rows' standard deviation, and training restarts at step 0 with a fresh optimizer and schedule. A checkpoint whose recorded vocabulary differs from the model is likewise warm-restarted automatically instead of failing, and a strict resume onto a different vocabulary remains blocked with an actionable error (`TrainConfig.ExpectedVocabSize`, with `vocabSize` recorded in checkpoint metadata). New `VocabSuggester`/`BpeGrowthAnalysis` expose the per-merge savings curve. Pinned by `VocabSuggesterTests`, `BpeGrowTests`, `CheckpointWarmRestartTests`, and `GuardVocabTests`.
- **Training: expert-residency telemetry and heat-profile pre-warming** — `TransformerWeights` now reports what MoE streaming actually touched: `GetExpertRouteCounts()` (per-layer, per-expert route counts), `GetPinnedExperts()`/`GetResidentExperts()`, a per-token `ExpertMisses` counter with `GetExpertMissesPerLayer()`, and `ResetExpertResidencyStats()` to clear between runs. A new `ExpertHeatProfile` (`FromRouteCounts`/`TopExperts`, JSON round-trippable) can be passed to `ModelFactory.CreateWeights(expertHeat:, initialPins:)` and is persisted in a `.smm` under metadata key `smm.expert_heat`, so the CUI `SessionLauncher` can pre-warm the hottest experts for a residency budget instead of cold-starting every layer. An explicit `InitialPins` list overrides the profile, and with neither the pin selection is byte-for-byte unchanged. Pinned by `MoeStreamingResidencyTests` (heat-profile selection/round-trip, pre-warm from profile and from an explicit list, `.smm` round-trip, and route/miss reset).
- **Storage: `DeviceProfile` and a sequential-read benchmark** — `SequentialReadBenchmark` measures random-access storage throughput (1 MiB buffer, 256 MiB default cap; `Measure`/`MeasureAsync`) and returns a `DeviceProfile` (`BytesRead`, `ElapsedSeconds`, `SequentialReadBytesPerSecond`/`MiBPerSecond`, `IsValid`, `Unknown(source)`); missing/empty/IO-failing paths yield `Unknown` instead of throwing. Pinned by `SequentialReadBenchmarkTests`.
- **`IChatSession.WarmupPrefillAsync` is part of the public chat contract** — hosts that hold only `IChatSession` can prefill/restore a saved session cache and surface its progress, instead of reaching for the concrete `ChatSession`. The CUI already uses the concrete method before showing the chat; the interface now exposes the same operation for other hosts and test doubles.

- **Full BERT-family encoder support — `bge`, `roberta`, `xlm-roberta` and `albert` now encode end to end (previously only the streaming plumbing worked; the tensors were silently mis-mapped).** BERT is post-norm, learned-position and LayerNorm-with-bias — three things the decoder-shaped loader assumed away. `GgufLoader` resolves the family to `PositionalEncoding.Learned` (`xlnet` stays `NoPE`, everything else `RoPE`) and reads the encoder metadata: `tokenizer.ggml.token_type_count`, `{arch}.pooling_type`, and `{arch}.attention.layer_norm_epsilon` (BERT stores its real epsilon under that key, not the `_rms_` spelling the loader only knew). A new `PoolingType` enum (`None`/`Mean`/`Cls`/`Last`, llama.cpp-compatible) plus `ModelConfig.Pooling`/`NumTokenTypes`/`HasTokenTypes`/`PostNormResidual` carry it. The block forward gained a `PostNormResidual` order — `x += attn(x); x = attn_output_norm(x); x += ffn(x); x = layer_output_norm(x)`, with the FFN reading the post-attention-normed state — gated by the config flag so the pre-norm decoder path is byte-for-byte unchanged. The two per-layer output norms are mapped (`attn_output_norm`→`Norm1W`/`Norm1B`, `layer_output_norm`→`Norm2W`/`Norm2B`) and excluded from the *global* `output_norm`/`token_embd_norm`→final-norm branch they used to fall into; weight **and** bias are loaded (the `NormLayer` biases are allocated only for LayerNorm, since `RmsNormLayer` ignores a null bias). Segment embeddings reach a new `TransformerWeights.TokenTypeEmbedding` (`[NumTokenTypes, HiddenDim]`, from GGUF `token_types.weight` `[hidden, types]`) added into every token, and `Transformer.EncodeHidden` / `PooledEmbedding` expose the final-normed hidden state and CLS/mean/last pooling with optional L2 normalisation. Validated on `bge-small-en-v1.5-q8_0`: `LoadMode.Streaming` reproduces the full load's `EncodeHidden` **bit-for-bit** (0 mismatches across 3072 elements), max magnitude ≈ 5.05 with a unit-norm CLS embedding, and `BertEncoderTests` pin the metadata parse and streaming==full on a synthetic BERT GGUF (2708 tests green).

- **Full Gemma-4 support (`gemma4`)** — Gemma-4 is a hybrid-attention decoder with per-layer input embeddings. `GgufLoader`/`ModelConfig` now read the whole geometry: dual head sizes and rotary spans (256-dim heads and a 10k RoPE base on sliding-window layers, 512-dim heads and a 1M base on the period-6 full-attention layers, via `key_length_swa`/`value_length_swa`/`rope.dimension_count_swa`/`rope.freq_base_swa`), the `sliding_window_pattern`, trailing KV sharing (`shared_kv_layers`, with `KvSourceLayer` reproducing vLLM's `n_layer_kv_from_start - (is_swa ? 2 : 1)` map), unweighted value RMSNorm, `attention_scale = 1.0` (not `1/sqrt(head_dim)`), per-layer `layer_output_scale`, and `final_logit_softcapping = 30`. Two new layers implement the per-layer-embedding tail llama.cpp calls `inp_per_layer`: `PerLayerInputs` builds `[NumLayers, tokens, PerLayerEmbdDim]` from `per_layer_token_embd` (kept as raw quantized bytes — a float copy would be ~11 GB) and the `per_layer_model_proj` projection + norm, and `PerLayerEmbedding` runs each block's `inp_gate`→GELU→·layerInput→`proj`→`post_norm`→residual and applies the layer output scale last. The embedding scale is `sqrt(hiddenDim)` (llama.cpp's `1/sqrt(n_embd)` is applied inside the PLE projection). `SharpMindConfig.ForModel` resolves `gemma4` to the GELU/GeGLU/RMSNorm decoder preset. Validated end-to-end on `gemma-4-E4B-it-Q4_0`: a greedy decode with llama.cpp's default sampling (no repetition penalty) reproduces llama.cpp's completion token-for-token.


- **Training: best checkpoint tracking** — TrainLoop now saves to best/ on improved validation loss when evaluation is configured.
- **Training telemetry** — Extended TrainStepResult with TokensThisStep, TokensSeen, TokensPerSecond and optional ValLoss; added EvalResult type, TrainConfig.EvalInterval and an optional evaluate callback to TrainLoop.RunAsync (invoked on interval, with ValLoss propagated to logged steps); Checkpoint/CheckpointMeta now carry an Extra metadata dictionary (round-tripped to meta.json) for base fingerprints, hashes and other lineage fields.

- **Chat session config helpers** — Added IChatSession.SetSamplingConfig/SetGenerationConfig (default interface implementations) and concrete overrides on ChatSession so hosts can bulk-apply SamplingConfig (temperature/top-k/top-p) and GenerationConfig (max new tokens, repetition penalty/window, and stop tokens/strings when provided). AgentBuilder.SamplingConfig is now settable and ChatSession.SetSamplingConfig propagates it when an agent builder is present. SessionLauncher maps SessionOptions.Sampling/Generation through these helpers.

- **CUI: streaming cache layers option** — Added SessionOptions.ResidentWindow (default 1) to control TransformerWeightsStreaming.ResidentWindow for streaming loads. ModelFactory.CreateWeights accepts an optional ResidentWindow parameter (default 1) passed to the streaming initializer, SessionOptions.CopyTo preserves it, the CUI OptionsView exposes a 'Cache layers (streaming, 0 = none)' field, and SessionLauncher passes options.ResidentWindow through. SessionOptionsCloneTests now guards DesiredResidentExperts and ResidentWindow.

### Changed

- **Tool-calling sampling is now greedy** — `SamplingConfig.ToolCalling` uses temperature 0 (was 0.4). A tool call has one correct shape, and in measurement sampling only added malformed JSON and separator drift (Qwen2.5-1.5B parsed 3/3 calls at 0.0–0.4 but only 2/3 at 0.6, and 0.2–0.4 sometimes comma-joined two choices onto one line). The creative presets used by writing agents are unchanged.

- **CPU decode: Q8_0 wide matmul shares activation loads across two row groups** — the wide kernel already kept sixteen output rows cache-hot, but called the single-group dot twice and reloaded/re-broadcast each activation quartet. A paired microkernel keeps one accumulator per group and shares the activation work while preserving each row's block accumulation order. Vocabulary-sized heads stay on the single-group path, where the larger pair count makes the extra live registers a loss. Decode scratch up to 8 KiB now stays on the stack instead of renting from `ArrayPool`, and hot-path `TensorShape.Dims` allocations were removed from norms, activations, FFN, and projection reshape. Interleaved full-model A/B on Qwen2-0.5B-Q8_0: **130.63 → 110.71 ms/token (~15% lower)**; Qwen3-0.6B-Q8_0: **116.49 → 103.13 ms/token (~12% lower)**. Greedy token IDs are unchanged, and the full suite is 2929 green. `GgufSmokeProbe` gained `bench`, `benchab`, and `widebench` for repeatable, frequency-drift-resistant comparisons.

### Fixed

- **Resuming after the training sources change no longer stalls replaying a stale data cursor** - the data loader's positional cursor (`batchesConsumed`) indexes the corpus it was recorded against. After adding or removing sources, replaying it walked the *new* corpus (re-cleansing and re-tokenising it pass after pass) with no output, so the run appeared hung right after "Training … steps". The run now resets the cursor when the source fingerprints change; every checkpoint records a compact `dataFingerprint` so a later resume onto a different corpus also starts at the head; and a long replay reports `Data cursor: replayed N/M batches…` instead of staying silent. Pinned by `ResumeCursorTests` (a different fingerprint does not skip, a matching one still does).

- **Sliding-window inference keeps absolute RoPE positions instead of resetting to cache length** — after `TrimToLast` dropped early rows, generators fed the next token at position `cache.Length`, rotating it as if the conversation had restarted. `Prefill.ForwardLastLogitsChunked` now accepts `startPosition`; `StandardGenerator`, `SpeculativeGenerator`, `MedusaGenerator` and `GpuInferenceEngine` track the absolute position separately from cache length; and RoPE tables cover `max(MaxSeqLen, EffectiveInferenceCacheLength)`. Speculative and Medusa rollback now trims at round boundaries, snapshots and replays accepted tokens for non-truncatable short-conv caches, and Medusa reserves room for the whole draft batch before forwarding (it could previously write past a small sliding-window cache). `ChatSession` re-prefills instead of truncating recurrent caches. Pinned by `AbsolutePositionTrackingTests`, including speculative/Medusa small-window overflow tests, plus the standard-generator trim comparison and `ShortConvRollbackTests` (speculative/Medusa rejection on LFM2 short-conv caches must reproduce the greedy token stream).
- **Generation stops at the declared context instead of throwing from a RoPE table lookup** — a sliding window can keep the cache small, but absolute positions still advance; once they reach the model's declarable range there is no rotary row to read. `ModelConfig.MaxPosition` (the larger of `MaxSeqLen` and the effective cache length) now drives the RoPE tables, `Transformer`/`Prefill` reject an over-long prompt or direct forward with a clear context-window error, while `StandardGenerator` stops at that boundary, `SpeculativeGenerator`/`MedusaGenerator` shorten their final draft rounds to use the remaining slots instead of stopping a full round early, and engine-backed generation stops there rather than throwing mid-stream. Pinned by `ContextLimitTests`.
- **Speculative and Medusa caches can be reused across chat turns** — both generators now expose `CacheTokens`/`CurrentGeneratedIds`/`OnTokenGenerated`, keep resident ids in step through accepted drafts, rejection replay, trims, and short-conv rollback, and implement `SetCacheTokens`/`TruncateCache` bookkeeping. A stop-token rollback leaves the cache unvouched (`null`) rather than claiming a stale prefix, while a clean extension stays usable, so `ChatSession` no longer resets a warm LFM2 short-conv cache on every turn. Pinned by `SpeculativeMedusaCacheReuseTests` and the short-conv rollback tests.
- **Out-of-bounds and stale-view fixes in tensors, Q6_K tails, streaming weights, and GPU inputs** — `Tensor.DataPtr` now includes the view offset; Q6_K scalar/AVX2/FMA tails and `ReadQ6K_Scalar` bound-check the final 16/8-value groups instead of reading past the block; streaming block load/free now uses `HasAttachedWeights` and keeps `ResidentWindow` at least one layer; short-conv kernel adoption marks the kernel as unowned so disposal no longer frees borrowed weights; GPU prefill/decode reject token ids outside the vocabulary and CE validates labels before the device gather/kernel. Pinned by `TensorTests`, `VecDotTests`, `GpuInferenceEngineTests`, `LossKernelTests`, and the LFM2 short-conv suites.
- **Gradient dispatch no longer asks for non-existent FMA/AVX2 activation/backprop kernels** — `MappingBuilder` maps FMA/AVX2 to the AVX2 `layernormrow` and activation-gradient targets, SSE/unknown to scalar, and training/gradient-linear kernels only to implementations that exist. This fixes `Method ApplyLayerNormRow has no target for option 'fma' under 'layernormrow'` on FMA hosts. Pinned by `GradientMappingTests`.
- **Gradient accumulation now scales the summed microbatch gradients before clipping and the optimizer step** — each microbatch contributes a mean gradient, but the loop used their sum, making the effective learning rate and pre-clip norm `GradAccumSteps` times too large. `Gradients.Scale` now divides by the actual accumulation count first. Pinned by `TrainLoopEngineTests` (two +2 microbatches reach the optimizer as 2, not 4).
- **Checkpoint retention keeps the newest rolling checkpoints, and step parsing is numeric** — the pruning query sorted newest-first and then deleted from the front, removing the checkpoints it was meant to keep; `ParseStep` also returned 0 for every valid `step-*` name because its prefix test was inverted. `ParseStep` now parses the number, `FindLatest` handles non-zero-padded names, and pruning skips the newest `KeepRecent - 1` others. Checkpoint writes now stage complete files and publish them with same-volume renames (meta last), and reads use exact-length reads so a truncated `model.bin` fails with a clear `InvalidDataException` instead of silently loading partial weights. Pinned by `CheckpointRetentionTests`, `CheckpointTests` (numeric latest, overwrite failure leaves the old checkpoint intact, truncated model), and the GPU resume loop.
- **AdamW excludes `RmsNormLayer.weight`/`LayerNormLayer.weight` from weight decay** — the default no-decay list only had `norm.weight`/`layernorm.weight`, which do not match the names the layers actually expose. The list now also matches `rmsnorm` and `layernorm`. Pinned by `AdamWDecayTests`.
- **Evaluator loss is weighted by real tokens, and its accuracy progress reaches 100%** — batch means were averaged equally regardless of `RealTokenCount`, and `NextTokenAccuracy` reported `(samples-1)/samples` on the last sample. It now accumulates `loss * RealTokenCount` over the total and reports `(i+1)/samples`. `LogInterval = 0` also disables step logging instead of dividing by zero. Pinned by `EvaluatorTests` and `TrainLoopEngineTests`.
- **Model weight ownership is explicit at the server, desktop, sizer, and browser hosts** — `LoadedModel` now carries and disposes the `TransformerWeights` its `Transformer` borrows, and `ModelManager` disposes partially initialized weights when loading or transformer construction fails. `TrainRunner` and `ModelSizer` hold training weights in `using` scopes, the WASM `EngineState` disposes the transformer and its weights on unload, and `SessionLauncher` releases weights if initialization or transformer creation throws. The server CLI also accepts `--models-dir` (the spelling it emits when spawning its service) as an alias for `--models`.
- **Data pipeline cannot hang or silently drop distinct documents** — `VocabularyBuilder` now bounds random root+suffix attempts and throws a clear error when `Affixes=0` or the finite word space cannot reach `VocabSize`, instead of spinning forever. `BlacklistFilter` with no terms passes documents through rather than matching every word boundary, and `DeduplicateFilter` uses SHA-256 instead of the process-randomised 32-bit `string.GetHashCode`, so collisions cannot drop distinct documents. Pinned by `PseudoLanguageGeneratorTests`, `SafetyStageTests`, and `BuiltInStageTests`.
- **Tokenizer pre-tokenisers round-trip, and the Llama/Qwen converters select the right one** — `TokenizerFile` serialises `Cl100kPreTokeniser` as `"cl100k"` and parses `cl100k`/`cl100k_base`/legacy names instead of silently downgrading to GPT-2. `LlamaConverter` selects Cl100k when a Llama-3 header token is present (Llama 2 stays GPT-2), and `QwenConverter` uses Cl100k and no longer re-adds its default specials as additional tokens. Pinned by `TokenizerFileRoundTripTests`.
- **Corpus hashing and JSON ingestion stream instead of materialising whole files** — `SourceHasher` appends each file in 80 KiB chunks, and `FusechatSource` deserialises the root array one entry at a time with `JsonSerializer.DeserializeAsyncEnumerable` instead of building a multi-GB `JsonDocument`. Pinned by `FusechatSourceTests` and the existing `SourceHasherTests`.
- **Tool and server guard hardening** — `GitTool` rejects global options that bypass the read-only guard (`-c`/`--config-env`, `--exec-path`, `--git-dir`, `--work-tree`, `--output`, external diff/textconv, and mutating subcommands), while `GrepTool` prunes ignored directories instead of traversing them and applies a finite regex timeout. Server API-key checks now use fixed-time SHA-256 comparisons, and `StartBackgroundAsync` observes/logs a failed background start instead of losing the exception.
- **Training exports keep their resolved `.smm` location, and old checkpoints still warm-restart** — an unsaved job's blank export path now resolves to `DefaultFolder/{Name}.smm` beside its tokenizer (no extra `{Name}/` folder), and a successful run writes the resolved path back to `TrainJobSettings.ExportPath`, with the progress screen and wizard `RefreshAll` repopulating the Export field, so the retained path is visible. When a checkpoint predates the `vocabSize` metadata, the runner reads the embedding element count from `model.bin` and forces the same warm-restart path, preserving the old embedding rows instead of failing a strict resume. Pinned by `TrainJobSettingsTests` and `CheckpointTests`.
- **Warm restart now continues the optimizer and step counter, including across a grown vocabulary** — `Checkpoint.LoadForWarmRestart` accepts the optimizer and migrates state by parameter name/shape: unchanged tensors copy verbatim, a grown 2-D embedding copies its overlapping rows, and new rows start with zero moments. `TrainConfig.StartStep` lets the loop resume at the base checkpoint's step so the LR schedule and reported step continue instead of restarting at 0. The CUI passes the migrated optimizer and starts at the old step; strict resume remains unchanged. Pinned by `AdamWWarmRestartTests` and `TrainLoopEngineTests`.

- **Training runs no longer silently return to the wizard as "interrupted" while unattended** — the only path to the `Error == "cancelled"` branch was the Interrupt button, and that button held default focus (`_interruptButton.SetFocus()`), so a stray Enter/Space — or a click bottom-left of an idle terminal — cancelled a long run. The read-only log now takes focus instead (arrow keys scroll it), and Interrupt asks for confirmation with **"Keep training" listed first as the dialog default**, so a stray key dismisses the prompt safely. `TrainRunner` also now reports `OperationCanceledException` as a user interrupt only when `cancellationToken.IsCancellationRequested`; any incidental cancellation (a framework timeout, a linked token) is surfaced as a real failure with its type and message, so the next occurrence identifies its true cause.
- **The training wizard no longer silently rewrites legacy QAT targets** — the list offered only K-quants and the stored-name mapping collapsed a saved `Q8_0`/`Q4_0` job onto `Q8_K`/`Q4_K`, changing the target on save. `Q8_0` and `Q4_0` are now their own entries and the mapping (centralised as `TrainingModelOptions.QatLabels`/`QatIndexFor`/`QatStoredName`) round-trips every name losslessly.
- **QAT problems are caught before tokenizer/model build, and the model vocab is padded to fit** — `TrainingModelOptions.ValidateQat` checks `HiddenDim` up front (a multiple of 32 for `Q8_0`/`Q4_0`, of 128 for the K-quants) with a clear message, and `ResolveModelConfig` rounds the **model** vocab up to the target's block alignment without touching the tokenizer (safe because the tokenizer only emits ids below its own vocab). `TrainRunner` logs the padding and returns a clear error when `HiddenDim` cannot be fixed.
- **Training export paths default beside the job file, not the shared training folder** — a new `TrainJobSettings.SourcePath` remembers the `.smmt` a job was loaded from or saved to (runtime-only: `[JsonIgnore]`, never written into the job file or the dirty-tracking payload), so a blank `ExportPath` resolves `ExportFolder`/`ExportFilePath`/`CheckpointDir` beside that job file. An unsaved job still falls back to `DefaultFolder`, and an explicit `ExportPath` still wins. The wizard tracks this via `SourcePath` instead of a private `_savedPath`, and new jobs no longer prefill the last-used export folder (`AppSettings.ResolvedExportFolder` removed). Pinned by `TrainJobSettingsTests` (anchoring, explicit-path precedence, and `SourcePath` never serialized).
The `{Name}.tokenizer.json` cache follows the same rule: `TrainJobSettings.TokenizerFilePath` defaults beside the job's `.smmt` (via `SourcePath`) rather than into the shared training folder, so a job's tokenizer sits with its checkpoints and export. `TrainRunner` uses it in place of the old `DefaultFolder`-based path. An explicit `TokenizerCachePath` still wins, and an unsaved job still falls back to `DefaultFolder`. Pinned by `TrainJobSettingsTests`.

- **The Jinja chat-template engine now renders Gemma-4's template, so chat no longer ignores the user's message** — Gemma-4's `tokenizer.chat_template` uses features `JinjaTemplateFormatter` did not implement, so the chat path (which resolves the formatter from the stored template via `ChatPromptFormatterFactory`) produced a malformed prompt: `{% macro %}` bodies executed inline as literal text and `message.get('content')` evaluated to nothing, dropping the user's content entirely, which surfaced as the model replying about "a simple boolean value, `True`" to *"what is the capital of america"*. The evaluator is restructured around Jinja2's operator precedence and gains the missing constructs: `{% macro name(a, b=default) %}…{% endmacro %}` definitions with positional, keyword and defaulted arguments (including recursive calls), `{% set name %}…{% endset %}` capture blocks, method calls (`.get(key[, default])`, `.split(sep)`, `startswith`/`endswith`/`keys`/`values`/`items`), the `trim`/`upper`/`lower`/`string`/`length`/`list`/`join`/`first`/`last`/`default(v[, flag])`/`dictsort`/`map('upper')`/`tojson` filters with chaining, the `is mapping`/`is sequence`/`is boolean`/`is none`/`is string`/`is iterable`/`is defined`/`is true`/`is false` tests (`is not …` included), `in`/`not in` with a non-literal left-hand side and list/dict/string containers, `for key, value in … | dictsort` tuple unpacking, `range(n)`/`range(a, b)`, list literals, and inline `X if C else Y` conditionals. `Format` always exposes `tools`/`custom_tools` (empty when none) and `preserve_thinking` so templates that test them see a falsy value rather than an undefined-variable error. The dead pre-rewrite scanner helpers were removed. Pinned by `Gemma4ChatTemplateTests`, whose single-turn, multi-turn and tool-declaration outputs are byte-for-byte the rendering of the same template by Python Jinja2, and confirmed end-to-end on `gemma-4-E4B-it-Q4_0` (chat now answers *"The capital of France is Paris."*).

- **Gemma-4's `per_layer_model_proj` was loaded transposed, garbling every layer's per-layer input** — the global was routed through `ModelLoaderBase`'s top-level float path, which dequantizes straight into `target.Data`, unlike the block F32 path that transposes GGUF `[in, out]` weights into SharpMind's `[inFeatures, outFeatures]` layout. Copied verbatim, a `[n_embd, n_embd_per_layer * n_layer]` weight was applied as Wᵀ, so the per-layer projection was wrong and every block's per-layer-embedding tail fed corrupted input — the model emitted symbol soup instead of text. The top-level path now transposes a 2D global declared in GGUF order (same `[ne0, ne1]` as the file, i.e. a linmath weight), while the position/token-type tables (declared with reversed SharpMind dims so a verbatim copy is already correct) are left untouched. Pinned by `Gemma4WeightLoadTests.PerLayerModelProj_LoadsTransposedIntoInOutOrder`, which builds a synthetic gemma-4 GGUF and checks the loaded orientation element-by-element.

- **Encoder models (BERT/bge) load and run in `LoadMode.Streaming` instead of dying at the first forward or producing all-zero logits** — streaming weight loading was gated on `DecoderArch`, so an encoder never received per-layer weights (`[q_proj] RawQuantizedData is null and no float fallback available`). Streaming is now arch-agnostic: `IArchitecture` exposes its `Blocks` and a `BeforeBlock` per-layer hook (both defaulting to no-op so external implementers keep compiling), `EncoderArch` implements them, `Transformer` takes `_blocks` from `arch.Blocks`, and `ModelFactory` wires the load/free/preload callback for any `TransformerWeightsStreaming`. Separately, `AllocateInferenceBlockWeights` (streaming, and `LoadMode.Full` with `quantizedResident`) defaulted `Norm1W`/`Norm2W` to zeros where `AllocateBlockWeights` (full) defaulted them to `Tensor<float>.Ones`. That default is harmless for models that carry `attn_norm`/`ffn_norm` tensors (they overwrite it during load), but BERT/bge has neither, so streaming kept zeros and every block collapsed to zero. The inference allocator now matches the full one (identity norms). Verified on `bge-small-en-v1.5-q8_0`: streaming reproduces the full path's per-block magnitudes and non-zero logits, `Qwen2-0.5B` streaming is unchanged, and 2706 tests stay green.

- **BERT streaming no longer drops its dense-FFN biases or over-reads a learned position table** — two latent bugs surfaced the moment a real encoder ran through streaming. `Transformer.AddPositionEmbeddingInPlace` used `Shape.Rows` as the batch count, but for the `[B, S, H]` embedding that is `S`; with `S > 1` (any full-sequence encode) it indexed `b * S * H` out of the element array (`IndexOutOfRangeException`). No earlier model reached it — learned positions were only ever wired for `NoPE`/`RoPE` models — and the method is now shape-driven. Separately, `AllocateInferenceBlockWeights` never allocated `Wf1Bias`/`Wf2Bias`, and `FfnLayer.SetWeights` only pushed a bias alongside a float weight, so a streaming load silently dropped every dense-FFN bias and diverged from the full load. Both are now allocated for `FfnKind.Dense` and pushed on their own when there is no float weight. Pinned by `BertEncoderTests.StreamingLoad_EncodeHidden_MatchesFullLoad`, whose bit-equality plus magnitude checks caught both.

- **Model loads retry through a transient Windows share/lock, and `TempDirectory` teardown survives an AV scan** — antivirus/indexers on Windows can hold a freshly written .gguf/.smm open for a few milliseconds (usually without `FILE_SHARE_DELETE`), which surfaced as intermittent `The process cannot access the file ... because it is being used by another process` failures in CI — both when a load was opened right after an export (the `StreamingLoad_*` suite) and when a test temp dir was deleted at teardown. Metadata/tensor-data opens (`SmmLoader`, `GgufLoader.LoadMeta`, and `WeightStreamFactory` via `ModelLoaderBase`) now go through `ModelFileIo`, which retries only the two sharing/lock violations (`ERROR_SHARING_VIOLATION`/`ERROR_LOCK_VIOLATION`) for a bounded ~1.9 s before failing — a missing file still throws immediately. `TempDirectory.Dispose` retries its recursive delete the same way and leaves a stray temp dir behind rather than failing the test. Pinned by `ModelFileIoTests` (an exclusive `FileShare.None` handle clears the retry path; a missing file throws without waiting).

## [1.0.8.0]

### Added

- **Parallel `LoadMode.Full` weight loading, on by default** — a full load is dominated by per-tensor seeks and dequantization, and both are independent per tensor, so the work parallelizes almost perfectly; it was previously forced through a single-threaded, file-order loop. Both loaders now partition the model's tensors by the transformer block they resolve to, balance the partitions by on-disk byte size (so no worker draws a 30x-larger slice than another), and load them concurrently — each worker on its own file stream, letting the OS spread the reads across the page cache — while the tensors that aren't block-scoped (embedding, output head, final norms) and the non-block tail stay on the calling thread. The new `maxParallelLoadDegree` argument on `ModelFactory.CreateWeights` / `GetModelLoaderFor` and the `SessionOptions.MaxParallelLoadDegree` property control it: `0`, the new default, means one worker per core; `1` keeps the original sequential loop byte-for-byte; `2`+ caps the degree. The resulting weights are byte-identical at every degree — no accuracy or output difference, only wall-clock time — pinned by `ParallelWeightLoadTests` (byte-identity for GGUF and SMM including MoE expert dictionaries, partition balance, progress monotonicity, degree resolution and clamping, cancellation, and the sequential fallback). Across the 14 model/quantization combinations present in both validation runs on a 4-core host, `CreateWeights` (`Create` + `InitializeWeights`) dropped from **279.61s to 124.72s total, a 2.24x aggregate speedup**, per model 1.49x–3.30x (median ~2.1x); a 5.6 GB Qwen1.5-MoE went from ~113–160s to a steady ~83s (~66–68 MiB/s). Inference timings are unaffected. The one real trade-off is that **peak transient memory scales with the degree**, since each in-flight tensor is dequantized before being copied into its destination, so memory-tight hosts should lower the degree or pass `1`; a single-core host and safe-I/O mode (`useSafeIo: true`, i.e. WASM) ignore the request and load sequentially, `LoadMode.Streaming` is untouched (it already loads one layer at a time on a background task), cancellation still aborts mid-load, and a failure surfaces as the original exception rather than an `AggregateException`.

- **`GgufSmokeProbe ref` — an independent forward pass to diff SharpMind against.** `ref <file> [prompt | @promptfile]` rebuilds a model's forward from the GGUF file alone — its own header/tensor parser, its own dequantization, RoPE, attention, dense and MoE FFN, and its own lm head — sharing no loader or kernel code with `SharpMind.Model`, so the two are free to disagree and the disagreement itself localizes the bug. This is what found the F32-router bug fixed below: on the dense control the reference tracked SharpMind's per-block outputs to 4–5 decimal places and reproduced llama.cpp's top token exactly, which made its disagreement on the MoE model decisive (attention matched to 4 decimals; only the routed expert branch diverged). Because a whole-model run across 24 layers is slow, `REF_BLOCKS=n` limits it to the first n layers, `REF_TRACE=1` prints per-layer magnitudes, and `REF_DUMP=<file>` writes the final hidden state for element-wise comparison against llama.cpp's `/embedding`. `fwdmulti <file> <promptfile> single` was added alongside it to run SharpMind's own forward over the same prompt file.

- **Canonical GGUF type-id ↔ `QuantDType` bridge with loud failure for unsupported types** — SharpMind's internal `QuantDType` enum is a convenience index (I8=16, I16=17, I32=18, IQ1_M=21, TQ1_0=22, TQ2_0=23), not the GGUF wire format, so `(QuantDType)reader.ReadUInt32()` silently mis-decoded real IQ2/IQ3 tensors as raw integer types and mis-mapped the rest (IQ4_XS read as I32, BF16 read as Q5_0, MXFP4 as TQ1_0, NVFP4 as TQ2_0, and IQ3_S/IQ2_S colliding with the alias range). All GGUF reads now go through `GgufTypeMap.FromGgufId` and all writes through `GgufTypeMap.ToGgmlType`, which use the canonical `ggml_type` ids; a real GGML type SharpMind does not implement (IQ2_XXS/XS, IQ3_XXS/S, IQ2_S, IQ4_XS, I64, F64, Q4_0/Q4_1 4x4/4x8/8x8 layouts, IQ4_NL 4x4/4x8/8x8, MXFP4, NVFP4) now fails loudly with the tensor name ("… is not supported by SharpMind. Convert the model to a supported format (e.g. Q8_0, F16, Q4_K_M) and try again.") instead of producing garbage weights, and unknown ids are rejected the same way. K-quant S/M/L aliases (100-108) are written as their base type. Pinned by `GgufTypeMapTests` (supported-id → dtype mapping, loud-fail theories for unsupported/unknown ids, alias round-trips, and synthetic-GGUF `GgufWriter` → `GgufLoader` round-trips where a hand-crafted IQ2_XXS header must throw).
- **Functional BF16 (bfloat16) tensors** — llama.cpp models exported as `BF16` (e.g. `Llama-3.2-1B-Instruct-BF16`) previously failed to load (`GGML type BF16 (id 30)` was unmapped); they now load and run end-to-end. BF16 weights are raw-resident (2 bytes/element, each element its own block) and widened to float at dot time via `bits << 16`, mirroring the F16 path: `VecDotBF16`, `QuantizedMatMulBF16` (scalar/SSE/AVX2/FMA serial and parallel), `ReadBF16`, byte counts, the vec-dot/read/matmul registrations, `MappingBuilder`, and the `InferenceLinearLayer`/`LogitOps` compounds. Cross-validated against the C reference in `VecDotTests` (`ref_30_c0/c1.bin`, `refread_30_c0/c1.bin`) across every hardware tier.
- **Mixture-of-experts GGUF support (`qwen2moe`, Mixtral)** — real MoE GGUFs loaded and then failed inside the first forward pass. Detection is one shared predicate (`TransformerWeights.IsMoEGguf`) used by every load path, because it had been computed from a narrower tensor-name check on the streaming path (`".exps."`) than on the others, so streaming built MoE layers from the architecture string while every tensor fell through to the dense `ffn_gate` branch. On top of that: fused 3D expert stacks (`ffn_{gate,up,down}_exps`, GGUF shape `[in, out, num_experts]`) are sliced into contiguous per-expert planes, both when the bytes are read and when the streaming `TensorMeta` scan registers them so each expert's `LinearLayer` is constructed with the right dtype; the plane size comes from the 2D sub-shape rather than the 3D total, because the legacy 32-block types lay blocks out along the last dim — the expert axis here — which over-counted and was not even divisible by the expert count; the router (`ffn_gate_inp`) takes the float path, since routers are unquantized and returning a raw field made the loader store bytes and return before the float path filled `WRouter`; routed experts are sized from a new `ModelConfig.ExpertFfnDim` (`expert_feed_forward_length`) instead of `FfnDim`, which on Qwen1.5-MoE is 4x too wide; and the always-on shared expert (`ffn_{gate,up,down}_shexp`) is loaded and applied, with its `ffn_gate_inp_shexp` sigmoid gate computed **per token** rather than once for the batch. Two ordering bugs that made failures depend on the order tensors happen to appear in the file are also fixed: `ffn_gate_inp_shexp` contains `ffn_gate` and `WRouter` is created with `??=`, so a file with `_shexp` tensors but no `expert_shared_feed_forward_length` let the rank-1 shared gate overwrite the real `[HiddenDim, NumExperts]` router (surfacing as `[router] weightElements=2048, expected=122880`); and the shared-expert branch is no longer gated on that metadata key, with `ResolvedSharedFfnDim` sizing it when the key is absent. `ModelConfig.ResolvedExpertFfnDim` (falls back to `FfnDim`) and `HasSharedExpert` are the accessors. Pinned by `MoeGgufExpertBindingTests`.
- **Mixtral's per-expert tensors bind to their own weights** — Mixtral spells its experts `ffn_gate.{n}.weight`, a bare dotted index with no `.exps.` segment, and only the `.exps.` spelling was recognised. All eight experts therefore fell through to the dense/router branches and aliased one slot — every gate landed in the router, every up in the dense `Wf1` — and weight loading died with `Index was outside the bounds of the array`. `RegexGenerated.ExpertIndex` now recognises the index beside either `.exps.` or an `ffn_{gate,up,down}.` token, which covers all three spellings in use (GGUF `ffn_gate.exps.3.weight`, `.smm` `blk.0.exps.3.ffn_gate`, Mixtral `ffn_gate.3.weight`). Deliberately *not* a bare `\.(\d+)\.`: that also matches the layer index and files the router `blk.0.ffn_gate_inp.weight` under expert 0.
- **`GgufSmokeProbe` gains `bind` and `load1`** — `bind` runs every tensor name in a real file through the same resolver the loader uses and reports any tensor bound to a slot of the wrong size, or with no destination at all; `load1` reads the global tensors plus a single block, which is where "Failed to load weights" crashes live, at ~1.4 GB instead of Mixtral's 45 GB. Both failures above are silent to unit tests because they depend on the tensor names and order in the actual file.
- **More GGUF architectures resolve to the right preset** — `gemma2`, `llama`/`llama2`/`llama3`/`llama4`, `lfm2`/`lfm2moe`, `qwen2`/`qwen2vl`, `glm4`, `deepseek`, `internlm2` and others are now named explicitly in `SharpMindConfig.ForModel` instead of relying on the catch-all. `qwen2` in particular was never listed at all and happened to work only because the unlisted case fell through to the standard decoder preset; it stays on that preset here, so its behaviour is now deliberate rather than accidental. Unknown architectures also keep falling back to the decoder preset — that fallback is load-bearing, since essentially every current LLM is a SiLU/SwiGLU/RMSNorm decoder, and `ModelFactory` already rejects the architectures known *not* to work with a specific explanation. Pinned by `UnsupportedArchitectureTests.ForModel_*`.
- **GGUF-driven `PositionalEncoding`** — encoder architectures (`bert`, `roberta`, `xlnet`) now resolve to `PositionalEncoding.NoPE` instead of inheriting RoPE.
- **Weight loading is cancellable end-to-end (`CancellationToken`)** — `TransformerWeights.InitializeWeights` now accepts a `CancellationToken`, threaded from the callers through `IModelLoader` (`LoadAllWeights`, `LoadLayerWeights`, `LoadGlobalTensors`) into both the GGUF and SMM loaders, and observed between every tensor (the same cadence as the load progress), so an interrupted model load aborts instead of grinding through the whole dequantization pass. Previously the CUI/server wrapped the load in `Task.Run(…, ct)`, but the token only took effect *before* the delegate started — a running load was uninterruptible. The CUI chat launcher and the server's `ModelManager` now pass their existing cancellation tokens into `InitializeWeights`, so quitting a load mid-way surfaces as `OperationCanceledException` (CUI shows "Operation cancelled") and the partially-loaded weights are dropped through the normal disposal paths. Streaming mode forwards the token to its global (embedding/final-norm/head) load — the heavy part of streaming init — while per-layer loads during the forward pass stay cooperative with the generation lifecycle. The parameter is optional throughout, so training, samples, and tests are unaffected.

- **`GgufSmokeProbe kbench` — one decode matmul, measured on its own.** `kbench <q2k|q3k|q4k|q5k|q6k|q8k|q4_0|q4_1|iq4nl|q5_0|q5_1|q8_0|q8_1|f32> [K] [N] [iters] [fma|avx2|scalar]` allocates a weight buffer, runs an M=1 quantized matmul repeatedly and prints the achieved GMAC/s for the parallel and serial entry points. It exists because a whole forward pass multiplies kernel cost by orchestration cost and cannot tell them apart; `run` also gained a `serialmm` flag that forces `ToJigSawMapping(null, false)` so the parallel-vs-serial matmul question can be asked end-to-end too. The buffer is filled `0x11`/`0x22` rather than zeros: an all-zero buffer lets the FMA take a zero-input path and makes the kernel look faster than it is on real weights, while those bytes give half fields that are never 0 or 31, so nothing is a denormal or a NaN. Both the buffer pattern and a 60-call interleaved warmup matter — tiered JIT promotes a method after ~30 calls, and an unwarmed run lets that promotion land mid-measurement, which is worth roughly 1.7x on its own.

### Changed

- **Fast-math approximations now have one definition (`MathEx`)** — the range-reduced degree-6 `exp` polynomial had been copied three times (the AVX2 `ActivationKernels.FastExp`, a private copy in `GradientKernels`, and the scalar `BackpropEngine.FastExpScalar`) and the GELU tanh-approximation constants lived across four files, so tuning either meant editing every copy in lockstep. `SharpMind.Core/MathEx.cs` is now the single source: `FastExp`/`FastTanh` (`Vector256<float>`), `FastExpScalar`, `Sigmoid`, `Gelu`, `GeluDerivative`, and the `SqrtTwoPiInv`/`GeluCoeff` constants, each `[MethodImpl(AggressiveInlining)]`. `ActivationKernels` (GELU/GeGLU/SiLU/softmax), `GradientKernels` (SiLU/GELU backward), `BackpropEngine` (softmax tail lanes) and `MoEFfnLayer` (shared-expert sigmoid) call them, and the hot softmax/norm/ffn entry points gained `AggressiveInlining`. The arithmetic is deliberately identical — same polynomial, clamps and constants — so every output is bit-for-bit unchanged and the 2695-test suite stays green; the only change is that an approximation is now trivially inlinable and has a single definition to tune.

- **Both model loaders are now one implementation (`ModelLoaderBase`)** — `GgufLoader` and `SmmLoader` had grown near-duplicate copies of the whole tensor loop (`LoadAllWeights`, the weight-balanced parallel partition, the four layer/expert/predicate helpers, `LoadLayerTensors`/`LoadGlobalTensors`, `LoadSingleTensor`, and the raw-buffer/dequant handling), so a fix to the load path had to be made twice and could be made only once — which is precisely how the .SMM container ended up missing two GGUF behaviors (fixed below). The shared logic now lives in `SharpMind.Model/Format/ModelLoaderBase.cs`, parameterized by two seams: `LoadIndex()` (GGUF's binary tensor header vs the .SMM JSON index) and `RawByteCount(TensorInfo)` (GGUF's row-aligned `GetRawTensorByteCount` vs the .SMM flat `GetFlatTensorByteCount`). Each loader keeps only its format-specific statics and its index reader. Unifying on the GGUF code path carries documented changes: raw bytes are read straight from the file stream into pooled (block) or fresh (top-level) buffers and dequantized from those bytes through a `MemoryStream`, so the GGUF path no longer performs a second mapped-file read per tensor; fused-expert planes are read one expert at a time off the stream instead of staging the whole 3D stack; and the oversized-tensor guard now runs after the raw bytes are loaded (the .SMM ordering). Weights stay byte-identical — `ParallelWeightLoadTests` (GGUF and .SMM, sequential vs parallel, byte-for-byte) and the full suite stay green.

- **Quantized decode kernels run four independent chains instead of one — Qwen1.5-MoE `Q2_K` decode is 5.6–6.3x faster end to end.** Three separate problems were stacked on top of each other. First, Q2_K and Q3_K unpacked one weight at a time into a stack buffer (divides, per-element indexing) before every multiply; both now widen a packed group straight from memory (`Q2KCodes8`/`Q3KCodes8`, later `Q2KCodesAt`/`Q3KCodesAt` with the byte address and plane shift resolved once by the caller rather than re-derived from the running index inside the loop). IQ4_NL had the same shape of problem and now does a vectorized table lookup instead of indexing `kvalues_iq4nl` per element. Second — and this is what `DOTNET_JitDisasm` on `VecDotQ2K_FMA` showed once the unpack was fast — the hot loop was **latency-bound, not instruction-bound**: the `vpmovzxbd → vpsrld → vpand → vcvtdq2ps → vmulps → vsubps → vfmadd` chain is ~21 cycles, and a *single accumulator* registers a false dependency that makes every iteration wait for the previous one to complete, so the whole chain re-executes serially (24 instructions, 8 MACs, ~21 cycles each). Hoisting the pointer and shift arithmetic out of the loop cut it to 14 instructions and changed nothing, which is how the real cause was isolated. Each 32-value group shares one packed-byte run, one plane shift and two scales, so Q2_K, Q3_K and IQ4_NL now decode it as four chains with four accumulators, and the `vw` values are materialised *before* any FMA — otherwise the scheduler shares one temp register across the four `mul/sub` pairs and serialises on it again. IQ4_NL also ran a horizontal reduce every 32 elements, which cost about as much as the chains themselves; its accumulator now lives outside the block loop and is summed once. (The same hoist for `Q8_0` and the other FMA functions landed earlier.) Measured on `Qwen1.5-MoE-A2.7B-Q2_K` (48-token greedy, output byte-identical to llama.cpp and unchanged across all five runs): **627.6s → 99.8–112.7s, median 111.4s (5.6–6.3x)**, taking the model from 0.077 to 0.43 tok/s. Serial `kbench` at K=N=2048 now reads Q2_K 1.18, Q6_K 1.05, IQ4_NL 0.85–1.06, Q3_K 0.75–0.85 GMAC/s against reference ceilings of f32 1.86 and q8_0 1.72 GMAC/s on the same host — Q2_K sits at ~64% of what an unpack-free kernel manages, and its four-op unpack is already near-minimal, so what remains of the gap to llama.cpp is mostly codegen rather than algorithm. Pinned by the existing quantization agreement and K-quant unpack parity suites (2669 tests, green), which is what makes the byte-identical greedy output a meaningful check rather than a coincidence.

- **`Q5_1` and `Q5_K` vec-dot kernels vectorize instead of decoding in scalar code — Q5 files run 4.2-9.7x faster end to end, byte-identical.** `VecDotQ5_1` and `VecDotQ5K` decoded each weight element in scalar code into a stack buffer before the vector multiply, so their `avx2`/`fma` entry points measured within noise of `scalar` (`Q5_K` 0.167/0.168/0.171 parallel GMAC/s across avx2/fma/scalar — the vector variants were *slower* than the scalar path; `Q5_1`'s fma 0.511 vs scalar 0.575). They were the last two vec-dots in that state. `VecDotQ5_1` now reuses `Q5_0`'s packed-code widening (`Q5_0Codes8`) with the Q5_0 bit chains — four independent chains over a 32-value group, accumulator hoisted out of the block loop, one horizontal reduce per call, and a full-block fast path with a scalar tail for short rows. `VecDotQ5K` decodes eight lanes per load through a new `Q5KCodes8` helper, with each 32-value group's scale and min broadcast across four chains (value = `sc*q*d - mn*min`, kept as two multiplies so the integer `codes*vs` product stays exact and nothing is rounded differently from the scalar reference), scalar head/tail around the 8-lane-aligned loops, and `Q5KValueScalar` sharing the exact scalar element formula. `kbench` (K=N=2048, iters=3000): `Q5_K` 0.17→1.86 parallel / 0.07→0.87 serial GMAC/s (**~11x/~12x**), `Q5_1` 0.51→2.37 / 0.20→1.09 (**~4.6x/~5.5x**); at real Qwen2-0.5B shapes (K=896 and 4864) both now sit beside `q6k`/`q4k` (q5_1 2.33/2.40 vs q6k 2.46/2.58 parallel). End to end via `GgufSmokeProbe run` (greedy, same prompt, output byte-identical before and after on every model): `Qwen3-0.6B-Q5_K_M` **0.22→2.14 tok/s (9.7x)**, `Qwen2-0.5B.Q5_1` **1.18→4.91 (4.2x)**, `Qwen2-0.5B.Q3_K_L` **0.34→1.90 (5.6x)** — Q3_K_L's file mixes 24 Q5_K and 48 Q5_1 tensors in, which is why it moved with them. 2669 tests stay green (`QuantizationAgreementTests`, `KQuantUnpackTests`, `LogitKernelWiringTests`, `MoeGgufExpertBindingTests`, `ParallelWeightLoadTests`).

### Fixed

- **Gemma-3/4 models no longer throw on the first decode past their sliding window — the KV cache and RoPE keep the full declared context.** gemma-3 mixes windowed and full-attention layers (`il % period == period - 1` is full attention), but `ModelConfig.EffectiveInferenceCacheLength` collapsed *every* layer to `min(MaxSeqLen, SlidingWindowSize)` whenever a window was declared. On `gemma-3-270m-it-Q8_0` (window 512, context 32768) that sized both the production KV cache and — worse — the RoPE tables to 512 for all 18 layers, so the first token past the window threw `Position 513 exceeds MaxSeqLen 512`, even though the per-layer attention mask (`WindowSizeForLayer`) was already correct. A new `ModelConfig.IsHybridSlidingWindow` flag (set by the GGUF loader for the `gemma3`/`gemma4` families when a window and a sliding-window pattern are both present, and persisted through the `.SMM` container) makes `EffectiveInferenceCacheLength` keep `MaxSeqLen` for hybrid configs; legacy all-window models (mistral/ministral, or pre-gemma-3 files) still cap to the window exactly as before. Pinned by `ModelConfigSwaTests` (hybrid sizing, the new flag's validation and its `.SMM` round-trip) and `ChunkedPrefillTests.ForwardLastLogits_HybridSlidingWindow_DecodesPastWindowWithoutRoPeOverflow`, which decodes 228 tokens against a 64-token window and previously threw at position 65.

- **The `.SMM` loader gains the fused-QKV split and the short-conv transpose it was missing** — because the load path was duplicated, two GGUF-only behaviors never reached `SmmLoader`. A fused `attn_qkv` tensor (Phi-3-style, `[out, 3*in]`) resolves to the `RawWqkv` field, for which `SetRawField` has no case, so the .SMM loader stored nothing and Q/K/V silently stayed null — the bytes were dropped — whereas the GGUF loader splits them into `RawWq`/`RawWk`/`RawWv` thirds. And the LFM2 short-conv kernel (`shortconv.conv.weight`), stored ggml channel-major, fell into the generic 2D branch and was written to the wrong positions instead of being transposed into the `[tap][channel]` layout `ApplyConv` indexes (`pKernel[tap*hidden + channel]`). Both now run in the shared `ModelLoaderBase`: the fused tensor becomes three contiguous `rawSize/3` buffers with per-part `TensorMeta`, and the conv kernel is transposed. Pinned by `SmmPortParityTests`, which asserts the .SMM split and transpose on the load and compares them byte-for-byte against the GGUF-converted twin.

- **An F32 weight is no longer handed to a quantized matmul kernel — MoE routers produce correct output again.** `InferenceLinearLayer.Forward`'s F32 branch passed `_weight`'s raw float bytes straight to `QuantizedMatMulFn`, which reinterprets its input as Q8_0 blocks (an fp16 scale followed by 32 int8 values). Routers are never quantized — llama.cpp keeps `ffn_gate_inp` in F32 in the GGUF, and SharpMind's loader duly stores a float tensor and no raw payload — so every MoE ran its 2048×60 router projection through a kernel that was decoding those floats as quantized blocks. The result was not a crash but a near-flat softmax (logit spread ~1.16 where the correct values spread ~5.9), so each token was routed to essentially arbitrary experts; `Qwen1.5-MoE-A2.7B-Q2_K` produced `?` and unrelated continuations while the shared expert and the whole attention path stayed correct, which is why nothing failed loudly. The branch now runs a `FloatMatMul` over the same `[InFeatures, OutFeatures]` layout `LoadWeightTransposed` writes (`w[i * OutFeatures + o]`), and the shared expert's rank-1 sigmoid gate — the other float-only layer — is unaffected. Verified end-to-end against llama.cpp on both directions of the fix: the dense control is unchanged (`Qwen2-0.5B.Q8_0` → `Ġfollowing`), `The` → `1` on the MoE, and the 50-token few-shot prompt → `ĠRome`, all matching llama.cpp exactly.

- **Qwen1.5-MoE (and any MoE with an F32 router) no longer dies on the first forward pass in the CUI** - `[router] RawQuantizedData is null and no float fallback available (dtype=F32, weightElements=2048, expected=122880)`. Every MoE router is stored unquantized, as is Qwen's shared-expert sigmoid gate (`ffn_gate_inp_shexp`), so those layers hold a float tensor and *no* raw quantized payload. `ModelFactory.CreateTransformer` calls `Transformer.FreeFloatWeights()` when `optimizeMemory` is set (the CUI's default), and `InferenceLinearLayer.FreeFloatWeight()` assumed every layer had a raw payload to fall back on: it cleared the weight cache and replaced the tensor with an `InFeatures`-sized placeholder. For Qwen's `[2048, 60]` router that placeholder is exactly 2048 elements, which is the `weightElements=2048` in the error. Streaming hid the bug because it builds the transformer before any weights are resident and re-pushes them per layer during the forward; the Full-load path the CUI actually uses stranded the router. `FreeFloatWeight()` now returns early when `RawQuantizedData` is null, so a float-only layer keeps its only copy, while quantized layers are still released as before. Mixtral's router was hit by the same bug. Pinned by `MoeGgufExpertBindingTests.FreeFloatWeight_KeepsFloatOnlyLayersAndStillFreesQuantizedOnes`, and reproducible without the 19 GB model via `GgufSmokeProbe fwd <file> full resident`.
- **MoE top-k weights are no longer renormalized when the architecture does not ask for it** — llama.cpp hardcodes `norm_w = false` for `qwen2moe`, so the selected experts keep their raw softmax probabilities computed over *all* experts (for Qwen1.5-MoE, 4 of 60, summing to roughly 0.7–0.9) rather than being rescaled to sum to 1. `FfnKernels.MoE` was unconditionally dividing the selected weights by that sum, which inflated the routed branch relative to the shared expert next to it — and the shared expert *is* correctly gated by its own per-token `sigmoid(ffn_gate_inp_shexp · cur)` — so every layer's residual stream drifted toward the routed experts. Normalization is now gated on a new `ModelConfig.NormTopKProb` (`false` by default, passed through by `MoEFfnLayer`) and carries ggml's `6.103515625e-5` divisor clamp, matching `llama-graph.cpp`'s `ggml_soft_max_ext` call for the architectures that do normalize. Pinned by `MoeGgufExpertBindingTests.MoeRouting_DefaultsToUnnormalisedTopKWeights`.
- **GGUF quantized tensor byte counts use the row dimension, not the last one** — `QuantizationOps.GetRawTensorByteCount` treated the tensor's *last* dimension as the quantized row and sized the payload from a flat element count. ggml lays K-quant blocks along `ne[0]` and pads each row to a block boundary, so for any tensor whose `ne[1]` is not block-aligned the two disagree, and the count came out *larger* than the real payload: Qwen1.5-MoE's `ffn_gate_exps`/`ffn_up_exps` (Q2_K, `[2048, 1408]`) reported 1,032,192 bytes per expert plane against ggml's 946,176, pulling 5,160,960 bytes of neighbouring tensors into the expert weights across all 60 experts; `ffn_down_shexp` (Q3_K, `[5632, 2048]`) was 640 bytes long. Nothing failed loudly — the weights were simply wrong. Rank-3 tensors were miscounted twice over, by also rounding the *expert* axis to whole blocks (so a 3D total was not even divisible by the expert count). The size is now `ceil(rowLength / blockSize) * blockBytes * rows`, with `rowLength = shape[0]`. Because `.smm` genuinely packs flat (`TensorQuantizer` divides the whole value buffer by `blockSize`) while GGUF pads per row, sharing one function is what let the bug hide: the helper is split into `GetRawTensorByteCount` (GGUF, row-padded) and `GetFlatTensorByteCount` (SMM), and every SMM call site now names the layout it is reading. A companion bug hid alongside it — `InferenceLinearLayer.SetRawWeight` passed `[OutFeatures, InFeatures]` as the expected shape, which happened to be right only while `InFeatures` was block-aligned. Pinned by `MoeGgufExpertBindingTests` (Qwen's gate/up/down plane sizes, row padding at 1408 for both the K-quant and 32-block families, 3D totals equal to `plane × experts`, and 2D/3D agreement).

## [1.0.7.0]

### Added

- **An int8 KV cache with its own flash attention kernel (`CacheStrategy.Int8`, opt-in)** — `Int8KVCache` stores every K and V row of every KV head as int8 with symmetric quantization (scale = max\|x\| / 127, values rounded and clamped to ±127). A value row is one float scale followed by `headDim` int8 values; a key row carries one scale per 16 values (all scales first, then the values) because keys have outlier channels — one scale per row measured +4.3% perplexity on Qwen2-0.5B against −0.2% with a scale per 16, while values cost ~nothing per row (~¼ of Standard's memory). The rows of one head are contiguous behind the existing quantized-cache pointers, so `AttentionLayer` reaches it through its quantized dispatch: `QuantKind.I8` selects a new `ScaledDotProductI8` corner piece whose kernel keeps the query in float, scores each key block with a float-by-int8 dot (one horizontal sum per key in the AVX2/FMA tiers, a scalar short tail so no load leaves its row), softmaxes with the tiled online form of the other flash kernels, and accumulates values straight from int8. Snapshot bytes now carry the format — tag 4 for int8, 3 for Q8_0/Q4_0 — because at `headDim` 64 a Q8_0 row and an int8 value row are both 68 bytes and a snapshot of one could otherwise restore into the other as garbage; `RestoreBytes` refuses a mismatched tag. The CUI exposes it as `CacheStrategy.Int8` (`Int8KVCacherBuilder`); the default stays Standard. Pinned by `Int8KVCacheTests` (row layout with one scale per value row / per key block, the outlier-channel case, trim, snapshot round-trip, and the tag refusal), `Int8AttentionKernelTests` (scalar reference plus AVX2/FMA match it across head dims, sequences, causality, windows and ALiBi; stride handling; zeroed rows), and `Int8KVCacheAttentionTests` (`PrefillAndDecode_WithTheInt8Cache_StayCloseToTheFloatCache` across hardware tiers).
- **`SharpMind.Live` in-browser demo caches the model in the browser's Cache Storage** — the demo re-downloaded the ~93 MB GGUF on every page load, because Hugging Face serves it without `Cache-Control`/`Last-Modified`, so the browser never retained it. `LoadModel` now checks a Cache Storage bucket (`sharpmind-models-v1`, keyed by URL) first and serves the stored bytes with zero network traffic on later visits; the first visit downloads once, captures the `ETag`, and writes the bytes into the cache. Pointing `MODEL_URL` at a new file re-downloads naturally, and any environment without Cache Storage falls back to a plain download.

### Fixed

- **`FileSystemTool` sandbox no longer leaks a sibling directory with the same name prefix** — `ResolvePath` sandboxed by `StartsWith` on the root path, so `D:\Proj\…` was "inside" a `D:\ProjEvil` root as long as the string matched: a tool rooted at `D:\ProjEvil` could read `D:\Proj\confidential.txt` by walking `..\..\Proj\confidential.txt` (or by using a sibling that shared the first path segment), and a write path resolved through the same hole wrote *outside* the sandbox. Paths must now pass a component-wise boundary check (`Path.GetRelativePath` from the rooted target, then verify the relative path neither starts with `..` nor is a full rooted path), so siblings whose name merely shares a prefix are rejected. Pinned by `FileSystemToolTests`: the prefix-sibling `Proj`/`ProjEvil` pair must be rejected for both read and write while genuinely inside-root paths still resolve.
- **`ChatSession.Interrupt` now cancels in-flight tool calls and sub-agents** — interrupt only cancelled the main sampling loop; a tool call or sub-agent already dispatched kept running on its own token, so interrupt queued the next generation behind the very work it was meant to stop. The single `linkedCts` is now threaded into `ProcessToolRequest`, `DispatchToolAsync`, `ExecuteSubAgentAsync` and the `subChannel` read loop, and the request seam observes it, so an interrupt cancels the dispatch itself — not just the generation after it. Pinned by `Interrupt_CancelsInFlightToolRequest`.
- **Seeded sampling no longer re-creates the RNG on every call** — `Sampler` built a fresh `Random(seed)` per `Sample` when a seed was set, so every token repeated the deterministic sequence of the same initial squall: with a fixed `seed`, `top_k=1`-style greediness aside, each decode step sampled from the same first few `Random` outputs, producing visibly cyclic/unchanging output. The seeded RNG now lives in a `[ThreadStatic]` cache (one stable instance per thread, valid for any caller thread), and decoding zeroing of the state is removed so successive calls draw fresh numbers from the same sequence. Pinned by `SamplerTests`.
- **Stop-string retention no longer drops preceding text** — when a stop string terminated decoding, each generator truncated the buffer at the first occurrence of the separator, and the pre-stop text was discarded along with it (e.g. a `</s>` stop at position N dropped everything before it, returning an empty/eaten completion). The generators now slice *up to* the match start so the captured prefix survives the stop, and the stop string itself is not appended. Pinned by `EngineGeneratorTests` stop-string cases.
- **`/v1/shutdown` and `DELETE /v1/models/{model}` are no longer unauthenticated** — any client that could reach the host could take the server down or evict a loaded model. A configured `--api-key` (server option `ApiKey`) now forces `Authorization: Bearer <key>` or `X-Api-Key: <key>` on both operations; without a configured key they stay open. The CLI adds `--api-key` and, when set, sends the header on its own `--stop`/unload calls. `DELETE /v1/models/{model}` also splits its failure modes: a loaded-but-unloadable model (one with an in-flight request holding it) returns HTTP 409 `resource_in_use`, while an absent/never-loaded model returns 404. Pinned by `ModelDeleteAuthTests` and `ModelManagerTests`.
- **`ModelManager.Unload` no longer races in-flight requests** — `Unload` removed and disposed a loaded model's weights without reference counting, so a request that had already read `LoadAsync`'s cache and was about to increment its ref count could be handed a disposed `Transformer` (use-after-dispose). All ref-count mutations plus the removal/dispose now happen under one lock; `Unload` refuses when a reference is still held and the loaded model releases its initial hold after warm-up so an idle model is genuinely unloadable. Pinned by `ModelManager_Unload_RefusesWhileReferenceHeld_ThenSucceeds` and `ModelManager_Preload_LeavesModelLoadableAndUnloadable`.
- **Repetition penalty no longer allocates a `HashSet<int>` on every decode step** — the penalty is enabled by default (`GenerationConfig.Default`), yet each of the three generators (Standard, Speculative, Engine) built a fresh set per step just to track which distinct token ids had been seen in the window, turning every token into a small heap churn. Each generator now pools one set per instance and clears it at the top of the step, keeping the scratch-buffer-once-reuse-everywhere shape already used for the logits copy. Pinned by `ClearedPooledSeenSet_IsEquivalentToAFreshSetPerStep` (pool semantics) and `EngineGeneratorTests.RepetitionPenalty_DoesNotAllocatePerDecodeStep` (an allocation regression that fails if the per-step `new` comes back).
- **`.smmt` jobs and presets resolve data sources across assembly version bumps** — a saved job's `TypeName` is the source's *assembly-qualified* name, which embeds the assembly version; after a version bump (1.0.6.1 → 1.0.7.0), `ComponentRegistry.Find` compared the stored name to the current `AssemblyQualifiedName` for equality, so continuing training failed with `Unknown data source 'SharpMind.Data.Sources.TextFileSource, SharpMind.Data, Version=1.0.6.1, Culture=neutral, PublicKeyToken=null'`. Matching now also accepts the type's full-name prefix regardless of the version suffix (exact assembly-qualified, full-name, and simple-name matches still win), so files saved by an earlier build load unchanged. Pinned by `Find_Match_BypassesAssemblyVersionSuffix`.

## [1.0.6.1]

### Added

- **Training wizard exposes the full training-option set** — the wizard now surfaces the remaining `TrainJobSettings` options the pipeline consumes: a BPE/Char tokenizer choice, Packing/RandomWindow batching, grad-accumulation steps, log interval, minimum learning rate, weight decay, SGD momentum (shown only when Optimizer = SGD), and norm epsilon. Loaded jobs redraw these rows too — they flow through the shared `HyperFieldText` mapping added in 1.0.6.0 — so a loaded job displays what it actually holds.

### Fixed

- **Training wizard saves a loaded job back where it was loaded from** — `TrainingWizardView.SaveJob` always wrote through `TrainJobSettings.DefaultFolder`, ignoring the file the job was loaded from, so "Save job" on a loaded `.smmt` deposited a copy in the default folder and left the source file untouched. Saving now writes back to the exact loaded path (new jobs still go under the default folder).
- **Training start asks about unsaved changes** — starting training with unsaved edits previously launched the run anyway, dropping them. The wizard now keeps a serialized baseline of the job (compared via a new `TrainJobSettings.ToPayloadJson`) and prompts "Save & start / Discard & start / Cancel" before training begins; cancel or a failed save aborts the start.
- **Half-precision conversions are numerically correct** — `DtypeOps.SingleToHalf` produced `0xDC01` (a NaN bit pattern) for any subnormal float and forced naive truncation elsewhere; denormal inputs decoded to `0` or, worse, a `NaN` half. `HalfToFloat` now decodes half denormals as `mantissa × 2⁻²⁴` and maps the zero bit patterns to signed ±0, and `SingleToHalf` is rewritten end-to-end: float zero and subnormals map to the signed-number bit pattern, normals keep the top 10 mantissa bits with round-half-to-even (carry into the exponent on overflow), subnormals are rescaled into the 24-bit subnormal window with RNE and saturated to the minimum normal when they go below it. Pinned by the new `DtypeOpsTests` coverage (all 1023 subnormals decode exactly, signed zero, min/max subnormal round-trip, and the `2⁻²⁵`/`2⁻²⁵+2⁻²⁶` rounding boundary).
- **`GlobResolver` matches globs against the right directory** — the resolver derived the search root by trimming the pattern's absolute path, which produced garbage for relative patterns (`data/**` matched nothing) and, after a refactor cut the glob at the first wildcard, dropped literal filename prefixes so `a?.txt` no longer matched `a1.txt`/`aa.txt`. The root is now the literal directory before the first `*`/`?` (full-pathed with `Path.GetFullPath`), and the file pattern is the original pattern minus that directory — keeping `a?.txt`'s prefix and still handling `**` recursion, forward-slash patterns, and bare `**`. Pinned by 10 new `GlobResolverTests` covered with `JsonlSourceTests`/`TextFileSourceTests`/`Fusechat`.
- **Tokenizer save/load no longer drops SentencePiece merge scores** — `TokenizerFile.ToJson` never persisted the per-token scores (`tokenizer.ggml.scores`) that SentencePiece-style models use to rank merges, so a save/load silently lost them and could change the encoding. `BpeModel`/`BpeEncoder` now expose `TokenScores`, `ToJson` writes an optional `"scores"` array parallel to vocab id order, and `FromJson` reads it back into the model (absent for plain BPE/char models, so legacy files load unchanged). Pinned by `TokenizerFileRoundTripTests`: a score-sensitive `ab`/`bx` vocabulary must encode `abx` identically before and after the round trip.
- **`ParquetSource` reads schema-typed columns instead of hardcoded arrays** — the source assumed its documents came from hardcoded `from`/`value`/`source` columns read as `string[]`/`double[]`, then cast the buffers back to `string[]` (`(string[])double[]` throws) and yielded nothing for any other `textField`. It now resolves the requested `_textField` column case-insensitively against `reader.Schema`, reads it through the schema-typed `ReadAsync<T>` buffer chosen by `DataField.ClrType`, and stringifies every value with the invariant culture (`"R"` round-trip for floats, base64 for binary, O/c round-trip for timestamps); unknown column types surface as `NotSupportedException`. Pinned by 5 new `ParquetSourceTests` (string/long/float columns incl. round-trip float formatting, missing-column error listing the available columns).
- **`InterceptingFileSystem` gates its full `IFile`/`IDirectory` surface** — a large set of members bypassed the permission check entirely (`AppendAll*` in every byte/line/text/span/async variant, `Copy`/`Move` overwrite, all `Create` overloads, `CreateSymbolicLink`, `Open` overloads, `Replace`, the `ReadLinesAsync`/`WriteAll*` span and memory variants, `SetAttributes`, every path-based `Set*Time`, `SetCurrentDirectory`, `ResolveLinkTarget`, `CreateTempSubdirectory`, and all `Enumerate*`/`Get*` search-pattern overloads), so a denied tool could still write and touch files through them. Those are now gated; the read-only getters (`Exists`, `GetAttributes`, `Get*Time`, `GetLogicalDrives`, `GetParent`, `GetDirectoryRoot`) stay ungated. `Gate` also hops the permission check onto a thread-pool thread before blocking on it, so a tool's async check can never capture the caller's synchronization context and deadlock. Pinned by `InterceptingFileSystemTests` covering every gated member under a deny-all permit and the "gating only while activated" behaviour.

## [1.0.6.0]

### Added

- **Grammar-constrained decoding for structured output** - a GBNF (llama.cpp-style) grammar engine in `SharpMind.Inference/Grammar`: `TokenByteTable` + `TokenTrie` resolve every vocabulary token's byte sequence against the grammar, `GbnfParser`/`GbnfGrammar` compile the textual grammar into a stack-based RTN (per-rule entry/exit states, call edges, depth guard) whose configurations are expanded one consuming `TokenTrie` step at a time, and `GrammarConstraint` (`IGrammarConstraint`) exposes `CanStop`/`IsAllowed`/`Apply`/`Accept`/`Reset`. All sampling funnels through one choke point (`SamplingHelpers.TrySampleConstrained`) that masks forbidden tokens (and EOS ids, offered only while the constraint can stop) to a finite floor, so the engine can never emit a grammar-violating token; `SamplingConfig.Constraint` threads the constraint through the Standard, Speculative, Medusa, and Engine generators.
- **JSON Schema-driven structured output** - `JsonSchemaGrammar` translates a JSON Schema into GBNF (`type` including `null`, `properties` all required in schema order, `items`, `enum`, `const`, boolean `additionalProperties`) and throws `JsonSchemaException` over constructs it cannot represent (`$ref`, `oneOf`/`anyOf`/`allOf`, `pattern`, `format`, `patternProperties`, `contains`, `if`/`then`/`else`, non-boolean `additionalProperties`) rather than emitting a silently-wrong grammar. `IChatSession.Grammar` lets a host pin a grammar on a session, and the OpenAI server maps `response_format` (`json_object` -> any-JSON, `json_schema` -> the schema under `json_schema.schema` or inline) through `OpenAiMapper.ResolveGrammar`, validating it before the model load and answering malformed or unsupported formats with HTTP 400 `invalid_request_error`.
- **Native tool-call formats for Mistral, Llama 3, and Gemma** — `ToolCallFormat` gains `Mistral`, `Llama3`, and `Gemma` alongside `None`/`SharpMind`/`Qwen`, resolved by `ToolCallFormatDetector` from the chat template that actually fills the model's context (template markers are weighed above model-name heuristics): `[TOOL_CALLS]` for Mistral, `<|python_tag|>` for Llama 3, `functionCall`/`<function_call>` for Gemma, plus name fallbacks. `AgentBuilder` teaches each format its native shape — Mistral wraps the raw call object in `[TOOL_CALLS]`, Llama 3 emits `<|python_tag|>` + raw JSON, Gemma uses `{"name":…,"args":{…}}` with a dedicated example — and `ChatSession` captures, sanitizes and dispatches all three (including a pipe-less `<python_tag>` variant), feeding results back under `ChatRole.Tool` for Mistral (Qwen-style) and `ChatRole.System` for Llama 3/Gemma. Gemma's `args` key is normalized to `arguments` so dispatch reads one shape everywhere.
- **Prompt rules tell native-format models to stop at the call** — each native format's rules say to emit only the call JSON and then stop (no preamble, no follow-up narration, no restating the arguments), and to wait for the tool result before speaking again, so a model never answers a request it has already handed to a tool.

### Changed

- **Weight-shape validation hoisted out of the decode loop** — `InferenceLinearLayer.Forward` recomputed the expected quantized byte count (including a fresh shape array) as a heap-corruption guard on every projection of every token. `SetRawWeight` already validates the same invariant at load time, so the per-forward check is removed and only the matmul kernel call remains in the hot path.
- **Sampling no longer double-scans the vocabulary** — `Sampler.Sample` now threads the top-k survivor indices into top-p, so top-p collects and sorts only the k candidates (O(k log k)) instead of renting two more full-vocabulary buffers and re-scanning every token (O(n log n)). With TopK=40 over a ~128K vocabulary that removes the two largest per-token pooled-buffer allocations and the secondary full-vocabulary sort on every non-greedy decode step. `ApplyTopK` returns its survivor indices (pool ownership moves to the caller) and returns null — "nothing filtered" — when top-p should fall back to scanning all non-zero probabilities, preserving sampling semantics exactly.
- **`Transformer.LastCachedHidden` snapshot is now lazy** — every `Forward`/`ForwardLastLogits` used to allocate and copy a full hidden-state snapshot so Medusa could read rows later, which standard and speculative decoding never do. The snapshot is now materialized only when `LastCachedHidden` or `GetNormedHiddenRow` is first accessed (copied from the still-live cached hidden state), so non-Medusa decoding skips the allocation+copy per token entirely.
- **Chunked prefill projects the LM head once per prompt, not once per chunk** — `Transformer.ForwardFill` runs the embedding and the blocks and appends to the KV cache, sharing its body with `ForwardLastLogits` but skipping the final norm and the vocabulary projection. `Prefill.ForwardLastLogitsChunked` uses it for every chunk but the last, so an N-chunk prompt projects the head exactly once instead of N times; `ModelManager.WarmUp` fills its first passes the same way and projects on the last, so the head's kernel is still warmed. A KV cache with no room left before the last chunk now throws instead of returning the logits of the truncated prompt, and a new `ForwardFill_LeavesTheSameCacheAsForwardLastLogits` test pins the fill path bit-for-bit against the one-shot reference.
- **Tool-call format is now a first-class `ToolCallFormat` enum** (`None`, `SharpMind`, `Qwen`) resolved automatically from the model's metadata by `ToolCallFormatDetector`: models whose chat template speaks `tool_calls`, or whose name/basename/finetune mentions Qwen, get `Qwen`; anything else defaults to the tagged `SharpMind` format. `ChatSession` syncs the resolved format onto the agent builder, so prompt building and tool-call capture can never disagree. `None` (unknown model / no metadata) omits the tools section from the prompt entirely and disables capture.
- **Qwen-native tool calling in the prompt** — `AgentBuilder` now teaches models the format they were actually trained with. For Qwen, `## Tool Call Format` shows a ready-to-copy example built from a real registered tool (`{"name":"<tool>","arguments":{...}}` instead of a placeholder), and the rules treat "can you run a tool" as an order (never answer a tool request by describing what you could do), require reporting what a tool actually returned (never claim it was unavailable after a result is in context), and forbid inventing names or merging list arguments into `prompt`. The legacy `<tool_call>…</tool_call>` narration rules remain the `SharpMind` default.
- **`ChatRole.Tool`** — tool results are fed back to the model under the role its template was trained with. Qwen's function-calling shape uses `<|im_start|>tool`, which the Jinja formatter previously rendered as a mid-conversation `<|im_start|>system` block; a 0.5B model recognized neither and answered "the tool is not available". Result-role messaging is now template-faithful for Qwen and unchanged (system framing) for the tagged format. All prompt formatters and the summarization compactor explicitly render `Tool` instead of silently dropping it.
- **Tool-calling guidance unified across call formats** — `AgentBuilder.BuildToolRules` previously taught the Qwen native JSON shape a richer decision frame (agent identity, "only call when it is best suited", treat "can you…" as orders, call one tool at a time and wait for its result, reply with *only* the call and stop, fall back to pure prose when no tool matches) while Mistral/Llama-3/Gemma/SharpMind got a shorter three-rule set — and it showed: the compact guidance made Qwen reliable from a 0.5B to the larger models, while the other formats still waffled. The Qwen frame is now replicated verbatim across `Mistral` (`[TOOL_CALLS]` + `{"name":…,"arguments":{…}}`), `Llama3` (raw object), `Gemma` (`{"name":…,"args":{…}}`, list args in the `args` field), and the tagged `SharpMind` default (narration + `<tool_call>` tags, with no raw JSON or tags emitted when no tool matches), so every format gets the same "call decisively, stop, wait, or don't call at all" discipline while keeping its native call shape.
- **Q8_0 wide int8 matmul, eight output rows per 256-bit load** — a new `Q8_0WideWeights` packed layout repacks each Q8_0 tensor into groups of eight output rows (per 32-column block: the eight row scales as float32, then eight quartets with the eight rows' four bytes side by side), so one ymm load holds four columns of eight rows and abs/sign + maddubs + madd yield the eight rows' dot products against an int8 activation quartet broadcast across all eight lanes (technique from pulsarforge, MIT). Activations are quantized to int8 per 32 values; threads split by pairs of row groups, each sweeping every input row. The wide kernel replaces the parallel FMA Q8_0 path in `InferenceLinearLayer` and `LogitOps` for `K % 32 == 0` (rows past the last group of eight fall back to `VecDotQ8_0_FMA`), is built lazily on the first CPU use under a lock and kept alongside the raw bytes (+5.9% of the Q8_0 bytes), so GPU-served layers build it only on a CPU fallback. Median speedup over the prior A/V tree on a Zen 5 laptop (pp512 / tg64 @ 512 / pp512 @ 512): Qwen3-0.6B-Q8_0 1.18× / 1.24× / 1.14×, Qwen2-0.5B-Q8_0 1.16× / 1.24× / 1.15×, Qwen2.5-1.5B-Q8_0 1.27× / 1.14× / 1.25×. As on llama.cpp's CPU path, this carries int8 activation quantization noise (+0.24% Qwen2-0.5B perplexity over float activations, +0.34% over F16).

### Fixed

- **Qwen-slop tool calls now work end-to-end** — a 0.5B model half-remembering its function-calling contract no longer breaks the loop. Capture accepts the raw JSON object (`{"name":…,"arguments":…}`) with or without a `<tool_call` prefix and with missing closing braces, tolerates trailing prose after a call, silently swallows straggler closing brackets, and drops a held-back response that is a failed call attempt (`{"name":…,"arguments":{"}}`) instead of leaking it as user-visible text. Malformed or failed attempts are never shown, persisted, or dispatched.
- **Small models no longer duplicate the option-list dialog** — a 0.5B Qwen calling `UIShowOptionSelection` and then ALSO narrating the options ("I recommend: Red, Green, Blue") before the tool result arrived showed the options twice. In native JSON formats, a call object naming a registered tool now suppresses the entire pre-result tail (the tool loop regenerates after the result); an unregistered-tool object still drops only the object and keeps its surrounding narration.
- **`TruncatingCompactor` no longer evicts the agent prompt** — the first System message (the synthesized prompt: role, rules, tool schema) is now always protected from truncation, matching `SummarizingCompactor`, instead of being silently removed as the oldest message — which looked identical from outside to "the model stopped trying to call tools".
- **`UIShowOptionSelection` wraps long prompts** — Terminal.Gui v1 labels clip rather than wrap, so a long question was lopped off at the dialog edge. The prompt is now word-wrapped to the dialog's content width, the dialog grows to fit the wrapped lines, and the option list sits below them.
- **KV-cache, tensor-view, and GGUF loading robustness** — transient reshape views in FFN, quantized linear, and Q/K-normalization paths are now disposed; quantized cache window compaction safely handles overlap; float and quantized multi-head cache snapshots preserve every head; `Transformer.LastCachedHidden` returns an owned snapshot rather than workspace-backed storage; and GGUF string/array lengths are validated before allocation or stream seeking.
- **Tiled GEMM sizes its group to the accelerator** — the non-cuBLAS GEMM fallback (`GemmKernels`) launched a fixed 16×16 group, which exceeds ILGPU's CPU accelerator when the host offers fewer than 256 threads in a group (16 here), throwing "Not supported total group size" on the first matmul of a `preferCpu: true` device. The tile is now picked from `Accelerator.MaxNumThreadsPerGroup` — the largest square tile whose thread count fits (16 → 8 → 4 → 2 → 1) — so the CPU-accelerator path the GPU tests rely on in CI actually runs. CUDA and OpenCL admit ≥ 256 threads, so their tile stays 16 and behavior is unchanged; `GpuDevice.Create` now also documents that `preferCpu` is a debug/test path, and a new `Gemm_OnCpuFallback_MatchesDoubleReference` test gives the fallback real CPU-accelerator coverage.
- **CUI model memory leak on repeated session close/load cycles** — closing a chat session never freed the shared model, and the raw weight memory it owned had no deterministic teardown at all, so repeatedly creating and closing sessions ratcheted process memory up by roughly a model footprint per cycle (2699 → 5530 MB across one user's session test). Three gaps are fixed:
  - A `Transformer` borrows its weights — the architecture, norms, embedding table and every block hold `_ownsWeight=false` tensors — so `Transformer.Dispose` was never the weights' owner and shared-weight models freed nothing until a rare finalizer. `TransformerWeights` is `IDisposable`, and its owner now tears it down deterministically: `MainWindow.CloseSession` disposes `LoadedModel.Weights` (in addition to the model) exactly when `ModelCache.Release` reports the last user closed. The first attempt at this fix made `Transformer.Dispose` release the shared weights itself, which silently broke callers that reuse one weights instance across several transformers — `BuilderOptions.RunAsync` shares a single instance across every generator × cache-builder combo, so the sandbox `OptionsRunner` sweep stopped generating after the first combo (later combos forwarded from a weights set whose quantized byte payloads had been nulled) — the regression is fixed by restoring borrow semantics and transferring ownership to the caller, pinned by `DisposingOneTransformer_LeavesSharedWeightsUsableByTheNext`.
  - Closing a non-final session skipped `ChatSession.DisposeAsync` entirely, leaking the per-session runtime (GPU engine, KV caches, generator workspace). `ChatSessionBridge` previously held a `DisposeUnderlyingSession` flag defaulting to false; the bridge now always disposes the underlying session, and `MainWindow.CloseSession` decides only whether the *shared model* gets disposed too, based on `ModelCache.Release`'s ref count ("was this the last user?").
  - The raw quantized weight data (`RawEmbedding`, `RawWq`, MoE dictionaries, etc.) is large-object-heap `byte[]`; disposing the float tensors freed the native side, but the LOH only comes back under compaction, which never happened — so each reload allocated fresh LOH while the old segments stayed resident, and `WorkingSet` kept climbing even with the model fully disposed. `TransformerWeights.Dispose` and `BlockWeights.Dispose` now null the raw arrays, and `MainWindow.CloseSession` forces one compacting LOH collection exactly when the last user of a model closes, so unloaded models actually return their memory to the OS.
  - `ModelCache` ref-counts shared (full-load) models and reports "was this the last user?" to `MainWindow.CloseSession`, which disposes the shared `Transformer` and its `TransformerWeights` exactly once — when the last session using it closes. Streaming-mode sessions are never cached, so `Release` returns true for them and they also dispose their own per-session model through the same path instead of relying on GC.
- **Chunked prefill no longer silently skips prompt tokens mid-window** — `Prefill.ForwardLastLogitsChunked` advanced its loop by the fixed `MaxChunkLength` even when a mid-loop KV-cache trim shrank the space actually processed below that (the window keeps only `MaxSeqLen/2` after a trim). A prompt longer than the cache then had its middle dropped: with a 64-token window and a 200-token prompt, tokens 114–127 and 178–191 were never prefilled, the returned logits answered an earlier token than the last, and progress stalled at 75% instead of reaching 1.0. The loop now advances by the chunk length actually run and detects the final chunk from `start + len >= promptIds.Length`, so the whole prompt is always processed (standard sliding-window behaviour — the cache holds the tail). Pinned by `ForwardLastLogitsChunked_SlidingWindow_ProcessesEntirePrompt` (cache capacity 100, 200-token prompt, progress must reach 1.0), which fails against the old advance.
- **Streaming loads no longer drop the untied output head** — `LoadMode.Streaming` skipped `output.weight`/`lm_head.weight` entirely: `LoadGlobalTensors` routed tensors through `ResolveTarget`, which returns the `LmHeadWeight` target for the head — but that target is null until `LoadSingleTensor` creates the head lazily (PR #55), so the tensor was passed over and `HasLmHead` stayed false. The model then silently projected against the token embedding: on the issue's tiny qwen2 repro an untied head produced `max|full − streaming|` logits of 8.20. Both `GgufLoader` and `SmmLoader` now route the head by name via `TransformerWeights.IsLmHeadTensorName` (covering `output.weight` **and** `lm_head.weight`, which the old inline `Contains("output.weight")` predicate missed), so a streaming load keeps the raw head bytes and its logits match a full load. `ModelFactory` also no longer dequantizes the head (~544 MB for Qwen2.5-1.5B) only to dispose it and install a 1x1 placeholder: the lazy head is left untouched unless a consumer already forced it, and `DisposeMaterializedLmHead` then frees and re-arms it from the raw bytes. Pinned by `StreamingLoad_UntiedLmHead_IsLoadedAndFeedsLogits` (`.smm` and `.gguf`).
- **Streaming preload can no longer be pushed as a half-loaded layer** — `TransformerWeightsStreaming.EnsureLayerLoadedSync` decided whether to wait for an in-flight async preload by testing `Wq == null && RawWq == null`. Because `LoadLayerWeights` fills a block one tensor at a time, once the attention bytes had landed the test was already false, the wait was skipped and the partially filled block (attention present, FFN still missing) was pushed into its `TransformerBlock` and marked loaded — producing intermittent `[down_proj] RawQuantizedData is null` and `[wgated_proj] … expects 65536 bytes but the model provides 32768` on later forwards. The method now waits for the layer's preload task before inspecting the block, so a push can only happen once the whole layer finished. Pinned by `EnsureLayerLoadedSync_WaitsForInFlightPreloadBeforePushingLayer`, which fails against the state-based wait.
- **Streaming loads resolve the FFN projection dtype before building the layer, so the right quantized kernel is used** — `FfnLayer` read each projection's dtype from the per-field properties (`QuantDtypeWgate`/`QuantDtypeWup`/…), which are only filled once a layer's bytes are actually read. A streaming load constructs its layers first, so those were still null and `LinearLayerFactory.Create` baked the **F32** kernel into the assembled `InferenceLinearLayer`. When the layer later received its Q8_0 raw bytes, `SetRawWeight` rejected them as the wrong size (`[wgated_proj] weight shape does not match this architecture: dtype=F32, K=896, N=9728 expects 34865152 bytes but the model provides 9261056`). The construction dtype now comes from `BlockWeights.TensorMeta`, which `InitializeWeights` populates before the blocks are built — the same source `AttentionLayer` already used. Patching the dtype after construction is not an option: the kernel is baked into the assembled type, so a late `Q8_0` label over an `F32` kernel reads far past the raw buffer and faults with `0xc0000005`. Pinned by `StreamingLoad_LogitsMatchFullLoad` (F32/F16/Q8_0 gated `.smm`).
- **Streaming free no longer disposes the norm and bias tensors the layers hold by reference** — `BlockWeights.ReleaseLayerData` called `Dispose()`, which disposed *every* tensor including the block norms and the per-projection biases, then nulled them. `NormLayer` stores the norm tensor it was handed at construction and `TransformerBlock.SetWeights` only copies data into it (it never repoints it), and `LinearLayer` stores the bias tensor directly — so after streaming freed a layer and reloaded it on the next forward, the norm still pointed at the disposed tensor and the first read threw `ObjectDisposedException: Cannot access a disposed object. Object name: 'NativeBuffer'`. It only surfaced once the pool actually freed the buffer (a merely-pooled buffer still answered `.Data`, which is why it looked intermittent and why a small fixture couldn't reproduce it). `ReleaseLayerData` now frees only the large 2D weights and raw quantized bytes, keeping the tiny norms, biases and the F32 short-conv kernel resident; `Dispose()` still frees them all on final teardown. Pinned by `ReleaseLayerData_KeepsTensorsTheLayersHoldByReference` and the two-pass `StreamingLoad_SecondForwardAfterLayerFree_MatchesFullLoad`.
- **Streaming loads no longer silently drop Gemma-3's post-attention / post-FFN norms** — those two norms are 1D and carry no raw weight field, so `TransformerWeightsStreaming.InitializeWeights`'s metadata scan never allocated them. `ModelFactory.BuildBlock` builds each `NormLayer` only when the tensor already exists, and a streaming load builds every block before any layer's bytes are read, so `_postAttnNorm`/`_postFfnNorm` stayed null and `UnhookedTransformerBlock.Forward` skipped both norms — `gemma-3-270m-it-q8_0` generated garbage under `LoadMode.Streaming` while a full load was correct (Q/K norms were unaffected: `AttentionLayer.SetWeights` rebuilds those). The scan now pre-allocates `PostNorm1W`/`PostNorm2W` for any `post_attention_norm`/`post_ffw_norm` tensor so `BuildBlock` wires the layers and the per-layer reload fills them in place. Pinned by `StreamingLoad_GemmaStylePostNorms_LogitsMatchFullLoad` (F32/F16/Q8_0), which asserts a streaming load builds both norms and matches a full load bit-for-bit.
- **Streaming `FreeLayer` now actually releases the Q8_0 repack** — `InferenceLinearLayer` caches the eight-rows-wide repacked copy in a `Q8_0WideWeights.Cache`, and the cache slot roots both the copy and the raw source array it was built from — for a quantized layer, its entire weight payload. Nothing cleared that slot on `FreeFloatWeight`, so every streaming free left the layer's Q8_0 bytes (plus the ~6% wider repack, and the fused FFN gate+up buffer) reachable for the lifetime of the layer. After one forward pass a `LoadMode.Streaming` model was therefore holding essentially every layer's weights at once — it read as *more* memory than a full `quantizedResident` load, not less. `FreeFloatWeight` and `Dispose` now drop the slot; the next reload installs a fresh raw array and the repack is rebuilt on first use. Pinned by `FreeFloatWeight_ReleasesTheCachedRepackAndItsRawSource`, which fails against the cleared-in-`Dispose`-only behavior, plus the `Cache.Clear`/`HasSlot` assertions in `Q8_0WideWeightsTests`. Note the KV cache is allocated per session from the model config and does not depend on the load mode, so it is not the source of the difference between a full and a streaming load.

- **CUI wizard redraws every hyperparameter row after loading a job** — `TrainingWizardView.LoadJob` replaced `_job` and refreshed only the model rows (`RefreshMap`), so the hyperparameter text fields kept the values they were built with (Total steps always re-showed the default 200) and editing a stale field overwrote the loaded value with the stale text. `RefreshAll` now also calls `RefreshHyperRows`, which redraws Seq len, Batch size, Total steps, Learning rate, Warmup steps, Grad clip norm, Label smoothing, Checkpoint interval, and MoE experts/top-k from the job through a shared `HyperFieldText` label mapping (the same invariant `0.#####` format the fields' own parsers require), so a loaded job always displays what it actually holds. Pinned by `TrainingWizardHyperFieldTests` and extra asserts in `TrainJobSettingsTests.SaveLoad_RoundTripsFullJob`.

## [1.0.5.0]

### Added

- **Accelerator plugin seam** — `IAcceleratorPlugin` in `SharpMind.Core` (`Name`, `Description`, `Capabilities` picked by type) with `AcceleratorLoader` scanning the plugins folder recursively; `IMappingOverrides` for kernel-level (JigSaw) substitution; `ITrainingEngine` / `ITrainingEngineFactory` / `TrainingEngineContext` in `SharpMind.Training` for a whole-step, device-resident training engine. `TrainLoop` accepts an `engine:`; the default `CpuTrainingEngine` is the previous step verbatim. Training jobs (`.smmt`) gain `Accelerator` and the wizard an "Accelerator:" selector listing discovered plugins; a name that cannot be honoured fails the run instead of silently training on the CPU. No accelerator code ships in the main line.
- **SharpMind.Server** — OpenAI-compatible HTTP server (`SharpMind.Server` class library + `SharpMind.Server.CLI` executable). Exposes `/v1/chat/completions` (streaming and non-streaming), `/v1/models`, `/v1/models/loaded`, `/v1/models/{model}`, `/v1/models/{model}/load`, `DELETE /v1/models/{model}`, `/v1/health`, and `/v1/shutdown`. Models load lazily on first request, cache with ref-counting, and stay resident until explicitly unloaded. CLI spawns the service as an orphaned process and provides an interactive REPL with `/model`, `/models`, `/loaded`, `/unload`, `/unloadall`, `/clear`, `/restart`, `/stop`, `/exit` commands. Flags: `--models`, `--host`, `--port`, `--model` (comma-separated), `--stop`, `--nocli`, `--no-files`, `--no-network`.
- **Ministral-3-3B-Instruct support** — full sliding-window attention (SWA) for ministral/mistral3 architectures. All 12 SDPA kernels updated with per-layer window masking; KV-cache capped to the model's sliding window; RoPE tables sized accordingly; GgufLoader fallback defaults to 4096 when the GGUF omits the key.
- **Tool-dispatch interception seam** (`IChatSession.ProcessToolRequest`) — a single host-facing point where a caller decides, per tool call, what happens to it. The seam is a `Func<string, JsonObject, CancellationToken, Task<ToolRequestResult>>` returning one of three outcomes per call: `Handled(result)` (the host ran the tool; the session feeds the result back and continues the agentic loop), `Defer` (the session dispatches natively through its agent loop with File/Network gating), or `ReturnToCaller` (the session hands the whole call back to the caller and ends the turn, surfacing it as a new `ChatStatus.ToolCall` + `ChatStreamEntry.ToolCall` entry without dispatching or feeding a result back). When the seam is left null the session's built-in native dispatch is unchanged. `SharpMindChatClient` wires the seam to the MEAI tool adapter (MEAI-registered functions are host-dispatched; native SharpMind tools defer), matching the old behavior with no regression.
- `IChatSession.StopStrings` property — allows callers to set text-based stop sequences on a session. `ChatSession` merges formatter defaults with session-level stop strings into `GenerationConfig.StopStrings` at generation time.
- `IChatPromptFormatter.MergeStopStrings` helper in `ChatSession` — deduplicates formatter default stop strings with caller-supplied stop strings.
- **Fused QKV tensor support** — `GgufLoader.LoadSingleTensor` now detects a single `attn_qkv` weight and splits it into separate Q/K/V projections, enabling models that export attention as a fused matrix.
- **Q1_0 quantization (1-bit)** — new `QuantDType.Q1_0` (dtype 41) with sign-only quantization: `value = (2*bit - 1) * d`. VecDot kernels (scalar, FMA, AVX2, AVX512) and QuantizedMatMul dispatch added.
- **`ComputeMaxCacheLength`** — static helper on `ModelConfig` that caps KV-cache size to 40% of available system memory, with optional user override. Prevents OOM on large models with high head counts.
- **`--max-cache-len` CLI option** — allows manual KV-cache cap override, threaded through generator builders to `ChatSession`.
- **Streaming layer sentinel** — `EnsureLayerLoadedSync`, `PreloadLayerAsync`, `FreeLayer`, and `CompleteForward` now check `Wq == null && RawWq == null` instead of just `Wq == null`, correctly detecting layer-loaded state for models with fused QKV where the float tensor is never allocated.
- **Chat sidebar model name** — the chat screen's status sidebar pins the loaded model's file name (extension stripped) to its bottom row so it stays visible while chatting; debug sessions show `(none — UIDebug mode)`. Same name source as the session manager's "Continue with" button.
- **Phi-3-mini-4k-instruct support** — validated end to end (load → fused-QKV prefill → decode, Q4_K, `Phi-3-mini-4k-instruct-q4.gguf`) and added to the README compatibility matrix. Phi-3's GGUF lays out a fused `attn_qkv.weight` and a fused gate+up FFN stored under `ffn_up` with no `ffn_gate` tensor; together the two fused-tensor corrections above and below are what make it load and generate.
- **LFM2 support (short-conv blocks)** — validated end to end (load → prefill → decode, Q8_0, `LFM2.5-2.6B-Q8_0.gguf`) and added to the README compatibility matrix. LFM2 (Section 2.2 of its technical report) replaces the attention sublayer in most blocks with a **short-conv branch**: a single in-projection fans out to `[b, c, x]` gates, a depthwise 1-D conv mixes each channel's short history, an output gate applies `c`, and an out-projection returns to the hidden dimension. The layer's conv history lives in a per-layer `ShortConvCache` (rows = `l_cache − 1`), so a short-conv block carries no KV-cache machinery; all three generators (`StandardGenerator`, `SpeculativeGenerator`, `MedusaGenerator`) and `MedusaHeads` allocate a `ShortConvCache` for short-conv layers and a `KVCache` for the residual attention layers. The depthwise kernel is always F32 (`WScConv`, `[l_cache, hidden]`) and is loaded via the block float path, transposed from the GGUF's channel-major `{l_cache, hidden}` layout into the `[tap][channel]` order `ApplyConv` reads.
- **`GpuStepProfiler`** — per-phase wall-clock breakdown of a GPU training step, reached as `GpuBackpropEngine.Profiler` and enabled by `SM_PROF=1` or by setting `Enabled`. Every mark synchronises the device, because kernel launches are asynchronous and an unsynchronised phase's cost lands on whichever later phase happens to block; a profiled step is therefore slower than a real one, and throughput must be read from an unprofiled run. Disabled — the default — a mark is a single bool test, so the calls stay in the shipped engine and a breakdown never needs a rebuild of a plugin that is loaded from a path.
- **`tools/GpuTrainBench`** — measures the wall-clock cost of a GPU LoRA training step at a configurable shape (`--batch`, `--seq`, `--steps`, `--warmup`, `--layers`, `--flash`, `--prof`). Times and profiles in separate passes over the same warmed engine so the reported ms/step is never a profiled one.
- **Accelerator inference engines** — `IInferenceEngine` / `IInferenceEngineFactory` / `InferenceEngineContext` in `SharpMind.Inference` model GPU accelerate inference the same way `ITrainingEngine` does training: an engine owns the numerics and KV cache while a generator (`EngineGenerator`) handles sampling, streaming and stop strings. `IAcceleratorPlugin.Capabilities` now also advertises `IInferenceEngineFactory`; the CUDA plugin ships `GpuInferenceEngineFactory` with a hybrid hybrid first-turn GPU prefill → host-CPU decode. `InferenceEngineResolver` resolves an engine by plugin name from the plugins folder, honouring the choice or failing the launch — never silently falling back to the CPU. `SessionOptions.InferenceAccelerator` (persisted with the session) wires a session onto an accelerator engine; `ChatSession` special-cases engine-backed sessions for snapshot/restore via `ExportCache`/`ImportCache`. Continued-turn prefill and all decode run on the CPU against a host KV cache materialized from the GPU prefill; true GPU decode is (deliberately) a follow-up.
- **Plugin renamed `cuda` → `ilgpu`** — `CudaAcceleratorPlugin` is now `IlgpuAcceleratorPlugin` (`Name == "ilgpu"`, plugin folder `Plugins/ilgpu/`); it is the cross-vendor ILGPU backend (OpenCL devices work too), not NVIDIA-only. The legacy `cuda` name still resolves as an alias in both `TrainingEngineResolver` and `InferenceEngineResolver`, so stored `.smmt` jobs and session presets from before the rename load unchanged.
- **Consent-based device fallback** — when an accelerator that can't actually run here is chosen (e.g. `ilgpu` selected but no CUDA/OpenCL device present), the CUI now asks the user how to proceed instead of failing the run or launching silently: the dialog lists the CPU (guaranteed) plus every discovered plugin that offers the matching factory capability, and the choice is stored under the plugin's canonical name.
- **GPU inference kernels for K-quants (Q2_K..Q6_K)** — the ILGPU inference path now dequantizes the K-quant families on the device (`Q2_K`..`Q6_K`), extending GPU inference past Q8_0 to the K-quant block types. `Q8_K` deliberately has no device kernel: its F32 super-block scale cannot be reinterpreted in ILGPU, making it the canonical host-routed quant instead.
- **Per-tensor CPU fallback for GPU-incompatible content** — an accelerator can now run a mixed GPU+CPU model instead of refusing the whole thing. Quants without an on-device kernel (notably `Q8_K`, and any deferred K-quant) route their `blk.*` linears through the host: `GpuLinear` downloads the input, runs the layer's own CPU quantized `Forward` on the raw bytes (the exact call the CPU transformer makes, bias included), and uploads the result — while every other tensor keeps its GPU kernel. `GpuInferenceEngine.CheckSupported` no longer refuses any quant; only genuine architecture limits (MoE, LayerNorm-final, dense FFN, non-RoPE, zero blocks) still refuse. `IInferenceEngineFactory.DescribeCpuFallback` (a defaulted, backward-compatible member) reports which dtypes would fall back and to what backend, and the GPU factory delegates to a static that filters to dtypes actually sitting on `blk.` linears.
- **Pre-load CPU-fallback consent gate** — before the weight read (fail-fast, so a model can't half-load and then stop), the CUI session launcher asks how to proceed when the chosen accelerator needs host fallback: the dialog's first option is **Allow CPU fallback** (keep the accelerator, run the fallen-back tensors on the CPU), with the existing CPU and plugin rows after it. Consent sets a transient `SessionOptions.AllowCpuFallback` flag (deliberately excluded from `Clone`/`CopyTo` and settings persistence, so every fresh launch asks again) and the load retries past the metadata gate without re-prompting. The pre-load gate distinguishes a real architecture refusal (`ModelLoadResult.AcceleratorRefusal`) from a mere quant fallback it can proceed with once consented (`CpuFallbackWarning`) — neither is a hard error like a file/parse/tokenizer failure. Non-CUI callers default silently to the mixed path, and boundary tensors (embedding, LM head) never fall back because the loader always keeps F32 copies for them.
- **Standalone SharpMind CLI Setup installer** — `SharpMind CLI Setup/` packages the `SharpMind.Server.CLI` executable (via its `PublishItems` output group) into its own MSI with a distinct product identity, so the OpenAI-protocol server CLI installs separately from the interactive console app. The console setup's `ProductVersion` is likewise kept in sync with the assembly/NuGet version prefix; Windows Installer only supports `major.minor.build` (the 4th revision lives in the assembly metadata, not the MSI).
- **Engine-usage display** — `ITrainingEngine.Description` and `IInferenceEngine.Description` report the actual backend in use (e.g. `[Cuda] GTX 1060, cuBLAS 12.8`, `OpenCL`, or `CPU`). Training shows it on the training-progress screen and chat shows it in the status sidebar, so OpenCL vs. ILGPU-CUDA vs. cuBLAS vs. CPU is always visible.
- **Backend hint in accelerator selectors** — the Options and training-wizard accelerator rows now show which backend the ILGPU path would actually run on this machine (e.g. `ilgpu (OpenCL)`, `ilgpu (CUDA · cuBLAS)` or `ilgpu (CUDA)`), not just a bare plugin name, via a new `IBackendHintProvider` plugin capability probed once per process by `GpuDevice`. The hint is presentation only — the stored value, job/preset matching and legacy `cuda` alias all keep the bare canonical plugin name.
- **Per-layer sliding-window attention config** — `ModelConfig` gains `SlidingWindowPattern` (llama.cpp `dense_first=false` semantics: SWA on every layer except `layer % period == period - 1`, e.g. Gemma-3's period-6 layout with full-attention layers {5, 11, 17}) and `RopeThetaSwa` (the distinct RoPE base for windowed layers), plus per-layer accessors `IsSwaLayer` / `RopeThetaForLayer` / `WindowSizeForLayer`. `BlockWeights` carries its `LayerIndex` so the attention layer selects the correct theta, and `DecoderArch` now masks only the SWA layers instead of applying the window uniformly. The SMM mirror (`SharpMindModelConfig`, `SmmToGufConverter`) round-trips the new fields (`rope.freq_base_swa`, `attention.sliding_window_pattern`).
- **Split-K flash attention for GPU decode** — `GpuInferenceEngine`'s decode and continued-prefill attention (`GpuKernels.AttnFwdKvLen`) launched only `numHeads·qLen` threads, each serially looping the whole KV cache; decode is `numHeads` threads regardless of cache size. The new `GpuKernels.AttnFwdKvLenChunked` splits the cache span into 128-wide chunks with a parallel `PartialKvLen` kernel (one thread per (head, query-row, chunk), writing chunk-private slots — no shared accumulator, so no race) and a `MergeKvLen` kernel that folds the chunk partials with the same rescale-on-new-max online-softmax identity the single kernel already uses across individual keys (each chunk's partial is normalised to its own local max, so naive summation — the earlier "gibberish" bug — stays impossible by construction). Short caches (under 4 chunks) keep the single-kernel path; initial prefill is deliberately unaffected (its launch already has `qLen·numHeads` threads). The engine's scratch arena now reserves the chunk slots it rents. Verified against the single kernel as an oracle on the ILGPU CPU accelerator across 1–16 chunks, ragged kvLen tails, GQA groups, and the causal-masked/empty-chunk paths before any decode path was switched over.

### Changed

- **Attention runs on cuBLAS** — `GpuKernels.AttnFwd`/`AttnBwd` now issue scores, output, dP, dQ, dK and dV as GEMMs instead of the hand-written thread-per-row kernels, which were 85% of a training step at the SmolLM2-135M shape (`AttentionKernels.BwdKV` alone 59%, occupancy-bound at `batch·numKv·seqLen` threads). `AttentionKernels` keeps only the two genuine row reductions, `SoftmaxRow` and `SoftmaxRowBwd`; both write the masked upper triangle as zero because the GEMMs fill and read the whole S×S block, which also removes the forward's pre-zero of the probabilities. `FlashAttentionKernels` is unchanged and remains the slower path. Measured on a GTX 1060 with cuBLAS 12.8 at 134M params, LoRA r=8, seq 256: attention 2339 → 75 ms/step (31×) and the step 2760 → 444 ms at batch 2, 182 → 1153 tok/s.
- `GpuDevice.Gemm` takes an `ldc` row stride for C (0 = dense = `n`), so one attention head's `[seqLen, headDim]` result can be written directly into a `[batch·seqLen, heads·headDim]` tensor whose rows sit a head-stride apart. Threaded through `Cublas.GemmRowMajor` and the `tiled16` ILGPU fallback.
- `GpuKernels` holds its `GpuDevice` so the attention entry points can issue GEMMs through it.

### Removed

- **`SharpMind.Benchmarks` project** — removed from the solution. It was the sole consumer of BenchmarkDotNet but was unreferenced by any other project: its active `KernelsBenchmarks` was trivial, the VecDot/HSum256 benchmarks were commented out and used a stale net9 job moniker, `BenchToConfig` produced a `qconfig.json` with no consumer in the codebase, and the `Evaluation/` metrics (perplexity/BLEU/F1) were referenced nowhere and untested. Contrast with the retained `tools/GpuTrainBench`, which has no equivalent parity tool.
- **`SharpMind.GPU.Tests` project** — folded into the main `SharpMind.Tests` suite as the `SharpMind.Tests.GPU` namespace (files under `SharpMind.Tests/GPU/`). The standalone project was removed from the solution and `SharpMind.Tests` now references `SharpMind.GPU` (transitively ILGPU), so the main suite is no longer accelerator-free — the GPU collection runs via `GpuDevice.Shared`, falling back to ILGPU's CPU accelerator when no GPU is present. Its tests were updated for the merge: namespaces renamed, files that relied on enclosing-namespace resolution of `SharpMind.GPU` types gained explicit `using SharpMind.GPU;`, `SharpMind.GPU`'s `InternalsVisibleTo` now points at the `SharpMind.Tests` assembly, and `AcceleratorPluginTests.Plugin_IsDiscoverableThroughTheHostsOwnLoader` scans an isolated temp folder (copied from the output minus `SharpMind.Tests.dll`) so the host's own `AcceleratorLoader` no longer picks up the main suite's plugin fakes.
- **Real-model tests** — `Lfm2RealLoadTests` and `GpuQuantizedResidentTests` pointed at local GGUF files (`C:\Users\tarra\SharpMind\Models\...`). Repository tests must be synthetic-only with no external model-file dependency, so both were removed; their coverage lives on in the synthetic `Lfm2ShortConvTests` and the reference-model-driven suite.

### Fixed

- **`NativeBufferPoolTests` false failure under the merged GPU suite** — `Rent_Reuses_SameInstance_WellBeyond_BucketCapacity` asserts the double bucket keeps reusing the same instance, but `NativeBufferPoolConfig.MaxTotalMemoryMB` is a global across every pooled type. With the GPU tests now in-process their cumulative native-float allocations drive `TotalMemoryUsed` toward/over the 512 MB cap, so `Return()` freed the ~8 MB probe buffer instead of pooling it — a spurious "double-increment bug" failure at cycle 0. The test now pins the cap high for its duration (restoring it after, via `finally`) so reuse is decided purely by `bucket.Count`.
- **`SharpMindChatClient` leaked tool-call markup as assistant text and dropped returned tool calls.** The session streams every generated fragment as it arrives and only parses the completed buffer for a `<tool_call>` afterwards, so the raw markup reached the adapter as ordinary `Responding` text and was forwarded to the MEAI caller verbatim — visible in the default wiring, where the native loop dispatches the tool and carries on, as `<tool_call>{"tool":…}</tool_call>` sitting in front of the reply. The adapter now suppresses a completed tool-call block, holds a partial opening tag until the next fragment resolves it, and releases trailing prose unchanged. Separately, a call handed back by `ToolRequestOutcome.ReturnToCaller` arrived as a `ChatStatus.ToolCall` entry whose `Token` is the tool *name*: that name was appended to the assistant text and the call itself discarded, so the turn finished `stop` with no `FunctionCallContent` and no tool middleware could ever see it. It is now mapped to `FunctionCallContent` with `ChatFinishReason.ToolCalls`. `GetResponseAsync` aggregates the streaming path rather than duplicating it, so both forms behave identically.
- **Multi-part message content passed as raw JSON** — `OpenAiMapper.ExtractTextContent` now parses JSON array content (`[{"type":"text","text":"..."}]`) sent by modern OpenAI client libraries, extracting and concatenating text parts instead of passing the raw JSON string to the model as if it were the user's message.
- **Stop sequences silently ignored** — `OpenAiMapper.ApplyToSession` no longer attempts `int.TryParse` on stop strings (which silently dropped all non-numeric values). Stop strings from the OpenAI request are now mapped to `IChatSession.StopStrings` and merged into `GenerationConfig.StopStrings` at generation time.
- **Progress tick display** — service-side `CreateProgress` now calls `Output.Flush()` after writing `\r`-prefixed tick text, ensuring data hits the pipe immediately. CLI-side `PipeStreamAsync` now flushes accumulated text at the end of each read batch, so the final progress tick (e.g. `100.00%`) is always visible instead of being stuck in an unflushed buffer.
- **Progress line overlap** — status messages following a tick (e.g. "Creating transformer...") now advance past the tick line with `\n` before writing, preventing them from appearing on the same line as the progress percentage.
- **Prefill progress leaked to client** — the streaming handler in `SharpMindService` now skips `ChatStatus.Updating` entries (prefill progress like "Prefilling 92.75%") so they are not sent as SSE content to the CLI client.
- **Streaming KV weight typo** — `TransformerWeights` streaming path wrote `RawVv` instead of `RawWv` for the V projection, causing the attention layer to default to F32 for V weights on every forward pass.
- **Non-block dequant memory** — `GgufLoader.LoadSingleTensor` now reads non-block tensors (embedding, lm_head, norms) directly into the target tensor's backing array instead of allocating a temporary buffer, eliminating a large transient allocation for models with very large embedding tables.
- **Inner exception chain in error dialog** — the CUI error dialog now walks `InnerException` showing each exception type, message, and stack trace, instead of displaying only the top-level message.
- **Fused gate+up FFN support** — `FfnLayer` now handles GGUFs that store the gated FFN as a single fused `[HiddenDim, 2*FfnDim]` tensor under only `ffn_up` (no separate `ffn_gate`, e.g. Phi-3): `SetWeights` uses `RawWup` directly when `RawWgate` is absent, and the gated projection's quant dtype comes from the nullable `QuantDtypeWgate`/`QuantDtypeWup` properties that `SetRawField` fills. Previously the dtype was read with `TensorMeta.GetValueOrDefault(...)`; `TensorMeta` is a record struct, so a missing key returned the default (`F32`, never null) and the `RawWup` fallback was dead code — `SetRawWeight` then validated the fused Q4_K tensor's 28,311,552 bytes against an F32 shape expecting 201,326,592 and threw `NotSupportedException`. `ResolveFloatTarget` lazily initializes `Wf1` so the float fallback path has valid data.
- **LFM2 access violation (0xC0000005) on load** — LFM2 stores its output RMSNorm as `token_embd_norm.weight`, which matched the loose "contains `token_embd`" embedding matcher and overwrote the real Q8_0 `token_embd.weight` embedding bytes with the tiny F32 norm tensor; the logits decode then read ~1 GB from an 8 KB buffer and crashed. The embedding matcher now requires the exact `token_embd.weight` name (excluding `token_embd_norm` and `per_layer_token_embd`), and `token_embd_norm.weight` is routed to the final output norm (`FinalNormWeight`).
- **LFM2 generated only EOS (coherence collapse)** — every short-conv layer ran a zeroed depthwise kernel because `shortconv.conv.weight` was never resolved to its block: `TransformerWeights.ResolveTarget` only matched `shortconv.in_proj`/`shortconv.out_proj`, so the F32 kernel fell through, the loader's float path early-returned, and `WScConv` stayed null. It now returns `(null, block, null)` for `shortconv.conv.weight`, so the kernel loads through `ResolveFloatTarget` and the blocks actually mix history. Separately, `ShortConvLayer.Forward` now advances the cache's position length by the tokens processed (mirroring `AttentionLayer`), so a short-conv layer in slot 0 keeps the RoPE position offset correct for the residual attention layers; without this every token was processed at position 0.
- **Gemma-3 generated "The The The" collapse (`gemma-3-270m-it-Q8_0`, Unsloth)** — three related bugs around sliding-window attention:
  - **Wrong RoPE base on windowed layers** — llama.cpp reads `rope.freq_base_swa` (`gemma3.cpp`) and defaults it to `10_000` when the GGUF omits the key — which this file does, matching Unsloth's `rope_local_base_freq=10000` while the dense base is `rope_theta=1000000`. SharpMind applied the 1_000_000 dense base to *every* layer, so all 15 SWA layers rotated 100× too fast. `GgufLoader` now reads `freq_base_swa` and defaults gemma3-family models to 10_000; `AttentionLayer` picks the per-layer base via `RopeThetaForLayer(LayerIndex)`.
  - **Halved rotary dimension** — the loader's gemma3 fallback forced `rope.dimension_count = key_length / 2` (128), but llama.cpp defaults `n_rot` to the full key length (256) when the key is absent, so only half of each 256-dim q/k head rotated. The `/2` fallback is removed; rotation now spans the full head.
  - **Window applied to every layer** — `DecoderArch` masked all 18 layers to the 512 sliding window, but llama.cpp masks only SWA layers, leaving the period-6 full-attention layers ({5, 11, 17}) with full causal attention. `DecoderArch` now calls `WindowSizeForLayer` per block.
- **GPU inference ignored a separate LM head** — `GpuInferenceEngine.LmHead` always projected the final-normed hidden state against the *tied embedding*, never the model's `output.weight`. The CPU transformer picks the separate head when one exists and only falls back to the embedding tie otherwise, so an **untied** model (any checkpoint whose output head is not `token_embd` — the larger Qwen/LLaMA families) ran on the GPU path and returned logits from the wrong matrix, silently; the small tied Qwen2 checkpoints are why the parity tests never caught it. The engine now uploads the head like the embedding — raw bytes for an on-device-dequant head (`DequantMatmul`), the float copy otherwise, with an explicit `[Vocab, Hidden]` shape gate so a streaming model's placeholder head throws instead of mis-projecting — and routes the head through it for prefill, continued prefill, and decode. `Transformer` exposes `RawLmHead`/`RawLmHeadDtype` so the engine can read them. Verified against the CPU oracle for both an F32 and a Q8_0 head, prefill and decode.

## [1.0.4.0] - 2026-08-23

### Added

- **Limit Breaker** — removed the int.MaxValue element-count ceiling from the inference and loading paths:
  - `BigArray<T>` — paged array backed by `ArrayPool<T>.Shared` segments, supporting more than int.MaxValue elements with long-indexed access and int-sized block iteration for SIMD kernels.
  - `IWorkspace` interface extracted from `Workspace`, enabling pluggable workspace implementations.
  - `BigWorkspace` — workspace variant for oversized contexts (throws for >int.MaxValue deferred to a future release).
  - `MemoryHelpers` — central routing layer for all memory allocations: `RentArray<T>`, `ReturnArray<T>`, `Rent<T>` (auto-selects array vs BigArray based on count), `CreateWorkspace`, `RentBuffer<T>`, `ReturnBuffer<T>`. All ArrayPool and NativeBufferPool calls in production code now route through this single entry point.
  - `TensorLoadHelper` — shared helper for computing element counts (`ComputeElementCount`, `ComputeElementCountChecked`) and guarding long→int casts (`CheckedInt`) during model loading.
  - 20 unit tests covering BigArray, BigWorkspace, and MemoryHelpers.
- SmmLoader int-overflow bug fixed — the element-count computation `int count = 1; foreach (int d in shape) count *= d;` silently wrapped negative for large tensors, causing `ArrayPool.Rent(-...)` crashes downstream. Now uses `TensorLoadHelper.ComputeElementCountChecked` with an explicit guard.
- Oversized tensor guards added to both loaders — LmHead creation, rawSize casts, and colBytes casts in GgufLoader and SmmLoader now throw `NotSupportedException` with a clear message instead of silently overflowing.
- Oversized tensors in both loaders now degrade gracefully instead of crashing — when element count exceeds int.MaxValue, raw quantized bytes are loaded but dequantization is skipped, matching the streaming-mode precedent. The streaming forward pass reads the raw bytes directly.
- **Training sample with actual data** — `SharpMind.Samples/Training/Acutal/` now ships a complete, reproducible training run: the Shakespeare corpus (`shakespeare.txt`, 40K lines), the training job config (`shakespeare-job.smmt`), and the resulting trained checkpoint (`shakespeare.smm`). Run `SmmRealTextExample` to reproduce the end-to-end pipeline from raw text to a chat-capable .SMM model.
- **Actual training checkpoint** — `shakespeare.smm` is a pre-trained GPT-2-style model (HiddenDim=384, 6 layers, 6 heads, MaxSeqLen=256) trained on the Shakespeare corpus for 600 steps. Load it directly in the CUI or via `SmmTrainingPipeline.LoadForInference` to chat with a model that was genuinely trained (not just loaded from a GGUF).

### Changed

- All layer/model method signatures changed from `Workspace?` to `IWorkspace?` across 36 method signatures in 20 files (IArchitecture, Transformer, TransformerBlock, AttentionLayer, FfnLayer, LinearLayer, NormLayer, LogitOps, ActivationOps, EmbeddingTable, and their implementations).
- Generator workspace creation (`StandardGenerator`, `SpeculativeGenerator`, `MedusaGenerator`) now uses `MemoryHelpers.CreateWorkspace` instead of `new Workspace(...)`, routing through the central allocation layer.
- `Prefill.ForwardLastLogitsChunked` internal parameter type changed from `Workspace` to `IWorkspace`.
- `Tensor` constructor routes `NativeBufferPool<T>.Rent` through `MemoryHelpers.RentBuffer<T>`.
- `Sampler` all ArrayPool calls (6 Rent + 6 Return) routed through `MemoryHelpers.RentArray<T>` / `MemoryHelpers.ReturnArray`.
- `GgufLoader` and `SmmLoader` ArrayPool calls routed through `MemoryHelpers.RentArray<float>` / `MemoryHelpers.ReturnArray`.
- GgufLoader manual long guard for element count replaced with `TensorLoadHelper.ComputeElementCountChecked`.

### Fixed

- `WarmupPrefillAsync` now trims the encoded prompt to `MaxTokens` (= `MaxSeqLen`) before prefill, preventing RoPE overflow on small-context trained SMM checkpoints (e.g. MaxSeqLen=256) where the agent/system prompt exceeds the model's context window.
- `TrimToFitContext` negative-capacity crash fixed — the importance-scored message-level eviction loop computed `new List<ChatMessage>(_history.Count - removed.Count)` where `removed` tracked original indices but `_history` shrank each iteration, eventually producing a negative capacity. Removed the capacity hint and added a no-progress break so the loop falls through to Phase 2 token-level truncation when message eviction can't shrink enough.
- Sliding-window decode position bug fixed in all three generators (`StandardGenerator`, `SpeculativeGenerator`, `MedusaGenerator`) — after `TrimToLast` rewound the KV cache, the decode position was still computed from pre-trim bookkeeping (`posOffset + promptLen + step` / `currentPos`), causing RoPE to receive an offset past `MaxSeqLen`. All three generators now derive position from `_caches[0].Length` (the live cache length) after any trim operation.

## [1.0.3.0] - 2026-08-22
contains a few slightly breaking changes.

### Added

- `SessionOptions.MaxTokens` override — `null`/`0` uses the model's full context window (`MaxSeqLen`); a positive value clamps to `[1, MaxSeqLen]` to opt back into a truncated window.
- `SessionOptions.SkipAgentPrompt` — drops the whole agent layer (no synthesized agent prompt, no sub-agents, no tool loop).
- `SessionOptions.DisableTools` — keeps the agent prompt but registers no tools; the tool-call loop is additionally guarded on `RegisteredToolNames.Count > 0`.
- Options view: "Max context tokens (0 = full)" field plus "Skip agent prompt" and "Disable tools" toggles.
- Chunked prompt prefill with UI progress surfaced as "Prefilling NN.NN%" (`IGenerator<T>.PrefillProgress`, drained via `ChatSession`);
- `SessionOptions.Clone()` / `CopyTo()` — a single deep-copy path shared by every clone/preset/resume path.
- CUI error surfacing for session-launch failures.
- Quantized-resident loading — chat/inference loads keep only the raw quantized bytes and skip the per-layer dequantized F32 copies, roughly halving resident memory for a load.
- Load-time validation: weight shapes are checked against the config by name and unsupported architectures rejected by name, so a bad model fails with a clear message instead of a byte-count mismatch at the first matmul.
- Vectorised decode/prefill kernels — SIMD-widened fp16 weights (exact for normals and denormals), vectorised LM head, work-based attention parallelism, work-chunked decode, F16 matmul row blocking, cache-line-aligned row tiling, and vectorised Q8 block tails.
- Deterministic test reference data — `TinyReferenceModel` builds a seed-fixed reference `.SMM` in milliseconds so the session/CUI tests exercise the full load → chat path without loading a real model file.
- KV-cache persistence: sessions now save and restore the pre-filled KV cache alongside chat history. On resume, if the prompt (system prompt + tools + history) hasn't changed, the expensive prefill is skipped entirely — the cache is restored from disk and the first user turn extends it incrementally.
- Quantized-resident loading no longer allocates a dead full-F32 weight per inference layer — `InferenceLinearLayer` passes `allocateFullWeight: false` to the base constructor, cutting peak memory by ~28 GB on a 7B model (PR #8).
- **`SharpMind.Extensions.AI`** — new library bridging SharpMind into the `Microsoft.Extensions.AI` ecosystem:
  - `SharpMindChatClient` — `IChatClient` adapter wrapping any `IChatSession`; supports both single-shot (`GetResponseAsync`) and streaming (`GetStreamingResponseAsync`) via a channel-based bridge.
  - `ChatMessageConverter` — bidirectional `ChatMessage` mapping between MEAI and SharpMind types, plus `ChatOptions` → `IChatSession` option forwarding.
  - `AiFunctionToolAdapter` — routes MEAI `AIFunction` instances into SharpMind's `IAgentBuilder.WithTool` delegate path, so MEAI-defined tools work inside SharpMind's agent loop without a separate execution path.
- `IAgentBuilder.WithTool(name, description, schema, execute)` — delegate-based tool registration overload, enabling external callers (e.g. the MEAI adapter) to register tools with an explicit JSON Schema and async executor without reflection or `[ToolDesc]` attributes.
- **`SharpMind.Extensions.Tools`** — optional common tools package, auto-discovered from the CUI plugins folder:
  - `GrepTool` — regex/literal file-content search across a directory tree, returns matching lines with file paths and line numbers.
  - `GitTool` — read-only git command execution (status, log, diff, show, blame, branch, remote); write commands (push, commit, merge, etc.) are blocked.
  - `DateTimeTool` — current UTC/local time, time zone conversion, time zone listing.
  - CUI build automatically copies `SharpMind.Tools.dll` to the `plugins/` output folder via a post-build target.

### Changed

- `Session.MaxTokens` is now the **context-window budget** and defaults to the model's full `MaxSeqLen` instead of being capped at `MaxNewTokens`; long conversations are kept intact rather than trimmed into a token budget that silently evicted the agent/tool system prompt.
- Agent system prompt reworked to be more compact.
- BPE merge encoding rewritten; embeddings routed per-layer; NeoX rotary convention applied for architectures that need it.
- The RoPE table cache is keyed by config instead of a hash of it.
- Native buffer pooling: the pooled marker is now a CompareExchange transition (`0 → -1`), so a view racing a return-to-pool always wins and the buffer stays alive rather than being freed or re-rented out from under it.
- CUI/formatter warnings surfaced when a chosen formatter's turn markers are absent from the model vocabulary.
- Chat turns now extend the KV cache incrementally via `FeedForPrompt`: a comparison-based prefix detector finds the longest common prefix between the current prompt and the generator's cached tokens, truncates the cache, and feeds only the tail — no manual bookkeeping, no formatter-specific code paths. Any mismatch (history edit, thinking strip, tokenization drift) falls back to a full prefill automatically.
- Chat status sidebar now shows the resolved formatter name (e.g. "Llama3Formatter", "ChatMLFormatter") instead of the strategy enum value ("Auto").
- Saved sessions now include chat history — loading a saved session restores the previous conversation in the chat view instead of starting empty.

### Fixed

- CUI option cloning silently dropped fields (`UserName`, and the new knobs) on every session launch/resume — launched sessions now honor all options.
- Broken solution restore; `Transformer.DisposeCache` properly wired into disposal.
- KV cache `Snapshot` used 32-bit arithmetic that could overflow at full context windows (`KVCache`, `PagedKVCache`, `QuantizedKVCache`).
- A hallucinated `<tool_call>` no longer enters the tool loop when tools are disabled.
- Removed redundant/unused implementation code.
- Native buffer pool contamination under parallel load — a concurrent `AddRef` racing a buffer's return to the pool could free (or re-rent) a buffer a live view still held, surfacing as `ObjectDisposedException` in MoE backprop (`FfnOut.Reshape`) and foreign-bucket pops in the pool probe.
- Pooled buffers were silently re-allocated on every rent (the Rent CAS compared against the old pooled marker) — pooling now actually reuses instances past its configured capacity.
- Training linear layer data race on gradient writes under parallel backprop.
- Session loading now shows chunked "Prefilling X%" progress while encoding the system prompt, tools, and agent configuration into the KV cache — the first user turn then extends the already-warm cache instead of re-prefilling everything from scratch.
- Transcript now correctly populates when loading a saved session — `RebuildTranscript()` runs after the view is added to the layout instead of during construction, so `SetNeedsDisplay` actually takes effect; `SourceFilePath` is now carried through all load/resume paths including the welcome screen.
- Progress during session loading now renders in real time via main-loop polling (not `MainLoop.Invoke` which never drains while `await`-ing), displays two decimal places, and labels reflect whether the KV cache is being built or rebuilt.
- Chat sidebar widened by 6 characters to accommodate longer formatter names.
- Save session now offers a Save As file picker for first-time saves and asks before overwriting an existing file instead of silently replacing it.
- Q4_0 KV-cache quantization packed nibbles in half-split layout but attention kernels dequantized interleaved — swapped to interleaved packing so the two are consistent.
- `SessionOptions.CopyTo` was copying the transient `PendingSnapshot` field, causing a stale snapshot to silently resurrect old history into unrelated sessions launched later.
- Interrupting a turn that only produced `<think>` tokens left stale thinking content and a stale `_liveResponseStartOffset`, corrupting the next turn's transcript rendering.
- Swapping away from a ChatView (e.g. launching a new session while one is generating) left its 16ms poll timer running on the orphaned view; `SwapContent` now disposes removed child views.

### Removed

- Real-model diagnostic probes (`ModelSpeedProbeTests`, `RealModelPrefillDiagnosticsTests`) — the suite no longer loads a real GGUF, cutting the full run from ~22 minutes to ~1.5 minutes (≈15× faster); the chunked-prefill regression coverage lives on in reference-model-driven tests.

### Breaking

- `IGenerator<T>` gained a `PrefillProgress` member — custom/plugin generator implementations must add it (build break).
- `IGenerator<T>` gained a `Caches`, `CacheTokens`, `TruncateCache`, and `SetCacheTokens` members — custom/plugin generator implementations must expose their KV-cache array and cache-token tracking (build break).
- `ChatSession` no longer disposes a model it was handed by the caller (ownership is now explicit) — callers that relied on the session disposing the model must dispose it themselves.
- KV caches now throw `ArgumentOutOfRangeException` where a buffer/stride would overflow `int` instead of silently truncating/overflowing.

## [1.0.0.0] - 2026-08-16

Initial release of SharpMind.

### Added

- **Console User Interface** — full terminal chat client (model browser, session manager, settings, file picker, plugin loading, permission gate UI).
- **Model loading** — GGUF and SMM loading, in full (`LoadMode.Full`) and streaming (`LoadMode.Streaming`, memory-mapped, layer-at-a-time) variants.
- **Inference** — standard, quantized, and Medusa decoding, plus speculative decoding, behind a common `IGenerator<T>` / `IGeneratorBuilder` interface.
- **GPU kernels** for common quant types via `SharpMind.GPU` (ILGPU-backed, opt-in).
- **Terminal chat app with agent tooling** — tool-calling, permission gating (`Never` / `Ask` / `Always`), and sub-agent orchestration.
- **Training** — autograd engine, optimizers & schedulers, LoRA fine-tuning, `ModelSizer`, synthetic data, and composable data sources (CSV, JSONL, text, HuggingFace datasets-server streaming).
- **Quantization** — GGUF-style coverage Q2_K through Q8_0/Q8_1/Q8_K, classic block types (Q4_0/Q4_1/Q5_0/Q5_1), and 1-bit/ternary formats (IQ1_S, IQ1_M, TQ1_0, TQ2_0), with scalar/SSE/AVX2/FMA and GPU kernel variants.
- **Conversion** — model conversion tooling.
- **Documentation and getting-started guides** — quick-start, compatibility matrix, and deep dives.
- **JigSaw kernel dispatch** — pluggable hardware-specific kernel variants selected at runtime without `if`/`switch` ladders.

[Unreleased]: https://github.com/Integral2u/SharpMind/compare/v1.1.6.0...HEAD
[1.1.6.0]: https://github.com/Integral2u/SharpMind/compare/v1.1.5.0...v1.1.6.0
[1.1.5.0]: https://github.com/Integral2u/SharpMind/compare/v1.1.4.0...v1.1.5.0
[1.1.4.0]: https://github.com/Integral2u/SharpMind/compare/v1.1.3.0...v1.1.4.0
[1.1.3.0]: https://github.com/Integral2u/SharpMind/compare/v1.1.2.0...v1.1.3.0
[1.0.9.0]: https://github.com/Integral2u/SharpMind/releases/tag/v1.0.9.0
[1.0.5.0]: https://github.com/Integral2u/SharpMind/releases/tag/v1.0.5.0
[1.0.4.0]: https://github.com/Integral2u/SharpMind/releases/tag/v1.0.4.0
[1.0.3.0]: https://github.com/Integral2u/SharpMind/releases/tag/v1.0.3.0
[1.0.0.0]: https://github.com/Integral2u/SharpMind/releases/tag/v1.0.0.0

