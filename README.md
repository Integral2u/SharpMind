<p align="center">
  <img src="SharpMind.Core/sharpmind_logo.svg" alt="SharpMind logo" width="512" height="512"/>
</p>

<p align="center"><b>SharpMind. A pure C# / .NET LLM engine — inference and agent tooling in one solution.</b></p>

<p>
  <a href="https://github.com/Integral2u/SharpMind/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Integral2u/SharpMind/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="status" src="https://img.shields.io/github/v/release/Integral2u/SharpMind?label=status&color=brightgreen">
  <img alt="lang" src="https://img.shields.io/badge/language-C%23%20(.NET%2010)-239120">
  <img alt="deps" src="https://img.shields.io/badge/dependencies-near--zero-blue">
</p>

[![NuGet Downloads](https://img.shields.io/nuget/dt/SharpMind.Core.svg)](https://www.nuget.org/packages/SharpMind.Core)
[![GitHub Sponsor](https://img.shields.io/github/sponsors/Integral2u?label=Sponsor&logo=GitHub)](https://github.com/sponsors/Integral2u)
[![Last commit](https://img.shields.io/github/last-commit/Integral2u/SharpMind)](https://github.com/Integral2u/SharpMind/commits/master)
[![CodeQL Advanced](https://github.com/Integral2u/SharpMind/actions/workflows/codeql.yml/badge.svg)](https://github.com/Integral2u/SharpMind/actions/workflows/codeql.yml)
---

## What is SharpMind?

SharpMind is an end-to-end LLM stack written entirely in C#, with no dependency on llama.cpp, PyTorch, or any native runtime for its core path. It loads GGUF models, runs quantized CPU inference with modern decoding acceleration (speculative + Medusa-style drafting), and — unusually for a C# inference engine — also includes its own autograd engine so you can fine-tune (LoRA) and distill models in the same process that serves them. Inference and LoRA fine-tuning can optionally run on an ILGPU accelerator (CUDA with cuBLAS, or OpenCL) via a separate plugin (see [GPU acceleration](#gpu-acceleration-inference-and-training)).

It ships as a set of composable libraries plus **SharpMind Studio**, the desktop and web front end intended to replace the terminal client (`SharpMind.CUI`). The CUI remains available for terminal-only workflows.

Watch the SharpMind Studio playlist on [YouTube](https://www.youtube.com/playlist?list=PLcjsJKYG3RwU)

| | |
|---|---|
| **[Live in-browser demo](https://integral2u.github.io/SharpMind/)** | **CUI Chat View** |
| ![Live in-browser view](<SharpMind.Core/Live OnlineView.PNG>) | ![Options view](<SharpMind.Core/CUI ChatView.PNG>) |
| **Model & session welcome view** | **[SharpMind Studio](https://www.integral2u.com/)** |
| ![Welcome screen](<SharpMind.Core/CUI WelcomeScreen.PNG>) | [![SharpMind Studio](<SharpMind.Core/Studio ChatView.png>)](https://www.integral2u.com/) |

---

## Why SharpMind

- **No native runtime required.** Tensor math, quantization kernels, and the training loop are all managed C#. Inference defaults to the CPU; an optional ILGPU accelerator (CUDA + cuBLAS or OpenCL) can run prefill and decode, and the same plugin accelerates LoRA training. The CPU path never needs it.
- **Runs models bigger than your RAM.** A disk-streaming load mode pages transformer layers in and out during the forward pass instead of holding the whole model resident (details below).
- **Modern decoding, not just greedy/top-p.** Both classic speculative decoding and Medusa-style multi-head speculative decoding are implemented from scratch, with careful KV-cache rollback on rejection.
- **A genuinely pluggable kernel system.** Hardware-specific kernel variants (scalar/SSE/AVX2/FMA, plus Arm64 NEON for Q4_K, Q6_K and Q8_0) are wired up at runtime through a small internal dispatch layer [JigSawDotNet](https://github.com/Integral2u/JigSawDotNet) rather than hand-written `if`/`switch` ladders - adding a new backend means adding an assembly, not editing the core.
- **Agent tooling included.** Tool-calling, permission gating (`Never` / `Ask` / `Always`), and sub-agent orchestration ship in `SharpMind.Inference.Agent`.
- **Inference *and* training in one codebase.** Most C# "LLM" libraries are thin bindings around llama.cpp and only run models. SharpMind can load a GGUF checkpoint, chat with it, or train a model from scratch. LoRA fine-tuning and distillation are also present in the training stack but are still experimental — see [Training](#training-experimental).

---

## Live in-browser demo

**[SharpMind.Live](https://integral2u.github.io/SharpMind/)** is the engine running entirely inside your browser tab — no server, no native runtime, no API call leaving the page. It fetches SmolLM2-135M-Instruct (Q3_K_M) from Hugging Face into the Blazor virtual filesystem, then runs inference through the **AOT-compiled** engine (IL →
WebAssembly via `RunAOTCompilation`, from the same managed C# kernels the desktop CLI uses).

- **Zero backend.** GitHub Pages hosts the static site; the model streams in client-side on first load and is then served from the browser's own cache on later visits — no re-download.
- **Live streaming.** Boot, model load, and every generated token stream to the page as they happen — the decode loop yields to the browser between tokens.
- **What to expect:** GitHub Pages can't set the cross-origin headers WASM threading needs, so the demo runs single-threaded on scalar kernels — roughly 1 token/s on a mid-size laptop. It's the real engine in a tab, not a wrapper.

---

## SharpMind Studio

SharpMind Studio is the new front end for the SharpMind libraries and is intended
to replace the CUI for everyday use: chat, instruction tuning and LoRA fine-tuning,
Data Factory, HuggingFace model downloads, Work projects, and local or cloud GPU
compute hosts.

- **Live site and guides:** <https://www.integral2u.com/>
- **Install from the Microsoft Store:** <https://apps.microsoft.com/detail/9n792cx03gtv>
- **Direct downloads:** [MSI](https://github.com/Integral2u/SharpMindStudio/releases/latest/download/SharpMind.Studio.Setup.msi.zip) or [ZIP](https://github.com/Integral2u/SharpMindStudio/releases/latest/download/SharpMindStudio.zip)
- **Source:** <https://github.com/Integral2u/SharpMindStudio>

The terminal `SharpMind.CUI` remains available below for terminal-only workflows.

---

## Terminal client (CUI)

The terminal client remains available for terminal-only workflows. Its installer
sets up `SharpMind.CUI`, Start Menu + desktop shortcuts, and the app folder:

**[Download SharpMind Console Setup (MSI)](https://github.com/Integral2u/SharpMind/releases/latest/download/SharpMind.Console.Setup.zip)**

**[Download SharpMind CLI Setup (MSI)](https://github.com/Integral2u/SharpMind/releases/latest/download/SharpMind.CLI.Setup.zip)**

Requires the [.NET 10 Runtime](https://dotnet.microsoft.com/download/dotnet/10.0). Running the MSI installs the app and shortcuts; uninstall or repair is available via Apps & Features. Then grab a model as described in [Quick Start](#quick-start-load-and-run-a-model) — the running app also has a built-in model browser.

---
## Quick Start: Load and Run a Model

This walks through the smallest possible program that loads a GGUF model and starts an interactive chat session.

### 1. Get a model

Download a small instruct model to get started — [Qwen3-0.6B-Q8_0](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) is a good first choice: it's under 1GB, loads quickly, and is known to produce coherent output out of the box.

Place the `.gguf` file in a folder, e.g. `C:\Models\Qwen3-0.6B-Q8_0.gguf`.

### 2. Minimal Program.cs

```csharp
using SharpMind.Core.Quantization;
using SharpMind.Inference;
using SharpMind.Inference.Chat;
using SharpMind.Model;
using SharpMind.Model.Config;
using SharpMind.Model.Format;
using SharpMind.Tokenization;

var modelPath = @"C:\Models\Qwen3-0.6B-Q8_0.gguf";

// 1. Load model metadata, config, and tokenizer from the GGUF file.
var metaHelper = ModelFormatHelpers.GetModelMetaHelperFor(ModelFormat.Gguf);
metaHelper.Load(modelPath, null, out ModelMetaData meta, out ModelConfig modelConfig, out Tokenizer? tokenizer);

if (tokenizer == null)
{
    Console.WriteLine("No tokenizer data found in this GGUF file.");
    return;
}

// 2. Resolve hardware/quant mapping and load the weights.
var sharpConfig = modelConfig.ForModel();
var qOps = QuantizationFactory.Create(sharpConfig.ResolvedHardware);

using var weights = ModelFactory.CreateWeights(modelConfig, sharpConfig, qOps, modelPath, LoadMode.Full);
weights.InitializeWeights();

// 3. Build the transformer.
using var model = ModelFactory.CreateTransformer(weights, sharpConfig);

// 4. Start a chat session.
await using var session = new ChatSession<StandardGeneratorBuilder<KVCacherBuilder>, KVCacherBuilder>(model, tokenizer, meta)
{
    MaxTokens = 512,
    Temperature = 0.7f,
    TopK = 40,
    TopP = 0.9f,
};
session.InitializeChat();

Console.WriteLine("Chat ready! Type a message (or 'exit' to quit).\n");
var cts = new CancellationTokenSource();

await session.StartChatAsync(Prompt, Response, cts.Token);

async Task<ChatMessage> Prompt()
{
    Console.Write("\nYou: ");
    var input = Console.ReadLine() ?? "exit";
    if (input == "exit") cts.Cancel();
    return new ChatMessage { Content = input, Role = ChatRole.User };
}

void Response(ChatStreamEntry entry) => Console.Write(entry.Token);
```

### What each step does

| Step | Purpose |
|---|---|
| `metaHelper.Load` | Reads the GGUF file's architecture, hyperparameters, and tokenizer vocab. Pass `null` for the second argument unless the model ships an external tokenizer file. |
| `modelConfig.ForModel()` | Resolves the config into a hardware-aware mapping (CPU SIMD tier, quant ops). |
| `ModelFactory.CreateWeights(..., LoadMode.Full)` | Loads and dequantizes all weights into memory up front, fanning the reads out across cores by default (see [Parallel full loading](#parallel-full-loading)). Use `LoadMode.Streaming` instead on memory-constrained machines — it loads one layer at a time during inference rather than holding everything resident. |
| `ModelFactory.CreateTransformer` | Wires the loaded weights into the actual forward-pass graph. |
| `ChatSession<...>` | Manages conversation history, prompt formatting (auto-detected from the model's chat template), and the generation loop. |
| `StartChatAsync(Prompt, Response, token)` | Runs the chat loop — `Prompt` supplies the next user message, `Response` receives streamed output tokens as they're generated. |

### Notes

- `Temperature = 0.7f`, `TopK = 40`, `TopP = 0.9f` give more natural, varied output than greedy decoding (`Temperature = 0`). Set `Temperature = 0` for deterministic, reproducible output when debugging.
- `MaxTokens` caps the response length per turn — lower it (e.g. `128`) on slower hardware if you don't need long responses.
- On memory-constrained machines, prefer `LoadMode.Streaming` over `LoadMode.Full`, and stick to Q4–Q8 quantized models under ~1B–3B params for reasonable throughput. If `LoadMode.Full` fits but a parallel load pushes you over, cap the degree (or pass `1`) rather than switching modes — see [Parallel full loading](#parallel-full-loading).

---

## Compatibility matrix

Validated across releases against the model/architecture/quantization combinations below. Rows without a star completed repeated benchmark runs (load, build a transformer, and all five benchmark prompts with no exceptions); rows marked \* are single-run smoke checks. "Runs clean" is **not** a quality claim; output coherence varies a lot by model size and quant level, which is expected and not specific to SharpMind.

| Architecture | Model | Quant | Runs clean |
|---|---|---|---|
| Gemma (function-calling variant) | functiongemma-270m-it | Q8_0 | ✅ |
| Gemma 3 | gemma-3-270m-it | Q8_0 | ✅ |
| Gemma 3 | gemma-3-270m-it | Q4_K_M | ✅ |
| Gemma 3 | gemma-3-1b-it | Q4_K_M | ✅ * |
| Gemma 4 | gemma-4-E4B-it | Q4_0 | ✅ (1.0.9.0) |
| SmolLM2 | SmolLM2-135M-Instruct | Q4_K_M | ✅ |
| SmolLM | SmolLM-135M | Q4_K_M | ✅ |
| Qwen2 | Qwen2-0.5B | Q2_K | ✅ |
| Qwen2 (instruct) | qwen2-0.5b-instruct | Q4_K_M | ✅ |
| Qwen2 (instruct) | qwen2-0.5b-instruct | Q8_0 | ✅ |
| Qwen2.5 (instruct) | qwen2.5-1.5b-instruct | Q8_0 | ✅ |
| Qwen3 | Qwen3-0.6B | Q8_0 | ✅ |
| Qwen3 (instruct) | Qwen3-1.7B | Q4_K_M | ✅ * |
| DeepSeek-R1-Distill-Qwen | DeepSeek-R1-Distill-Qwen-1.5B | Q3_K_M | ✅ |
| DeepSeek-R1-Distill-Qwen | DeepSeek-R1-Distill-Qwen-1.5B | Q8_0 | ✅ |
| TinyLlama | tinyllama-1.1b-chat-v1.0 | Q8_0 | ✅ |
| Llama 3 (small) | llama3-small | Q2_K | ✅ |
| Llama 3 (small) | llama3-small | Q3_K_M | ✅ |
| Ministral 3 (sliding window) | Ministral-3-3B-Instruct-2512 | Q4_K_M | ✅ |
| Phi-3 | Phi-3-mini-4k-instruct | Q4_K | ✅ |
| LFM2 (short-conv) | LFM2.5-2.6B-Instruct | Q8_0 | ✅ |
| LFM3 (tri-hybrid) | LFM3-1.7B | Q8_0 | ✅ * |
| Qwen3.5 (hybrid Gated DeltaNet) | Qwen3.5-0.8B | Q8_0 | ✅ * |
| Qwen3.5 (hybrid Gated DeltaNet) | Qwen3.5-0.8B | Q4_K_S | ✅ * |
| Qwen3.5 (hybrid Gated DeltaNet) | Qwen3.5-4B | Q4_K_M | ✅ * |
| Qwen3.5 (hybrid Gated DeltaNet) | Qwen3.5-4B | Q8_0 | ✅ * |
| MiniCPM-V (Qwen3.5 text backbone) | MiniCPM-V-4_6 | Q8_0 | ✅ * |
| Qwen1.5 MoE (60 experts) | Qwen1.5-MoE-A2.7B | Q2_K | ✅ * |

_Tested on: **AMD Ryzen 3 2200U (2C/4T, 2.5GHz base) w/ Radeon Vega Mobile Graphics, 12GB RAM** — a modest mobile/laptop-class chip, not a workstation. Load times and throughput scale heavily with hardware and quant level — as a rough sense of range on this machine, `SmolLM-135M.Q4_K_M` loaded in ~2s, while `qwen2.5-1.5b-instruct-q8_0` took ~2 minutes and `Qwen1.5-MoE-A2.7B-Q2_K` (5.5 GB, the largest model tested) took ~3 minutes to load and initialize. That everything above ran clean on a 2-core/4-thread laptop CPU is itself a reasonable data point for SharpMind's baseline hardware requirements — run your own copy of the benchmark against your target hardware before relying on these numbers for capacity planning._

_* Single-run validations, not part of the two-run set above: the Mixture-of-Experts path is new in 1.0.8.0, and the Qwen3.5/MiniCPM-V text-backbone rows are smoke checks added in 1.0.9.0. It loads and generates without errors, but MoE throughput on a CPU is low — about **0.4 tokens/s of decode** on the machine above, which is 5.6–6.3× faster than the 0.08 tokens/s it managed before the kernel work in this release (see [Performance](#performance)). Every token still runs only its top-4 of 60 experts plus the shared expert, so cost tracks FLOPs rather than resident weight size, and the whole 5.5 GB of expert weights is held in memory for the life of the model (`LoadMode.Full`, the default; see [Streaming model loading](#streaming-model-loading-loadmodestreaming))._

_* LFM3-1.7B was added in 1.1.1.0 as a single-run text smoke check. The tri-hybrid layer map resolves as **13 short-conv / 5 sliding-window / 6 global** blocks and the per-head `attn_gate` is applied. A templated smoke run answers a simple arithmetic prompt coherently (2+2 -> 4); broader quality evaluation is still pending. The LFM3-VL and LFM3-Audio variants have their own `mmproj` runtimes, ZONOS3-Mini has a native 44.1 kHz TTS runtime, and Nemotron `asr` checkpoints run through the native FastConformer-RNNT runtime; see [Multimodal and speech status](#multimodal-and-speech-status) below._

_* Added in 1.1.6: `Qwen3-1.7B-Q4_K_M` (about 7.3 tok/s decode on the 2200U host, with clean Qwen strict-schema tool calls) and `gemma-3-1b-it-Q4_K_M` (about 9.0 tok/s; coherent prose, but malformed tool-call arguments against strict schemas). `Qwen3.5-4B-Q4_K_M` and `Qwen3.5-4B-Q8_0` are dense hybrid Gated DeltaNet + attention models (not MoE); both load and generate at roughly 1 tok/s on the 2200U host. Hybrid/recurrent batch support was validated separately on `Qwen3.5-0.8B` (`batchbench`: 13.86 tok/s at batch 1, 16.19 tok/s at batch 4)._

### Multimodal and speech status

| Capability | Status | Notes |
|---|---|---|
| Text chat | Yes | LFM3 text backbone loads and a templated smoke run is coherent. |
| Image input / VL | Yes (LFM3-VL) | The vision `mmproj` supplies the encoder and the 2x2 merge projector. |
| Audio input / ASR | Yes (LFM3-Audio, Nemotron, Parakeet, Qwen3-ASR) | LFM3-Audio and Qwen3-ASR use their `mmproj` encoder; `asr`/`parakeet` GGUFs run through `ConformerAsrRuntime` (FastConformer + RNNT/TDT/CTC) with no projector. Nemotron streams cache-aware; Parakeet is offline full-attention; Qwen3-ASR is an audio-LLM decoder with 30 languages. |
| Voice activity detection | Yes (Silero v6.2) | One speech probability per 32 ms frame; batch trim/split/no-speech and streaming silence gating, on by default. |
| Speech output / TTS | Yes | ZONOS3-Mini at 44.1 kHz through the ZAC codec, and LFM3-Audio at 24 kHz through LiquidCodec, both from the model's `mmproj`. |

### Speech models

| Model | Runtime | Output | Notes |
|---|---|---|---|
| ZONOS3-Mini | `Zonos3TtsRuntime` | 44.1 kHz WAV | ZAC codec; official F32 `mmproj` preferred; 27 built-in voices. |
| LFM3-Audio-2B | `Lfm3TtsRuntime` | 24 kHz WAV | LiquidCodec; the audio encoder and codec live in the LFM3-Audio `mmproj`. |
| Nemotron-3.5-ASR-Streaming-0.6B | `ConformerAsrRuntime` | Text | Cache-aware FastConformer-RNNT `asr` GGUF; 39 languages via the prompt MLP; batch, long-form, streaming sessions, and word spans. |
| Parakeet-TDT-0.6B-v3 | `ConformerAsrRuntime` | Text | Offline FastConformer with a token-and-duration transducer; 25 European languages; full attention, batch + long-form. |
| Parakeet-TDT-CTC-110M / 1.1B | `ConformerAsrRuntime` | Text | TDT + auxiliary CTC heads; reads both the transcribe.cpp and CrispASR GGUF conventions; `DecodeMode` picks TDT or CTC. |
| Parakeet-CTC-0.6B / 1.1B | `ConformerAsrRuntime` | Text | CTC-only offline FastConformer; the runtime detects `head_kind=ctc` and loads the `head.ctc` weights with no predictor/joint. |
| Parakeet-RNNT-0.6B / 1.1B | `ConformerAsrRuntime` | Text | Plain RNNT transducers over the same encoder; batch and long-form. |
| Qwen3-ASR-0.6B | `Qwen3AsrRuntime` | Text | Qwen3 decoder + `mmproj` audio encoder; 30 languages plus auto detection; accepts bias context in the system message; no word timestamps or streaming. |

### Unified speech API

`SharpMind.Model.Speech.SpeechModel` detects the speech family from the GGUF
metadata and builds the right runtime, so a host no longer branches on
`asr` vs `mmproj` vs TTS:

```csharp
SpeechCapabilities caps = SpeechModel.Inspect(backbone, projector);
using SpeechModel speech = SpeechModel.Open(backbone, projector);

TranscriptionResult result = speech.TranscribeWav("clip.wav", new AsrOptions
{
    Language = "en",
    Context = "SharpMind, Nemotron, Parakeet", // where supported
});

Console.WriteLine($"{result.Text} ({result.Words.Count} words, speech={result.IsSpeech})");
```

Every existing `string` overload (`Transcribe`, `TranscribeWav`, `Synthesize`)
keeps working unchanged. The result overloads differ by taking `AsrOptions`, so
`Transcribe(samples)` still resolves to the original string method.

### Voice activity detection

`SileroVad` (Silero v6.2 GGUF, 1.2 MB) scores one probability per 32 ms frame.
Batch transcription trims leading/trailing silence, decodes only windows that
overlap speech, and returns `IsSpeech = false` for a silent clip. Streaming
gates decoding on silent chunks and resets the predictor after two seconds of
silence. VAD is on by default; pass `new AsrOptions { Vad = false }` (or set
`session.VadEnabled = false`) for the exact previous behaviour. Point
`SHARPMIND_VAD` at the GGUF or place `silero-vad*.gguf` beside the speech model.

### Local model smoke

`scripts/model-smoke.ps1` (or `dotnet run --project tools/ModelSmoke`) runs the
manifest in `tools/ModelSmoke/manifest.json` against local GGUFs: ASR batch and
streaming, audio-LLM ASR, TTS round-trip, VAD and text cases. Each case loads
its model independently, so the reported wall time and real-time factor include
that load; `--bench` writes the same numbers as JSON. The opt-in xUnit tests use
the same files (`SHARPMIND_SMOKE=1` plus `SHARPMIND_MODELS`/`SHARPMIND_AUDIO`),
so CI stays self-contained.

The Speech panel in Studio prints the resolved runtime, sample rate and projector before synthesizing, so a model/projector mismatch is visible before generating.

---

## Performance

All of the numbers in this section come from one machine — the **AMD Ryzen 3 2200U (2C/4T, 2.5 GHz, 12 GB RAM)** named under the compatibility matrix. Treat them as a baseline for that class of hardware, not an absolute; re-run against your own. Model *loading* is covered separately under [Parallel full loading](#parallel-full-loading) (2.24× aggregate speedup over the sequential loader); everything below is about *decode*.

### Cross-engine decode comparison (2026-12-27)

SharpMind exists so other projects can run GGUF inference with no native libs, no runtime installs and no ecosystem to set up — a managed dependency, nothing more. The bar is "loads a model and isn't embarrassing", and the comparison below keeps the numbers honest rather than flattering. The harness is `scripts/compare-engines.ps1`: it runs each engine against the same local GGUF files, interleaves and rotates engine order across repetitions, and records the median. Ranked models must load in **every** requested engine; models an engine cannot load (for example Gemma 3 and Qwen3.5, which dotLLM rejects) are reported only under `-Coverage`.

Setup: Ryzen 3 2200U (2C/4T), 12 GB RAM, Windows 10, CPU only, 4 threads, greedy decoding, raw prompt `The capital of France is` (no chat template), 16 warmup tokens, 3 rotated repetitions. 0.1–1.1B models measured 64 tokens; slower 1.5–3B models measured 32 tokens. SharpMind ran full resident weights with its default f32 KV cache, llama.cpp ran `llama-bench` with its default f16 KV (and measures decode only, without prompt prefill), and dotLLM ran with f32 KV. All numbers are decode tokens/s (median).

| Model | Tokens | SharpMind | llama.cpp | dotLLM |
|---|---:|---:|---:|---:|
| SmolLM2-135M Q4_K_M | 64 | 15.84 | 32.25 | 16.47 |
| Qwen2-0.5B Q4_K_M | 64 | 15.20 | 12.60 | 6.70 |
| Qwen2.5-0.5B Q8_0 | 64 | 11.08 | 11.07 | 6.86 |
| Qwen3-0.6B Q8_0 | 64 | 9.98 | 9.80 | 6.91 |
| TinyLlama-1.1B Q4_K_M | 64 | 6.53 | 9.09 | 3.59 |
| DeepSeek-R1-1.5B Q8_0 | 32 | 5.09 | 4.08 | 2.49 |
| Phi-3-mini Q4 | 32 | 2.08 | 2.71 | 1.09 |
| Qwen2.5-1.5B Q8_0 | 32 | 4.56 | 5.32 | 3.32 |
| Qwen2.5-1.5B F16 | 32 | 1.18 | 2.03 | 0.97 |
| Qwen2.5-3B Q4_K_M | 32 | 2.68 | 3.92 | 1.29 |

SharpMind is competitive rather than uniformly ahead: it leads on `Qwen2-0.5B Q4_K_M` (15.20 vs 12.60 tok/s) and is neck-and-neck on `Qwen2.5-0.5B Q8_0` and `Qwen3-0.6B Q8_0`, but trails llama.cpp on memory-bound F16 and on the larger 1.1–3B models. It beats dotLLM on every model all three engines can load; dotLLM supports fewer architectures and quant types, which is why the ranked suite is restricted. The 2C/4T laptop host is noisy, so treat ranges as part of the result and re-run the harness on your own hardware:

```powershell
powershell scripts/compare-engines.ps1
powershell scripts/compare-engines.ps1 -Coverage   # also run models dotLLM cannot load, reported separately
```

### Quantized decode kernels

Decode is almost entirely quantized matmul, so the vec-dot kernels set the ceiling on tokens/s. `GgufSmokeProbe` has a `kbench` mode that allocates one weight buffer and times a single `M=1` matmul on its own — a whole forward pass multiplies kernel cost by orchestration cost and cannot tell the two apart:

```
dotnet tools/GgufSmokeProbe/bin/Release/net10.0/GgufSmokeProbe.dll kbench q2k 2048 2048 3000
```

K = N = 2048, 3000 iterations, one run, host as above, FMA path:

| Kernel | Serial (GMAC/s) | Parallel (GMAC/s) |
|---|---|---|
| `f32` — unpack-free reference | 2.35 | 3.66 |
| `Q8_K` | 3.03 | 5.04 |
| `Q8_0` | 1.82 | 3.73 |
| `Q8_1` | 1.82 | 3.45 |
| `Q2_K` | 1.17 | 2.78 |
| `Q5_0` | 1.14 | 2.57 |
| `Q6_K` | 1.15 | 2.40 |
| `Q4_K` | 1.19 | 2.37 |
| `Q5_1` | 1.09 | 2.37 |
| `IQ4_NL` | 1.02 | 2.17 |
| `Q5_K` | 0.87 | 1.86 |
| `Q3_K` | 0.81 | 1.81 |
| `Q4_0` | 0.50 | 1.19 |
| `Q4_1` | 0.46 | 1.17 |

`f32` is the reference rather than a target: at 4 bytes per MAC it is bandwidth-bound, saturating a single core's share of RAM at ~10 GB/s instead of compute. `Q8_0` reads ~1.06 bytes per MAC and still lands near the `f32` row — its unpack is effectively free. `Q8_K`, the fastest measured kernel, is the ceiling a K-quant can hope for; the rest of the table is that ceiling minus unpack arithmetic and unvectorized decoding.

**This release made those kernels materially faster.** Q2_K and Q3_K were unpacking one weight at a time through a stack buffer — a divide and a per-element index inside the hot loop — and IQ4_NL was indexing its value table per element; all three now widen a packed group straight from memory, with the byte address and plane shift resolved once by the caller. Once the unpack was out of the way, `DOTNET_JitDisasm` showed the remaining loop was **latency-bound, not instruction-bound**: one accumulator registers a false dependency across the whole unpack → shift → convert → mul → sub → fma chain, so every iteration waits for the last one to retire. Hoisting the loop's pointer arithmetic cut it from 24 instructions to 14 and changed nothing, which is how the real cause was isolated. A 32-value group shares one packed-byte run, one plane shift and two scales, so these kernels now decode it as **four independent chains with four accumulators**, and `IQ4_NL`'s horizontal reduce moved out of the block loop.

`Q5_1` and `Q5_K` were the last two vec-dots still decoding each weight element in scalar code on every tier, so their `avx2` and `fma` entry points measured within noise of `scalar` — `Q5_K` at 0.167/0.168/0.171 (avx2/fma/scalar), `Q5_1`'s `fma` slower than its own scalar path. Both now take the four-chain route: `Q5_1` reuses `Q5_0`'s packed-code widening and bit chains, and `Q5_K` decodes eight lanes per load with each 32-value group's scale and min shared across four chains (two multiplies per element, so the integer code×scale product stays exact and nothing is rounded differently from the scalar path). kbench: **`Q5_K` 0.17 → 1.86 parallel (11×), `Q5_1` 0.51 → 2.37 (4.6×)**, and at real Qwen shapes (K = 896/4864) both sit beside `Q4_K`/`Q6_K` exactly as the table predicts. End to end with `GgufSmokeProbe run`, greedy, output byte-identical before and after: `Qwen3-0.6B-Q5_K_M` **0.22 → 2.14 tok/s (9.7×)**, `Qwen2-0.5B.Q5_1` **1.18 → 4.91 (4.2×)**, `Qwen2-0.5B.Q3_K_L` **0.34 → 1.90 (5.6×)** — the L variant mixes Q5_K and Q5_1 tensors into the file, which is why it moved with them.

Measured end to end on `Qwen1.5-MoE-A2.7B-Q2_K` — 48 tokens of greedy decoding, byte-identical output to llama.cpp both before and after, across five runs: **627.6s → 99.8–112.7s (median 111.4s), a 5.6–6.3× speedup**, taking the model from 0.08 to 0.43 tok/s.

`kbench` covers every vec-dot above - `kbench <kind> [K] [N] [iters] [fma|avx2|scalar|arm64]` with the kinds listed in the usage line - so any new kernel can be ranked against this table the same way. (`arm64` selects the NEON kernels where they exist - Q4_K, Q6_K and Q8_0 - and the scalar kernels for every kind that does not have one yet, which is the baseline the next NEON kernel will be compared against.)

**Wide K-quant repacks.** `Q4KWideWeights` groups eight output rows and evaluates each 32-value sub-block as `scale * Σ(v*q) - bias * Σq` against int8 activations, with the 4-bit nibbles left packed. `Q6KWideWeights` uses the same group layout but widens the 6-bit values to bytes during the repack, so a 256-bit load holds four columns of eight rows and each 16-value sub-block is `scale * (Σ(q6*q) - 32*Σq)`.

On a Ryzen 3 2200U (`Qwen3.5-2B-Q4_K_M`, greedy, 32 measured tokens) decode moved **1.24 → 4.23 tok/s**, essentially matching the same model's all-Q8_0 file at **4.32 tok/s** while holding Q4_K's 1.24 GB weights. The isolated kernels measure **0.77 → 2.73 GMAC/s** for Q4_K and **0.98 → 4.04 GMAC/s** for Q6_K (`q4kwidebench` / `q6kwidebench 2048 4864`); the model's Q6_K LM head fell from ~32% of decode to ~8%. The repack grows a Q4_K tensor about 1.11x and a Q6_K tensor about 1.37x (roughly 0.2 GB extra for this 2B), and rows past a full group of eight, or a K that is not a multiple of 256, keep the old kernel.

**The remaining block formats share one wide kernel.** `WideByteWeights` normalises Q4_0, Q4_1, Q5_0, Q5_1, Q5_K, Q2_K, Q3_K, IQ4_NL, IQ4_XS, IQ2_XXS/IQ2_XS/IQ2_S, IQ3_XXS/IQ3_S and MXFP4 into eight-row groups with a float scale/bias per sub-block and signed int8 values. `WideByteOps` is assembled by JigSawDotNet once per mapping (`widebyte16/32_fma` or `_scalar`), so the hot loop has no ISA check, format branch, or sub-block-size branch. The repack runs once at load; formats with a non-linear table are decoded to their grid value during that pass.

`Qwen3-0.6B`, greedy, 32 measured tokens, same prompt:

| Quant | Before | After |
|---|---:|---:|
| Q6_K (dedicated kernel) | 10.49 | 10.49 |
| Q8_0 (dedicated kernel) | 9.37 | 9.37 |
| Q5_K_M | 2.66 | **9.01** |
| Q4_0 | 0.70 | **8.63** |
| Q2_K | 1.82 | **8.47** |
| Q4_1 | 0.93 | **8.21** |
| Q3_K_M | 3.42 | **7.2-9.3** |
| UD-IQ2_XXS | 0.46 | **4.35** |
| UD-IQ3_XXS | 0.39 | **4.35** |

Q4_K and Q6_K keep their dedicated packed/byte kernels by default. Setting `WideByteWeights.UseForQ4K = true` opts Q4_K/Q4_K_S/Q4_K_M into the generic byte kernel; the byte repack is about 2.0x raw versus the packed ~1.11x, so it is a memory-for-speed trade and the global budget can refuse it, falling back to the packed copy. It is model-dependent: on the 2200U, `Qwen3.5-2B-Q4_K_M` measured ~3.62 tok/s packed vs ~4.3-5.1 tok/s with `bench ... q4kbyte`, while `Qwen3-0.6B-Q4_K_M` (7.96 vs 7.63) and `qwen2.5-3b-instruct-q4_k_m` (3.79 vs 3.79) were neutral. Measure before enabling. The generic byte kernel processes two row groups against one activation block, which measured about **6%** on Q4_0 and **12%** on Q2_K with `widebytebench`; pairing the packed K-quant kernels spilled registers and measured 30-45% slower, so those stay single-group. The byte repack costs about 1.5-2x for the 32-value formats (Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL) and roughly 2.9-3.8x for Q2_K/Q3_K, less for the IQ formats. Repacked scale/bias metadata is stored as `Half` and widened eight at a time with `QuantizationKernels.WidenHalf8`; for Q4_K/Q6_K that cuts the repack to about 1.11x/1.37x of raw, and Q8_0's repack is now the same size as its raw tensor. Every wide kernel draws from one process-wide budget, `WideRepackBudget.MaxBytes` (4 GB by default), so repacks cannot accumulate past it: a layer whose copy would exceed the remaining budget stays on its old kernel. Raise it when the box has free RAM for raw + repack + KV, or lower it on a smaller machine. After a complete repack (`N` a multiple of eight and a block-aligned `K`) the layer drops its own raw reference and runs from the repacked copy alone. A full-resident `TransformerWeights` still owns the model's raw bytes for reload/reuse unless you set `ReleaseRawAfterRepack = true` before constructing the transformer; then the block drops its raw reference too and the peak becomes the repack instead of raw + repack. That eviction is irreversible (the weights cannot back a second transformer), streaming ignores it, and the LM head/embedding stay raw because GPU and Medusa read them. Tail rows always keep raw.

The same harness is dispatchable on both CI architectures: the manual `Bench` workflow runs it on `ubuntu-latest` (`fma`/`avx2`/`scalar`) and `ubuntu-24.04-arm` (`arm64`/`scalar`) with identical shapes and records the table in the run summary. Hosted runners are different CPUs, so compare ratios within a runner - AVX2 over scalar on x64, NEON over scalar on Arm64 - rather than absolute GMAC/s between them.

`Transformer.PrebuildWideRepacks(progress)` builds every layer's wide repack and the LM head's before the first token, moving the lazy repack cost out of prefill/TTFT. Call it after load; when `ReleaseRawAfterRepack` is set first, the raw copies are released during prebuild. `GgufSmokeProbe stages` measures the remaining first-token latency.

The sampler's top-p filter finds the nucleus threshold with a three-way quickselect instead of sorting the vocabulary, so Chat's `TopK=0, TopP=0.9` path no longer pays an O(V log V) sort per token. Greedy and top-k sampling are unchanged.

On the 4-thread 2200U, chunk sweeps put the wide kernels at 4-8 chunks; the production default is `ProcessorCount * 2`, and `Q8_0WideWeights`/`Q4KWideWeights`/`Q6KWideWeights`/`WideByteWeights.ParallelChunkOverride` remain the per-kernel knobs. `genbench` on `Qwen3.5-2B-Q4_K_M` measured `standard+int8` at 5.05 tok/s versus `standard+MTP` at 1.98, so MTP stays opt-in per model.

### Decoding strategy

`qwen2-0.5b-instruct-q8_0`, prompt "what is the capital of america", across all four KV-cache strategies:

| Generator | tok/s | Note |
|---|---|---|
| `Standard` | 25.2 – 29.2 | Baseline |
| `Speculative` | 28.7 – 30.8 | Compatibility alias for `StandardGenerator`; real multi-token decoding comes from MTP or prompt lookup |
| `Medusa` | 6.2 – 6.5 | This run used random heads. Set `CalibrationSamples` and `CalibrationPrompt` on `MedusaGeneratorBuilder` before decoding; see [Decoding strategies](#decoding-strategies) |

The KV-cache strategy moves throughput by less than ±10% here — choose it for memory footprint and concurrent sequences, not speed. `F16` (opt-in, 1.1.6) halves KV memory but its decode speed is model-dependent on this CPU: about 14% faster than f32 on Llama-3.2-1B Q8_0, slower on Qwen2-0.5B Q8_0 and Qwen2.5-3B Q4_K_M. f32 stays the default, and f16 rounding can flip greedy output at logit ties.

### End-to-end throughput

One run, single prompt, `Standard` generator, `LoadMode.Full`:

| Model | Quant | Load (s) | tok/s |
|---|---|---|---|
| gemma-3-270m-it | Q8_0 | 2.5 | 42.4 |
| qwen2-0.5b-instruct | Q8_0 | 4.0 | 29.6 |
| SmolLM2-135M-Instruct | Q4_K_M | 1.1 | 23.0 |
| Qwen3-0.6B | Q8_0 | 7.2 | 20.8 |
| TinyLlama-1.1B-Chat | Q8_0 | 24.2 | 13.2 |
| Qwen2.5-1.5B-Instruct | Q8_0 | 46.4 | 7.5 |
| Qwen3-0.6B | Q4_K_M | 7.6 | 5.0 |
| Ministral-3-3B-Instruct | Q8_0 | 239.1 | 4.6 |
| Llama-3.2-1B-Instruct | BF16 | 86.9 | 2.6 |
| Qwen1.5-MoE-A2.7B | Q2_K | 112.7 | 1.2 |
| Qwen2-0.5B | Q5_1 | 4.1 | 4.9 ‡ |
| Qwen3-0.6B | Q5_K_M | 8.3 | 2.1 ‡ |

‡ Re-measured with `GgufSmokeProbe run` after the Q5 kernel fix (prompt `1, 2, 3, 4, 5, 6, 7, 8, 9,`, greedy, `LoadMode.Full` resident): these two rows ran at 1.1 and 0.4 tok/s before the fix, with byte-identical output before and after. The other rows are from the original run.

Load time is dominated by dequantizing the file to float, so it scales with file size. Decode throughput scales with quant level far more than with parameter count, and on this host `Q8_0` is consistently the fastest quant to *run* — its unpack is the cheapest — so a smaller quant is currently a *slower* quant here — memory traffic losing to unpack cost.

---

## Extensibility: plugins

Beyond JigSaw's compile-time kernel dispatch, `SharpMind.CUI` has a separate, simpler **runtime plugin loader** for extending the app itself without touching the core libraries. Drop a `.dll` into the app's `Plugins/` folder and `PluginLoader.LoadFrom` will scan it and wire up anything it recognizes:

- **Tools** — any class with a method tagged `[ToolDesc("...")]` (parameters can carry their own `[ToolDesc]` too, for per-argument descriptions) is picked up as an agent tool automatically, the same mechanism the built-in `EchoTool`, `FileSystemTool`, and `WeatherTool` use:

  ```csharp
  public class WeatherTool
  {
      [ToolDesc("Gets the current weather for a specified city.")]
      public async Task<string> GetCurrentWeather([ToolDesc("The name of the city.")] string city) { ... }
  }
  ```

  Parameters that must not come from the model can be marked `[ToolSecret("vault.key")]`. The parameter is hidden from the tool schema and is resolved at call time by the host's `IAgentBuilder.ToolSecretResolver`; without one it receives its declared default, or `null`. Only `string`/`string?` parameters are supported, and a mis-annotated tool is rejected with a registration warning rather than exposing the value to the model:

  ```csharp
  [ToolDesc("Sends mail through the configured account.")]
  public Task<string> SendEmail(
      [ToolDesc("Recipient.")] string to,
      [ToolDesc("Body.")] string body,
      [ToolSecret("smtp.password")] string? password = null) { ... }

  builder.ToolSecretResolver = key => vault.TryGet(key, out var value) ? value : null;
  ```

- **Context compactors** — classes implementing `IContextCompactor` register under their own `Name` and become selectable alongside the built-in summarizing/truncating compactors.
- **Prompt pre/post-processors** — `IPromptPreProcessor` / `IPromptPostProcessor` implementations get to rewrite a prompt before it's sent or a completion after it comes back.
- **Generators** — any type implementing `IGeneratorBuilder<TCache>` is discovered by matching the open generic interface via reflection and added to the generator-strategy list next to Standard/Speculative/Medusa — a third-party decoding strategy can appear in the same options menu as the built-in ones.

The loader is defensive by design: each `.dll` loads independently (a failure is recorded as a warning, not a crash), duplicate names are rejected rather than silently overwritten, and only concrete classes with a public parameterless constructor are considered. Today this loader is wired into `SharpMind.CUI` specifically; nothing about the interfaces is CUI-specific, so the same plugin assemblies work if you host the inference/chat libraries directly.

---

### Streaming model loading (`LoadMode.Streaming`)

Normally (`LoadMode.Full`) every transformer layer's weights are allocated and loaded up front. `LoadMode.Streaming` instead:

1. Memory-maps the GGUF file and reads only tensor **metadata** (offsets, shapes, dtypes) at load time — no weight bytes are touched yet.
2. Before each layer runs in the forward pass, `EnsureLayerLoadedSync` blocks (if needed) on that layer's data being read from disk.
3. While the current layer computes, the **next** layer is prefetched on a background task (`PreloadLayerAsync`), overlapping I/O with compute.
4. Once a layer has been consumed, its weights are released (`FreeLayer`) — only the current and next layer's weights are ever resident at once.
5. `CompleteForward` sweeps any remaining resident layers at the end of a pass so memory doesn't creep up across tokens.

The net effect: a model whose full weights don't fit in RAM can still run, trading some throughput for a small, roughly constant memory footprint (current + next layer, rather than all layers). The quantized LM head is also read directly from its raw on-disk bytes in streaming mode rather than materialized as a float tensor, cutting one of the largest single allocations for typical vocab sizes.

---

### Parallel full loading

`LoadMode.Full` is I/O- and dequantization-bound: each tensor is read from a different offset in the file and dequantized independently, so the work parallelizes almost perfectly. Both loaders therefore fan a full load out across threads **by default**:

```csharp
// One worker per core (the default).
var weights = ModelFactory.CreateWeights(modelConfig, sharpConfig, qOps, path, LoadMode.Full);

// Cap it, e.g. to leave cores free for something else.
weights = ModelFactory.CreateWeights(modelConfig, sharpConfig, qOps, path, LoadMode.Full,
    maxParallelLoadDegree: 2);

// Opt out entirely — the original single-threaded, file-order loop.
weights = ModelFactory.CreateWeights(modelConfig, sharpConfig, qOps, path, LoadMode.Full,
    maxParallelLoadDegree: 1);
```

How `maxParallelLoadDegree` resolves:

| Value | Behaviour |
|---|---|
| `0` *(default)* | One worker per core. |
| `1` | Original sequential loop, tensor by tensor in file order. |
| `2`+ | That many workers, capped at the core count and at the number of tensors to load. |

Each worker gets its own file stream (the OS spreads the reads across the page cache) and owns a disjoint set of transformer blocks, balanced by on-disk size so one worker never gets a 30x-larger slice than another. The weights produced are byte-identical either way — there is no accuracy or output difference, only wall-clock time.

Notes and limits:

- **Peak transient memory scales with the degree**, since each in-flight tensor is dequantized before being copied into its destination. This is the one real trade-off; on a memory-starved host, lower the degree or pass `1`.
- `LoadMode.Streaming` is unaffected — it already loads one layer at a time on a background task.
- A single-core host ignores the request and loads sequentially, as does safe-I/O mode (`useSafeIo: true`, used for WASM).
- Cancellation and load errors behave as before: cancelling aborts the load, and a failure surfaces as the original exception rather than an `AggregateException`.

Measured on a 4-core host across 14 model/quantization combinations present in both runs, `CreateWeights` (`Create` + `InitializeWeights`) went from **279.61s to 124.72s total — a 2.24x aggregate speedup**, per-model ranging from 1.49x to 3.30x (median ~2.1x). Inference timings are unaffected by this option.

---

## Inference deep dive

### Decoding strategies

SharpMind ships three interchangeable generators behind a common `IGenerator<T>` / `IGeneratorBuilder` interface, so switching strategy is a builder call, not a rewrite:

| Generator | Idea | Where |
|---|---|---|
| `StandardGenerator` | Classic one-token-per-forward-pass autoregressive decoding. | `SharpMind.Inference/StandardGenerator.cs` |
| `SpeculativeGenerator<T>` | Compatibility alias for `StandardGenerator<T>`, kept so saved profiles and samples keep working. | `SharpMind.Inference/SpeculativeGenerator.cs` |
| `MedusaGenerator<T>` | K extra "draft heads" attached to one hidden state each predict a token at a future offset; all K+1 candidates are verified in one forward pass — no separate draft model needed. | `SharpMind.Inference/MedusaGenerator.cs` |

**Medusa in more detail**, since it's the more novel of the two: each decoding round, the LM head's own greedy pick becomes `token₀`, and K trained head projections from the *same* hidden state produce `token₁ … token_K`. That draft of length K+1 is run through the model as one batch. Verification then walks the draft left to right — `token₀` is always accepted (it's the model's own choice), and each subsequent token is accepted only if the model's forward pass agrees with the head's guess; the walk stops at the first disagreement. If every token in the draft is accepted, a bonus token is generated for free before the next round starts. On partial acceptance, the KV cache is trimmed back to the last accepted position so generation is bit-for-bit identical to plain greedy decoding — Medusa can only change throughput, never correctness. In the ideal case, with K=3 well-calibrated heads, this gives up to a ~2.5× reduction in forward passes per token. Heads start random; set `MedusaGeneratorBuilder.CalibrationSamples` (and optionally `CalibrationPrompt`) to train them on the model's own greedy continuation before decoding. `MedusaGeneratorBuilder.LastCalibration` and `MedusaGenerator.Calibration` return the calibration loss, and `MedusaGenerator.Stats` reports draft acceptance and forwards per token. Calibration accepts a `CancellationToken` and `IProgress<MedusaCalibrationProgress>` through the builder. Set `MedusaHeadsPath` to persist the trained heads in a sidecar file: the next builder loads them instead of retraining, and `LastHeadLoad` says whether they were loaded or calibrated.

Multi-token drafting lives in `StandardGenerator` and `BatchedGenerator`: set `GenerationConfig.MtpDraft` to use the model's MTP (NextN) head, or `PromptLookupDraft` to copy candidate continuations from the prompt. Both verify a whole draft in one forward and keep the output identical to plain greedy decoding. In `BatchedGenerator`, prompt-lookup drafting is per row: enabled rows propose their own draft lengths, simpler rows still decode in the same forward, and every row accepts only the verified prefix. `SpeculativeGenerator` delegates to the same single-sequence implementation; it is a compatibility name, not a separate algorithm.

### KV-cache strategies

The attention cache is just as swappable as the generator: sessions build one through an `IKVCacheBuilder`, chosen by `ChatSession<T,C>`'s second type parameter (or by `CacheStrategy` on the CUI's Options screen). SharpMind ships five:

| Cache | Idea | Where |
|---|---|---|
| `KVCacherBuilder` (Standard) | Full-precision float32 K/V in one flat pre-allocated buffer. Simplest, most memory per sequence, and the default. | `SharpMind.Model/KVCacherBuilder.cs` |
| `F16KVCacherBuilder` | IEEE-754 half-precision K/V in the same row layout; halves KV memory and bandwidth with near-lossless precision. Attended to through the float flash kernel after widening each shared KV head once. Exposed as `CacheStrategy.F16` / `HostedKvCache.F16` / `--kv-cache f16`; opt-in (f32 remains the default). | `SharpMind.Model/F16KVCache.cs` |
| `PagedKVCacherBuilder` | Block/page-based allocation — better for many concurrent or growing sequences than one big contiguous reservation. | `SharpMind.Model/PagedKVCacherBuilder.cs` |
| `QuantizedKVCacherBuilder` | K/V stored block-quantized (Q8_0 by default, other `QuantDType`s selectable) — far less memory at a small accuracy cost. | `SharpMind.Model/QuantizedKVCacherBuilder.cs` |
| `Int8KVCacherBuilder` | K and V stored as int8 with symmetric scaling (values: one scale per row; keys: one scale per 16 values, so outlier channels don't spoil the block) and attended to by a dedicated int8 flash-attention kernel (`ScaledDotProductI8`) — about ¼ of Standard's memory. Exposed in the CUI as `CacheStrategy.Int8`; opt-in. | `SharpMind.Model/Int8KVCacherBuilder.cs` |

Like generator builders, a custom `IKVCacheBuilder` is discovered by reflection and appears in the same options as the built-ins — the cache strategy is a plug point, not a fork.

---

### Quantization

Full GGUF-style quant coverage - Q2_K through Q8_0/Q8_1/Q8_K, plus the classic block types (Q4_0/Q4_1/Q5_0/Q5_1) and several 1-bit/ternary formats (Q1_0, Q2_0, IQ1_S, IQ1_M, TQ1_0, TQ2_0, PTQ1_0) - each with scalar and AVX2/FMA vec-dot/matmul kernel variants. On Arm64 a `HardwareTier.Arm64` tier is detected (AdvSimd); Q4_K, Q6_K and Q8_0 have NEON vec-dot and matmul kernels, and every other quant key still resolves to its scalar target until its NEON kernel lands. GPU inference adds on-device dequant matmul/gather kernels for Q8_0, the classic block types, Q2_K..Q6_K/Q8_K, MXFP4, the IQ families and the 1-bit/ternary formats (Q1_0, Q2_0, PTQ1_0, IQ1_S, IQ1_M, TQ1_0, TQ2_0); a dtype with no device kernel (for example IQ4_NL/Q8_1) is host-routed per tensor instead of refusing the model. The 1-bit/ternary formats are loadable but experimental: at 1-2 bits, output quality degrades sharply (for chat, prefer IQ3_XXS/Q2_K or higher). See [GPU acceleration](#gpu-acceleration-inference-and-training).

For writing/quantizing, `TensorQuantizer` encodes F32/F16, Q4_0/Q8_0, the K-quants Q2_K..Q8_K, and the practical I-quants IQ4_NL, IQ4_XS, IQ3_S and IQ3_XXS; `SmmQuantizer`, `GgufQuantizer`, `SmmWriter` and QAT export all route through it. The 1-bit/ternary formats (plus IQ1/IQ2 and MXFP4) remain read/decode-only. `GgufSmokeProbe quantize` accepts `iq4nl`/`iq4xs`/`iq3s`/`iq3xxs` targets alongside the K-quants and legacy formats, and the CUI model quantizer lists them with their approximate bits per weight.

### Looped transformers and recurrent depth

Ouro and Nanbeige GGUFs (`general.architecture` = `ouro` / `nanbeige`)
represent a physical decoder stack applied `{arch}.num_loops` times with shared
weights and an independent KV-cache slot per loop/layer pair. SharpMind reads
the loop count and Nanbeige's `skip_loop_final_norm` flag, maps the post-attention
and post-FFN sandwich norms onto the existing post-norm blocks, and applies the
shared final norm between loops. `ModelConfig.NumLogicalLayers` is the runtime
cache count; `NumLayers` remains the physical block count. The decoder rewinds
its workspace scratch after each logical layer, so looped models reuse one
layer's scratch instead of scaling workspace memory by the loop count. Looped
inference is CPU-only in this pass: streaming weight loading, GPU inference and
training report a clear unsupported-model message.

SenseNova-Loop GGUFs (`general.architecture` = `sensenova_loop`) use a partial
loop schedule: physical layers 4-27 execute twice while layers 0-3 and 28-31
run once, producing 56 layer executions from 32 stored blocks on the 9B model.
SharpMind reads `{arch}.loop.start` / `loop.end` / `loop.count`, maps post-loop
tensors named by execution slot (the release GGUF stores physical layers 28-31
as `blk.52..55`) back to their physical blocks via
`ModelConfig.MapStoredLayerIndexToPhysical`, and allocates a separate cache
slot for every execution (42 Gated DeltaNet states and 14 full-attention KV
slots for the 9B model). The architecture is a Qwen3.5-family hybrid (three
linear-attention layers and one full-attention layer per four) with fused
`attn_qkv_gate` / `ssm_beta_alpha` tensors that SharpMind splits while loading.
Inside the loop interval, two-stream manifold-constrained hyper-connections
(mHC) replace the ordinary residual path: FP32 routers produce sigmoid
pre/post branch weights and a 20-iteration log-space Sinkhorn stream-mixing
matrix, and each loop visit expands or reduces the residual streams at the
interval boundaries. `ModelConfig` exposes `LoopStart`, `LoopEnd`,
`MhcStart/End/Streams/Iterations`, `PhysicalLayerIndex` and
`MapStoredLayerIndexToPhysical`. The optional MTP block carried at the end of
the release GGUF is ignored for trunk inference because looped MTP remains
unsupported; GPU inference, streaming loading and training still fail loudly
for all looped models.

Looped GGUFs can be converted to SMM with `GgufToSmmConverter`. Direct
GGUF-to-SMM conversion was verified on `Ouro-1.4B-Q4_K_M.gguf`,
`Nanbeige4.2-3B-Q4_K_M.gguf` and `SenseNova-Loop-9B-Q4_K_M.gguf`: the SMM keeps
the loop/mHC configuration, tokenizer JSON, tensor index and exact prompt
logits (`maxAbsDiff = 0`) and generates the same greedy tokens as the source
GGUF. Whole-stack Ouro/Nanbeige also round-trip back through `SmmToGufConverter`
(`GGUF -> SMM -> GGUF`) with exact parity; `SmmToGufConverter` now preserves
SentencePiece merge `scores` for Nanbeige's tokenizer. SenseNova-Loop's
partial-loop/mHC `SMM -> GGUF` export is still refused with a clear
`NotSupportedException`, so keep its source GGUF for export.

---

## The "JigSaw" dispatch mechanism

Most inference engines pick a kernel implementation with a big `switch` over CPU features, duplicated at every call site. SharpMind instead defines each swappable operation (a vec-dot, a quantized matmul, an activation, a norm, an optimizer step, …) once as an **abstract method** on a small "ops" class, decorated with a `[PuzzleCornerPiece]` attribute that lists the concrete method for each hardware variant:

```csharp
[PuzzleCornerPiece(QuantizationKeys.KeyVecDotQ4K, true, null,
    "q4k_fma",    $"{NS}.{nameof(QuantizationKernels.VecDotQ4K_FMA)}",
    "q4k_avx2",   $"{NS}.{nameof(QuantizationKernels.VecDotQ4K_AVX2)}",
    "q4k_sse",    $"{NS}.{nameof(QuantizationKernels.VecDotQ4K_Scalar)}",
    "q4k_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotQ4K_Scalar)}")]
public abstract unsafe float VecDotQ4K(float* input, byte* rawWeights, int col, int inFeatures);
```

At startup, a `MappingBuilder` inspects the detected `HardwareTier` (or an explicit override) and the active `SharpMindConfig` (activation, attention, gating, quantization scheme, etc.) and produces a `Dictionary<string,string>` mapping each operation key to the variant name it should use — `"q4k_fma"`, `"q4k_avx2"`, and so on. `Assembler.CreateInstance<QuantizationOps>(mapping)` then builds a concrete implementation of the abstract class at runtime, resolving every abstract method straight to its chosen static kernel. The result is cached by a hash of the mapping, so a given hardware/config combination only pays the assembly cost once.

The part that makes this genuinely extensible rather than just "reflection instead of a switch": **other assemblies can contribute additional variants for an existing key without the core project referencing them.** An assembly declares its own `[PuzzleCornerPiece]` entries against an existing key (`KeyVecDotQ4_0`, `KeyQuantizedMatMulQ4K`, …) pointing at its own kernels; JigSaw discovers these via assembly scanning at startup, so loading that assembly into the process is enough for its variants to become selectable, with no compile-time dependency from `SharpMind.Core` on the contributing project at all. Adding a future Metal, Vulkan, or SIMD-width-specific inference backend is the same pattern: a new assembly, new `[PuzzleCornerPiece]` entries, zero changes to existing call sites. (`SharpMind.GPU` does not currently use this mechanism - it contributes inference and training engines through separate plugin interfaces instead; see [GPU acceleration](#gpu-acceleration-inference-and-training).)

---

## Training

This half of SharpMind is functional today but earlier in its lifecycle than inference — expect the fastest churn here.

- **Autograd** (`SharpMind.Training/Autograd`) — a from-scratch gradient engine (`ForwardContext`, `BlockContext`, `Gradients`) underpinning the training loop.
- **Optimizers & schedulers** — including AdamW, gradient norm, and LR scheduling, each also dispatched through the JigSaw mapping system so training kernels get the same hardware-tier treatment as inference kernels.
- **LoRA** (`SharpMind.Training/LoRA`) — low-rank adapters over attention and FFN layers for parameter-efficient fine-tuning.
- **`ModelSizer`** - given a data source, samples it, trains a throwaway tokenizer, and grid-searches architecture hyperparameters under a `SizingBudget`/`SizingConstraints` to recommend a model configuration that fits a target parameter budget - a small AutoML step for "how big a model should I even train on this data."
- **`BpeTrainer`** - incremental pair counts, an inverted pair-to-words index and a lazy priority queue keep tokenizer training practical: the 54 MB Razor pilot corpus reaches a 16,384-token vocabulary in about 42 s on the Ryzen 3 2200U reference laptop (previously >30 min timeout), with duplicate merges reusing existing tokens instead of burning target slots.
- **Synthetic data** (`SharpMind.Data/Sources/PseudoLanguage`) - a generated toy-language pipeline (morphemes, vocabulary, configurable complexity) for exercising the tokenizer/training pipeline without needing a real corpus.
- **Data sources** — CSV, JSONL, plain text, HuggingFace `datasets-server` streaming (dependency-free, via `HttpClient` + `System.Text.Json`), and a composable cleaning `Pipeline` with branch/merge nodes.

Expect the training API surface (config records, trainer entry points) to change as this matures.

### GPU acceleration (inference and training)

`SharpMind.GPU` is an optional ILGPU accelerator for inference and training (from-scratch pretraining and LoRA fine-tuning). It is loaded as a plugin (dropped in the CUI's `Plugins/ilgpu/` folder, discovered at runtime via `AcceleratorLoader`), so the CPU-only main line never references it at compile time. CUDA hardware uses cuBLAS; when cuBLAS is unavailable the engine falls back to the tiled ILGPU GEMM, and OpenCL devices are supported through the same ILGPU path.

#### Inference

`GpuInferenceEngine` implements `IInferenceEngine`: prefill, continued prefill and single-token decode all run against a device KV cache, and the engine reports which backend it actually opened. It supports RoPE or NoPE models with RMSNorm/LayerNorm and a gated SwiGLU or dense GELU FFN. MoE, per-head Q/K RMS norm (Qwen3), Gemma post-norms and similar architecture limits are refused with an explicit message rather than silently falling back. Quant dtypes with a device dequant kernel (Q8_0, the classic block types, Q2_K..Q6_K/Q8_K, MXFP4, the IQ families and the 1-bit/ternary formats) stay on the device; a dtype without one (for example IQ4_NL/Q8_1) is host-routed per tensor.

Accuracy is validated against the exact CPU kernels, not the production wide repacks: on a Vultr A16 (CUDA 13.0, cuBLAS 13.10), Qwen2.5-0.5B Q8_0/Q5_0/Q6_K/Q4_K_M and Llama-3.2-1B Q8_0 (128k and 152k vocab) matched top-1 exactly, with max logit differences around `1e-4`, using both cuBLAS and the tiled GEMM. The report and repro are in [docs/handoff/gpu-accuracy-2026-12-10.md](docs/handoff/gpu-accuracy-2026-12-10.md).

The production CPU wide repacks (`Q8_0WideWeights` and friends) quantize activations to int8 and are intentionally approximate; the GPU matches the exact CPU kernel, so CPU and GPU text can diverge after enough tokens. The wide repacks remain enabled by default because they are faster on CPU, and a host normally uses one backend or the other rather than mixing them for the same stream.

GPU is not automatically faster. On the 4-core Ryzen 3 2200U APU, the CPU is 16-25x faster for small models, the Vega OpenCL path has a known large-vocabulary zero-logit issue, and Qwen3 is refused for its per-head QK norms. CUDA is the validated backend; the A16 run above establishes correctness, not a speed win.

#### Training

`GpuBackpropEngine` is the training counterpart. Weights and activations stay device-resident for the whole training step (a bump-allocated arena, reset once per step). A training job (`.smmt`) opts in with an `Accelerator: ilgpu` setting (the pre-1.0.5 name `cuda` still resolves as a legacy alias); if the named plugin isn't found the run fails with an explicit error, and if a suitable device isn't available the CUI asks the user how to proceed (CPU or another plugin that can) rather than silently falling back.

Current scope (`GpuBackpropEngine`): RMSNorm-only models with RoPE or no positional encoding and a gated FFN. From-scratch pretraining and LoRA fine-tuning both train every parameter the job lists (embedding/head, block weights and biases, norms) with the same optimizer path as the CPU; LoRA adapters of rank >= 2 remain supported. LayerNorm, MoE, dense (ungated) FFN, and quantization-aware training fall back to the CPU engine (`BackpropEngine`), which supports the full training surface. Measured on a GTX 1060 with cuBLAS 12.8 at SmolLM2-135M scale, LoRA rank 8, sequence length 256: roughly 1,150 tok/s at batch 2.

Special Thanks to [MBrekhof](https://github.com/MBrekhof) efforts.
### Training sample with actual data

`SharpMind.Samples/Training/Acutal/` ships a complete, reproducible end-to-end training run on real text:

| File | Description |
|---|---|
| `shakespeare.txt` | The training corpus — 40,000 lines of Shakespeare's complete works. |
| `shakespeare-job.smmt` | The training job config (GPT-2-style: HiddenDim=384, 6 layers, 6 heads, MaxSeqLen=256, 650 steps, AdamW with warmup). |
| `shakespeare.smm` | The resulting trained checkpoint — a real model you can load and chat with immediately. |

Run `SmmRealTextExample` to reproduce the full pipeline: BPE tokenizer training → data loading → finite-difference training → .SMM export → reload → greedy/sampled/chat inference. The model is deliberately tiny (finite-difference gradients are O(parameters) forwards per step), but it produces recognisably language-like output and exercises every stage of the training-to-inference path.

To load the pre-trained checkpoint directly in the CUI, point it at `shakespeare.smm` or use `SmmTrainingPipeline.LoadForInference` in code. The chat formatter is auto-resolved from the ChatML-style Jinja template embedded in the .SMM file.

### Actual output run to 766 steps
```
You: who dwells there

Delta: The queen of Hereford have been so forth,
And then to come home, they shall be then.

BUCKINGHAM:
Yea, and I rejoice the word of Enonestrfresthe istrisid thear
Frondwerond hashe wisagrrrunouse and wofte kine'twe Lessenfer:
I How wendd thament tou twindrith

```

---

## IChatClient integration (`Microsoft.Extensions.AI`)

`SharpMind.Extensions.AI` bridges SharpMind into the standard .NET AI ecosystem by wrapping an `IChatSession` behind an `IChatClient`. This means any library that accepts `IChatClient` — semantic-kernel planners, ASP.NET minimal APIs, MAUI apps, or your own code — can use a SharpMind-backed model without knowing anything about GGUF, KV caches, or prompt formatters.

### What it does

| Component | Role |
|---|---|
| `SharpMindChatClient` | `IChatClient` adapter — supports both single-shot (`GetResponseAsync`) and streaming (`GetStreamingResponseAsync`). |
| `ChatMessageConverter` | Bidirectional `ChatMessage` mapping (MEAI ↔ SharpMind) plus `ChatOptions` → `IChatSession` forwarding (temperature, top-k, top-p, max tokens). |
| `AiFunctionToolAdapter` | Routes MEAI `AIFunction` instances into SharpMind's `IAgentBuilder.WithTool` delegate path — MEAI tools run inside SharpMind's agent loop, not as a separate execution path. |

### Quick start

```csharp
using Microsoft.Extensions.AI;
using SharpMind.Core.Quantization;
using SharpMind.Extensions.AI;
using SharpMind.Inference;
using SharpMind.Inference.Agent;
using SharpMind.Inference.Chat;
using SharpMind.Model;
using SharpMind.Model.Config;
using SharpMind.Model.Format;
using SharpMind.Tokenization;

var modelPath = @"C:\Models\Qwen3-0.6B-Q8_0.gguf";

// 1. Load the model (same as the basic Quick Start).
var metaHelper = ModelFormatHelpers.GetModelMetaHelperFor(ModelFormat.Gguf);
metaHelper.Load(modelPath, null, out ModelMetaData meta, out ModelConfig modelConfig, out Tokenizer? tokenizer);
var sharpConfig = modelConfig.ForModel();
var qOps = QuantizationFactory.Create(sharpConfig.ResolvedHardware);
using var weights = ModelFactory.CreateWeights(modelConfig, sharpConfig, qOps, modelPath, LoadMode.Full);
weights.InitializeWeights();
using var model = ModelFactory.CreateTransformer(weights, sharpConfig);

// 2. Create a SharpMind chat session (with optional agent builder for tools).
var agentBuilder = new AgentBuilder("MyAgent");
using IChatSession session = ChatSessionFactory.CreateChatSession(
    typeof(StandardGeneratorBuilder<KVCacherBuilder>),
    typeof(KVCacherBuilder),
    model, tokenizer!, meta,
    agentBuilder: agentBuilder);

// 3. Wrap it in the IChatClient adapter.
await using var client = new SharpMindChatClient(session, agentBuilder);

// 4. Use the standard IChatClient API.
var messages = new List<ChatMessage>
{
    new(ChatRole.System, "You are a helpful assistant."),
    new(ChatRole.User, "What is 2 + 2?"),
};

// Single-shot response.
ChatResponse response = await client.GetResponseAsync(messages);
Console.WriteLine(response.Text);

// Streaming response.
await foreach (ChatResponseUpdate update in client.GetStreamingResponseAsync(messages))
    Console.Write(update.Text);
```

### Using MEAI tools with SharpMind

Tools defined as `AIFunction` instances are automatically routed into SharpMind's agent loop when passed via `ChatOptions.Tools`:

```csharp
using Microsoft.Extensions.AI;

// Define a tool using the MEAI factory.
var getWeather = AIFunctionFactory.Create(
    (string city) => $"72°F and sunny in {city}",
    name: "GetWeather",
    description: "Get the current weather for a city.");

// The adapter registers it with the agent builder on first use.
var response = await client.GetResponseAsync(
    new List<ChatMessage>
    {
        new(ChatRole.User, "What's the weather in London?")
    },
    new ChatOptions { Tools = [getWeather] });

Console.WriteLine(response.Text);
```

The tool executes inside SharpMind's existing tool-loop infrastructure — no separate execution path, no extra dependencies beyond `Microsoft.Extensions.AI.Abstractions`.

### Installation

`SharpMind.Extensions.AI` is a separate project/package. Add it alongside your SharpMind references:

```xml
<ProjectReference Include="..\SharpMind.Extensions.AI\SharpMind.Extensions.AI.csproj" />
```

Or as a NuGet package (once published):

```
dotnet add package SharpMind.Extensions.AI
```

The only additional dependency is `Microsoft.Extensions.AI.Abstractions` — no full `Microsoft.Extensions.AI` or `Microsoft.Extensions.DependencyInjection` required.

---

## OpenAI-compatible HTTP server

`SharpMind.Server` exposes an HTTP API wire-compatible with the OpenAI chat completions spec, so any OpenAI client library (or raw `curl`) can talk to a SharpMind-backed model. It ships as two projects:

| Project | Role |
|---|---|
| `SharpMind.Server` | Class library — `SharpMindService`, `ModelManager`, `SessionFactory`, and the ASP.NET endpoint map. |
| `SharpMind.Server.CLI` | Executable — spawns the service as an orphaned process, provides an interactive REPL, and forwards chat messages over HTTP. |

### Quick start

```
# Start the server with a model directory
sharpmind-server --models C:\Models

# Start and preload a specific model
sharpmind-server --models C:\Models --model Qwen3-0.6B-Q8_0.gguf

# Connect to an already-running service
sharpmind-server
```

The CLI spawns the service process, waits for the health endpoint, then drops into a REPL:

```
you (Qwen3-0.6B-Q8_0.gguf)> Hello!
assistant> Hello! How can I help you today?
you> /models                  # list available models on disk
you> /loaded                  # list models loaded in memory
you> /model SmolLM-135M.Q4_K_M.gguf   # switch model (unloads previous)
you> /unload                  # unload current model from memory
you> /stop                    # shut down the service and exit
```

### CLI flags

| Flag | Description |
|---|---|
| `--models-dir, --models <path>` | Directory containing `.gguf` model files (default: `~/SharpMind/Models`) |
| `--catalog <path>` | JSON model catalog: per-tier models, limits, low/medium/max presets, and TTS voices; served at `/v1/catalog`. |
| `--host <host>` | Hostname or IP to bind to (default: `localhost`) |
| `--port <port>` | HTTP port to listen on (default: `11435`) |
| `--model <names>` | Model(s) to preload at startup (comma-separated for multiple) |
| `--calibrate` | Measure this host and model, write a reusable profile, and exit. |
| `--profile-provider <name>` | Provider label stored in the calibrated profile key. |
| `--profile-instance <name>` | Instance label stored in the calibrated profile key. |
| `--profile-gpu <name>` | GPU label stored in the calibrated profile key (default `unknown`). |
| `--calibrate-output <path>` | Write the calibrated profile JSON here. |
| `--calibrate-report-url <url>` | POST the calibrated profile JSON to the director. |
| `--calibrate-report-token <token>` | Bearer token for `--calibrate-report-url`. |
| `--calibrate-p95-budget <ms>` | Latency ceiling for concurrency selection (default 4000). |
| `--calibrate-memory-headroom <0..1>` | Maximum fraction of host memory the profile may use (default 0.70). |
| `--stop` | Shut down a running service and exit |
| `--nocli` | Process args, start the service, then exit without REPL |
| `--no-files` | Disable file IO for tool calls (read/write only) |
| `--no-network` | Disable network IO for tool calls |
| `--max-cache-len <n>` | Cap KV cache length in tokens (auto-capped by available memory when omitted). |
| `--max-concurrent <n>` | Chat completions allowed to generate at once (default 1). |
| `--max-queued <n>` | Requests allowed to wait behind that cap before returning 429 (default 32). |
| `--prefix-cache-mb <n>` | Keep up to n MB of finished-request KV for the next turn of a conversation (default 0 = off). |
| `--completion-batch-size <n>` | `/v1/completions` sequences decoded together per model; the KV budget is split across rows (default 8). |
| `--no-chat-batching` | Give each chat request its own generator and KV cache instead of sharing the model's batch; keeps incremental per-turn KV reuse and the cross-request prefix cache. |
| `--kv-cache <kind>` | KV cache for non-batched chat sessions: `standard` (default), `f16`, `paged`, `quantized-q8_0`, `int8`. `f16` halves KV memory with near-lossless precision; quantized/Int8 change outputs and need a quality check. Ignored while chat batching is on. |
| `--generator <kind>` | Only `standard` is supported on the hosted server. |
| `--api-key <key>` | Require this key (`Authorization: Bearer` or `X-Api-Key`) for shutdown/model-delete endpoints; the CLI also sends it with `--stop` and unload. |
| `--mtp` | Use the model's MTP (NextN) draft head for chat and completion requests. No effect without an MTP head. |
| `--mtp-tokens <n>` | MTP draft chain length, 1–8 (implies `--mtp`; default 4). |
| `--prompt-lookup` | Prompt-lookup drafting for chat and completion requests (default draft length 6; output unchanged). |
| `--prompt-lookup-draft <n>` | Prompt-lookup draft length, 1–16 (implies `--prompt-lookup`). |
| `-h, --help` | Show help |

### API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/v1/health` | Returns `{"status":"ok"}` when the service is up. |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat completion (streaming and non-streaming). |
| `POST` | `/v1/completions` | OpenAI-compatible text completion. Batched: every request for a model shares one generator. |
| `GET` | `/v1/models` | List all `.gguf` models found on disk. |
| `GET` | `/v1/models/loaded` | List models currently loaded in memory. |
| `GET` | `/v1/models/{model}` | Get info for a specific model. |
| `POST` | `/v1/models/{model}/load` | Load a model into memory. |
| `DELETE` | `/v1/models/{model}` | Unload a model from memory. |
| `POST` | `/v1/shutdown` | Gracefully stop the service. |

### Example: curl

```bash
# Non-streaming
curl http://localhost:11435/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3-0.6B-Q8_0.gguf","messages":[{"role":"user","content":"Hello"}]}'

# Streaming
curl http://localhost:11435/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3-0.6B-Q8_0.gguf","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

### Example: Python (openai library)

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11435/v1", api_key="not-needed")

response = client.chat.completions.create(
    model="Qwen3-0.6B-Q8_0.gguf",
    messages=[{"role": "user", "content": "What is 2+2?"}],
)
print(response.choices[0].message.content)
```

### Architecture notes

- **Lazy loading** — models are loaded on first request (or at startup with `--model`). The `ModelManager` scans the models directory at startup and reports available models immediately; weights are loaded on demand.
- **Ref-counted caching** — each `/v1/chat/completions` request increments the model's ref count; when the response completes, the ref count decrements. Models stay resident until explicitly unloaded (`DELETE /v1/models/{model}`) or the service stops.
- **Session-per-request** — each chat completion creates a fresh `IChatSession`. Conversation history from the `messages` array is replayed via `AddMessage` before generation.
- **Batched chat and completions** - `/v1/completions` is stateless, and by default `/v1/chat/completions` also generates through the same per-model `BatchedGenerator`, so concurrent requests advance one token per forward pass instead of one forward each. Hybrid and recurrent models are supported too: Gated DeltaNet and short-conv layers keep per-row state alongside the attention KV caches. The trade is per-session KV reuse: a batched chat session prefills its whole prompt each turn and the cross-request prefix cache is bypassed (the batcher owns the rows). `--no-chat-batching` restores per-session generators and prefix reuse. `--completion-batch-size` sets the batch width; the KV memory budget is divided across its rows. Every engine takes a per-model lease around the transformer (a whole response for a non-batched chat, one forward pass for the batcher), because a transformer cannot serve two overlapping forwards.
- **MTP drafting** — models that ship an MTP/NextN head can draft several tokens and verify them in one forward. Enable globally with `--mtp` and size the chain with `--mtp-tokens` (1–8, default 4). Per request, send the SharpMind extensions `"mtp": true` and `"mtp_tokens": 4` in the JSON body; the request value overrides the server default. Models without an MTP head ignore it. The CUI exposes the same setting under session options, and `ChatSession.MtpDraft` / `MtpDraftTokens` are available to embedders.
- **Prompt-lookup drafting** — needs no draft head: the server guesses tokens that repeat earlier prompt/context spans and verifies them in one forward, so output is unchanged while code edits, quoting, and rewrites get faster. Enable globally with `--prompt-lookup` (draft length 6) or `--prompt-lookup-draft <n>` (1–16), or override per request with the SharpMind extensions `"prompt_lookup": true/false` and `"prompt_lookup_draft": n` in `/v1/chat/completions` and `/v1/completions`. It works through both the batched server paths (each row drafts independently) and `--no-chat-batching` sessions. `SharpMindServerOptions.PromptLookupDraft` exposes the same default to embedders.
- **Permission gating** — `--no-files` and `--no-network` restrict tool calls at the session level. The flags are forwarded from the CLI to the service process.
- **Streaming** — uses `text/event-stream` (SSE) with the standard `data: {...}` / `data: [DONE]` framing. Prefill progress and other status-only entries are filtered out; only actual token content is streamed to the client.

---

## Also included

- **Agent framework** (`SharpMind.Inference.Agent`) — tool-calling with a three-state permission model (`Never` / `Ask` / `Always`), tool categories, and auto-named sub-agents (temperature → a "Greek tier" naming scheme, e.g. `Athena-Alpha` at low temperature, `Prometheus-Epsilon` at high).
- **Chat layer** (`SharpMind.Inference.Chat`) — pluggable prompt formatters (ChatML, a small Jinja-template evaluator, a simple formatter), pinned-message-aware context compaction (summarizing or truncating), and a `ChatArtifact` concept for attaching text/image/code/JSON blocks to a response.
- **`SharpMind.CUI`** — a full terminal chat client: model browser, session manager, settings, file picker, plugin loading, and a permission gate UI, shown above.
- **`SharpMind.GPU`** — optional ILGPU accelerator for inference prefill/decode and LoRA training (CUDA + cuBLAS, or OpenCL), loaded as a plugin — see [GPU acceleration](#gpu-acceleration-inference-and-training).
- **`SharpMind.Extensions.AI`** — `IChatClient` adapter for the `Microsoft.Extensions.AI` ecosystem. Wraps any SharpMind `IChatSession` into a standard `IChatClient`, routes MEAI tools through SharpMind's agent loop, and maps chat types bidirectionally — see [IChatClient integration](#ichatclient-integration-microsoftextensionsai).
- **`SharpMind.Extensions.Tools`** — optional common tools (grep, git, datetime) packaged as a plugin DLL. Auto-discovered from the CUI's `plugins/` folder at runtime — no compile-time dependency required. The CUI build copies it there automatically.
- **`SharpMind.Server`** — OpenAI-compatible HTTP server. Serves `/v1/chat/completions` (streaming and non-streaming), `/v1/models`, and related endpoints. Models load lazily, cache with ref-counting, and stay resident until explicitly unloaded. Ships as a class library (`SharpMind.Server`) and a CLI executable (`SharpMind.Server.CLI`) with an interactive REPL, permission gating (`--no-files`, `--no-network`), and multi-model management.

---

## Project layout

```
SharpMind.Core          Zero-dependency tensor primitives, quantization, activations, memory pooling, MemoryHelpers/BigArray
SharpMind.Model         Architectures, layers, GGUF loading, model config
SharpMind.Inference     Generators (standard/speculative/Medusa), chat, agents, sampling
SharpMind.Training      Autograd, optimizers, LoRA
SharpMind.Tokenization  BPE tokenizer, vocab, serialization
SharpMind.Data          Data sources, cleaning pipeline, batching
SharpMind.Data.Parquet  Parquet data source
SharpMind.GPU           Optional ILGPU accelerator plugin for inference and LoRA training (CUDA/cuBLAS, OpenCL)
SharpMind.CUI           Terminal chat application
SharpMind.Extensions.AI Microsoft.Extensions.AI IChatClient adapter
SharpMind.Extensions.Tools Optional common tools (grep, git, datetime) — plugin DLL
SharpMind.Server        OpenAI-compatible HTTP server (class library)
SharpMind.Server.CLI    Server CLI executable + interactive REPL
SharpMind.Samples       Example programs + training sample data (Shakespeare corpus, checkpoint, job config)
SharpMind.Tests         Test suite
SharpMind.Live          Blazor WebAssembly browser demo — AOT-compiled engine, static-hostable on GitHub Pages
```

---

## Status & roadmap

See [CHANGELOG.md](CHANGELOG.md) for release history.

Longer-term ideas and proposals live in [Discussions → Wishlist](https://github.com/Integral2u/SharpMind/discussions/categories/wishlist-and-proposals) rather than here, so they can be discussed and voted on without going stale in the README.

Issues, questions, and early feedback are welcome.

# Notice
<sub>
The SharpMind.Live example in this repository uses SmolLM2-135M-Instruct-Q3_K_M.gguf Hosted on huggingface, a quantized
derivative of HuggingFaceTB/SmolLM2-135M-Instruct
(https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), GGUF conversion
by Unsloth (https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF).
Licensed under Apache 2.0. See LICENSE-SmolLM2 for the full license text.
</<sub>
