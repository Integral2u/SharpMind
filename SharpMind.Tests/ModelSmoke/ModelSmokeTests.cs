using SharpMind.Model.Asr;
using SharpMind.Model.Audio;
using SharpMind.Model.Speech;

namespace SharpMind.Tests.ModelSmoke;

/// <summary>
/// Opt-in checks that load the real ASR GGUFs from disk. They are skipped
/// (return immediately) unless <c>SHARPMIND_SMOKE=1</c>, so CI and the normal
/// gate stay pure. Point <c>SHARPMIND_MODELS</c> and <c>SHARPMIND_AUDIO</c> at
/// the model and clip folders; the defaults match the developer layout
/// (~/SharpMind/Models and ~/SharpMind/Samples).
/// </summary>
public sealed class ModelSmokeTests
{
    private static bool Enabled => Environment.GetEnvironmentVariable("SHARPMIND_SMOKE") == "1";

    private static string Models => Environment.GetEnvironmentVariable("SHARPMIND_MODELS")
        ?? Path.Combine(Home, "SharpMind", "Models");

    private static string Audio => Environment.GetEnvironmentVariable("SHARPMIND_AUDIO")
        ?? Path.Combine(Home, "SharpMind", "Samples");

    private static string Home => Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    [Fact]
    public void Nemotron_Batch_Transcribes_Hello()
    {
        if (!Enabled) return;
        string model = Model("nemotron-3.5-asr-streaming-0.6b.q8_0.gguf");
        using var runtime = new ConformerAsrRuntime(model);

        float[] pcm = Clip("speech-064555.wav", runtime.SampleRate);
        string text = runtime.Transcribe(pcm, "en-US", 64);

        Assert.Contains("hello", text, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Nemotron_Streaming_Commits_Words()
    {
        if (!Enabled) return;
        string model = Model("nemotron-3.5-asr-streaming-0.6b.q8_0.gguf");
        using var runtime = new ConformerAsrRuntime(model);
        float[] pcm = Clip("speech-064555.wav", runtime.SampleRate);

        using var session = runtime.StartStreaming("en-US", 1);
        int step = runtime.SampleRate / 10;
        for (int offset = 0; offset < pcm.Length; offset += step)
            session.Accept(pcm.AsSpan(offset, Math.Min(step, pcm.Length - offset)));
        string text = session.Complete();

        Assert.NotEmpty(session.Words);
        Assert.Contains("hello", text, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Parakeet_Tdt_Transcribes_Hello()
    {
        if (!Enabled) return;
        string model = Model("parakeet-tdt-0.6b-v3.q8_0.gguf");
        using var runtime = new ConformerAsrRuntime(model);

        float[] pcm = Clip("speech-064555.wav", runtime.SampleRate);
        (string text, IReadOnlyList<AsrWord> words) = runtime.TranscribeWithWords(pcm);

        Assert.Contains("hello", text, StringComparison.OrdinalIgnoreCase);
        Assert.NotEmpty(words);
    }

    [Fact]
    public void Parakeet_Ctc_Head_Transcribes_Hello()
    {
        if (!Enabled) return;
        string model = Model("parakeet-tdt_ctc-110m.q8_0.gguf");
        using var runtime = new ConformerAsrRuntime(model)
        {
            DecodeMode = AsrDecodeMode.Ctc,
        };

        float[] pcm = Clip("speech-064555.wav", runtime.SampleRate);
        string text = runtime.Transcribe(pcm, "English", 64);

        Assert.Contains("hello", text, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void SpeechInspect_Nemotron_ReportsStreamingAsr()
    {
        if (!Enabled) return;

        SpeechCapabilities capabilities = SpeechModel.Inspect(
            Model("nemotron-3.5-asr-streaming-0.6b.q8_0.gguf"));

        Assert.Equal(SpeechModelKind.Asr, capabilities.Kind);
        Assert.True(capabilities.Streaming);
        Assert.True(capabilities.WordTimestamps);
        Assert.Contains(capabilities.Languages,
            language => language.Equals("en-US", StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public void SpeechInspect_Parakeet_HasNoLanguagePrompts()
    {
        if (!Enabled) return;

        SpeechCapabilities capabilities = SpeechModel.Inspect(
            Model("parakeet-tdt-0.6b-v3.q8_0.gguf"));

        Assert.Equal(SpeechModelKind.Asr, capabilities.Kind);
        Assert.False(capabilities.Streaming);
        Assert.Empty(capabilities.Languages);
        Assert.False(capabilities.LanguageDetection);
    }

    [Fact]
    public void SpeechInspect_Zonos_ReportsTtsVoices()
    {
        if (!Enabled) return;

        SpeechCapabilities capabilities = SpeechModel.Inspect(
            Model("ZONOS3-Mini-Q8_0.gguf"), Model("mmproj-ZONOS3-Mini-F16.gguf"));

        Assert.Equal(SpeechModelKind.Tts, capabilities.Kind);
        Assert.Equal(44_100, capabilities.SampleRate);
        Assert.NotEmpty(capabilities.Voices);
    }

    [Fact]
    public void SpeechModel_Open_Parakeet_ReturnsWords()
    {
        if (!Enabled) return;

        using SpeechModel speech = SpeechModel.Open(Model("parakeet-tdt-0.6b-v3.q8_0.gguf"));
        TranscriptionResult result = speech.Transcribe(Clip("speech-064555.wav", speech.SampleRate));

        Assert.True(result.IsSpeech);
        Assert.NotEmpty(result.Words);
        Assert.NotEmpty(result.Segments);
        Assert.Contains("hello", result.Text, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void SpeechModel_Open_Parakeet_KeepsStringApi()
    {
        if (!Enabled) return;

        using SpeechModel speech = SpeechModel.Open(Model("parakeet-tdt-0.6b-v3.q8_0.gguf"));
        float[] pcm = Clip("speech-064555.wav", speech.SampleRate);

        string legacy = speech.Asr.Transcribe(pcm);

        Assert.Contains("hello", legacy, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void SileroVad_FindsSpeechInHelloClip()
    {
        if (!Enabled) return;
        using var vad = new SileroVad(VadModel());
        float[] pcm = Clip("speech-064555.wav", vad.SampleRate);

        IReadOnlyList<VadSegment> segments = vad.DetectSpeech(pcm);

        Assert.NotEmpty(segments);
        Assert.True(segments[0].Duration > 0.2);
        Assert.True(segments[^1].EndSeconds <= pcm.Length / (double)vad.SampleRate + 0.001);
    }

    [Fact]
    public void SileroVad_SilenceClipHasNoSpeech()
    {
        if (!Enabled) return;
        using var vad = new SileroVad(VadModel());
        string path = Path.Combine(Models, "LFM3-Audio-2B", "silence-4s.wav");
        Assert.True(File.Exists(path), $"missing clip {path}");
        float[] pcm = WavFile.ReadMono(path, vad.SampleRate);

        IReadOnlyList<VadSegment> segments = vad.DetectSpeech(pcm);

        Assert.Empty(segments);
    }

    [Fact]
    public void SileroVad_SpeechScoresHigherThanSilence()
    {
        if (!Enabled) return;
        using var vad = new SileroVad(VadModel());

        vad.Reset();
        float[] speech = vad.Score(Clip("speech-064555.wav", vad.SampleRate));
        vad.Reset();
        float[] silence = vad.Score(WavFile.ReadMono(
            Path.Combine(Models, "LFM3-Audio-2B", "silence-4s.wav"), vad.SampleRate));

        Assert.NotEmpty(speech);
        Assert.NotEmpty(silence);
        Assert.True(speech.Max() > 0.5f, $"speech max {speech.Max()}");
        Assert.True(silence.Max() < 0.5f, $"silence max {silence.Max()}");
    }

    [Fact]
    public void SpeechModel_Vad_ReportsNoSpeechForSilence()
    {
        if (!Enabled) return;

        using SpeechModel speech = SpeechModel.Open(Model("nemotron-3.5-asr-streaming-0.6b.q8_0.gguf"));
        float[] pcm = WavFile.ReadMono(
            Path.Combine(Models, "LFM3-Audio-2B", "silence-4s.wav"), speech.SampleRate);

        TranscriptionResult result = speech.Transcribe(pcm);

        Assert.False(result.IsSpeech);
        Assert.Equal("", result.Text);
        Assert.Empty(result.Words);
    }

    [Fact]
    public void SpeechModel_VadOff_MatchesTheStringApi()
    {
        if (!Enabled) return;

        using SpeechModel speech = SpeechModel.Open(Model("parakeet-tdt-0.6b-v3.q8_0.gguf"));
        float[] pcm = Clip("speech-064555.wav", speech.SampleRate);

        string legacy = speech.Asr.Transcribe(pcm, "English", 256);
        TranscriptionResult withoutVad = speech.Transcribe(pcm, new AsrOptions { Vad = false });

        Assert.Equal(legacy, withoutVad.Text);
    }

    [Fact]
    public void SpeechModel_Streaming_ReportsNoSpeechForSilence()
    {
        if (!Enabled) return;

        using SpeechModel speech = SpeechModel.Open(Model("nemotron-3.5-asr-streaming-0.6b.q8_0.gguf"));
        float[] pcm = WavFile.ReadMono(
            Path.Combine(Models, "LFM3-Audio-2B", "silence-4s.wav"), speech.SampleRate);

        using AsrStreamingSession session = speech.StartStreaming("en-US");
        int step = speech.SampleRate / 10;
        for (int offset = 0; offset < pcm.Length; offset += step)
            session.Accept(pcm.AsSpan(offset, Math.Min(step, pcm.Length - offset)));
        string text = session.Complete();

        Assert.True(session.NoSpeech);
        Assert.Equal("", text);
        Assert.Empty(session.Words);
    }

    [Fact]
    public void Parakeet_CtcOnly_TranscribesHello()
    {
        if (!Enabled) return;
        string model = Model("parakeet-ctc-0.6b-Q8_0.gguf");
        using var runtime = new ConformerAsrRuntime(model);

        (string text, IReadOnlyList<AsrWord> words) =
            runtime.TranscribeWithWords(Clip("speech-064555.wav", runtime.SampleRate));

        Assert.Contains("hello", text, StringComparison.OrdinalIgnoreCase);
        Assert.NotEmpty(words);
    }

    [Fact]
    public void SpeechInspect_Qwen3Asr_ReportsModernCapabilities()
    {
        if (!Enabled) return;

        SpeechCapabilities capabilities = SpeechModel.Inspect(
            Model("Qwen3-ASR-0.6B/Qwen3-ASR-0.6B-Q8_0.gguf"),
            Model("Qwen3-ASR-0.6B/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"));

        Assert.Equal(SpeechModelKind.AudioLlmAsr, capabilities.Kind);
        Assert.Equal(30, capabilities.Languages.Count);
        Assert.True(capabilities.LanguageDetection);
        Assert.True(capabilities.ContextBiasing);
        Assert.False(capabilities.Streaming);
        Assert.False(capabilities.WordTimestamps);
    }

    [Fact]
    public void Qwen3Asr_TranscribesHello()
    {
        if (!Enabled) return;

        using SpeechModel speech = SpeechModel.Open(
            Model("Qwen3-ASR-0.6B/Qwen3-ASR-0.6B-Q8_0.gguf"),
            Model("Qwen3-ASR-0.6B/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"));

        float[] pcm = Clip("speech-064555.wav", speech.SampleRate);
        TranscriptionResult result = speech.Transcribe(pcm,
            new AsrOptions { Language = "English", WordTimestamps = false, MaxNewTokens = 64 });

        Assert.True(result.IsSpeech, "no speech detected");
        Assert.Contains("hello", result.Text, StringComparison.OrdinalIgnoreCase);
    }

    private static string VadModel()
    {
        string path = Path.Combine(Models, "silero-vad-v6.2-F32.gguf");
        Assert.True(File.Exists(path), $"missing VAD model {path}");
        return path;
    }

    private static string Model(string name)
    {
        string path = Path.Combine(Models, name);
        Assert.True(File.Exists(path), $"missing model {path}; set SHARPMIND_MODELS");
        return path;
    }

    private static float[] Clip(string name, int sampleRate)
    {
        string path = Path.Combine(Audio, name);
        Assert.True(File.Exists(path), $"missing clip {path}; set SHARPMIND_AUDIO");
        return WavFile.ReadMono(path, sampleRate);
    }
}
