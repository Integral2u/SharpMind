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
