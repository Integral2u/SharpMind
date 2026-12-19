namespace SharpMind.Model.Speech;

/// <summary>What a speech model file can do.</summary>
public enum SpeechModelKind
{
    /// <summary>A conformer ASR GGUF (Nemotron, Parakeet) with a native encoder/decoder.</summary>
    Asr,

    /// <summary>An audio-LLM ASR model: a text backbone plus an audio-encoder projector.</summary>
    AudioLlmAsr,

    /// <summary>A text backbone plus a speech-codec projector (ZONOS3 or LFM3-Audio).</summary>
    Tts,
}
