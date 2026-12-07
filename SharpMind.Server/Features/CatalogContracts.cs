using System.Text.Json;
using System.Text.Json.Serialization;

namespace SharpMind.Server.Features;

/// <summary>
/// The per-tier model catalog Studio uses to build the SharpMind provider.
/// Each model carries the tier list, limits, defaults, settable options and
/// presets, plus modality-specific data such as TTS voices. The server returns
/// the full catalog; Studio filters by the user's entitlement tier.
/// </summary>
public sealed class ModelCatalogResponse
{
    [JsonPropertyName("userId")]
    public string? UserId { get; set; }

    [JsonPropertyName("tier")]
    public string Tier { get; set; } = nameof(InferenceTier.Low);

    [JsonPropertyName("displayName")]
    public string DisplayName { get; set; } = "";

    [JsonPropertyName("models")]
    public List<ModelCatalogEntry> Models { get; set; } = [];
}

/// <summary>One model and everything the client may configure for it.</summary>
public sealed class ModelCatalogEntry
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = "";

    [JsonPropertyName("displayName")]
    public string DisplayName { get; set; } = "";

    /// <summary>chat, tts, asr, vision or embedding.</summary>
    [JsonPropertyName("modality")]
    public string Modality { get; set; } = "chat";

    [JsonPropertyName("description")]
    public string? Description { get; set; }

    /// <summary>Backend tier identifiers this model is available to.</summary>
    [JsonPropertyName("tiers")]
    public List<string> Tiers { get; set; } = [];

    /// <summary>tools, json, vision, audio, streaming, etc.</summary>
    [JsonPropertyName("capabilities")]
    public List<string> Capabilities { get; set; } = [];

    [JsonPropertyName("limits")]
    public ModelLimits Limits { get; set; } = new();

    /// <summary>Default value per option key.</summary>
    [JsonPropertyName("defaults")]
    public Dictionary<string, JsonElement> Defaults { get; set; } = new();

    [JsonPropertyName("options")]
    public List<ModelOption> Options { get; set; } = [];

    /// <summary>Named bundles such as low, medium, max or default.</summary>
    [JsonPropertyName("presets")]
    public List<ModelPreset> Presets { get; set; } = [];

    /// <summary>TTS voices. Empty for other modalities.</summary>
    [JsonPropertyName("voices")]
    public List<ModelVoice> Voices { get; set; } = [];
}

/// <summary>Limits the server enforces for this model.</summary>
public sealed class ModelLimits
{
    [JsonPropertyName("contextTokens")]
    public int? ContextTokens { get; set; }

    [JsonPropertyName("maxOutputTokens")]
    public int? MaxOutputTokens { get; set; }

    [JsonPropertyName("maxConcurrentPerUser")]
    public int? MaxConcurrentPerUser { get; set; }

    [JsonPropertyName("maxSessionsPerUser")]
    public int? MaxSessionsPerUser { get; set; }

    [JsonPropertyName("maxTierConcurrency")]
    public int? MaxTierConcurrency { get; set; }
}

/// <summary>One settable option. Type is enum, int, float, bool or string.</summary>
public sealed class ModelOption
{
    [JsonPropertyName("key")]
    public string Key { get; set; } = "";

    [JsonPropertyName("label")]
    public string Label { get; set; } = "";

    [JsonPropertyName("type")]
    public string Type { get; set; } = "enum";

    [JsonPropertyName("default")]
    public JsonElement? Default { get; set; }

    [JsonPropertyName("min")]
    public JsonElement? Min { get; set; }

    [JsonPropertyName("max")]
    public JsonElement? Max { get; set; }

    [JsonPropertyName("choices")]
    public List<ModelOptionChoice> Choices { get; set; } = [];

    [JsonPropertyName("description")]
    public string? Description { get; set; }
}

/// <summary>One allowed value for an enum option.</summary>
public sealed class ModelOptionChoice
{
    [JsonPropertyName("value")]
    public string Value { get; set; } = "";

    [JsonPropertyName("label")]
    public string Label { get; set; } = "";

    [JsonPropertyName("description")]
    public string? Description { get; set; }
}

/// <summary>A named set of option values, e.g. low / medium / max.</summary>
public sealed class ModelPreset
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = "";

    [JsonPropertyName("label")]
    public string Label { get; set; } = "";

    [JsonPropertyName("description")]
    public string? Description { get; set; }

    [JsonPropertyName("values")]
    public Dictionary<string, JsonElement> Values { get; set; } = new();
}

/// <summary>A TTS voice the model can render.</summary>
public sealed class ModelVoice
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = "";

    [JsonPropertyName("label")]
    public string Label { get; set; } = "";

    [JsonPropertyName("language")]
    public string? Language { get; set; }

    [JsonPropertyName("gender")]
    public string? Gender { get; set; }

    [JsonPropertyName("description")]
    public string? Description { get; set; }
}
