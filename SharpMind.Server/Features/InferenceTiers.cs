namespace SharpMind.Server.Features;

/// <summary>
/// Backend tier identifiers. These are API/telemetry values only; the names
/// customers see come from <see cref="FeatureCatalog.DisplayName"/> and can be
/// changed without touching this contract.
/// </summary>
public enum InferenceTier
{
    Low,
    Medium,
    High,
    Custom,
}

/// <summary>
/// Feature flag names Studio probes at startup. Only the three supported tiers
/// are exposed today; <see cref="CustomInference"/> is reserved for 1.1.5 and
/// has no contract yet.
/// </summary>
public static class InferenceFeatures
{
    public const string LowInference = "LowInference";
    public const string MediumInference = "MediumInference";
    public const string HighInference = "HighInference";

    /// <summary>Reserved for the custom tier. Not part of the supported set.</summary>
    public const string CustomInference = "CustomInference";

    public static readonly IReadOnlyList<string> Supported =
        [LowInference, MediumInference, HighInference];

    public static bool TryGetTier(string? feature, out InferenceTier tier)
    {
        switch (feature)
        {
            case LowInference: tier = InferenceTier.Low; return true;
            case MediumInference: tier = InferenceTier.Medium; return true;
            case HighInference: tier = InferenceTier.High; return true;
            case CustomInference: tier = InferenceTier.Custom; return true;
            default: tier = default; return false;
        }
    }
}

/// <summary>Availability states reported to Studio.</summary>
public static class FeatureStates
{
    public const string Unavailable = "unavailable";
    public const string Cold = "cold";
    public const string Warming = "warming";
    public const string Ready = "ready";
    public const string Draining = "draining";
    public const string Error = "error";
}

/// <summary>Machine-readable reasons attached to a status.</summary>
public static class FeatureReasons
{
    public const string NotConfigured = "not_configured";
    public const string UnknownFeature = "unknown_feature";
    public const string NoEntitlement = "no_entitlement";
    public const string QuotaExceeded = "quota_exceeded";
    public const string Capacity = "capacity";
    public const string Starting = "starting";
}

/// <summary>Customer-facing labels, kept separate from backend tier names.</summary>
public static class FeatureCatalog
{
    public static string DisplayName(InferenceTier tier) => tier switch
    {
        InferenceTier.Low => "Starter",
        InferenceTier.Medium => "Standard",
        InferenceTier.High => "Pro",
        InferenceTier.Custom => "Enterprise",
        _ => tier.ToString(),
    };
}
