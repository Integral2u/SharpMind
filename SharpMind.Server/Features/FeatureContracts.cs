using System.Text.Json.Serialization;

namespace SharpMind.Server.Features;

/// <summary>
/// Availability of one inference feature for one user. This is a poll-safe
/// result: it is always returned with HTTP 200/202, never by throwing.
/// </summary>
public sealed class FeatureStatus
{
    [JsonPropertyName("feature")]
    public string Feature { get; set; } = "";

    [JsonPropertyName("tier")]
    public string Tier { get; set; } = "";

    [JsonPropertyName("displayName")]
    public string DisplayName { get; set; } = "";

    /// <summary>The user's plan includes this feature.</summary>
    [JsonPropertyName("entitled")]
    public bool Entitled { get; set; }

    /// <summary>The feature is usable right now (instance ready, capacity free).</summary>
    [JsonPropertyName("available")]
    public bool Available { get; set; }

    [JsonPropertyName("state")]
    public string State { get; set; } = FeatureStates.Unavailable;

    /// <summary>Estimated seconds until ready while <see cref="FeatureStates.Warming"/>.</summary>
    [JsonPropertyName("etaSeconds")]
    public int? EtaSeconds { get; set; }

    [JsonPropertyName("queuePosition")]
    public int? QueuePosition { get; set; }

    [JsonPropertyName("reason")]
    public string? Reason { get; set; }

    /// <summary>Base URL to send inference requests to when available.</summary>
    [JsonPropertyName("endpoint")]
    public string? Endpoint { get; set; }

    [JsonPropertyName("model")]
    public string? Model { get; set; }
}

/// <summary>Token and concurrency budget for a user.</summary>
public sealed class InferenceQuota
{
    [JsonPropertyName("periodStart")]
    public DateTimeOffset? PeriodStart { get; set; }

    [JsonPropertyName("periodEnd")]
    public DateTimeOffset? PeriodEnd { get; set; }

    [JsonPropertyName("tokensLimit")]
    public long TokensLimit { get; set; }

    [JsonPropertyName("tokensUsed")]
    public long TokensUsed { get; set; }

    [JsonPropertyName("tokensRemaining")]
    public long TokensRemaining { get; set; }

    [JsonPropertyName("concurrencyLimit")]
    public int ConcurrencyLimit { get; set; }

    [JsonPropertyName("concurrencyActive")]
    public int ConcurrencyActive { get; set; }
}

/// <summary>All feature statuses plus quota for a user.</summary>
public sealed class EntitlementsResponse
{
    [JsonPropertyName("userId")]
    public string? UserId { get; set; }

    [JsonPropertyName("tier")]
    public string Tier { get; set; } = nameof(InferenceTier.Low);

    [JsonPropertyName("displayName")]
    public string DisplayName { get; set; } = "";

    [JsonPropertyName("features")]
    public List<FeatureStatus> Features { get; set; } = [];

    [JsonPropertyName("quota")]
    public InferenceQuota Quota { get; set; } = new();
}
