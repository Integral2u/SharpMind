namespace SharpMind.Server.Features;

/// <summary>
/// Scaffold implementation: every feature is unavailable and nothing throws.
/// Studio can ship now, poll these endpoints at startup, and keep using its
/// local setup until a real implementation replaces this registration.
/// </summary>
public sealed class NullFeatureService : IFeatureService
{
    public Task<FeatureStatus> GetStatusAsync(string feature, string? userId, CancellationToken ct = default)
        => Task.FromResult(Status(feature));

    public Task<EntitlementsResponse> GetEntitlementsAsync(string? userId, CancellationToken ct = default)
    {
        var response = new EntitlementsResponse
        {
            UserId = userId,
            Tier = nameof(InferenceTier.Low),
            DisplayName = FeatureCatalog.DisplayName(InferenceTier.Low),
            Features = [.. InferenceFeatures.Supported.Select(Status)],
            Quota = new InferenceQuota(),
        };
        return Task.FromResult(response);
    }

    public Task<FeatureStatus> EnsureAsync(string feature, string? userId, CancellationToken ct = default)
        => Task.FromResult(Status(feature));

    public Task<InferenceQuota> GetUsageAsync(string? userId, CancellationToken ct = default)
        => Task.FromResult(new InferenceQuota());

    public Task<ModelCatalogResponse> GetCatalogAsync(string? userId, CancellationToken ct = default)
        => Task.FromResult(new ModelCatalogResponse
        {
            UserId = userId,
            Tier = nameof(InferenceTier.Low),
            DisplayName = FeatureCatalog.DisplayName(InferenceTier.Low),
        });

    private static FeatureStatus Status(string feature)
    {
        if (!InferenceFeatures.TryGetTier(feature, out InferenceTier tier))
        {
            return new FeatureStatus
            {
                Feature = feature,
                State = FeatureStates.Unavailable,
                Reason = FeatureReasons.UnknownFeature,
            };
        }

        return new FeatureStatus
        {
            Feature = feature,
            Tier = tier.ToString(),
            DisplayName = FeatureCatalog.DisplayName(tier),
            Entitled = false,
            Available = false,
            State = FeatureStates.Unavailable,
            Reason = FeatureReasons.NotConfigured,
        };
    }
}
