namespace SharpMind.Server.Features;

/// <summary>
/// Contract between the HTTP layer and whatever decides inference availability.
/// Implementations must never throw for an unknown feature or user: return a
/// typed <see cref="FeatureStatus"/> instead, so Studio can poll safely.
/// </summary>
public interface IFeatureService
{
    /// <summary>Status for one feature. Unknown features return an unavailable status.</summary>
    Task<FeatureStatus> GetStatusAsync(string feature, string? userId, CancellationToken ct = default);

    /// <summary>All supported feature statuses plus the user's quota.</summary>
    Task<EntitlementsResponse> GetEntitlementsAsync(string? userId, CancellationToken ct = default);

    /// <summary>
    /// Idempotent warm-up request. Returns the current status; callers poll
    /// <see cref="GetStatusAsync"/> until <see cref="FeatureStates.Ready"/>.
    /// </summary>
    Task<FeatureStatus> EnsureAsync(string feature, string? userId, CancellationToken ct = default);

    /// <summary>Token and concurrency usage for the user.</summary>
    Task<InferenceQuota> GetUsageAsync(string? userId, CancellationToken ct = default);

    /// <summary>
    /// Models, per-tier availability, defaults, presets and TTS voices Studio
    /// uses to build the SharpMind provider. Empty when no catalog is configured.
    /// </summary>
    Task<ModelCatalogResponse> GetCatalogAsync(string? userId, CancellationToken ct = default);
}
