using System.Text.Json;

namespace SharpMind.Server.Features;

/// <summary>
/// Loads a static JSON catalog so Studio can bind models, presets and voices
/// before the director has a real scheduler. The file is the same shape as
/// <see cref="ModelCatalogResponse"/>; see Features/catalog.example.json.
/// </summary>
public sealed class FileFeatureCatalog
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true,
    };

    private readonly ModelCatalogResponse _catalog;

    /// <summary>Parse error, or null when the file loaded (or did not exist).</summary>
    public string? LoadError { get; }

    public FileFeatureCatalog(string path)
    {
        if (!File.Exists(path))
        {
            _catalog = new ModelCatalogResponse();
            return;
        }

        try
        {
            _catalog = JsonSerializer.Deserialize<ModelCatalogResponse>(
                File.ReadAllText(path), JsonOptions) ?? new ModelCatalogResponse();
        }
        catch (Exception ex) when (ex is IOException or JsonException or UnauthorizedAccessException)
        {
            _catalog = new ModelCatalogResponse();
            LoadError = ex.Message;
        }
    }

    /// <summary>Return the catalog with the caller attached. The file is static.</summary>
    public ModelCatalogResponse Snapshot(string? userId) => new()
    {
        UserId = userId,
        Tier = _catalog.Tier,
        DisplayName = _catalog.DisplayName,
        Models = _catalog.Models,
    };
}

/// <summary>
/// Keeps the null availability statuses (nothing is live yet) but serves a real
/// model catalog from a JSON file. This lets Studio build the provider and
/// settings UI before the director's scheduler exists.
/// </summary>
public sealed class CatalogFeatureService(
    IFeatureService statusService,
    FileFeatureCatalog catalog) : IFeatureService
{
    public Task<FeatureStatus> GetStatusAsync(string feature, string? userId, CancellationToken ct = default)
        => statusService.GetStatusAsync(feature, userId, ct);

    public Task<EntitlementsResponse> GetEntitlementsAsync(string? userId, CancellationToken ct = default)
        => statusService.GetEntitlementsAsync(userId, ct);

    public Task<FeatureStatus> EnsureAsync(string feature, string? userId, CancellationToken ct = default)
        => statusService.EnsureAsync(feature, userId, ct);

    public Task<InferenceQuota> GetUsageAsync(string? userId, CancellationToken ct = default)
        => statusService.GetUsageAsync(userId, ct);

    public Task<ModelCatalogResponse> GetCatalogAsync(string? userId, CancellationToken ct = default)
        => Task.FromResult(catalog.Snapshot(userId));
}
