using SharpMind.Server.Features;
using Xunit;

namespace SharpMind.Tests.Server;

/// <summary>
/// Pins the scaffold contract: Studio can poll these endpoints from day one and
/// every call returns a typed status instead of throwing.
/// </summary>
public class FeatureScaffoldTests
{
    private readonly NullFeatureService _service = new();

    [Fact]
    public async Task SupportedFeatures_AreUnavailable_NotConfigured()
    {
        foreach (string feature in InferenceFeatures.Supported)
        {
            FeatureStatus status = await _service.GetStatusAsync(feature, "user-1");

            Assert.Equal(feature, status.Feature);
            Assert.False(status.Entitled);
            Assert.False(status.Available);
            Assert.Equal(FeatureStates.Unavailable, status.State);
            Assert.Equal(FeatureReasons.NotConfigured, status.Reason);
            Assert.Null(status.Endpoint);
        }
    }

    [Fact]
    public async Task UnknownFeature_IsReported_NotThrown()
    {
        FeatureStatus status = await _service.GetStatusAsync("NopeInference", "user-1");

        Assert.Equal(FeatureStates.Unavailable, status.State);
        Assert.Equal(FeatureReasons.UnknownFeature, status.Reason);
    }

    [Fact]
    public async Task Ensure_IsPollSafe()
    {
        FeatureStatus status = await _service.EnsureAsync(InferenceFeatures.HighInference, "user-1");

        Assert.False(status.Available);
        Assert.Equal(FeatureStates.Unavailable, status.State);
    }

    [Fact]
    public async Task Entitlements_ListsEverySupportedFeature()
    {
        EntitlementsResponse response = await _service.GetEntitlementsAsync("user-1");

        Assert.Equal("user-1", response.UserId);
        Assert.Collection(
            response.Features,
            f => Assert.Equal(InferenceFeatures.LowInference, f.Feature),
            f => Assert.Equal(InferenceFeatures.MediumInference, f.Feature),
            f => Assert.Equal(InferenceFeatures.HighInference, f.Feature));
        Assert.All(response.Features, f => Assert.False(f.Available));
    }

    [Fact]
    public async Task Usage_ReturnsZeroedQuota()
    {
        InferenceQuota quota = await _service.GetUsageAsync("user-1");

        Assert.Equal(0, quota.TokensLimit);
        Assert.Equal(0, quota.TokensUsed);
        Assert.Equal(0, quota.ConcurrencyLimit);
    }
}
