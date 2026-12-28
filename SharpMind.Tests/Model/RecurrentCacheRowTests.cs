using SharpMind.Model;
using Xunit;

namespace SharpMind.Tests.Model;

/// <summary>
/// Continuous batching keeps active sequences in dense rows and needs to move or
/// clear a row when a sequence finishes. Recurrent caches must carry their conv
/// and delta state (or short-conv window) with the row and reset only that row.
/// </summary>
public sealed class RecurrentCacheRowTests
{
    [Fact]
    public void DeltaNetCache_RowAdvanceMoveAndClear_KeepRowsIndependent()
    {
        using var cache = new DeltaNetCache(convKernel: 4, convDim: 8, numValueHeads: 2,
            keyHeadDim: 2, valueHeadDim: 4, batch: 2, maxSeqLen: 16);
        cache.AdvanceRow(0, 3);
        cache.AdvanceRow(1, 1);
        Assert.Equal(3, cache.LengthForRow(0));
        Assert.Equal(1, cache.LengthForRow(1));
        Assert.Equal(3, cache.Length);

        cache.ConvState.Data.Slice(0, 24).Fill(7f);
        cache.ConvState.Data.Slice(24, 24).Fill(-7f);
        cache.DeltaState.Data.Slice(0, 16).Fill(5f);
        cache.DeltaState.Data.Slice(16, 16).Fill(-5f);

        cache.MoveRow(0, 1);
        Assert.Equal(0, cache.LengthForRow(0));
        Assert.Equal(3, cache.LengthForRow(1));
        Assert.All(cache.ConvState.Data.Slice(0, 24).ToArray(), v => Assert.Equal(0f, v));
        Assert.All(cache.ConvState.Data.Slice(24, 24).ToArray(), v => Assert.Equal(7f, v));
        Assert.All(cache.DeltaState.Data.Slice(16, 16).ToArray(), v => Assert.Equal(5f, v));

        cache.ClearRow(1);
        Assert.Equal(0, cache.LengthForRow(1));
        Assert.Equal(0, cache.Length);
        Assert.All(cache.ConvState.Data.ToArray(), v => Assert.Equal(0f, v));
        Assert.All(cache.DeltaState.Data.ToArray(), v => Assert.Equal(0f, v));
    }

    [Fact]
    public void ShortConvCache_RowAdvanceMoveAndClear_KeepRowsIndependent()
    {
        using var cache = new ShortConvCache(stateRows: 2, channels: 4, batch: 2, maxSeqLen: 16);
        cache.AdvanceRow(0, 2);
        cache.AdvanceRow(1, 1);
        Assert.Equal(2, cache.LengthForRow(0));
        Assert.Equal(1, cache.LengthForRow(1));
        Assert.Equal(2, cache.Length);

        cache.State.Data.Slice(0, 8).Fill(3f);
        cache.State.Data.Slice(8, 8).Fill(-3f);

        cache.MoveRow(0, 1);
        Assert.Equal(0, cache.LengthForRow(0));
        Assert.Equal(2, cache.LengthForRow(1));
        Assert.All(cache.State.Data.Slice(0, 8).ToArray(), v => Assert.Equal(0f, v));
        Assert.All(cache.State.Data.Slice(8, 8).ToArray(), v => Assert.Equal(3f, v));

        cache.ClearRow(1);
        Assert.Equal(0, cache.Length);
        Assert.All(cache.State.Data.ToArray(), v => Assert.Equal(0f, v));
    }
}
