using SharpMind.Core.Quantization;
using SharpMind.Core.Tensors;
using SharpMind.Model;

namespace SharpMind.Tests.Model;

/// <summary>
/// <see cref="F16KVCache"/> stores every K/V row in IEEE-754 half precision using the same
/// [batch, head, position, headDim] layout as the float cache. Rows are ragged-capable, and
/// snapshots are the f16 bytes per head with a format tag of their own.
/// </summary>
public sealed class F16KVCacheTests
{
    private static Tensor<float> Rows(int seqLen, int numKvHeads, int headDim, Func<int, float> value)
    {
        var t = new Tensor<float>(1, seqLen, numKvHeads, headDim);
        for (int i = 0; i < t.ElementCount; i++) t.Data[i] = value(i);
        return t;
    }

    private static (int Position, byte[] Keys, byte[] Values) SnapshotOf(IKVCache cache) =>
        ((int, byte[], byte[]))cache.Snapshot()!;

    [Fact]
    public void DescribesItselfAsAContiguousF16Cache()
    {
        using var cache = new F16KVCache(1, 2, 8, 4);
        Assert.True(cache.IsQuantized);
        Assert.True(cache.IsContiguous);
        Assert.True(cache.SupportsRaggedRows);
        Assert.Equal(QuantDType.F16, cache.QuantKind);
        Assert.Equal(8, cache.MaxSeqLen);
        Assert.Equal(0, cache.Length);
        Assert.Equal(2 * 2 * 8 * 4 * sizeof(float), cache.StorageBytes * 2);
    }

    [Fact]
    public void Update_StoresHalfRowsInHeadMajorOrder()
    {
        const int seqLen = 3, heads = 2, headDim = 20;
        using var cache = new F16KVCache(1, heads, 8, headDim);
        using var keys = Rows(seqLen, heads, headDim, i => (i % 7 - 3) * 1.37f + i * 0.01f);
        using var values = Rows(seqLen, heads, headDim, i => -(i % 3) * 250.5f + 0.25f);
        cache.Update(keys, values, heads, headDim);

        var (position, k, v) = SnapshotOf(cache);
        Assert.Equal(seqLen, position);
        int rowBytes = headDim * sizeof(ushort);
        Assert.Equal(heads * seqLen * rowBytes, k.Length);
        Assert.Equal(heads * seqLen * rowBytes, v.Length);
        for (int h = 0; h < heads; h++)
            for (int s = 0; s < seqLen; s++)
            {
                int source = (s * heads + h) * headDim;
                int destination = (h * seqLen + s) * rowBytes;
                for (int d = 0; d < headDim; d++)
                {
                    ushort expectedK = QuantizationKernels.FloatToHalf_F16C(keys.Data[source + d]);
                    ushort expectedV = QuantizationKernels.FloatToHalf_F16C(values.Data[source + d]);
                    Assert.Equal(expectedK, BitConverter.ToUInt16(k, destination + d * sizeof(ushort)));
                    Assert.Equal(expectedV, BitConverter.ToUInt16(v, destination + d * sizeof(ushort)));
                }
            }
    }

    [Fact]
    public void RaggedRows_UpdateTruncateMoveClearAndSnapshotGuard()
    {
        const int heads = 2, headDim = 8;
        using var cache = new F16KVCache(2, heads, 8, headDim);
        float[] row0 = [.. Enumerable.Range(0, 2 * heads * headDim).Select(i => i * 0.25f - 5f)];
        float[] row1 = [.. Enumerable.Range(0, 1 * heads * headDim).Select(i => -i * 0.5f + 2f)];

        cache.UpdateRow(0, row0, row0, heads, headDim);
        cache.UpdateRow(1, row1, row1, heads, headDim);
        Assert.Equal(2, cache.LengthForRow(0));
        Assert.Equal(1, cache.LengthForRow(1));
        Assert.Equal(2, cache.Length);
        Assert.Throws<InvalidOperationException>(() => cache.Snapshot());

        // The first appended token of row 0's head 1 is at position 0, so its
        // second position holds the next 8 half values.
        unsafe
        {
            ushort* keyPtr = (ushort*)cache.GetQuantizedKeyPtr(0, 1, 1);
            int source = (1 * heads + 1) * headDim;
            for (int d = 0; d < headDim; d++)
                Assert.Equal(QuantizationKernels.FloatToHalf_F16C(row0[source + d]), keyPtr[d]);
        }

        cache.TruncateRow(0, 1);
        Assert.Equal(1, cache.LengthForRow(0));
        Assert.Equal(1, cache.Length);

        cache.MoveRow(1, 0);
        Assert.Equal(0, cache.LengthForRow(1));
        Assert.Equal(1, cache.LengthForRow(0));
        Assert.Equal(1, cache.Length);

        cache.ClearRow(0);
        Assert.Equal(0, cache.Length);
        Assert.Equal(0, cache.LengthForRow(0));
        Assert.Null(cache.Snapshot());
    }

    [Fact]
    public void TrimToLast_RetainsTheLatestRows()
    {
        using var cache = new F16KVCache(1, 1, 8, 32);
        using var keys = Rows(4, 1, 32, i => i % 32 + (i / 32) * 100);
        using var values = Rows(4, 1, 32, i => -(i % 32 + (i / 32) * 100));
        cache.Update(keys, values, 1, 32);
        cache.TrimToLast(3);

        using var expected = new F16KVCache(1, 1, 8, 32);
        using var expectedKeys = Rows(3, 1, 32, i => keys.Data[32 + i]);
        using var expectedValues = Rows(3, 1, 32, i => values.Data[32 + i]);
        expected.Update(expectedKeys, expectedValues, 1, 32);

        Assert.Equal(3, cache.Length);
        Assert.Equal(SnapshotOf(expected).Keys, SnapshotOf(cache).Keys);
        Assert.Equal(SnapshotOf(expected).Values, SnapshotOf(cache).Values);
    }

    [Fact]
    public void Truncate_Reset_AndCapacity()
    {
        using var cache = new F16KVCache(1, 1, 4, 8);
        using var rows = Rows(3, 1, 8, i => i + 1);
        cache.Update(rows, rows, 1, 8);
        cache.Truncate(2);
        Assert.Equal(2, cache.Length);
        cache.Truncate(5);
        Assert.Equal(2, cache.Length);

        using var two = Rows(2, 1, 8, i => -i);
        cache.Update(two, two, 1, 8);
        Assert.True(cache.IsFull);
        Assert.Throws<InvalidOperationException>(() => cache.Update(two, two, 1, 8));

        cache.Reset();
        Assert.Equal(0, cache.Length);
        Assert.Null(cache.Snapshot());
    }

    [Fact]
    public void SnapshotBytes_RoundTripsEveryHead()
    {
        using var cache = new F16KVCache(1, 2, 8, 32);
        using var keys = Rows(3, 2, 32, i => i - 50);
        using var values = Rows(3, 2, 32, i => 50 - i * 0.5f);
        cache.Update(keys, values, 2, 32);
        byte[]? bytes = ((IKVCache)cache).SnapshotBytes();

        using var restored = new F16KVCache(1, 2, 8, 32);
        ((IKVCache)restored).RestoreBytes(bytes);
        Assert.Equal(3, restored.Length);
        Assert.Equal(SnapshotOf(cache).Keys, SnapshotOf(restored).Keys);
        Assert.Equal(SnapshotOf(cache).Values, SnapshotOf(restored).Values);
    }

    [Fact]
    public void RestoreBytes_RejectsOtherFormats()
    {
        using var rows = Rows(2, 1, 64, i => i * 0.1f - 3f);

        using var f16 = new F16KVCache(1, 1, 8, 64);
        f16.Update(rows, rows, 1, 64);
        byte[]? f16Bytes = ((IKVCache)f16).SnapshotBytes();

        using var q8 = new QuantizedKVCache(1, 1, 8, 64);
        q8.Update(rows, rows, 1, 64);
        byte[]? q8Bytes = ((IKVCache)q8).SnapshotBytes();
        using var int8 = new Int8KVCache(1, 1, 8, 64);
        int8.Update(rows, rows, 1, 64);
        byte[]? int8Bytes = ((IKVCache)int8).SnapshotBytes();

        Assert.Throws<InvalidDataException>(() => ((IKVCache)f16).RestoreBytes(q8Bytes));
        Assert.Throws<InvalidDataException>(() => ((IKVCache)f16).RestoreBytes(int8Bytes));
        using var otherQ8 = new QuantizedKVCache(1, 1, 8, 64);
        Assert.Throws<InvalidDataException>(() => ((IKVCache)otherQ8).RestoreBytes(f16Bytes));
        using var otherInt8 = new Int8KVCache(1, 1, 8, 64);
        Assert.Throws<InvalidDataException>(() => ((IKVCache)otherInt8).RestoreBytes(f16Bytes));
    }
}
