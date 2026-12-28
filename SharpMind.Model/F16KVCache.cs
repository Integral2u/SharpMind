using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using SharpMind.Core.Quantization;
using SharpMind.Core.Tensors;

namespace SharpMind.Model;

/// <summary>
/// Attention KV cache storing every key and value as IEEE-754 half precision.
/// The layout is the float cache's <c>[batch, kvHead, position, headDim]</c>
/// order with two bytes per element, so the attention kernels read half rows
/// directly and the cache uses half the memory and bandwidth of <see cref="KVCache"/>.
/// </summary>
public sealed unsafe class F16KVCache : IKVCache
{
    private readonly ushort[] _keys;
    private readonly ushort[] _values;
    private readonly byte* _keyBase;
    private readonly byte* _valueBase;
    private readonly int _batchSize;
    private readonly int _numKvHeads;
    private readonly int _headDim;
    private readonly int _rowBytes;
    private readonly int[] _rowLengths;
    private int _maxLength;

    public F16KVCache(int batchSize, int numKvHeads, int maxSeqLen, int headDim)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(batchSize, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(numKvHeads, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxSeqLen, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(headDim, 1);

        _batchSize = batchSize;
        _numKvHeads = numKvHeads;
        _headDim = headDim;
        _rowBytes = checked(headDim * sizeof(ushort));
        long totalElements = (long)batchSize * numKvHeads * maxSeqLen * headDim;
        if (totalElements > Array.MaxLength)
            throw new ArgumentOutOfRangeException(nameof(maxSeqLen),
                $"F16KVCache of {totalElements} elements exceeds a single array.");
        MaxSeqLen = maxSeqLen;
        _rowLengths = new int[batchSize];

        _keys = GC.AllocateArray<ushort>((int)totalElements, pinned: true);
        _values = GC.AllocateArray<ushort>((int)totalElements, pinned: true);
        _keyBase = (byte*)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(_keys));
        _valueBase = (byte*)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(_values));
    }

    public int MaxSeqLen { get; }
    public int Length => _maxLength;
    public int RowCount => _batchSize;
    public bool SupportsRaggedRows => true;
    public int LengthForRow(int row) => _rowLengths[row];
    public bool IsFull => _maxLength >= MaxSeqLen;
    public bool IsContiguous => true;
    public bool IsQuantized => true;
    public QuantDType QuantKind => QuantDType.F16;

    /// <summary>Bytes allocated for keys plus values (the float cache uses twice this).</summary>
    public long StorageBytes => 2L * _batchSize * _numKvHeads * MaxSeqLen * _headDim * sizeof(ushort);

    public byte* GetQuantizedKeyPtr(int batchIdx, int position, int kvHead) =>
        _keyBase + RowOffset(batchIdx, position, kvHead, _rowBytes);

    public byte* GetQuantizedValuePtr(int batchIdx, int position, int kvHead) =>
        _valueBase + RowOffset(batchIdx, position, kvHead, _rowBytes);

    public float* GetKeyPtr(int batchIdx, int position, int kvHead) => null;
    public float* GetValuePtr(int batchIdx, int position, int kvHead) => null;

    private long RowOffset(int batchIdx, int position, int kvHead, int rowBytes) =>
        (((long)batchIdx * _numKvHeads + kvHead) * MaxSeqLen + position) * rowBytes;

    public void Reset()
    {
        Array.Clear(_rowLengths);
        _maxLength = 0;
    }

    public void Truncate(int length)
    {
        for (int b = 0; b < _batchSize; b++)
            if (_rowLengths[b] > length) _rowLengths[b] = length;
        RecomputeMax();
    }

    public void TruncateRow(int row, int length)
    {
        if ((uint)row >= (uint)_batchSize)
            throw new ArgumentOutOfRangeException(nameof(row), row, $"Row must be in [0, {_batchSize}).");
        if (length < 0) length = 0;
        if (_rowLengths[row] > length) _rowLengths[row] = length;
        RecomputeMax();
    }

    public void TrimToLast(int keep)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(keep);
        long headBlockBytes = (long)MaxSeqLen * _rowBytes;
        long rowBytes = (long)_numKvHeads * headBlockBytes;

        for (int b = 0; b < _batchSize; b++)
        {
            int length = _rowLengths[b];
            if (keep >= length) continue;
            int offset = length - keep;
            byte* kRow = _keyBase + (long)b * rowBytes;
            byte* vRow = _valueBase + (long)b * rowBytes;
            for (int h = 0; h < _numKvHeads; h++)
            {
                byte* kHead = kRow + (long)h * headBlockBytes;
                byte* vHead = vRow + (long)h * headBlockBytes;
                Buffer.MemoryCopy(kHead + (long)offset * _rowBytes, kHead, headBlockBytes, (long)keep * _rowBytes);
                Buffer.MemoryCopy(vHead + (long)offset * _rowBytes, vHead, headBlockBytes, (long)keep * _rowBytes);
            }
            _rowLengths[b] = keep;
        }
        RecomputeMax();
    }

    public void Update(Tensor<float> k, Tensor<float> v, int numKvHeads, int headDim)
    {
        int batch = k.Shape[0];
        int seqLen = k.Shape[1];
        if (batch > _batchSize)
            throw new InvalidOperationException(
                $"F16KVCache holds {_batchSize} row(s) but the update carries {batch}.");
        for (int b = 0; b < batch; b++)
        {
            long rowStart = (long)b * seqLen * numKvHeads * headDim;
            int rowLength = seqLen * numKvHeads * headDim;
            UpdateRow(b,
                k.Data.Slice((int)rowStart, rowLength),
                v.Data.Slice((int)rowStart, rowLength),
                numKvHeads, headDim);
        }
    }

    public void UpdateRow(int row, ReadOnlySpan<float> k, ReadOnlySpan<float> v, int numKvHeads, int headDim)
    {
        if ((uint)row >= (uint)_batchSize)
            throw new ArgumentOutOfRangeException(nameof(row), row, $"Row must be in [0, {_batchSize}).");
        if (headDim != _headDim)
            throw new InvalidOperationException(
                $"F16KVCache stores {_headDim}-wide heads but the update carries {headDim}.");
        if (numKvHeads != _numKvHeads)
            throw new InvalidOperationException(
                $"F16KVCache stores {_numKvHeads} KV head(s) but the update carries {numKvHeads}.");
        if (k.Length != v.Length)
            throw new InvalidOperationException(
                $"Key and value updates differ in length ({k.Length} vs {v.Length}).");

        int rowElements = numKvHeads * headDim;
        if (k.Length % rowElements != 0)
            throw new InvalidOperationException(
                $"Update length {k.Length} is not a multiple of {rowElements} elements per position.");
        int seqLen = k.Length / rowElements;
        int position = _rowLengths[row];
        if (position + seqLen > MaxSeqLen)
            throw new InvalidOperationException(
                $"F16KVCache overflow: row {row} at position {position} + seqLen {seqLen} exceeds capacity {MaxSeqLen}.");

        fixed (float* kPtr = k)
        fixed (float* vPtr = v)
        {
            for (int s = 0; s < seqLen; s++)
            {
                for (int h = 0; h < numKvHeads; h++)
                {
                    long source = ((long)s * numKvHeads + h) * headDim;
                    ushort* dstK = (ushort*)GetQuantizedKeyPtr(row, position + s, h);
                    ushort* dstV = (ushort*)GetQuantizedValuePtr(row, position + s, h);
                    ConvertToHalf(kPtr + source, dstK, headDim);
                    ConvertToHalf(vPtr + source, dstV, headDim);
                }
            }
        }

        _rowLengths[row] = position + seqLen;
        if (_rowLengths[row] > _maxLength) _maxLength = _rowLengths[row];
    }

    private static void ConvertToHalf(float* source, ushort* destination, int n)
    {
        for (int i = 0; i < n; i++)
            destination[i] = QuantizationKernels.FloatToHalf_F16C(source[i]);
    }

    /// <summary>
    /// Widens <paramref name="rows"/> contiguous half rows (one head's positions) to float.
    /// Used by the attention layer to expand a shared KV head once before running the
    /// existing float flash-attention kernel for every query head in the GQA group.
    /// </summary>
    public static unsafe void WidenRows(byte* source, float* destination, int rows, int headDim)
    {
        int total = checked(rows * headDim);
        ushort* src = (ushort*)source;
        int i = 0;
        for (; i <= total - 8; i += 8)
            Vector256.StoreUnsafe(QuantizationKernels.WidenHalf8(src + i), ref destination[i]);
        for (; i < total; i++)
            destination[i] = QuantizationKernels.HalfToFloat_F16C(src[i]);
    }

    public void MoveRow(int from, int to)
    {
        if ((uint)from >= (uint)_batchSize || (uint)to >= (uint)_batchSize)
            throw new ArgumentOutOfRangeException(nameof(from), "Row index outside the cache.");
        if (from == to) return;

        long rowBytes = (long)_numKvHeads * MaxSeqLen * _rowBytes;
        Buffer.MemoryCopy(_keyBase + (long)from * rowBytes, _keyBase + (long)to * rowBytes, rowBytes, rowBytes);
        Buffer.MemoryCopy(_valueBase + (long)from * rowBytes, _valueBase + (long)to * rowBytes, rowBytes, rowBytes);
        _rowLengths[to] = _rowLengths[from];
        _rowLengths[from] = 0;
        RecomputeMax();
    }

    public void ClearRow(int row)
    {
        if ((uint)row >= (uint)_batchSize)
            throw new ArgumentOutOfRangeException(nameof(row), row, $"Row must be in [0, {_batchSize}).");
        _rowLengths[row] = 0;
        RecomputeMax();
    }

    private void RecomputeMax()
    {
        int max = 0;
        foreach (int length in _rowLengths)
            if (length > max) max = length;
        _maxLength = max;
    }

    public object? Snapshot()
    {
        int position = RequireUniformLengths();
        if (position == 0) return null;
        int perHeadBytes = checked(position * _rowBytes);
        long totalLong = (long)_batchSize * _numKvHeads * perHeadBytes;
        if (totalLong > int.MaxValue)
            throw new InvalidOperationException($"F16KVCache snapshot of {totalLong} bytes overflows int.");
        int totalBytes = (int)totalLong;
        var k = new byte[totalBytes];
        var v = new byte[totalBytes];
        int destination = 0;
        fixed (byte* pk = k, pv = v)
        {
            for (int b = 0; b < _batchSize; b++)
            {
                for (int h = 0; h < _numKvHeads; h++)
                {
                    long source = (((long)b * _numKvHeads + h) * MaxSeqLen) * _rowBytes;
                    Buffer.MemoryCopy(_keyBase + source, pk + destination, perHeadBytes, perHeadBytes);
                    Buffer.MemoryCopy(_valueBase + source, pv + destination, perHeadBytes, perHeadBytes);
                    destination += perHeadBytes;
                }
            }
        }
        return (position, k, v);
    }

    public void Restore(object? snapshot)
    {
        if (snapshot is null)
        {
            Reset();
            return;
        }
        var (pos, k, v) = ((int, byte[], byte[]))snapshot;
        if ((uint)pos > (uint)MaxSeqLen)
            throw new InvalidDataException($"F16KVCache snapshot position {pos} exceeds capacity {MaxSeqLen}.");
        int perHeadBytes = checked(pos * _rowBytes);
        int expectedLength = checked(_batchSize * _numKvHeads * perHeadBytes);
        if (k.Length != expectedLength || v.Length != expectedLength)
            throw new InvalidDataException("F16KVCache snapshot dimensions do not match this cache.");

        int source = 0;
        fixed (byte* pk = k, pv = v)
        {
            for (int b = 0; b < _batchSize; b++)
            {
                for (int h = 0; h < _numKvHeads; h++)
                {
                    long destination = (((long)b * _numKvHeads + h) * MaxSeqLen) * _rowBytes;
                    Buffer.MemoryCopy(pk + source, _keyBase + destination, perHeadBytes, perHeadBytes);
                    Buffer.MemoryCopy(pv + source, _valueBase + destination, perHeadBytes, perHeadBytes);
                    source += perHeadBytes;
                }
            }
        }
        Array.Fill(_rowLengths, pos);
        _maxLength = pos;
    }

    private int RequireUniformLengths()
    {
        int position = _rowLengths.Length > 0 ? _rowLengths[0] : 0;
        for (int b = 1; b < _batchSize; b++)
            if (_rowLengths[b] != position)
                throw new InvalidOperationException(
                    "Cannot snapshot a F16KVCache whose rows hold different lengths; " +
                    "the snapshot format stores one position per cache.");
        return position;
    }

    public void Dispose() { } // pinned managed arrays: nothing native to release
}
