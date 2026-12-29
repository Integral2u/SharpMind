using SharpMind.Core.Tensors;

namespace SharpMind.Model;

/// <summary>
/// Recurrent-state holder for a Qwen3.5 Gated DeltaNet layer. It carries the
/// conv window (the previous <c>kernel - 1</c> fused Q/K/V projection rows) and
/// the delta-rule memory matrix, one per value head and per batch row. It slots
/// into the same per-layer cache array as the attention KV caches so reset/trim/
/// truncate, continuous batching row moves, and snapshot/restore loops treat
/// every layer uniformly.
/// </summary>
public sealed class DeltaNetCache : IKVCache
{
    private readonly Tensor<float> _convState;
    private readonly Tensor<float> _deltaState;
    private readonly int[] _rowLengths;
    private readonly int _convStride;
    private readonly int _deltaStride;
    private int _maxLength;
    private bool _disposed;

    /// <param name="convKernel">Causal conv kernel width (e.g. 4). The state keeps <c>convKernel - 1</c> rows.</param>
    /// <param name="convDim">Fused Q/K/V channel width (<c>2*keyDim + valueDim</c>).</param>
    /// <param name="numValueHeads">Number of value heads (the delta state is one matrix per head).</param>
    /// <param name="keyHeadDim">Key dimension of one head.</param>
    /// <param name="valueHeadDim">Value dimension of one head.</param>
    /// <param name="batch">Sequences sharing this cache (1 for a single conversation).</param>
    /// <param name="maxSeqLen">Effective context bound used by the generator's IsFull check.</param>
    public DeltaNetCache(int convKernel, int convDim, int numValueHeads, int keyHeadDim, int valueHeadDim,
        int batch = 1, int maxSeqLen = 0)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(convKernel, 2);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(convDim);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numValueHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(keyHeadDim);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(valueHeadDim);
        ArgumentOutOfRangeException.ThrowIfLessThan(batch, 1);

        ConvRows = convKernel - 1;
        ConvDim = convDim;
        NumValueHeads = numValueHeads;
        KeyHeadDim = keyHeadDim;
        ValueHeadDim = valueHeadDim;
        _convStride = ConvRows * ConvDim;
        _deltaStride = numValueHeads * keyHeadDim * valueHeadDim;
        _rowLengths = new int[batch];

        _convState = new Tensor<float>(batch, ConvRows, convDim);
        _deltaState = new Tensor<float>(batch, numValueHeads, keyHeadDim * valueHeadDim);
        MaxSeqLen = Math.Max(0, maxSeqLen);
    }

    public int ConvRows { get; }
    public int ConvDim { get; }
    public int NumValueHeads { get; }
    public int KeyHeadDim { get; }
    public int ValueHeadDim { get; }

    /// <summary>Conv history [batch, ConvRows, ConvDim], updated in place by the layer.</summary>
    public Tensor<float> ConvState => _convState;

    /// <summary>Delta memory [batch, NumValueHeads, KeyHeadDim * ValueHeadDim], key-major per head.</summary>
    public Tensor<float> DeltaState => _deltaState;

    public int RowCount => _rowLengths.Length;
    public bool SupportsRaggedRows => true;
    public int LengthForRow(int row) => _rowLengths[row];
    public int Length => _maxLength;
    public int MaxSeqLen { get; }
    public bool IsFull => _maxLength >= MaxSeqLen;
    public bool IsContiguous => false;

    /// <summary>The delta state summarises the whole prefix; dropping the tail cannot rewind it.</summary>
    public bool SupportsTruncate => false;

    public void Update(Tensor<float> k, Tensor<float> v, int numKvHeads, int headDim)
    {
    }

    public void Reset()
    {
        ThrowIfDisposed();
        _convState.Data.Clear();
        _deltaState.Data.Clear();
        Array.Clear(_rowLengths);
        _maxLength = 0;
    }

    public void TrimToLast(int keep)
    {
        ThrowIfDisposed();
        for (int b = 0; b < _rowLengths.Length; b++)
            if (keep < _rowLengths[b]) _rowLengths[b] = keep;
        RecomputeMax();
    }

    public void Truncate(int length)
    {
        ThrowIfDisposed();
        if (length < 0) length = 0;
        for (int b = 0; b < _rowLengths.Length; b++)
            if (length < _rowLengths[b]) _rowLengths[b] = length;
        RecomputeMax();
    }

    public void TruncateRow(int row, int length)
    {
        ThrowIfDisposed();
        ValidateRow(row);
        if (length < 0) length = 0;
        if (length < _rowLengths[row]) _rowLengths[row] = length;
        RecomputeMax();
    }

    /// <summary>Applies <paramref name="seqLen"/> newly processed tokens to every row's position bookkeeping.</summary>
    public void Advance(int seqLen)
    {
        ThrowIfDisposed();
        for (int b = 0; b < _rowLengths.Length; b++) AdvanceRowCore(b, seqLen);
        RecomputeMax();
    }

    /// <summary>Applies <paramref name="seqLen"/> tokens to one row's position bookkeeping.</summary>
    public void AdvanceRow(int row, int seqLen)
    {
        ThrowIfDisposed();
        ValidateRow(row);
        AdvanceRowCore(row, seqLen);
        RecomputeMax();
    }

    private void AdvanceRowCore(int row, int seqLen)
    {
        if (seqLen >= int.MaxValue - _rowLengths[row]) _rowLengths[row] = int.MaxValue;
        else _rowLengths[row] += seqLen;
    }

    /// <summary>Empties one row's recurrent state and position, leaving other rows alone.</summary>
    public void ClearRow(int row)
    {
        ThrowIfDisposed();
        ValidateRow(row);
        _convState.Data.Slice(row * _convStride, _convStride).Clear();
        _deltaState.Data.Slice(row * _deltaStride, _deltaStride).Clear();
        _rowLengths[row] = 0;
        RecomputeMax();
    }

    /// <summary>Moves one row's conv and delta state to another row, clearing the source.</summary>
    public void MoveRow(int from, int to)
    {
        ThrowIfDisposed();
        ValidateRow(from);
        ValidateRow(to);
        if (from == to) return;

        _convState.Data.Slice(from * _convStride, _convStride)
            .CopyTo(_convState.Data.Slice(to * _convStride, _convStride));
        _deltaState.Data.Slice(from * _deltaStride, _deltaStride)
            .CopyTo(_deltaState.Data.Slice(to * _deltaStride, _deltaStride));
        _convState.Data.Slice(from * _convStride, _convStride).Clear();
        _deltaState.Data.Slice(from * _deltaStride, _deltaStride).Clear();
        _rowLengths[to] = _rowLengths[from];
        _rowLengths[from] = 0;
        RecomputeMax();
    }

    private void RecomputeMax()
    {
        int max = 0;
        foreach (int length in _rowLengths)
            if (length > max) max = length;
        _maxLength = max;
    }

    private void ValidateRow(int row)
    {
        if ((uint)row >= (uint)_rowLengths.Length)
            throw new ArgumentOutOfRangeException(nameof(row), row, $"Row must be in [0, {_rowLengths.Length}).");
    }

    public unsafe float* GetKeyPtr(int batchIdx, int position, int kvHead) => null;
    public unsafe float* GetValuePtr(int batchIdx, int position, int kvHead) => null;

    public object? Snapshot()
    {
        ThrowIfDisposed();
        int position = RequireUniformLengths();
        return position == 0
            ? null
            : (position, _convState.Data.ToArray(), _deltaState.Data.ToArray());
    }

    public void Restore(object? snapshot)
    {
        ThrowIfDisposed();
        if (snapshot is null)
        {
            Reset();
            return;
        }
        if (snapshot is not (int pos, float[] conv, float[] delta))
            throw new ArgumentException($"Invalid DeltaNetCache snapshot: {snapshot?.GetType().Name ?? "null"}");
        if (conv.Length != _convState.ElementCount || delta.Length != _deltaState.ElementCount)
            throw new ArgumentException("DeltaNetCache snapshot does not match the state size.");
        conv.CopyTo(_convState.Data);
        delta.CopyTo(_deltaState.Data);
        Array.Fill(_rowLengths, pos);
        _maxLength = pos;
    }

    private int RequireUniformLengths()
    {
        int position = _rowLengths.Length > 0 ? _rowLengths[0] : 0;
        for (int b = 1; b < _rowLengths.Length; b++)
            if (_rowLengths[b] != position)
                throw new InvalidOperationException(
                    "Cannot snapshot a DeltaNetCache whose rows hold different lengths; " +
                    "the snapshot format stores one position per cache.");
        return position;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _convState.Dispose();
        _deltaState.Dispose();
    }

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, nameof(DeltaNetCache));
}
