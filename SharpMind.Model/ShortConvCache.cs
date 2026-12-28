using SharpMind.Core.Tensors;

namespace SharpMind.Model;

/// <summary>
/// Recurrent-state holder for an LFM2 short-conv (no-attention) layer. Sits in the
/// same per-layer cache array as the attention KV caches so generators' reset/trim/
/// truncate loops, continuous batching row moves, the chat-session snapshot/restore
/// path, and speculative/medusa rollback all treat every layer uniformly.
///
/// The layer keeps the most recent <c>l_cache - 1</c> rows of its gated conv input
/// (<c>b * x</c>) as state; that is the entire "cache" this type needs. It is
/// deliberately tiny: <c>(l_cache - 1) * HiddenDim</c> floats per sequence.
/// </summary>
public sealed class ShortConvCache : IKVCache
{
    private readonly Tensor<float> _state;
    private readonly int[] _rowLengths;
    private readonly int _stateStride;
    private int _maxLength;
    private bool _disposed;

    /// <param name="stateRows">Number of retained rows (l_cache - 1).</param>
    /// <param name="channels">Hidden dimension.</param>
    /// <param name="batch">Sequences sharing this cache (1 for a single conversation).</param>
    /// <param name="maxSeqLen">Effective context bound used by the generator's IsFull check.</param>
    public ShortConvCache(int stateRows, int channels, int batch = 1, int maxSeqLen = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(stateRows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batch);
        StateRows = stateRows;
        Channels = channels;
        _stateStride = stateRows * channels;
        _rowLengths = new int[batch];
        _state = new Tensor<float>(batch, stateRows, channels);
        MaxSeqLen = Math.Max(0, maxSeqLen);
    }

    /// <summary>Number of retained rows (l_cache - 1).</summary>
    public int StateRows { get; }

    /// <summary>Hidden dimension of the gated state rows.</summary>
    public int Channels { get; }

    /// <summary>Backing state tensor [batch, StateRows, Channels], updated in place by the layer.</summary>
    public Tensor<float> State => _state;

    public int RowCount => _rowLengths.Length;
    public bool SupportsRaggedRows => true;
    public int LengthForRow(int row) => _rowLengths[row];
    public int Length => _maxLength;
    public int MaxSeqLen { get; }
    public bool IsFull => _maxLength >= MaxSeqLen;
    public bool IsContiguous => false;

    /// <summary>Retained rows summarise the whole prefix; dropping the tail cannot rewind them.</summary>
    public bool SupportsTruncate => false;

    /// <summary>No-op: short-conv layers never call the KV Update path.</summary>
    public void Update(Tensor<float> k, Tensor<float> v, int numKvHeads, int headDim)
    {
    }

    public void Reset()
    {
        ThrowIfDisposed();
        _state.Data.Clear();
        Array.Clear(_rowLengths);
        _maxLength = 0;
    }

    /// <summary>The conv is local (kernel width l_cache), so trimming older KV rows never
    /// invalidates the retained state, which always holds the most recent rows.</summary>
    public void TrimToLast(int keep)
    {
        ThrowIfDisposed();
        for (int b = 0; b < _rowLengths.Length; b++)
            if (keep < _rowLengths[b]) _rowLengths[b] = keep;
        RecomputeMax();
    }

    /// <summary>Truncating the conversation to its first <paramref name="length"/> tokens
    /// cannot reconstruct the retained state by itself - the caller must restore or
    /// re-prefill for the state to match the kept prefix.</summary>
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

    /// <summary>Empties one row's conv state and position, leaving other rows alone.</summary>
    public void ClearRow(int row)
    {
        ThrowIfDisposed();
        ValidateRow(row);
        _state.Data.Slice(row * _stateStride, _stateStride).Clear();
        _rowLengths[row] = 0;
        RecomputeMax();
    }

    /// <summary>Moves one row's conv state to another row, clearing the source.</summary>
    public void MoveRow(int from, int to)
    {
        ThrowIfDisposed();
        ValidateRow(from);
        ValidateRow(to);
        if (from == to) return;
        _state.Data.Slice(from * _stateStride, _stateStride)
            .CopyTo(_state.Data.Slice(to * _stateStride, _stateStride));
        _state.Data.Slice(from * _stateStride, _stateStride).Clear();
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
        return position == 0 ? null : (position, _state.Data.ToArray());
    }

    public void Restore(object? snapshot)
    {
        ThrowIfDisposed();
        if (snapshot is null)
        {
            Reset();
            return;
        }
        if (snapshot is not (int pos, float[] data))
            throw new ArgumentException($"Invalid ShortConvCache snapshot: {snapshot?.GetType().Name ?? "null"}");
        if (data.Length != _state.ElementCount)
            throw new ArgumentException(
                $"ShortConvCache snapshot length {data.Length} != state element count {_state.ElementCount}.");
        data.CopyTo(_state.Data);
        Array.Fill(_rowLengths, pos);
        _maxLength = pos;
    }

    private int RequireUniformLengths()
    {
        int position = _rowLengths.Length > 0 ? _rowLengths[0] : 0;
        for (int b = 1; b < _rowLengths.Length; b++)
            if (_rowLengths[b] != position)
                throw new InvalidOperationException(
                    "Cannot snapshot a ShortConvCache whose rows hold different lengths; " +
                    "the snapshot format stores one position per cache.");
        return position;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _state.Dispose();
    }

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, nameof(ShortConvCache));
}
