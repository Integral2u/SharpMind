using System.Buffers;
using SharpMind.Core.Threading;

namespace SharpMind.Core.Quantization;

internal enum WideQkvKind
{
    Q8_0,
    Q4_K,
    Q6_K,
    WideByte,
}

/// <summary>One projection's wide repack, handed from a layer to the fused Q/K/V path.</summary>
internal readonly struct WideQkvPart
{
    public WideQkvKind Kind { get; }
    public Q8_0WideWeights? Q8 { get; }
    public Q4KWideWeights? Q4K { get; }
    public Q6KWideWeights? Q6K { get; }
    public WideByteWeights? Byte { get; }

    private WideQkvPart(WideQkvKind kind, Q8_0WideWeights? q8 = null, Q4KWideWeights? q4k = null,
        Q6KWideWeights? q6k = null, WideByteWeights? byteWide = null)
    {
        Kind = kind;
        Q8 = q8;
        Q4K = q4k;
        Q6K = q6k;
        Byte = byteWide;
    }

    public static WideQkvPart ForQ8_0(Q8_0WideWeights wide) => new(WideQkvKind.Q8_0, q8: wide);
    public static WideQkvPart ForQ4K(Q4KWideWeights wide) => new(WideQkvKind.Q4_K, q4k: wide);
    public static WideQkvPart ForQ6K(Q6KWideWeights wide) => new(WideQkvKind.Q6_K, q6k: wide);
    public static WideQkvPart ForWideByte(WideByteWeights wide) => new(WideQkvKind.WideByte, byteWide: wide);

    public int InFeatures => Kind switch
    {
        WideQkvKind.Q8_0 => Q8!.InFeatures,
        WideQkvKind.Q4_K => Q4K!.InFeatures,
        WideQkvKind.Q6_K => Q6K!.InFeatures,
        _ => Byte!.InFeatures,
    };

    public int OutFeatures => Kind switch
    {
        WideQkvKind.Q8_0 => Q8!.OutFeatures,
        WideQkvKind.Q4_K => Q4K!.OutFeatures,
        WideQkvKind.Q6_K => Q6K!.OutFeatures,
        _ => Byte!.OutFeatures,
    };

    public int UnitCount => Kind switch
    {
        WideQkvKind.Q8_0 => Q8!.PairCount,
        WideQkvKind.Q4_K => Q4K!.GroupCount,
        WideQkvKind.Q6_K => Q6K!.GroupCount,
        _ => Byte!.GroupCount,
    };
}

/// <summary>
/// Fused Q/K/V wide matmul: one activation quantize and one parallel dispatch for the three
/// projections that share the attention input. Each projection keeps its existing wide layout
/// and accumulation order, so output is unchanged; only the redundant activation work and the
/// two extra per-projection fork/joins are removed.
/// </summary>
internal sealed unsafe class FusedQkvWide
{
    private const long MinParallelWork = 65_536;
    private const int StackScratchBytes = 8 * 1024;

    private readonly WideQkvKind _kind;
    private readonly Q8_0WideWeights? _q8q, _q8k, _q8v;
    private readonly Q4KWideWeights? _q4q, _q4k, _q4v;
    private readonly Q6KWideWeights? _q6q, _q6k, _q6v;
    private readonly WideByteWeights? _qb, _kb, _vb;

    public int InFeatures { get; }

    private FusedQkvWide(WideQkvKind kind, int inFeatures,
        Q8_0WideWeights? q8q = null, Q8_0WideWeights? q8k = null, Q8_0WideWeights? q8v = null,
        Q4KWideWeights? q4q = null, Q4KWideWeights? q4k = null, Q4KWideWeights? q4v = null,
        Q6KWideWeights? q6q = null, Q6KWideWeights? q6k = null, Q6KWideWeights? q6v = null,
        WideByteWeights? qb = null, WideByteWeights? kb = null, WideByteWeights? vb = null)
    {
        _kind = kind;
        InFeatures = inFeatures;
        _q8q = q8q; _q8k = q8k; _q8v = q8v;
        _q4q = q4q; _q4k = q4k; _q4v = q4v;
        _q6q = q6q; _q6k = q6k; _q6v = q6v;
        _qb = qb; _kb = kb; _vb = vb;
    }

    public static FusedQkvWide? TryCreate(WideQkvPart q, WideQkvPart k, WideQkvPart v)
    {
        if (q.Kind != k.Kind || q.Kind != v.Kind) return null;
        int inFeatures = q.InFeatures;
        if (inFeatures != k.InFeatures || inFeatures != v.InFeatures) return null;
        int outQ = OutFeatures(q), outK = OutFeatures(k), outV = OutFeatures(v);
        if (outQ <= 0 || outK <= 0 || outV <= 0) return null;

        return q.Kind switch
        {
            WideQkvKind.Q8_0 => new FusedQkvWide(q.Kind, inFeatures,
                q8q: q.Q8, q8k: k.Q8, q8v: v.Q8),
            WideQkvKind.Q4_K => new FusedQkvWide(q.Kind, inFeatures,
                q4q: q.Q4K, q4k: k.Q4K, q4v: v.Q4K),
            WideQkvKind.Q6_K => new FusedQkvWide(q.Kind, inFeatures,
                q6q: q.Q6K, q6k: k.Q6K, q6v: v.Q6K),
            WideQkvKind.WideByte => new FusedQkvWide(q.Kind, inFeatures,
                qb: q.Byte, kb: k.Byte, vb: v.Byte),
            _ => null,
        };
    }

    private static int OutFeatures(WideQkvPart part) => part.Kind switch
    {
        WideQkvKind.Q8_0 => part.Q8!.OutFeatures,
        WideQkvKind.Q4_K => part.Q4K!.OutFeatures,
        WideQkvKind.Q6_K => part.Q6K!.OutFeatures,
        _ => part.Byte!.OutFeatures,
    };

    /// <summary>
    /// Computes qOut = Wq * input, kOut = Wk * input and vOut = Wv * input for m rows.
    /// Outputs are [m, OutFeatures] row-major and must not alias the input.
    /// </summary>
    public void MatMul(float* input, float* qOut, float* kOut, float* vOut, int m)
    {
        if (m <= 0) return;
        switch (_kind)
        {
            case WideQkvKind.Q8_0:
                MatMulQ8(input, qOut, kOut, vOut, m);
                break;
            case WideQkvKind.Q4_K:
                MatMulQ4K(input, qOut, kOut, vOut, m);
                break;
            case WideQkvKind.Q6_K:
                MatMulQ6K(input, qOut, kOut, vOut, m);
                break;
            case WideQkvKind.WideByte:
                MatMulWideByte(input, qOut, kOut, vOut, m);
                break;
        }
    }

    private static int ChooseChunks(int units, int m, int k, int totalN, int overrideChunks)
    {
        if (units <= 1) return 1;
        int chunks = overrideChunks > 0
            ? Math.Min(units, overrideChunks)
            : (long)m * totalN * k < MinParallelWork
                ? 1
                : Math.Min(units, ParallelWork.MaxThreads * 2);
        if (chunks <= 1) return 1;
        int perChunk = (units + chunks - 1) / chunks;
        return (units + perChunk - 1) / perChunk;
    }

    // ---- Q8_0 ----

    private void MatMulQ8(float* input, float* qOut, float* kOut, float* vOut, int m)
    {
        int k = InFeatures;
        int blocks = k / Q8Block;
        int qBytes = checked(m * k);
        int scratchBytes = checked(qBytes + m * blocks * sizeof(float));
        if (scratchBytes <= StackScratchBytes)
        {
            byte* scratch = stackalloc byte[scratchBytes];
            MatMulQ8Core(input, qOut, kOut, vOut, m, (sbyte*)scratch, (float*)(scratch + qBytes));
            return;
        }

        byte[] rented = ArrayPool<byte>.Shared.Rent(scratchBytes);
        try
        {
            fixed (byte* scratch = rented)
                MatMulQ8Core(input, qOut, kOut, vOut, m, (sbyte*)scratch, (float*)(scratch + qBytes));
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rented);
        }
    }

    private void MatMulQ8Core(float* input, float* qOut, float* kOut, float* vOut, int m,
        sbyte* aq, float* ad)
    {
        int k = InFeatures, blocks = k / Q8Block;
        if (m >= 16)
        {
            long pinQ = (long)input, pqQ = (long)aq, pdQ = (long)ad;
            ParallelWork.For(0, m, p =>
                Q8_0WideWeights.QuantizeRow((float*)pinQ + (long)p * k, blocks,
                    (sbyte*)pqQ + (long)p * k, (float*)pdQ + (long)p * blocks));
        }
        else
        {
            for (int p = 0; p < m; p++)
                Q8_0WideWeights.QuantizeRow(input + (long)p * k, blocks,
                    aq + (long)p * k, ad + (long)p * blocks);
        }

        int qUnits = _q8q!.PairCount, kUnits = _q8k!.PairCount, vUnits = _q8v!.PairCount;
        int totalUnits = qUnits + kUnits + vUnits;
        int totalN = _q8q.OutFeatures + _q8k.OutFeatures + _q8v.OutFeatures;
        int chunks = ChooseChunks(totalUnits, m, k, totalN, Q8_0WideWeights.ParallelChunkOverride);
        if (chunks <= 1)
        {
            RunQ8Range(0, totalUnits, qOut, kOut, vOut, aq, ad, m);
            return;
        }

        int perChunk = (totalUnits + chunks - 1) / chunks;
        long qo = (long)qOut, ko = (long)kOut, vo = (long)vOut, pa = (long)aq, pd = (long)ad;
        ParallelWork.For(0, chunks, c =>
            RunQ8Range(c * perChunk, Math.Min(totalUnits, (c + 1) * perChunk),
                (float*)qo, (float*)ko, (float*)vo, (sbyte*)pa, (float*)pd, m));
    }

    private void RunQ8Range(int from, int to, float* qOut, float* kOut, float* vOut,
        sbyte* aq, float* ad, int m)
    {
        int qUnits = _q8q!.PairCount, kUnits = _q8k!.PairCount;
        int qEnd = qUnits, kEnd = qEnd + kUnits;
        if (from < qEnd)
            _q8q.RunPairsRange(from, Math.Min(to, qEnd), qOut, aq, ad, m);
        if (to > qEnd && from < kEnd)
            _q8k.RunPairsRange(Math.Max(from, qEnd) - qEnd, Math.Min(to, kEnd) - qEnd, kOut, aq, ad, m);
        if (to > kEnd)
            _q8v!.RunPairsRange(Math.Max(from, kEnd) - kEnd, to - kEnd, vOut, aq, ad, m);
    }

    // ---- Q4_K ----

    private void MatMulQ4K(float* input, float* qOut, float* kOut, float* vOut, int m)
    {
        int k = InFeatures;
        int blocks32 = k / 32;
        int qBytes = checked(m * k);
        int dBytes = checked(m * blocks32 * sizeof(float));
        int sBytes = checked(m * blocks32 * sizeof(int));
        int scratchBytes = checked(qBytes + dBytes + sBytes);
        if (scratchBytes <= StackScratchBytes)
        {
            byte* scratch = stackalloc byte[scratchBytes];
            MatMulQ4KCore(input, qOut, kOut, vOut, m,
                (sbyte*)scratch, (float*)(scratch + qBytes),
                (int*)(scratch + qBytes + dBytes));
            return;
        }

        byte[] rented = ArrayPool<byte>.Shared.Rent(scratchBytes);
        try
        {
            fixed (byte* scratch = rented)
                MatMulQ4KCore(input, qOut, kOut, vOut, m,
                    (sbyte*)scratch, (float*)(scratch + qBytes),
                    (int*)(scratch + qBytes + dBytes));
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rented);
        }
    }

    private void MatMulQ4KCore(float* input, float* qOut, float* kOut, float* vOut, int m,
        sbyte* aq, float* ad, int* aqSum)
    {
        int k = InFeatures, blocks32 = k / 32;
        if (m >= 16)
        {
            long pinQ = (long)input, pqQ = (long)aq, pdQ = (long)ad, psQ = (long)aqSum;
            ParallelWork.For(0, m, p =>
                Q4KWideWeights.QuantizeRow((float*)pinQ + (long)p * k, k,
                    (sbyte*)pqQ + (long)p * k,
                    (float*)pdQ + (long)p * blocks32,
                    (int*)psQ + (long)p * blocks32));
        }
        else
        {
            for (int p = 0; p < m; p++)
                Q4KWideWeights.QuantizeRow(input + (long)p * k, k,
                    aq + (long)p * k, ad + (long)p * blocks32, aqSum + (long)p * blocks32);
        }

        int qUnits = _q4q!.GroupCount, kUnits = _q4k!.GroupCount, vUnits = _q4v!.GroupCount;
        int totalUnits = qUnits + kUnits + vUnits;
        int totalN = _q4q.OutFeatures + _q4k.OutFeatures + _q4v.OutFeatures;
        int chunks = ChooseChunks(totalUnits, m, k, totalN, Q4KWideWeights.ParallelChunkOverride);
        if (chunks <= 1)
        {
            RunQ4KRange(0, totalUnits, qOut, kOut, vOut, aq, ad, aqSum, m);
            return;
        }

        int perChunk = (totalUnits + chunks - 1) / chunks;
        long qo = (long)qOut, ko = (long)kOut, vo = (long)vOut,
            pa = (long)aq, pd = (long)ad, ps = (long)aqSum;
        ParallelWork.For(0, chunks, c =>
            RunQ4KRange(c * perChunk, Math.Min(totalUnits, (c + 1) * perChunk),
                (float*)qo, (float*)ko, (float*)vo, (sbyte*)pa, (float*)pd, (int*)ps, m));
    }

    private void RunQ4KRange(int from, int to, float* qOut, float* kOut, float* vOut,
        sbyte* aq, float* ad, int* aqSum, int m)
    {
        int qUnits = _q4q!.GroupCount, kUnits = _q4k!.GroupCount;
        int qEnd = qUnits, kEnd = qEnd + kUnits;
        if (from < qEnd)
            _q4q.RunGroupsRange(from, Math.Min(to, qEnd), qOut, aq, ad, aqSum, m);
        if (to > qEnd && from < kEnd)
            _q4k.RunGroupsRange(Math.Max(from, qEnd) - qEnd, Math.Min(to, kEnd) - qEnd, kOut, aq, ad, aqSum, m);
        if (to > kEnd)
            _q4v!.RunGroupsRange(Math.Max(from, kEnd) - kEnd, to - kEnd, vOut, aq, ad, aqSum, m);
    }

    // ---- Q6_K ----

    private void MatMulQ6K(float* input, float* qOut, float* kOut, float* vOut, int m)
    {
        int k = InFeatures;
        int blocks16 = k / Q6Block;
        int qBytes = checked(m * k);
        int dBytes = checked(m * blocks16 * sizeof(float));
        int sBytes = checked(m * blocks16 * sizeof(int));
        int scratchBytes = checked(qBytes + dBytes + sBytes);
        if (scratchBytes <= StackScratchBytes)
        {
            byte* scratch = stackalloc byte[scratchBytes];
            MatMulQ6KCore(input, qOut, kOut, vOut, m,
                (sbyte*)scratch, (float*)(scratch + qBytes),
                (int*)(scratch + qBytes + dBytes));
            return;
        }

        byte[] rented = ArrayPool<byte>.Shared.Rent(scratchBytes);
        try
        {
            fixed (byte* scratch = rented)
                MatMulQ6KCore(input, qOut, kOut, vOut, m,
                    (sbyte*)scratch, (float*)(scratch + qBytes),
                    (int*)(scratch + qBytes + dBytes));
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rented);
        }
    }

    private void MatMulQ6KCore(float* input, float* qOut, float* kOut, float* vOut, int m,
        sbyte* aq, float* ad, int* aqSum)
    {
        int k = InFeatures, blocks16 = k / Q6Block;
        if (m >= 16)
        {
            long pinQ = (long)input, pqQ = (long)aq, pdQ = (long)ad, psQ = (long)aqSum;
            ParallelWork.For(0, m, p =>
                Q6KWideWeights.QuantizeRow((float*)pinQ + (long)p * k, k,
                    (sbyte*)pqQ + (long)p * k,
                    (float*)pdQ + (long)p * blocks16,
                    (int*)psQ + (long)p * blocks16));
        }
        else
        {
            for (int p = 0; p < m; p++)
                Q6KWideWeights.QuantizeRow(input + (long)p * k, k,
                    aq + (long)p * k, ad + (long)p * blocks16, aqSum + (long)p * blocks16);
        }

        int qUnits = _q6q!.GroupCount, kUnits = _q6k!.GroupCount, vUnits = _q6v!.GroupCount;
        int totalUnits = qUnits + kUnits + vUnits;
        int totalN = _q6q.OutFeatures + _q6k.OutFeatures + _q6v.OutFeatures;
        int chunks = ChooseChunks(totalUnits, m, k, totalN, Q6KWideWeights.ParallelChunkOverride);
        if (chunks <= 1)
        {
            RunQ6KRange(0, totalUnits, qOut, kOut, vOut, aq, ad, aqSum, m);
            return;
        }

        int perChunk = (totalUnits + chunks - 1) / chunks;
        long qo = (long)qOut, ko = (long)kOut, vo = (long)vOut,
            pa = (long)aq, pd = (long)ad, ps = (long)aqSum;
        ParallelWork.For(0, chunks, c =>
            RunQ6KRange(c * perChunk, Math.Min(totalUnits, (c + 1) * perChunk),
                (float*)qo, (float*)ko, (float*)vo, (sbyte*)pa, (float*)pd, (int*)ps, m));
    }

    private void RunQ6KRange(int from, int to, float* qOut, float* kOut, float* vOut,
        sbyte* aq, float* ad, int* aqSum, int m)
    {
        int qUnits = _q6q!.GroupCount, kUnits = _q6k!.GroupCount;
        int qEnd = qUnits, kEnd = qEnd + kUnits;
        if (from < qEnd)
            _q6q.RunGroupsRange(from, Math.Min(to, qEnd), qOut, aq, ad, aqSum, m);
        if (to > qEnd && from < kEnd)
            _q6k.RunGroupsRange(Math.Max(from, qEnd) - qEnd, Math.Min(to, kEnd) - qEnd, kOut, aq, ad, aqSum, m);
        if (to > kEnd)
            _q6v!.RunGroupsRange(Math.Max(from, kEnd) - kEnd, to - kEnd, vOut, aq, ad, aqSum, m);
    }

    // ---- WideByte ----

    private void MatMulWideByte(float* input, float* qOut, float* kOut, float* vOut, int m)
    {
        int k = InFeatures;
        int blocks32 = k / 32, blocks16 = k / 16;
        int qBytes = checked(m * k);
        int dBytes = checked(m * blocks32 * sizeof(float));
        int s16Bytes = checked(m * blocks16 * sizeof(int));
        int s32Bytes = checked(m * blocks32 * sizeof(int));
        int scratchBytes = checked(qBytes + dBytes + s16Bytes + s32Bytes + 16);
        if (scratchBytes <= StackScratchBytes)
        {
            byte* scratch = stackalloc byte[scratchBytes];
            MatMulWideByteCore(input, qOut, kOut, vOut, m, scratch,
                qBytes, dBytes, s16Bytes);
            return;
        }

        byte[] rented = ArrayPool<byte>.Shared.Rent(scratchBytes);
        try
        {
            fixed (byte* scratch = rented)
                MatMulWideByteCore(input, qOut, kOut, vOut, m, scratch,
                    qBytes, dBytes, s16Bytes);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rented);
        }
    }

    private void MatMulWideByteCore(float* input, float* qOut, float* kOut, float* vOut, int m,
        byte* scratch, int qBytes, int dBytes, int s16Bytes)
    {
        int k = InFeatures;
        int blocks32 = k / 32, blocks16 = k / 16;
        byte* p = scratch;
        sbyte* aq = (sbyte*)p; p += qBytes;
        float* d32 = (float*)p; p += dBytes;
        int* s16 = (int*)p; p += s16Bytes;
        int* s32 = (int*)p;

        if (m >= 16)
        {
            long pinQ = (long)input, pqQ = (long)aq, pdQ = (long)d32,
                p16Q = (long)s16, p32Q = (long)s32;
            ParallelWork.For(0, m, row =>
                WideByteWeights.QuantizeRow((float*)pinQ + (long)row * k, k,
                    (sbyte*)pqQ + (long)row * k,
                    (float*)pdQ + (long)row * blocks32,
                    (int*)p16Q + (long)row * blocks16,
                    (int*)p32Q + (long)row * blocks32));
        }
        else
        {
            for (int row = 0; row < m; row++)
                WideByteWeights.QuantizeRow(input + (long)row * k, k,
                    aq + (long)row * k, d32 + (long)row * blocks32,
                    s16 + (long)row * blocks16, s32 + (long)row * blocks32);
        }

        int qUnits = _qb!.GroupCount, kUnits = _kb!.GroupCount, vUnits = _vb!.GroupCount;
        int totalUnits = qUnits + kUnits + vUnits;
        int totalN = _qb.OutFeatures + _kb.OutFeatures + _vb.OutFeatures;
        int chunks = ChooseChunks(totalUnits, m, k, totalN, WideByteWeights.ParallelChunkOverride);
        if (chunks <= 1)
        {
            RunWideByteRange(0, totalUnits, qOut, kOut, vOut, aq, d32, s16, s32, m);
            return;
        }

        int perChunk = (totalUnits + chunks - 1) / chunks;
        long qo = (long)qOut, ko = (long)kOut, vo = (long)vOut,
            pa = (long)aq, pd = (long)d32, p16 = (long)s16, p32 = (long)s32;
        ParallelWork.For(0, chunks, c =>
            RunWideByteRange(c * perChunk, Math.Min(totalUnits, (c + 1) * perChunk),
                (float*)qo, (float*)ko, (float*)vo, (sbyte*)pa, (float*)pd,
                (int*)p16, (int*)p32, m));
    }

    private void RunWideByteRange(int from, int to, float* qOut, float* kOut, float* vOut,
        sbyte* aq, float* d32, int* s16, int* s32, int m)
    {
        int qUnits = _qb!.GroupCount, kUnits = _kb!.GroupCount;
        int qEnd = qUnits, kEnd = qEnd + kUnits;
        if (from < qEnd)
            _qb.RunGroupsRange(from, Math.Min(to, qEnd), aq, d32, s16, s32, qOut, m, _qb.OutFeatures);
        if (to > qEnd && from < kEnd)
            _kb.RunGroupsRange(Math.Max(from, qEnd) - qEnd, Math.Min(to, kEnd) - qEnd,
                aq, d32, s16, s32, kOut, m, _kb.OutFeatures);
        if (to > kEnd)
            _vb!.RunGroupsRange(Math.Max(from, kEnd) - kEnd, to - kEnd,
                aq, d32, s16, s32, vOut, m, _vb.OutFeatures);
    }

    private const int Q8Block = 32;
    private const int Q6Block = 16;
}
