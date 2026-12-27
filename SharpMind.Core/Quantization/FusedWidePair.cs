using System.Buffers;
using SharpMind.Core.Threading;

namespace SharpMind.Core.Quantization;

/// <summary>
/// Fused matmul for two projections that share one input (for example Qwen3.5's
/// Gated DeltaNet <c>attn_qkv</c> and <c>attn_gate</c>). Unlike <see cref="FusedQkvWide"/>
/// the two parts may use different wide layouts (Q6_K qkv with Q4_K gate is common),
/// so each used layout gets its own quantized-activation scratch but both share one
/// parallel dispatch and one pass over the chunked output groups.
/// </summary>
internal sealed unsafe class FusedWidePair
{
    private const long MinParallelWork = 65_536;
    private const int StackScratchBytes = 8 * 1024;

    private readonly WideQkvPart _a;
    private readonly WideQkvPart _b;
    private readonly int _mask;
    public int InFeatures { get; }

    private FusedWidePair(WideQkvPart a, WideQkvPart b, int inFeatures, int mask)
    {
        _a = a;
        _b = b;
        InFeatures = inFeatures;
        _mask = mask;
    }

    public static FusedWidePair? TryCreate(WideQkvPart a, WideQkvPart b)
    {
        int inFeatures = a.InFeatures;
        if (inFeatures != b.InFeatures) return null;
        if (a.OutFeatures <= 0 || b.OutFeatures <= 0) return null;
        int mask = (1 << (int)a.Kind) | (1 << (int)b.Kind);
        return new FusedWidePair(a, b, inFeatures, mask);
    }

    private static bool Has(int mask, WideQkvKind kind) => (mask & (1 << (int)kind)) != 0;

    private struct KindScratch
    {
        public sbyte* Q;
        public float* D;
        public int* S16;
        public int* S32;
    }

    private struct ScratchSet
    {
        public KindScratch Q8;
        public KindScratch Q4;
        public KindScratch Q6;
        public KindScratch WB;
    }

    private static int ScratchSize(int k, int m, int mask)
    {
        long qBytes = (long)m * k;
        long blocks32 = k / 32;
        long blocks16 = k / 16;
        long dB32 = (long)m * blocks32 * sizeof(float);
        long sB32 = (long)m * blocks32 * sizeof(int);
        long dB16 = (long)m * blocks16 * sizeof(float);
        long sB16 = (long)m * blocks16 * sizeof(int);

        long total = 0;
        if (Has(mask, WideQkvKind.Q8_0)) total += qBytes + dB32;
        if (Has(mask, WideQkvKind.Q4_K)) total += qBytes + dB32 + sB32;
        if (Has(mask, WideQkvKind.Q6_K)) total += qBytes + dB16 + sB16;
        if (Has(mask, WideQkvKind.WideByte)) total += qBytes + dB32 + sB16 + sB32;
        return checked((int)total + 32);
    }

    private ScratchSet BuildScratch(byte* scratch, int k, int m)
    {
        long qBytes = (long)m * k;
        long blocks32 = k / 32;
        long blocks16 = k / 16;
        long dB32 = (long)m * blocks32 * sizeof(float);
        long sB32 = (long)m * blocks32 * sizeof(int);
        long dB16 = (long)m * blocks16 * sizeof(float);
        long sB16 = (long)m * blocks16 * sizeof(int);
        long off = 0;
        var s = new ScratchSet();

        if (Has(_mask, WideQkvKind.Q8_0))
        {
            s.Q8.Q = (sbyte*)(scratch + off); off += qBytes;
            s.Q8.D = (float*)(scratch + off); off += dB32;
        }
        if (Has(_mask, WideQkvKind.Q4_K))
        {
            s.Q4.Q = (sbyte*)(scratch + off); off += qBytes;
            s.Q4.D = (float*)(scratch + off); off += dB32;
            s.Q4.S32 = (int*)(scratch + off); off += sB32;
        }
        if (Has(_mask, WideQkvKind.Q6_K))
        {
            s.Q6.Q = (sbyte*)(scratch + off); off += qBytes;
            s.Q6.D = (float*)(scratch + off); off += dB16;
            s.Q6.S16 = (int*)(scratch + off); off += sB16;
        }
        if (Has(_mask, WideQkvKind.WideByte))
        {
            s.WB.Q = (sbyte*)(scratch + off); off += qBytes;
            s.WB.D = (float*)(scratch + off); off += dB32;
            s.WB.S16 = (int*)(scratch + off); off += sB16;
            s.WB.S32 = (int*)(scratch + off);
        }
        return s;
    }

    public void MatMul(float* input, float* outputA, float* outputB, int m)
    {
        if (m <= 0) return;
        int k = InFeatures;
        int scratchBytes = ScratchSize(k, m, _mask);
        if (scratchBytes <= StackScratchBytes)
        {
            byte* scratch = stackalloc byte[scratchBytes];
            MatMulCore(input, outputA, outputB, m, scratch);
            return;
        }

        byte[] rented = ArrayPool<byte>.Shared.Rent(scratchBytes);
        try
        {
            fixed (byte* scratch = rented)
                MatMulCore(input, outputA, outputB, m, scratch);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rented);
        }
    }

    private void MatMulCore(float* input, float* outputA, float* outputB, int m, byte* scratch)
    {
        int k = InFeatures;
        int blocks32 = k / 32, blocks16 = k / 16;
        var s = BuildScratch(scratch, k, m);

        if (Has(_mask, WideQkvKind.Q8_0)) QuantizeKind(WideQkvKind.Q8_0, input, k, m, s.Q8, blocks32, blocks16);
        if (Has(_mask, WideQkvKind.Q4_K)) QuantizeKind(WideQkvKind.Q4_K, input, k, m, s.Q4, blocks32, blocks16);
        if (Has(_mask, WideQkvKind.Q6_K)) QuantizeKind(WideQkvKind.Q6_K, input, k, m, s.Q6, blocks32, blocks16);
        if (Has(_mask, WideQkvKind.WideByte)) QuantizeKind(WideQkvKind.WideByte, input, k, m, s.WB, blocks32, blocks16);

        int aUnits = _a.UnitCount, bUnits = _b.UnitCount;
        int totalUnits = aUnits + bUnits;
        int totalN = _a.OutFeatures + _b.OutFeatures;
        int chunks = ChooseChunks(totalUnits, m, k, totalN);
        if (chunks <= 1)
        {
            RunRange(0, totalUnits, outputA, outputB, m, scratch);
            return;
        }

        int perChunk = (totalUnits + chunks - 1) / chunks;
        long oa = (long)outputA, ob = (long)outputB, ps = (long)scratch;
        ParallelWork.For(0, chunks, c =>
            RunRange(c * perChunk, Math.Min(totalUnits, (c + 1) * perChunk),
                (float*)oa, (float*)ob, m, (byte*)ps));
    }

    private static void QuantizeKind(WideQkvKind kind, float* input, int k, int m, KindScratch s,
        int blocks32, int blocks16)
    {
        if (m >= 16)
        {
            long pin = (long)input, pq = (long)s.Q, pd = (long)s.D,
                p16 = (long)s.S16, p32 = (long)s.S32;
            ParallelWork.For(0, m, p =>
            {
                switch (kind)
                {
                    case WideQkvKind.Q8_0:
                        Q8_0WideWeights.QuantizeRow((float*)pin + (long)p * k, blocks32,
                            (sbyte*)pq + (long)p * k, (float*)pd + (long)p * blocks32);
                        break;
                    case WideQkvKind.Q4_K:
                        Q4KWideWeights.QuantizeRow((float*)pin + (long)p * k, k,
                            (sbyte*)pq + (long)p * k, (float*)pd + (long)p * blocks32,
                            (int*)p32 + (long)p * blocks32);
                        break;
                    case WideQkvKind.Q6_K:
                        Q6KWideWeights.QuantizeRow((float*)pin + (long)p * k, k,
                            (sbyte*)pq + (long)p * k, (float*)pd + (long)p * blocks16,
                            (int*)p16 + (long)p * blocks16);
                        break;
                    case WideQkvKind.WideByte:
                        WideByteWeights.QuantizeRow((float*)pin + (long)p * k, k,
                            (sbyte*)pq + (long)p * k, (float*)pd + (long)p * blocks32,
                            (int*)p16 + (long)p * blocks16, (int*)p32 + (long)p * blocks32);
                        break;
                }
            });
            return;
        }

        for (int p = 0; p < m; p++)
        {
            switch (kind)
            {
                case WideQkvKind.Q8_0:
                    Q8_0WideWeights.QuantizeRow(input + (long)p * k, blocks32,
                        s.Q + (long)p * k, s.D + (long)p * blocks32);
                    break;
                case WideQkvKind.Q4_K:
                    Q4KWideWeights.QuantizeRow(input + (long)p * k, k,
                        s.Q + (long)p * k, s.D + (long)p * blocks32, s.S32 + (long)p * blocks32);
                    break;
                case WideQkvKind.Q6_K:
                    Q6KWideWeights.QuantizeRow(input + (long)p * k, k,
                        s.Q + (long)p * k, s.D + (long)p * blocks16, s.S16 + (long)p * blocks16);
                    break;
                case WideQkvKind.WideByte:
                    WideByteWeights.QuantizeRow(input + (long)p * k, k,
                        s.Q + (long)p * k, s.D + (long)p * blocks32,
                        s.S16 + (long)p * blocks16, s.S32 + (long)p * blocks32);
                    break;
            }
        }
    }

    private void RunRange(int from, int to, float* outputA, float* outputB, int m, byte* scratch)
    {
        var s = BuildScratch(scratch, InFeatures, m);
        int aUnits = _a.UnitCount;
        if (from < aUnits)
            RunPart(_a, from, Math.Min(to, aUnits), outputA, s, m);
        if (to > aUnits)
            RunPart(_b, Math.Max(from, aUnits) - aUnits, to - aUnits, outputB, s, m);
    }

    private static void RunPart(WideQkvPart part, int from, int to, float* output, ScratchSet s, int m)
    {
        switch (part.Kind)
        {
            case WideQkvKind.Q8_0:
                part.Q8!.RunPairsRange(from, to, output, s.Q8.Q, s.Q8.D, m);
                break;
            case WideQkvKind.Q4_K:
                part.Q4K!.RunGroupsRange(from, to, output, s.Q4.Q, s.Q4.D, s.Q4.S32, m);
                break;
            case WideQkvKind.Q6_K:
                part.Q6K!.RunGroupsRange(from, to, output, s.Q6.Q, s.Q6.D, s.Q6.S16, m);
                break;
            case WideQkvKind.WideByte:
                part.Byte!.RunGroupsRange(from, to, s.WB.Q, s.WB.D, s.WB.S16, s.WB.S32,
                    output, m, part.Byte.OutFeatures);
                break;
        }
    }

    private int ChunkOverride()
    {
        if (Has(_mask, WideQkvKind.Q8_0) && Q8_0WideWeights.ParallelChunkOverride > 0)
            return Q8_0WideWeights.ParallelChunkOverride;
        if (Has(_mask, WideQkvKind.Q4_K) && Q4KWideWeights.ParallelChunkOverride > 0)
            return Q4KWideWeights.ParallelChunkOverride;
        if (Has(_mask, WideQkvKind.Q6_K) && Q6KWideWeights.ParallelChunkOverride > 0)
            return Q6KWideWeights.ParallelChunkOverride;
        if (Has(_mask, WideQkvKind.WideByte) && WideByteWeights.ParallelChunkOverride > 0)
            return WideByteWeights.ParallelChunkOverride;
        return 0;
    }

    private int ChooseChunks(int units, int m, int k, int totalN)
    {
        if (units <= 1) return 1;
        int chunks = ChunkOverride();
        chunks = chunks > 0
            ? Math.Min(units, chunks)
            : (long)m * totalN * k < MinParallelWork
                ? 1
                : Math.Min(units, ParallelWork.MaxThreads * 2);
        if (chunks <= 1) return 1;
        int perChunk = (units + chunks - 1) / chunks;
        return (units + perChunk - 1) / perChunk;
    }
}
