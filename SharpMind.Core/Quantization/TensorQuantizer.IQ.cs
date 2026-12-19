using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace SharpMind.Core.Quantization;

/// <summary>
/// I-quant encoder half of <see cref="TensorQuantizer"/>: IQ4_NL, IQ4_XS,
/// IQ3_XXS and IQ3_S. These cover the practical low-bit range without going to
/// the experimental 1-bit/ternary formats: IQ4_XS (~4.25 bpw) and IQ4_NL
/// (~4.5 bpw) sit around Q4_K, while IQ3_S (~3.44 bpw) and IQ3_XXS
/// (~3.06 bpw) sit around Q3_K/Q2_K.
///
/// Layouts match the existing SharpMind decoders exactly:
///   IQ4_NL  (32 values, 18B):   d[2] + qs[16]
///   IQ4_XS  (256 values, 136B): d[2] + scales_h[2] + scales_l[4] + qs[128]
///   IQ3_XXS (256 values, 98B):  d[2] + qs[64] + scales_and_signs[32]
///   IQ3_S   (256 values, 110B): d[2] + qs[64] + qh[8] + signs[32] + scales[4]
///
/// IQ4 blocks use the 16-entry <c>iq4nl</c> lattice with a least-squares scale
/// and nearest-code refinement. IQ3 blocks use the canonical 4-value grids
/// with a 4096-entry nearest-grid lookup table built once per grid, sign
/// planes for the lattice polarity, and a small coordinate-descent search over
/// the shared sub-block scale. Encoding is deterministic and self-contained;
/// it is not intended to be bit-identical to llama.cpp's own quantizers.
/// </summary>
public static partial class TensorQuantizer
{
    private const int IQ4BlockSize = 32;
    private const int IQ4XsBlockSize = 256;
    private const int IQ3BlockSize = 256;
    private const int IQ3GridNeighbors = 4;

    private static readonly float[] Iq4Codebook =
    [
        -127f, -104f, -83f, -65f, -49f, -35f, -22f, -10f,
        1f, 13f, 25f, 38f, 53f, 69f, 89f, 113f,
    ];

    private static readonly float[] Iq4Midpoints = BuildIq4Midpoints();

    private static float[] BuildIq4Midpoints()
    {
        var midpoints = new float[Iq4Codebook.Length - 1];
        for (int i = 0; i < midpoints.Length; i++)
            midpoints[i] = 0.5f * (Iq4Codebook[i] + Iq4Codebook[i + 1]);
        return midpoints;
    }

    private static byte[] WriteIq4Nl(ReadOnlySpan<float> values)
    {
        EnsureIqBlockAligned(values, IQ4BlockSize, "IQ4_NL");
        int nBlocks = values.Length / IQ4BlockSize;
        var result = new byte[checked(nBlocks * 18)];
        Span<byte> codes = stackalloc byte[IQ4BlockSize];

        for (int b = 0; b < nBlocks; b++)
        {
            int vOff = b * IQ4BlockSize;
            int o = b * 18;
            float scale = FitIq4Block(values.Slice(vOff, IQ4BlockSize), codes);
            WriteHalf(result, o, scale);

            for (int j = 0; j < 16; j++)
                result[o + 2 + j] = (byte)(codes[j] | (codes[j + 16] << 4));
        }
        return result;
    }

    private static byte[] WriteIq4Xs(ReadOnlySpan<float> values)
    {
        EnsureIqBlockAligned(values, IQ4XsBlockSize, "IQ4_XS");
        int nBlocks = values.Length / IQ4XsBlockSize;
        var result = new byte[checked(nBlocks * 136)];
        var scales = new float[8];
        var codes = new byte[IQ4XsBlockSize];

        for (int b = 0; b < nBlocks; b++)
        {
            int vOff = b * IQ4XsBlockSize;
            int o = b * 136;

            float maxScale = 0f;
            for (int ib = 0; ib < 8; ib++)
            {
                float s = FitIq4Block(
                    values.Slice(vOff + ib * 32, 32),
                    codes.AsSpan(ib * 32, 32));
                scales[ib] = s;
                if (s > maxScale) maxScale = s;
            }
            if (maxScale <= 0f) continue;

            // IQ4_XS stores eight signed 6-bit sub-block scales biased by 32.
            // We use the positive half (stored 32..63) so each sub-block's
            // multiplier is d*(ls-32), with l = ls-32 in 0..31.
            float d = maxScale / 31f;
            ushort dHalfBits = QuantizationKernels.FloatToHalf_F16C(d);
            float dHalf = QuantizationKernels.HalfToFloat_Scalar(dHalfBits);
            if (!(dHalf > 0f) || !float.IsFinite(dHalf)) continue;

            WriteHalf(result, o, dHalf);
            ushort scalesH = 0;
            for (int ib = 0; ib < 8; ib++)
            {
                int l = (int)MathF.Round(scales[ib] / dHalf, MidpointRounding.AwayFromZero);
                if (l < 0) l = 0;
                else if (l > 31) l = 31;
                int stored = l + 32;
                int scaleByte = o + 4 + ib / 2;
                if ((ib & 1) == 0)
                    result[scaleByte] = (byte)(stored & 0x0F);
                else
                    result[scaleByte] |= (byte)((stored & 0x0F) << 4);
                scalesH |= (ushort)(((stored >> 4) & 0x03) << (2 * ib));

                var codeSlice = codes.AsSpan(ib * 32, 32);
                if (l == 0)
                {
                    codeSlice.Clear();
                }
                else
                {
                    float dl = dHalf * l;
                    QuantizeIq4BlockWithScale(
                        values.Slice(vOff + ib * 32, 32), dl, codeSlice);
                }

                int qOff = o + 8 + ib * 16;
                for (int j = 0; j < 16; j++)
                    result[qOff + j] = (byte)(codeSlice[j] | (codeSlice[j + 16] << 4));
            }
            result[o + 2] = (byte)scalesH;
            result[o + 3] = (byte)(scalesH >> 8);
        }
        return result;
    }

    private static byte[] WriteIq3(ReadOnlySpan<float> values, bool useIq3S)
    {
        string name = useIq3S ? "IQ3_S" : "IQ3_XXS";
        EnsureIqBlockAligned(values, IQ3BlockSize, name);
        int blockBytes = useIq3S ? 110 : 98;
        int nBlocks = values.Length / IQ3BlockSize;
        var result = new byte[checked(nBlocks * blockBytes)];
        Iq3GridTable grid = useIq3S ? Iq3GridTable.S : Iq3GridTable.Xxs;

        var xvals = new float[IQ3BlockSize];
        var signMasks = new byte[8 * 4];
        var scales = new float[8];
        Span<int> chunkIdx = stackalloc int[8];

        for (int b = 0; b < nBlocks; b++)
        {
            int vOff = b * IQ3BlockSize;
            int o = b * blockBytes;
            float maxScale = 0f;

            // First pass: choose each sub-block's grid/signs freely and record
            // the scale. The global d is then chosen so l=15 reaches maxScale.
            for (int ib = 0; ib < 8; ib++)
            {
                int subOff = ib * 32;
                PrepareIq3SubBlock(
                    values.Slice(vOff + subOff, 32),
                    xvals.AsSpan(subOff, 32),
                    signMasks.AsSpan(ib * 4, 4),
                    evenParitySigns: !useIq3S);
                float s = FitIq3SubBlock(
                    xvals.AsSpan(subOff, 32), grid, chunkIdx);
                scales[ib] = s;
                if (s > maxScale) maxScale = s;
            }
            if (maxScale <= 0f) continue;

            float d = maxScale / 31f;
            ushort dHalfBits = QuantizationKernels.FloatToHalf_F16C(d);
            float dHalf = QuantizationKernels.HalfToFloat_Scalar(dHalfBits);
            if (!(dHalf > 0f) || !float.IsFinite(dHalf)) continue;
            WriteHalf(result, o, dHalf);

            // Second pass: quantize each sub-block's scale to an odd multiple
            // d*(2l+1) and re-search its grid entries with the actual multiplier.
            for (int ib = 0; ib < 8; ib++)
            {
                float target = scales[ib] / dHalf;
                int l = (int)MathF.Round((target - 1f) * 0.5f, MidpointRounding.AwayFromZero);
                if (l < 0) l = 0;
                else if (l > 15) l = 15;
                float dl = dHalf * (2 * l + 1);

                int subOff = ib * 32;
                Span<float> xv = xvals.AsSpan(subOff, 32);
                Span<byte> masks = signMasks.AsSpan(ib * 4, 4);
                AssignIq3Chunks(xv, dl, grid, chunkIdx, out _);

                if (useIq3S)
                {
                    byte qh = 0;
                    for (int k = 0; k < 8; k++)
                    {
                        int idx = chunkIdx[k];
                        result[o + 2 + ib * 8 + k] = (byte)(idx & 0xFF);
                        if ((idx & 0x100) != 0) qh |= (byte)(1 << k);
                    }
                    result[o + 66 + ib] = qh;
                    for (int lgroup = 0; lgroup < 4; lgroup++)
                        result[o + 74 + ib * 4 + lgroup] = masks[lgroup];
                    int scaleByte = o + 106 + ib / 2;
                    if ((ib & 1) == 0)
                        result[scaleByte] = (byte)(result[scaleByte] & 0xF0 | (byte)l);
                    else
                        result[scaleByte] = (byte)(result[scaleByte] & 0x0F | (byte)(l << 4));
                }
                else
                {
                    for (int k = 0; k < 8; k++)
                        result[o + 2 + ib * 8 + k] = (byte)chunkIdx[k];
                    uint word = 0;
                    for (int lgroup = 0; lgroup < 4; lgroup++)
                        word |= (uint)(masks[lgroup] & 0x7F) << (7 * lgroup);
                    word |= (uint)l << 28;
                    BinaryPrimitives.WriteUInt32LittleEndian(
                        result.AsSpan(o + 66 + ib * 4, 4), word);
                }
            }
        }
        return result;
    }

    private static float FitIq4Block(ReadOnlySpan<float> x, Span<byte> codes)
    {
        float amax = 0f;
        for (int j = 0; j < x.Length; j++)
        {
            float a = MathF.Abs(x[j]);
            if (a > amax) amax = a;
        }
        if (amax == 0f)
        {
            codes.Clear();
            return 0f;
        }

        float d = amax / 127f;
        for (int iter = 0; iter < 4; iter++)
        {
            double sumXC = 0, sumCC = 0;
            for (int j = 0; j < x.Length; j++)
            {
                float target = d > 0f ? x[j] / d : 0f;
                int best = NearestIq4Code(target);
                codes[j] = (byte)best;
                float q = Iq4Codebook[best];
                sumXC += x[j] * q;
                sumCC += q * q;
            }
            if (sumCC <= 0) break;
            float next = (float)(sumXC / sumCC);
            if (!(next > 0f) || !float.IsFinite(next)) break;
            d = next;
        }

        ushort halfBits = QuantizationKernels.FloatToHalf_F16C(d);
        float dActual = QuantizationKernels.HalfToFloat_Scalar(halfBits);
        if (!(dActual > 0f) || !float.IsFinite(dActual))
        {
            codes.Clear();
            return 0f;
        }
        QuantizeIq4BlockWithScale(x, dActual, codes);
        return dActual;
    }

    private static void QuantizeIq4BlockWithScale(
        ReadOnlySpan<float> x, float scale, Span<byte> codes)
    {
        if (!(scale > 0f) || !float.IsFinite(scale))
        {
            codes.Clear();
            return;
        }
        for (int j = 0; j < x.Length; j++)
            codes[j] = (byte)NearestIq4Code(x[j] / scale);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int NearestIq4Code(float target)
    {
        int lo = 0, hi = 15;
        while (lo < hi)
        {
            int mid = (lo + hi) >> 1;
            if (target <= Iq4Midpoints[mid]) hi = mid;
            else lo = mid + 1;
        }
        return lo;
    }

    private static void PrepareIq3SubBlock(
        ReadOnlySpan<float> x,
        Span<float> xval,
        Span<byte> signMasks,
        bool evenParitySigns)
    {
        for (int j = 0; j < 32; j++)
            xval[j] = MathF.Abs(x[j]);

        for (int group = 0; group < 4; group++)
        {
            int basePos = group * 8;
            int mask = 0;
            for (int j = 0; j < 8; j++)
                if (x[basePos + j] < 0f) mask |= 1 << j;

            if (evenParitySigns && (BitOperations.PopCount((uint)mask) & 1) != 0)
            {
                // IQ3_XXS stores a 7-bit sign index whose implied eighth bit is
                // the parity of the other seven, so each 8-value group must
                // have even sign parity. Flip the weakest value's sign bit and
                // mirror that change in the positive-magnitude target.
                int flip = 0;
                float minWeight = float.MaxValue;
                for (int j = 0; j < 8; j++)
                {
                    float w = xval[basePos + j];
                    w *= w;
                    if (w < minWeight)
                    {
                        minWeight = w;
                        flip = j;
                    }
                }
                mask ^= 1 << flip;
                xval[basePos + flip] = -xval[basePos + flip];
            }
            signMasks[group] = (byte)mask;
        }
    }

    private static float FitIq3SubBlock(
        ReadOnlySpan<float> xval,
        Iq3GridTable grid,
        Span<int> chunkIdx)
    {
        float max = 0f;
        for (int j = 0; j < 32; j++)
        {
            float a = MathF.Abs(xval[j]);
            if (a > max) max = a;
        }
        if (max == 0f)
        {
            chunkIdx.Clear();
            return 0f;
        }

        Span<int> tmpIdx = stackalloc int[8];
        Span<int> bestIdx = stackalloc int[8];
        float bestErr = float.MaxValue;
        float bestScale = 0f;
        ReadOnlySpan<float> seedDivisors = [15f, 13f, 17f];

        foreach (float divisor in seedDivisors)
        {
            float d = max / divisor;
            for (int iter = 0; iter < 3; iter++)
            {
                AssignIq3Chunks(xval, d, grid, tmpIdx, out _);
                double sumXC = 0, sumCC = 0;
                for (int k = 0; k < 8; k++)
                {
                    int pos = (k >> 1) * 8 + ((k & 1) << 2);
                    int codeBase = tmpIdx[k] * 4;
                    for (int i = 0; i < 4; i++)
                    {
                        float c = grid.Codes[codeBase + i];
                        sumXC += xval[pos + i] * c;
                        sumCC += c * c;
                    }
                }
                if (sumCC <= 0) break;
                float next = (float)(sumXC / sumCC);
                if (!(next > 0f) || !float.IsFinite(next)) break;
                d = next;
            }

            float err = AssignIq3Chunks(xval, d, grid, tmpIdx, out _);
            if (err < bestErr)
            {
                bestErr = err;
                bestScale = d;
                tmpIdx.CopyTo(bestIdx);
            }
        }

        bestIdx.CopyTo(chunkIdx);
        return bestScale;
    }

    private static float AssignIq3Chunks(
        ReadOnlySpan<float> xval,
        float scale,
        Iq3GridTable grid,
        Span<int> chunkIdx,
        out float totalError)
    {
        totalError = 0f;
        if (!(scale > 0f) || !float.IsFinite(scale))
        {
            chunkIdx.Clear();
            return float.MaxValue;
        }

        float invScale = 1f / scale;
        float sse = 0f;
        for (int k = 0; k < 8; k++)
        {
            int pos = (k >> 1) * 8 + ((k & 1) << 2);
            int key = 0;
            for (int i = 0; i < 4; i++)
            {
                float q = xval[pos + i] * invScale;
                int level = (int)MathF.Round(0.5f * (q - 1f), MidpointRounding.AwayFromZero);
                if (level < 0) level = 0;
                else if (level > 7) level = 7;
                key |= level << (3 * i);
            }

            int count = grid.Counts[key];
            int nearestBase = key * IQ3GridNeighbors;
            int bestGrid = -1;
            float bestChunkErr = float.MaxValue;
            for (int nidx = 0; nidx < count; nidx++)
            {
                int gidx = grid.Nearest[nearestBase + nidx];
                int codeBase = gidx * 4;
                float err = 0f;
                for (int i = 0; i < 4; i++)
                {
                    float diff = xval[pos + i] - scale * grid.Codes[codeBase + i];
                    err += diff * diff;
                }
                if (err < bestChunkErr)
                {
                    bestChunkErr = err;
                    bestGrid = gidx;
                }
            }
            chunkIdx[k] = bestGrid;
            sse += bestChunkErr;
        }

        totalError = sse;
        return sse;
    }

    private static void EnsureIqBlockAligned(ReadOnlySpan<float> values, int blockSize, string name)
    {
        if (values.Length % blockSize != 0)
            throw new InvalidOperationException(
                $"Cannot encode buffer of {values.Length} floats as {name}: {name} requires " +
                $"a flattened length that is a multiple of {blockSize}. Use F16 or keep F32.");
    }

    /// <summary>
    /// Precomputed nearest-grid lookup for one IQ3 lattice. A 4-value chunk is
    /// rounded to four 3-bit levels and looked up in a 4096-entry table; exact
    /// lattice points resolve to their one grid entry, other keys retain the
    /// few closest entries for the weighted scale search.
    /// </summary>
    private sealed class Iq3GridTable
    {
        public static readonly Iq3GridTable Xxs =
            Build(QuantizationGrids.IQ3XXS_Grid, 256, 0.25f);

        public static readonly Iq3GridTable S =
            Build(QuantizationGrids.IQ3S_Grid, 512, 1f);

        public readonly int Size;
        public readonly float[] Codes;
        public readonly ushort[] Nearest;
        public readonly byte[] Counts;

        private Iq3GridTable(int size, float[] codes, ushort[] nearest, byte[] counts)
        {
            Size = size;
            Codes = codes;
            Nearest = nearest;
            Counts = counts;
        }

        private static Iq3GridTable Build(ReadOnlySpan<byte> rawGrid, int size, float codeScale)
        {
            const int keyCount = 4096;
            var codes = new float[size * 4];
            for (int i = 0; i < size * 4; i++)
                codes[i] = rawGrid[i] * codeScale;

            var exact = new short[keyCount];
            Array.Fill(exact, (short)-1);
            for (int g = 0; g < size; g++)
            {
                int key = 0;
                for (int i = 0; i < 4; i++)
                {
                    float q = codes[g * 4 + i];
                    int level = (int)MathF.Round(0.5f * (q - 1f), MidpointRounding.AwayFromZero);
                    if (level < 0) level = 0;
                    else if (level > 7) level = 7;
                    key |= level << (3 * i);
                }
                if (exact[key] < 0) exact[key] = (short)g;
            }

            var nearest = new ushort[keyCount * IQ3GridNeighbors];
            var counts = new byte[keyCount];
            Span<int> bestIdx = stackalloc int[IQ3GridNeighbors];
            Span<float> bestD2 = stackalloc float[IQ3GridNeighbors];
            Span<float> target = stackalloc float[4];

            for (int key = 0; key < keyCount; key++)
            {
                if (exact[key] >= 0)
                {
                    nearest[key * IQ3GridNeighbors] = (ushort)exact[key];
                    counts[key] = 1;
                    continue;
                }

                for (int i = 0; i < 4; i++)
                    target[i] = 2 * ((key >> (3 * i)) & 7) + 1;
                bestD2.Fill(float.MaxValue);
                bestIdx.Fill(-1);
                for (int g = 0; g < size; g++)
                {
                    int codeBase = g * 4;
                    float d2 = 0f;
                    for (int i = 0; i < 4; i++)
                    {
                        float diff = codes[codeBase + i] - target[i];
                        d2 += diff * diff;
                    }
                    if (d2 < bestD2[IQ3GridNeighbors - 1])
                    {
                        int slot = IQ3GridNeighbors - 1;
                        while (slot > 0 && d2 < bestD2[slot - 1])
                        {
                            bestD2[slot] = bestD2[slot - 1];
                            bestIdx[slot] = bestIdx[slot - 1];
                            slot--;
                        }
                        bestD2[slot] = d2;
                        bestIdx[slot] = g;
                    }
                }

                int outBase = key * IQ3GridNeighbors;
                for (int i = 0; i < IQ3GridNeighbors; i++)
                    nearest[outBase + i] = (ushort)bestIdx[i];
                counts[key] = IQ3GridNeighbors;
            }

            return new Iq3GridTable(size, codes, nearest, counts);
        }
    }
}
