using ILGPU;
using ILGPU.Algorithms;
using SharpMind.Core.Quantization;

namespace SharpMind.GPU.Kernels;

/// <summary>
/// On-device fused dequant+matmul for GGUF quantized weights. Inference only (no backward):
/// the CPU engine's source of truth is the <c>VecDot*_Scalar</c> family — the block quants
/// Q8_0/Q4_0/Q4_1/Q5_0/Q5_1 (32-element blocks, <see cref="DequantMatmul"/>) and the K-quants
/// Q2_K/Q3_K/Q4_K/Q5_K/Q6_K (256-element super-blocks, <see cref="DequantMatmulK"/>) — for the
/// block linears and the weight-tied LM head, and the raw <c>token_embd.weight</c> gather. The
/// block quants read the same <c>[N, K]</c> block layout (<c>VecDotQ8_0_Scalar(input, raw, col, K)</c>):
/// output column <c>col</c>'s blocks live at <c>raw + col·nBlocks·blockBytes + b·blockBytes</c>,
/// each block a little-endian f16 scale then the quant payload (32 elements per block). The K-quant
/// stream is one run of 256-element super-blocks over the flattened [N, K] tensor, so column
/// <c>col</c> spans super-blocks from <c>col·K / 256</c> with its first element at <c>col·K % 256</c>.
/// The LM head is just the same matmul with <c>K = hidden, N = vocab</c> and raw = the embedding
/// (weight-tied), which is why one kernel shape serves every call site.
///
/// The per-thread reduction replicates the <c>_Scalar</c> accumulation order (double accumulator,
/// F32 products, same block/column iteration) so the result agrees with the CPU oracle on
/// identical raw bytes. Scale/min conversion is pure arithmetic — normal/subnormal half -> float —
/// matching <c>QuantizationKernels.HalfToFloat_Scalar</c> for every value a real weight can hold.
/// </summary>
internal static class QuantMatmulKernels
{
    public const int QK = 32;
    public const int QK_K = 256;

    /// <summary>K-quant variant alias → the base GGML block it shares its byte layout with.</summary>
    private static QuantDType BaseK(QuantDType q) => q switch
    {
        QuantDType.Q2_K_S => QuantDType.Q2_K,
        QuantDType.Q3_K_S or QuantDType.Q3_K_M or QuantDType.Q3_K_L => QuantDType.Q3_K,
        QuantDType.Q4_K_S or QuantDType.Q4_K_M => QuantDType.Q4_K,
        QuantDType.Q5_K_S or QuantDType.Q5_K_M => QuantDType.Q5_K,
        QuantDType.Q6_K_S => QuantDType.Q6_K,
        _ => q,
    };

    /// <summary>True for the K-quant family (super-blocks of 256) this engine runs on the device,
    /// including the legacy <c>_S/_M/_L</c> aliases and Q8_K, whose F32 scale is widened
    /// arithmetically instead of reinterpreted.</summary>
    internal static bool IsKQuant(QuantDType q) => BaseK(q) is QuantDType.Q2_K or QuantDType.Q3_K
        or QuantDType.Q4_K or QuantDType.Q5_K or QuantDType.Q6_K or QuantDType.Q8_K
        or QuantDType.IQ4_XS or QuantDType.IQ2_XXS or QuantDType.IQ2_XS or QuantDType.IQ3_XXS
        or QuantDType.IQ2_S or QuantDType.IQ3_S;

    /// <summary>
    /// The 1-bit/ternary/sub-byte formats with dedicated on-device decode kernels:
    /// Q1_0, Q2_0, PTQ1_0, IQ1_S, IQ1_M, TQ1_0 and TQ2_0. They use per-output-row
    /// block addressing (like the 32-element block formats) with format-specific
    /// block sizes; Q1_0/PTQ1_0 are 128-value blocks, Q2_0 is 64, the rest 256.
    /// </summary>
    internal static bool IsOneBit(QuantDType q) =>
        q is QuantDType.Q1_0 or QuantDType.Q2_0 or QuantDType.PTQ1_0
            or QuantDType.IQ1_S or QuantDType.IQ1_M or QuantDType.TQ1_0 or QuantDType.TQ2_0;

    /// <summary>Values covered by one raw block for the 1-bit/ternary formats.</summary>
    internal static int QKOneBit(QuantDType q)
    {
        if (q == QuantDType.Q1_0 || q == QuantDType.PTQ1_0) return 128;
        if (q == QuantDType.Q2_0) return 64;
        return 256;
    }

    /// <summary>Raw byte count of one block for the 1-bit/ternary formats (throwing host guard).</summary>
    internal static int BlockBytesOneBit(QuantDType q) => q switch
    {
        QuantDType.Q1_0 => 18,
        QuantDType.Q2_0 => 18,
        QuantDType.PTQ1_0 => 28,
        QuantDType.IQ1_S => 50,
        QuantDType.IQ1_M => 56,
        QuantDType.TQ1_0 => 54,
        QuantDType.TQ2_0 => 66,
        _ => throw new NotSupportedException($"Not a 1-bit/ternary GPU quant: {q}."),
    };

    private static int BlockSizeOneBit(QuantDType q)
    {
        if (q == QuantDType.Q1_0) return 18;
        if (q == QuantDType.Q2_0) return 18;
        if (q == QuantDType.PTQ1_0) return 28;
        if (q == QuantDType.IQ1_S) return 50;
        if (q == QuantDType.IQ1_M) return 56;
        if (q == QuantDType.TQ1_0) return 54;
        return 66;   // TQ2_0
    }

    private static int QKOneBitDevice(QuantDType q)
    {
        if (q == QuantDType.Q1_0 || q == QuantDType.PTQ1_0) return 128;
        if (q == QuantDType.Q2_0) return 64;
        return 256;
    }

    /// <summary>Little-endian f16 at <paramref name="block"/> -> float. Pure arithmetic, matching
    /// <c>HalfToFloat_Scalar</c>: subnormal (exp5 == 0) is <c>mant · 2^-24</c>, everything in the
    /// normal range is <c>±(1 + mant/1024) · 2^(exp5-15)</c>. Scale values in real weights are
    /// finite normals (or zero), so the exp5==31 inf/nan path is unreachable.</summary>
    private static float ReadHalf(ArrayView<byte> w, long offset)
        => HalfFromBits((ushort)(w[offset] | (w[offset + 1] << 8)));

    private static float HalfFromBits(ushort v)
    {
        int exp5 = (v >> 10) & 0x1F;
        float sign = (v & 0x8000) != 0 ? -1f : 1f;
        float res;
        if (exp5 == 0)
            res = (v & 0x3FF) == 0 ? 0f : (float)(v & 0x3FF) * 5.960464477539063e-8f;
        else
            res = (1.0f + (float)(v & 0x3FF) / 1024.0f) * XMath.Exp2(exp5 - 15);
        return sign * res;
    }

    /// <summary>BF16 is the top 16 bits of an IEEE float; the device has no bit-reinterpret
    /// intrinsic, so widen it arithmetically instead of reloading the float.</summary>
    private static float ReadBF16(ArrayView<byte> w, long offset)
    {
        ushort v = (ushort)(w[offset] | (w[offset + 1] << 8));
        int exp = (v >> 7) & 0xFF;
        int mant = v & 0x7F;
        float sign = (v & 0x8000) != 0 ? -1f : 1f;
        if (exp == 0)
            return mant == 0 ? 0f : sign * ((float)mant / 128f) * 1.17549435e-38f;
        if (exp == 255)
            return 0f;   // real weights are finite; inf/NaN are not valid weights
        return sign * (1f + (float)mant / 128f) * XMath.Exp2(exp - 127);
    }

    /// <summary>E8M0 power-of-two scale: e=0 is 2^-126, e=255 is NaN, else 2^(e-127).</summary>
    private static float ReadE8M0(byte e)
    {
        if (e == 255) return 0f;   // real scales are finite
        return e == 0 ? 1.17549435e-38f : XMath.Exp2(e - 127);
    }

    /// <summary>The E2M1 lattice indexed by an MXFP4 nibble.</summary>
    private static float Mxfp4Value(int nib) => nib switch
    {
        0 => 0f, 1 => 0.5f, 2 => 1f, 3 => 1.5f,
        4 => 2f, 5 => 3f, 6 => 4f, 7 => 6f,
        8 => 0f, 9 => -0.5f, 10 => -1f, 11 => -1.5f,
        12 => -2f, 13 => -3f, 14 => -4f, _ => -6f,
    };

    /// <summary>Block size in raw bytes for the block quants this engine runs on the device.</summary>
    internal static int BlockBytes(QuantDType q) => q switch
    {
        QuantDType.Q8_0 => 34,
        QuantDType.Q4_0 => 18,
        QuantDType.Q4_1 => 20,
        QuantDType.Q5_0 => 22,
        QuantDType.Q5_1 => 24,
        QuantDType.F16 => 64,
        QuantDType.BF16 => 64,
        QuantDType.MXFP4 => 17,
        _ => throw new NotSupportedException($"GPU inference supports only F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/MXFP4 quantized weights, got {q}."),
    };

    /// <summary>Throw-free <see cref="BlockBytes"/> for use inside device kernels (ILGPU rejects
    /// <c>throw</c> inlined into OpenCL code). The <c>DequantMatmul</c>/<c>DequantGather</c> entry
    /// points are only ever called with a supported quant from <see cref="GpuInferenceEngine"/>.</summary>
    private static int BlockSize(QuantDType q) => q == QuantDType.Q8_0 ? 34
        : q == QuantDType.Q4_0 ? 18
        : q == QuantDType.Q4_1 ? 20
        : q == QuantDType.Q5_0 ? 22
        : q == QuantDType.Q5_1 ? 24
        : q == QuantDType.F16 || q == QuantDType.BF16 ? 64 : 17;   // MXFP4: E8M0 + 16 nibble bytes

    /// <summary>Q8_0 stores quantized values as two's-complement sbyte; reinterpret the raw byte.</summary>
    private static int ToSByte(byte b) => b < 128 ? (int)b : b - 256;

    private static int ReadU32(ArrayView<byte> w, long offset)
        => w[offset] | (w[offset + 1] << 8) | (w[offset + 2] << 16) | (w[offset + 3] << 24);

    private static int ReadU16(ArrayView<byte> w, long offset) => w[offset] | (w[offset + 1] << 8);

    private static float IQSign(int signs, int j) => (signs & (1 << j)) == 0 ? 1f : -1f;

    /// <summary>Dequantises element <paramref name="t"/> (0..31) of the block at <paramref name="block"/>.
    /// Whitespace-free: all four nibble formats (Q4_0/Q4_1/Q5_0/Q5_1) share the low-nibble/high-nibble
    /// packing and differ only in scale offset, min ("m"), the high-quant bit table and the centering
    /// offset; Q8_0 is a plain sbyte.</summary>
    private static float Decode(QuantDType q, ArrayView<byte> w, long block, int t, float d, float m,
        int qh, int nibOff)
    {
        if (q == QuantDType.Q8_0)
            return ToSByte(w[block + 2 + t]) * d;
        int nib = t < 16 ? (w[block + nibOff + t] & 0x0F) : (w[block + nibOff + t - 16] >> 4);
        if (qh != 0 && ((qh >> t) & 1) != 0) nib |= 16;
        int off = q == QuantDType.Q4_0 ? 8 : q == QuantDType.Q5_0 ? 16 : 0;
        return (nib - off) * d + m;
    }

    /// <summary>
    /// y[i,o] = Σ_k x[i,k] · w[o,k] for a [N, K] block-quantized matrix in VecDot layout.
    /// One thread per output element (idx = i·N + o), reduction over K blocks in the same order
    /// as the CPU scalar. Used for every block linear (M=m, K=In, N=Out) and the weight-tied
    /// LM head (M=m, K=Hidden, N=Vocab) with the embedding's raw bytes.
    /// </summary>
    public static void DequantMatmul(Index1D idx, ArrayView<float> y, ArrayView<float> x,
        ArrayView<byte> w, int K, int N, int nBlocks, QuantDType q)
    {
        int blockBytes = BlockSize(q);
        bool hasMin = q == QuantDType.Q4_1 || q == QuantDType.Q5_1;
        bool hasQh = q == QuantDType.Q5_0 || q == QuantDType.Q5_1;
        int nibOff = q == QuantDType.Q8_0 ? 0 : (q == QuantDType.Q4_0 ? 2 : q == QuantDType.Q4_1 ? 4 : q == QuantDType.Q5_0 ? 6 : 8);
        int minOff = q == QuantDType.Q4_1 || q == QuantDType.Q5_1 ? 2 : -1;
        int qhOff = q == QuantDType.Q5_0 ? 2 : q == QuantDType.Q5_1 ? 4 : -1;
        int i = idx / N, o = idx - i * N;
        int inRow = i * K;
        double acc = 0;
        if (q == QuantDType.BF16)
        {
            for (int b = 0; b < nBlocks; b++)
            {
                long bf16Block = (long)o * nBlocks * blockBytes + (long)b * blockBytes;
                int inBaseBf = b * QK;
                int endBf = inBaseBf + QK < K ? QK : K - inBaseBf;
                for (int t = 0; t < endBf; t++)
                    acc += (double)x[inRow + inBaseBf + t] * ReadBF16(w, bf16Block + t * 2);
            }
            y[idx] = (float)acc;
            return;
        }
        if (q == QuantDType.MXFP4)
        {
            for (int b = 0; b < nBlocks; b++)
            {
                long mxBlock = (long)o * nBlocks * blockBytes + (long)b * blockBytes;
                float d = ReadE8M0(w[mxBlock]);
                int inBaseMx = b * QK;
                int endMx = inBaseMx + QK < K ? QK : K - inBaseMx;
                for (int t = 0; t < endMx; t++)
                {
                    int nib = t < QK / 2
                        ? (w[mxBlock + 1 + t] & 0x0F)
                        : (w[mxBlock + 1 + t - QK / 2] >> 4);
                    acc += (double)x[inRow + inBaseMx + t] * (d * Mxfp4Value(nib));
                }
            }
            y[idx] = (float)acc;
            return;
        }
        if (q == QuantDType.F16)
        {
            for (int b = 0; b < nBlocks; b++)
            {
                long f16Block = (long)o * nBlocks * blockBytes + (long)b * blockBytes;
                int inBaseF16 = b * QK;
                int endF16 = inBaseF16 + QK < K ? QK : K - inBaseF16;
                for (int t = 0; t < endF16; t++)
                    acc += (double)x[inRow + inBaseF16 + t] * ReadHalf(w, f16Block + t * 2);
            }
            y[idx] = (float)acc;
            return;
        }
        for (int b = 0; b < nBlocks; b++)
        {
            long block = (long)o * nBlocks * blockBytes + (long)b * blockBytes;
            float d = ReadHalf(w, block);
            float m = hasMin ? ReadHalf(w, block + minOff) : 0f;
            int qh = hasQh ? ReadU32(w, block + qhOff) : 0;
            int inBase = b * QK;
            int end = inBase + QK < K ? QK : K - inBase;
            for (int t = 0; t < end; t++)
                acc += (double)x[inRow + inBase + t] * Decode(q, w, block, t, d, m, qh, nibOff);
        }
        y[idx] = (float)acc;
    }

    /// <summary>
    /// x[i,d] = dequant(embedding[ids[i]][d]) for a [V, K] block-quantized embedding table. The embedding
    /// row for token <c>ids[i]</c> is output column <c>ids[i]</c> of the same layout the LM head
    /// matmul consumes, so the block addressing is identical. One thread per (row, feature).
    /// </summary>
    public static void DequantGather(Index1D idx, ArrayView<float> x, ArrayView<byte> table,
        ArrayView<int> ids, int cols, int nBlocks, QuantDType q)
    {
        int blockBytes = BlockSize(q);
        bool hasMin = q == QuantDType.Q4_1 || q == QuantDType.Q5_1;
        bool hasQh = q == QuantDType.Q5_0 || q == QuantDType.Q5_1;
        int nibOff = q == QuantDType.Q8_0 ? 0 : (q == QuantDType.Q4_0 ? 2 : q == QuantDType.Q4_1 ? 4 : q == QuantDType.Q5_0 ? 6 : 8);
        int minOff = q == QuantDType.Q4_1 || q == QuantDType.Q5_1 ? 2 : -1;
        int qhOff = q == QuantDType.Q5_0 ? 2 : q == QuantDType.Q5_1 ? 4 : -1;
        int t = idx / cols, d = idx - t * cols;
        int token = ids[t];
        int b = d / QK;
        long block = (long)token * nBlocks * blockBytes + (long)b * blockBytes;
        int tq = d - b * QK;
        if (q == QuantDType.BF16)
        {
            x[idx] = ReadBF16(table, block + tq * 2);
            return;
        }
        if (q == QuantDType.MXFP4)
        {
            int nib = tq < QK / 2
                ? (table[block + 1 + tq] & 0x0F)
                : (table[block + 1 + tq - QK / 2] >> 4);
            x[idx] = ReadE8M0(table[block]) * Mxfp4Value(nib);
            return;
        }
        if (q == QuantDType.F16)
        {
            x[idx] = ReadHalf(table, block + tq * 2);
            return;
        }
        float scale = ReadHalf(table, block);
        float m = hasMin ? ReadHalf(table, block + minOff) : 0f;
        int qh = hasQh ? ReadU32(table, block + qhOff) : 0;
        x[idx] = Decode(q, table, block, tq, scale, m, qh, nibOff);
    }

    /// <summary>y[i,o] = Σ_k x[i,k]·wQ8[o,k]; see <see cref="DequantMatmul"/>.</summary>
    public static void Q8_0Matmul(Index1D idx, ArrayView<float> y, ArrayView<float> x,
        ArrayView<byte> w, int K, int N, int nBlocks)
        => DequantMatmul(idx, y, x, w, K, N, nBlocks, QuantDType.Q8_0);

    /// <summary>Gather over a Q8_0 embedding table; see <see cref="DequantGather"/>.</summary>
    public static void Q8_0Gather(Index1D idx, ArrayView<float> x, ArrayView<byte> table,
        ArrayView<int> ids, int cols, int nBlocks)
        => DequantGather(idx, x, table, ids, cols, nBlocks, QuantDType.Q8_0);

    /// <summary>Ternary base-3 digit extraction matching the CPU <c>TQ1_0_Digit</c>
    /// (the byte multiply wraps at 256 before the top-two-bit shift).</summary>
    private static int Tq1Digit(byte raw, int n)
    {
        int pow = n == 0 ? 1 : n == 1 ? 3 : n == 2 ? 9 : n == 3 ? 27 : 81;
        int q = (raw * pow) & 255;
        return (q * 3) >> 8;
    }

    /// <summary>Decodes one element <paramref name="pos"/> of a 1-bit/ternary block.
    /// Mirrors the CPU Decode*Block helpers exactly; <paramref name="grid"/> is the
    /// signed IQ1_S codebook (stored as raw bytes and reinterpreted with ToSByte).</summary>
    private static float OneBitValue(QuantDType q, ArrayView<byte> w, ArrayView<byte> grid,
        long block, int pos)
    {
        if (q == QuantDType.Q1_0)
        {
            float d = ReadHalf(w, block);
            byte qs = w[block + 2 + (pos >> 3)];
            return ((qs >> (pos & 7)) & 1) != 0 ? d : -d;
        }
        if (q == QuantDType.Q2_0)
        {
            float d = ReadHalf(w, block);
            byte qs = w[block + 2 + (pos >> 2)];
            int v = ((qs >> ((pos & 3) * 2)) & 3) - 1;
            return v * d;
        }
        if (q == QuantDType.TQ2_0)
        {
            float d = ReadHalf(w, block + 64);
            int j = (pos >> 7) << 5;
            int within = pos & 127;
            int l = within >> 5;
            int m = within & 31;
            byte qs = w[block + j + m];
            int v = ((qs >> (l * 2)) & 3) - 1;
            return v * d;
        }
        if (q == QuantDType.TQ1_0)
        {
            float d = ReadHalf(w, block + 52);
            if (pos < 160)
            {
                int n = pos >> 5;
                int m = pos & 31;
                return (Tq1Digit(w[block + m], n) - 1) * d;
            }
            if (pos < 240)
            {
                int p = pos - 160;
                int n = p >> 4;
                int m = p & 15;
                return (Tq1Digit(w[block + 32 + m], n) - 1) * d;
            }
            int p2 = pos - 240;
            int n2 = p2 >> 2;
            int j2 = p2 & 3;
            return (Tq1Digit(w[block + 48 + j2], n2) - 1) * d;
        }
        if (q == QuantDType.PTQ1_0)
        {
            float d = ReadHalf(w, block + 26);
            if (pos < 80)
            {
                int n = pos >> 4;
                int m = pos & 15;
                return (Tq1Digit(w[block + m], n) - 1) * d;
            }
            if (pos < 120)
            {
                int p = pos - 80;
                int n = p >> 3;
                int m = p & 7;
                return (Tq1Digit(w[block + 16 + m], n) - 1) * d;
            }
            int p2 = pos - 120;
            int n2 = p2 >> 1;
            int h = p2 & 1;
            return (Tq1Digit(w[block + 24 + h], n2) - 1) * d;
        }
        if (q == QuantDType.IQ1_S)
        {
            float d = ReadHalf(w, block);
            int g = pos >> 5;
            int within = pos & 31;
            int l = within >> 3;
            int j = within & 7;
            int qhWord = ReadU16(w, block + 34 + g * 2);
            float dl = d * (2 * ((qhWord >> 12) & 7) + 1);
            float delta = (qhWord & 0x8000) != 0 ? -0.125f : 0.125f;
            int gridIdx = w[block + 2 + g * 4 + l] | (((qhWord >> (3 * l)) & 7) << 8);
            return dl * (ToSByte(grid[gridIdx * 8 + j]) + delta);
        }
        // IQ1_M
        int ib = pos >> 5;
        int withinM = pos & 31;
        int lM = withinM >> 3;
        int jM = withinM & 7;
        int sc0 = ReadU16(w, block + 48);
        int sc1 = ReadU16(w, block + 50);
        int sc2 = ReadU16(w, block + 52);
        int sc3 = ReadU16(w, block + 54);
        int halfBits = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0)
            | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000);
        float dM = HalfFromBits((ushort)halfBits);
        int scWord = ReadU16(w, block + 48 + (ib / 2) * 2);
        int scaleShift = 6 * (ib & 1);
        float dl1 = dM * (2 * ((scWord >> scaleShift) & 7) + 1);
        float dl2 = dM * (2 * ((scWord >> (scaleShift + 3)) & 7) + 1);
        int qh0 = w[block + 32 + 2 * ib];
        int qh1 = w[block + 32 + 2 * ib + 1];
        int idx0 = w[block + 4 * ib + 0] | ((qh0 << 8) & 0x700);
        int idx1 = w[block + 4 * ib + 1] | ((qh0 << 4) & 0x700);
        int idx2 = w[block + 4 * ib + 2] | ((qh1 << 8) & 0x700);
        int idx3 = w[block + 4 * ib + 3] | ((qh1 << 4) & 0x700);
        float delta0 = (qh0 & 0x08) != 0 ? -0.125f : 0.125f;
        float delta1 = (qh0 & 0x80) != 0 ? -0.125f : 0.125f;
        float delta2 = (qh1 & 0x08) != 0 ? -0.125f : 0.125f;
        float delta3 = (qh1 & 0x80) != 0 ? -0.125f : 0.125f;
        int gidx = lM == 0 ? idx0 : lM == 1 ? idx1 : lM == 2 ? idx2 : idx3;
        float dd = lM == 0 ? delta0 : lM == 1 ? delta1 : lM == 2 ? delta2 : delta3;
        float sc = lM < 2 ? dl1 : dl2;
        return sc * (ToSByte(grid[gidx * 8 + jM]) + dd);
    }

    /// <summary>
    /// y[i,o] = sum_k x[i,k] * w_q[o,k] for a 1-bit/ternary matrix using the
    /// CPU scalar per-column block addressing: nBlocks = ceil(K / qk), and each
    /// output column's blocks are contiguous starting at o*nBlocks*blockBytes.
    /// Supports padded tail blocks so unaligned GGUF rows stay on the device.
    /// </summary>
    public static void DequantMatmul1Bit(Index1D idx, ArrayView<float> y, ArrayView<float> x,
        ArrayView<byte> w, ArrayView<byte> grid, int K, int N, int nBlocks, QuantDType q)
    {
        int i = idx / N, o = idx - i * N;
        int qk = QKOneBitDevice(q);
        int blockBytes = BlockSizeOneBit(q);
        int inRow = i * K;
        double acc = 0;
        for (int b = 0; b < nBlocks; b++)
        {
            long block = (long)o * nBlocks * blockBytes + (long)b * blockBytes;
            int inBase = b * qk;
            int end = inBase + qk < K ? qk : K - inBase;
            for (int t = 0; t < end; t++)
                acc += (double)(x[inRow + inBase + t] * OneBitValue(q, w, grid, block, t));
        }
        y[idx] = (float)acc;
    }

    /// <summary>x[i,d] = dequant(embedding[ids[i]][d]) for a 1-bit/ternary
    /// embedding table; row addressing matches <see cref="DequantMatmul1Bit"/>.</summary>
    public static void DequantGather1Bit(Index1D idx, ArrayView<float> x, ArrayView<byte> table,
        ArrayView<int> ids, ArrayView<byte> grid, int cols, int nBlocks, QuantDType q)
    {
        int t = idx / cols;
        int d = idx - t * cols;
        int token = ids[t];
        int qk = QKOneBitDevice(q);
        int blockBytes = BlockSizeOneBit(q);
        int b = d / qk;
        long block = (long)token * nBlocks * blockBytes + (long)b * blockBytes;
        int pos = d - b * qk;
        x[idx] = OneBitValue(q, table, grid, block, pos);
    }

    /// <summary>Block size for host-side guards of the K-quant super-block formats (throwing).</summary>
    internal static int BlockBytesK(QuantDType q)
    {
        return BaseK(q) switch
        {
            QuantDType.Q2_K => 84,
            QuantDType.Q3_K => 110,
            QuantDType.Q4_K => 144,
            QuantDType.Q5_K => 176,
            QuantDType.Q6_K => 210,
            QuantDType.Q8_K => 292,
            QuantDType.IQ4_XS => 136,
            QuantDType.IQ2_XXS => 66,
            QuantDType.IQ2_XS => 74,
            QuantDType.IQ3_XXS => 98,
            QuantDType.IQ2_S => 82,
            QuantDType.IQ3_S => 110,
            _ => throw new NotSupportedException($"GPU inference supports only Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K/IQ K-quantized weights, got {q}."),
        };
    }

    /// <summary>Throw-free <see cref="BlockBytesK"/> for device kernels (ILGPU rejects throw).</summary>
    private static int BlockSizeK(QuantDType q)
    {
        q = BaseK(q);
        if (q == QuantDType.Q2_K) return 84;
        if (q == QuantDType.Q3_K) return 110;
        if (q == QuantDType.Q4_K) return 144;
        if (q == QuantDType.Q5_K) return 176;
        if (q == QuantDType.Q6_K) return 210;
        if (q == QuantDType.Q8_K) return 292;
        if (q == QuantDType.IQ4_XS) return 136;
        if (q == QuantDType.IQ2_XXS) return 66;
        if (q == QuantDType.IQ2_XS) return 74;
        if (q == QuantDType.IQ3_XXS) return 98;
        if (q == QuantDType.IQ2_S) return 82;
        return 110;   // IQ3_S
    }

    /// <summary>Q8_K's block scale is a little-endian IEEE F32; widen it arithmetically because
    /// ILGPU device code has no bit-reinterpret intrinsic.</summary>
    private static float ReadFloat32(ArrayView<byte> w, long offset)
    {
        int bits = w[offset] | (w[offset + 1] << 8) | (w[offset + 2] << 16) | (w[offset + 3] << 24);
        int exp = (bits >> 23) & 0xFF;
        int mant = bits & 0x7FFFFF;
        float sign = bits < 0 ? -1f : 1f;
        if (exp == 0)
            return mant == 0 ? 0f : sign * ((float)mant / 8388608f) * 1.17549435e-38f;
        if (exp == 255)
            return 0f;   // real scales are finite; inf/NaN are not valid weights
        return sign * (1f + (float)mant / 8388608f) * XMath.Exp2(exp - 127);
    }

    /// <summary>The 16-entry IQ4_NL lattice indexed by an IQ4_XS nibble.</summary>
    private static float Iq4NlValue(int nib) => nib switch
    {
        0 => -127f, 1 => -104f, 2 => -83f, 3 => -65f,
        4 => -49f, 5 => -35f, 6 => -22f, 7 => -10f,
        8 => 1f, 9 => 13f, 10 => 25f, 11 => 38f,
        12 => 53f, 13 => 69f, 14 => 89f, _ => 113f,
    };

    /// <summary>The Q4_K/Q5_K six-bit scale and min of sub-block <paramref name="j"/> (0..7), packed
    /// across the 12 byte fields at scales + 0. Mirrors <c>GetScaleMinK4_*_Scalar</c>.</summary>
    private static int KScale(ArrayView<byte> w, long block, int j)
    {
        if (j < 4) return w[block + 4 + j] & 0x3F;
        return (w[block + 4 + j + 4] & 0x0F) | ((w[block + 4 + j - 4] >> 6) << 4);
    }

    private static int KMin(ArrayView<byte> w, long block, int j)
    {
        if (j < 4) return w[block + 4 + j + 4] & 0x3F;
        return (w[block + 4 + j + 4] >> 4) | ((w[block + 4 + j] >> 6) << 4);
    }

    /// <summary>The 16 Q3_K signed scale bytes and the 32-byte sign table of a super-block. The
    /// 12 scale bytes at +96 hold the 16 six-bit scales interleaved (llama's <c>get_scale_min_k8</c>);
    /// the byte-level unwinding below is algebraically identical to the CPU scalar's uint32 shuffle
    /// (<see cref="QuantizationKernels.VecDotQ3K_Scalar"/>) but reads only what one group needs.</summary>
    private static int K3Scale(ArrayView<byte> w, long block, int g)
    {
        int high, low;
        if (g < 4) { low = w[block + 96 + g] & 0x0F; high = w[block + 104 + g] & 0x03; }
        else if (g < 8) { low = w[block + 100 + g - 4] & 0x0F; high = (w[block + 104 + g - 4] >> 2) & 0x03; }
        else if (g < 12) { low = (w[block + 96 + g - 8] >> 4) & 0x0F; high = (w[block + 104 + g - 8] >> 4) & 0x03; }
        else { low = (w[block + 100 + g - 12] >> 4) & 0x0F; high = (w[block + 104 + g - 12] >> 6) & 0x03; }
        int sc8 = low | (high << 4);
        return (sc8 & 0x80) != 0 ? sc8 - 256 : sc8;     // signed byte
    }

    /// <summary>Dequantises K-quant element <paramref name="pos"/> (0..255) of the super-block at
    /// <paramref name="block"/>. One scalar reads exactly what the matching <c>VecDot*K_Scalar</c>
    /// computes for that element — scale batches read once per block by the CPU, per element here,
    /// which is byte-for-byte the same float arithmetic (products are F32, values int→float).</summary>
    private static float KValue(QuantDType q, ArrayView<byte> w, ArrayView<byte> grid,
        ArrayView<byte> signs, long block, int pos)
    {
        q = BaseK(q);
        if (q == QuantDType.Q2_K)
        {
            float dS = ReadHalf(w, block + 80);
            float mS = ReadHalf(w, block + 82);
            int g = pos >> 4;                                          // scales[16] pairs at block start
            int s0 = w[block + g] & 0x0F;
            int m0 = w[block + g] >> 4;
            int qsByte = (pos >> 7) * 32 + (pos & 31);
            int v = (w[block + 16 + qsByte] >> (((pos & 127) >> 5) << 1)) & 3;
            return (float)s0 * v * dS - (float)m0 * mS;
        }
        if (q == QuantDType.Q3_K)
        {
            float dAll = ReadHalf(w, block + 108);
            int g = pos >> 4;
            int sc = K3Scale(w, block, g) - 32;
            int qsByte = (pos >> 7) * 32 + (pos & 31);
            int s2 = (w[block + 32 + qsByte] >> (((pos & 127) >> 5) << 1)) & 3;
            int hBit = (w[block + (pos & 31)] >> (pos >> 5)) & 1;      // hmask[32] at block start
            int actual = s2 - (hBit == 0 ? 4 : 0);
            return dAll * sc * actual;
        }
        if (q == QuantDType.Q4_K)
        {
            float dS = ReadHalf(w, block);
            float mS = ReadHalf(w, block + 2);
            int j = pos >> 5;
            int s = KScale(w, block, j);
            int m = KMin(w, block, j);
            int qsByte = (pos >> 6) * 32 + (pos & 31);
            int v = (w[block + 16 + qsByte] >> (((pos & 63) >> 5) << 2)) & 0x0F;
            return (float)s * v * dS - (float)m * mS;
        }
        if (q == QuantDType.Q5_K)
        {
            float d = ReadHalf(w, block);
            float min = ReadHalf(w, block + 2);
            int j = pos >> 5;
            int sc = KScale(w, block, j);
            int mn = KMin(w, block, j);
            int idx32 = pos & 31, group64 = pos >> 6, half = (pos & 63) >> 5;
            int bitPos = group64 * 2 + half;
            int hAdd = (w[block + 16 + idx32] & (1 << bitPos)) != 0 ? 16 : 0;
            int q5 = half == 0
                ? (w[block + 48 + group64 * 32 + idx32] & 0x0F)
                : (w[block + 48 + group64 * 32 + idx32] >> 4);
            q5 |= hAdd;
            return (float)sc * q5 * d - (float)mn * min;
        }
        if (q == QuantDType.Q8_K)
            return ReadFloat32(w, block) * ToSByte(w[block + 4 + pos]);
        if (q == QuantDType.IQ4_XS)
        {
            float d = ReadHalf(w, block);
            ushort scalesH = (ushort)(w[block + 2] | (w[block + 3] << 8));
            int ib = pos >> 5;
            int ls = ((w[block + 4 + ib / 2] >> (4 * (ib % 2))) & 0x0F)
                | (((scalesH >> (2 * ib)) & 0x03) << 4);
            long qsBase = block + 8 + ib * 16;
            int j = pos & 31;
            int nib4 = j < 16 ? (w[qsBase + j] & 0x0F) : (w[qsBase + j - 16] >> 4);
            return d * (ls - 32) * Iq4NlValue(nib4);
        }
        if (q == QuantDType.IQ2_XXS)
        {
            float d = ReadHalf(w, block);
            int ib = pos >> 5, lg = (pos & 31) >> 3, j = pos & 7;
            uint word = (uint)ReadU32(w, block + 2 + ib * 8 + 4);
            float db = d * (0.5f + (word >> 28)) * 0.25f;
            int sg = signs[(int)((word >> (7 * lg)) & 127)];
            int offset = w[block + 2 + ib * 8 + lg] * 8;
            return db * grid[offset + j] * IQSign(sg, j);
        }
        if (q == QuantDType.IQ2_XS)
        {
            float d = ReadHalf(w, block);
            int ib = pos >> 5, lg = (pos & 31) >> 3, j = pos & 7;
            int entry = ReadU16(w, block + 2 + (ib * 4 + lg) * 2);
            int sg = signs[entry >> 9];
            int offset = (entry & 511) * 8;
            float db = lg < 2
                ? d * (0.5f + (w[block + 66 + ib] & 0x0F)) * 0.25f
                : d * (0.5f + (w[block + 66 + ib] >> 4)) * 0.25f;
            return db * grid[offset + j] * IQSign(sg, j);
        }
        if (q == QuantDType.IQ3_XXS)
        {
            float d = ReadHalf(w, block);
            int ib = pos >> 5, lg = (pos & 31) >> 3, j = pos & 7;
            uint word = (uint)ReadU32(w, block + 66 + ib * 4);
            float db = d * (0.5f + (word >> 28)) * 0.5f;
            int sg = signs[(int)((word >> (7 * lg)) & 127)];
            int g1 = w[block + 2 + ib * 8 + 2 * lg] * 4;
            int g2 = w[block + 2 + ib * 8 + 2 * lg + 1] * 4;
            return j < 4
                ? db * grid[g1 + j] * IQSign(sg, j)
                : db * grid[g2 + j - 4] * IQSign(sg, j);
        }
        if (q == QuantDType.IQ2_S)
        {
            float d = ReadHalf(w, block);
            int ib = pos >> 5, lg = (pos & 31) >> 3, j = pos & 7;
            int index = w[block + 2 + ib * 4 + lg]
                | ((w[block + 66 + ib] << (8 - 2 * lg)) & 0x300);
            int sg = w[block + 34 + ib * 4 + lg];
            float db = lg < 2
                ? d * (0.5f + (w[block + 74 + ib] & 0x0F)) * 0.25f
                : d * (0.5f + (w[block + 74 + ib] >> 4)) * 0.25f;
            return db * grid[index * 8 + j] * IQSign(sg, j);
        }
        if (q == QuantDType.IQ3_S)
        {
            float d = ReadHalf(w, block);
            int ib = pos >> 5, lg = (pos & 31) >> 3, j = pos & 7;
            byte scale = w[block + 106 + ib / 2];
            float db = d * (1 + 2 * ((ib % 2) == 0 ? (scale & 0x0F) : (scale >> 4)));
            int sg = w[block + 74 + ib * 4 + lg];
            int g1 = (w[block + 2 + ib * 8 + 2 * lg]
                | ((w[block + 66 + ib] << (8 - 2 * lg)) & 256)) * 4;
            int g2 = (w[block + 2 + ib * 8 + 2 * lg + 1]
                | ((w[block + 66 + ib] << (7 - 2 * lg)) & 256)) * 4;
            return j < 4
                ? db * grid[g1 + j] * IQSign(sg, j)
                : db * grid[g2 + j - 4] * IQSign(sg, j);
        }
        // Q6_K
        float dAll6 = ReadHalf(w, block + 208);
        int nOff = (pos >> 7) << 7;                                    // 0 or 128
        int l = pos & 31;
        int col = (pos - nOff) >> 5;                                   // 0..3
        int qlOff = nOff == 0 ? 0 : 64;
        int qhOff = nOff == 0 ? 0 : 32;
        int qlIdx = (col & 1) == 0 ? l : l + 32;
        int nib = (w[block + qlOff + qlIdx] >> ((col & 2) != 0 ? 4 : 0)) & 0x0F;
        int hi = (w[block + 128 + qhOff + l] >> (col << 1)) & 0x03;
        int qq = nib | (hi << 4);
        int scaleOff = 192 + (nOff == 0 ? 0 : 8) + (l >> 4) + (col << 1);
        int sc8 = ToSByte(w[block + scaleOff]);
        return dAll6 * sc8 * (qq - 32);
    }

    /// <summary>
    /// y[i,o] = Σ_k x[i,k]·wQK[o,k] for a [N, K] K-quant matrix. The K-quant raw buffer is one
    /// stream of 256-element super-blocks over the flattened [N, K] tensor (QK_K ≠ the small-quant
    /// 32), so column <paramref name="o"/> spans super-blocks starting at <c>o·K / QK_K</c>, and its
    /// elements are offset by <c>o·K % QK_K</c> within the first block. The per-block iteration below
    /// reproduces exactly the <c>startBlock</c>/<c>colBlockStart</c> addressing and accumulation order
    /// of the matching CPU <c>VecDot*K_Scalar</c> — including Q6_K's four-at-a-time add order and its
    /// partial-tail break — so the device result is bit-for-bit the oracle on identical raw bytes.
    /// Used for every K-quant block linear and the weight-tied LM head (raw = embedding, K = Hidden).
    /// </summary>
    public static void DequantMatmulK(Index1D idx, ArrayView<float> y, ArrayView<float> x,
        ArrayView<byte> w, ArrayView<byte> grid, ArrayView<byte> signs,
        int K, int N, int nBlocks, QuantDType q)
    {
        int i = idx / N, o = idx - i * N;
        int startBlock = (o * K) >> 8;
        int colBlockStart = o * K & 255;
        int inBase = i * K;
        double acc = 0;
        if (q == QuantDType.Q6_K || BaseK(q) == QuantDType.Q6_K)
        {
            for (int b = 0; b < nBlocks; b++)
            {
                long block = (startBlock + (long)b) * BlockSizeK(q);
                int curStart = b == 0 ? colBlockStart : 0;
                int blockEnd = K + colBlockStart - (b << 8);
                if (blockEnd > QK_K) blockEnd = QK_K;
                if (blockEnd <= curStart) continue;
                int bound = (b << 8) + blockEnd - colBlockStart;
                for (int nOff = curStart; nOff < blockEnd; nOff += 128)
                {
                    int halfRem = blockEnd - nOff;
                    if (halfRem > 128) halfRem = 128;
                    for (int l = 0; l < 32 && l < halfRem; l++)
                    {
                        int e1 = (b << 8) + nOff + l - colBlockStart;
                        if (e1 + 32 >= bound)
                        {
                            acc += (double)x[inBase + e1] * KValue(q, w, grid, signs, block, nOff + l);
                            break;
                        }
                        acc += (double)x[inBase + e1] * KValue(q, w, grid, signs, block, nOff + l);
                        acc += (double)x[inBase + e1 + 32] * KValue(q, w, grid, signs, block, nOff + l + 32);
                        acc += (double)x[inBase + e1 + 64] * KValue(q, w, grid, signs, block, nOff + l + 64);
                        acc += (double)x[inBase + e1 + 96] * KValue(q, w, grid, signs, block, nOff + l + 96);
                    }
                }
            }
        }
        else
        {
            for (int b = 0; b < nBlocks; b++)
            {
                long block = (startBlock + (long)b) * BlockSizeK(q);
                int curStart = b == 0 ? colBlockStart : 0;
                int blockEnd = K + colBlockStart - (b << 8);
                if (blockEnd > QK_K) blockEnd = QK_K;
                if (blockEnd <= curStart) continue;
                int inOfs = b << 8;
                for (int pos = curStart; pos < blockEnd; pos++)
                    acc += (double)x[inBase + inOfs + pos - colBlockStart] * KValue(q, w, grid, signs, block, pos);
            }
        }
        y[idx] = (float)acc;
    }

    /// <summary>
    /// x[i,d] = dequant(embedding[ids[i]][d]) from a [V, K] K-quant embedding table: the row for token
    /// <c>ids[i]</c> occupies the flattened stream positions <c>[ids[i]·K, (ids[i]+1)·K)</c>, the same
    /// column the LM head matmul reads. One thread per (row, feature).
    /// </summary>
    public static void DequantGatherK(Index1D idx, ArrayView<float> x, ArrayView<byte> table,
        ArrayView<int> ids, ArrayView<byte> grid, ArrayView<byte> signs, int cols, QuantDType q)
    {
        int t = idx / cols, d = idx - t * cols;
        long g = (long)ids[t] * cols + d;
        long block = (g >> 8) * BlockSizeK(q);
        int pos = (int)(g & 255);
        x[idx] = KValue(q, table, grid, signs, block, pos);
    }
}