using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace SharpMind.Core.Quantization;

/// <summary>
/// Sub-1-bit and small-block 1/2-bit formats:
/// Q1_0 (128-element sign blocks), Q2_0 (64-element 2-bit blocks),
/// IQ1_S / IQ1_M (importance grid codebooks), TQ1_0 / TQ2_0 (BitNet ternary),
/// and PTQ1_0 (group-128 ternary). Block layouts and packing follow the
/// canonical ggml definitions; the normal quantized-matmul path uses float
/// activations, so the SIMD kernels decode a block into a float scratch
/// buffer and run an AVX2 FMA/MUL+ADD dot product over it.
/// </summary>
public static partial class QuantizationKernels
{
    private const int Q1_0_QK = 128;
    private const int Q1_0_BlockBytes = 18;
    private const int Q2_0_QK = 64;
    private const int Q2_0_BlockBytes = 18;
    private const int IQ1_QK = 256;
    private const int IQ1_S_BlockBytes = 50;
    private const int IQ1_M_BlockBytes = 56;
    private const int TQ1_QK = 256;
    private const int TQ1_0_BlockBytes = 54;
    private const int TQ2_0_BlockBytes = 66;
    private const int PTQ1_QK = 128;
    private const int PTQ1_0_BlockBytes = 28;

    private static readonly byte[] s_tqPow3 = [1, 3, 9, 27, 81];
    private static readonly float[] s_q1_0Lut = CreateQ1_0Lut();
    private static readonly float[] s_q2_0Lut = CreateQ2_0Lut();

    private static float[] CreateQ1_0Lut()
    {
        var lut = new float[256 * 8];
        for (int b = 0; b < 256; b++)
            for (int j = 0; j < 8; j++)
                lut[b * 8 + j] = ((b >> j) & 1) != 0 ? 1f : -1f;
        return lut;
    }

    private static float[] CreateQ2_0Lut()
    {
        var lut = new float[256 * 4];
        for (int b = 0; b < 256; b++)
            for (int j = 0; j < 4; j++)
                lut[b * 4 + j] = ((b >> (2 * j)) & 3) - 1;
        return lut;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte TQ1_0_Digit(byte raw, int n)
    {
        // ggml quantises base-3 digits through an 8-bit wrap (byte * pow3[n]),
        // then extracts the top two bits of (q * 3); match that exactly.
        byte q = (byte)(raw * s_tqPow3[n]);
        return (byte)((q * 3) >> 8);
    }

    private static unsafe void DecodeQ1_0Block(byte* block, float* dst)
    {
        float d = HalfToFloat_Scalar(*(ushort*)block);
        byte* qs = block + 2;
        for (int i = 0; i < Q1_0_QK; i++)
            dst[i] = ((qs[i >> 3] >> (i & 7)) & 1) != 0 ? d : -d;
    }

    private static unsafe void DecodeQ2_0Block(byte* block, float* dst)
    {
        float d = HalfToFloat_Scalar(*(ushort*)block);
        byte* qs = block + 2;
        for (int i = 0; i < Q2_0_QK; i++)
            dst[i] = (((qs[i >> 2] >> ((i & 3) * 2)) & 3) - 1) * d;
    }

    private static unsafe void DecodeTQ1_0Block(byte* block, float* dst)
    {
        float d = HalfToFloat_Scalar(*(ushort*)(block + 52));
        byte* qs = block;
        byte* qh = block + 48;
        int o = 0;
        for (int n = 0; n < 5; n++)
            for (int m = 0; m < 32; m++)
                dst[o++] = (TQ1_0_Digit(qs[m], n) - 1) * d;
        for (int n = 0; n < 5; n++)
            for (int m = 0; m < 16; m++)
                dst[o++] = (TQ1_0_Digit(qs[32 + m], n) - 1) * d;
        for (int n = 0; n < 4; n++)
            for (int j = 0; j < 4; j++)
                dst[o++] = (TQ1_0_Digit(qh[j], n) - 1) * d;
    }

    private static unsafe void DecodeTQ2_0Block(byte* block, float* dst)
    {
        float d = HalfToFloat_Scalar(*(ushort*)(block + 64));
        byte* qs = block;
        int o = 0;
        for (int j = 0; j < 64; j += 32)
            for (int l = 0; l < 4; l++)
                for (int m = 0; m < 32; m++)
                    dst[o++] = (((qs[j + m] >> (l * 2)) & 3) - 1) * d;
    }

    private static unsafe void DecodePTQ1_0Block(byte* block, float* dst)
    {
        float d = HalfToFloat_Scalar(*(ushort*)(block + 26));
        byte* qs = block;
        byte* qh = block + 24;
        int o = 0;
        for (int n = 0; n < 5; n++)
            for (int m = 0; m < 16; m++)
                dst[o++] = (TQ1_0_Digit(qs[m], n) - 1) * d;
        for (int n = 0; n < 5; n++)
            for (int m = 0; m < 8; m++)
                dst[o++] = (TQ1_0_Digit(qs[16 + m], n) - 1) * d;
        for (int n = 0; n < 4; n++)
            for (int h = 0; h < 2; h++)
                dst[o++] = (TQ1_0_Digit(qh[h], n) - 1) * d;
    }

    private static unsafe void DecodeIQ1_SBlock(byte* block, float* dst, sbyte* grid)
    {
        float d = HalfToFloat_Scalar(*(ushort*)block);
        byte* qs = block + 2;
        int o = 0;
        for (int g = 0; g < 8; g++)
        {
            ushort qhWord = Unsafe.ReadUnaligned<ushort>(block + 34 + g * 2);
            float dl = d * (2 * ((qhWord >> 12) & 7) + 1);
            float delta = (qhWord & 0x8000) != 0 ? -0.125f : 0.125f;
            for (int l = 0; l < 4; l++)
            {
                int gridIdx = qs[g * 4 + l] | (((qhWord >> (3 * l)) & 7) << 8);
                int gridOff = gridIdx * 8;
                for (int j = 0; j < 8; j++)
                    dst[o++] = dl * (grid[gridOff + j] + delta);
            }
        }
    }

    private static unsafe void DecodeIQ1_MBlock(byte* block, float* dst, sbyte* grid)
    {
        byte* qs = block;
        byte* qh = block + 32;
        byte* sc = block + 48;
        ushort sc0 = Unsafe.ReadUnaligned<ushort>(sc + 0);
        ushort sc1 = Unsafe.ReadUnaligned<ushort>(sc + 2);
        ushort sc2 = Unsafe.ReadUnaligned<ushort>(sc + 4);
        ushort sc3 = Unsafe.ReadUnaligned<ushort>(sc + 6);
        ushort halfBits = (ushort)((sc0 >> 12) | ((sc1 >> 8) & 0x00F0) |
                                   ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000));
        float d = HalfToFloat_Scalar(halfBits);
        int o = 0;
        for (int ib = 0; ib < 8; ib++)
        {
            ushort scWord = Unsafe.ReadUnaligned<ushort>(sc + (ib / 2) * 2);
            int scaleShift = 6 * (ib & 1);
            float dl1 = d * (2 * ((scWord >> (scaleShift + 0)) & 7) + 1);
            float dl2 = d * (2 * ((scWord >> (scaleShift + 3)) & 7) + 1);
            byte qh0 = qh[2 * ib];
            byte qh1 = qh[2 * ib + 1];
            int idx0 = qs[4 * ib + 0] | ((qh0 << 8) & 0x700);
            int idx1 = qs[4 * ib + 1] | ((qh0 << 4) & 0x700);
            int idx2 = qs[4 * ib + 2] | ((qh1 << 8) & 0x700);
            int idx3 = qs[4 * ib + 3] | ((qh1 << 4) & 0x700);
            float delta0 = (qh0 & 0x08) != 0 ? -0.125f : 0.125f;
            float delta1 = (qh0 & 0x80) != 0 ? -0.125f : 0.125f;
            float delta2 = (qh1 & 0x08) != 0 ? -0.125f : 0.125f;
            float delta3 = (qh1 & 0x80) != 0 ? -0.125f : 0.125f;
            for (int l = 0; l < 4; l++)
            {
                int gridIdx = l switch { 0 => idx0, 1 => idx1, 2 => idx2, _ => idx3 };
                float delta = l switch { 0 => delta0, 1 => delta1, 2 => delta2, _ => delta3 };
                float scale = l < 2 ? dl1 : dl2;
                int gridOff = gridIdx * 8;
                for (int j = 0; j < 8; j++)
                    dst[o++] = scale * (grid[gridOff + j] + delta);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe float DotFloatBlock_AVX2(float* input, float* weights, int count)
    {
        var acc0 = Vector256<float>.Zero;
        var acc1 = Vector256<float>.Zero;
        int i = 0;
        for (; i <= count - 16; i += 16)
        {
            acc0 = Avx.Add(acc0, Avx.Multiply(Vector256.LoadUnsafe(ref input[i]), Vector256.LoadUnsafe(ref weights[i])));
            acc1 = Avx.Add(acc1, Avx.Multiply(Vector256.LoadUnsafe(ref input[i + 8]), Vector256.LoadUnsafe(ref weights[i + 8])));
        }
        for (; i <= count - 8; i += 8)
            acc0 = Avx.Add(acc0, Avx.Multiply(Vector256.LoadUnsafe(ref input[i]), Vector256.LoadUnsafe(ref weights[i])));
        float sum = MathHelpers.HSum256_Avx(Avx.Add(acc0, acc1));
        for (; i < count; i++)
            sum += input[i] * weights[i];
        return sum;
    }

    private static unsafe float VecDotDecoded_Scalar(float* input, float* weights, int count)
    {
        double sum = 0;
        for (int i = 0; i < count; i++)
            sum += input[i] * weights[i];
        return (float)sum;
    }

    // ===== Q1_0 =====

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotQ1_0_Scalar(float* input, byte* rawWeights, int col, int inFeatures)
    {
        int nBlocks = (inFeatures + Q1_0_QK - 1) / Q1_0_QK;
        float* w = stackalloc float[Q1_0_QK];
        double sum = 0;
        for (int b = 0; b < nBlocks; b++)
        {
            byte* block = rawWeights + (long)col * nBlocks * Q1_0_BlockBytes + b * Q1_0_BlockBytes;
            DecodeQ1_0Block(block, w);
            int blockEnd = Math.Min(Q1_0_QK, inFeatures - b * Q1_0_QK);
            sum += VecDotDecoded_Scalar(input + b * Q1_0_QK, w, blockEnd);
        }
        return (float)sum;
    }

    public static unsafe float VecDotQ1_0_AVX2(float* input, byte* rawWeights, int col, int inFeatures)
    {
        int nBlocks = (inFeatures + Q1_0_QK - 1) / Q1_0_QK;
        double sum = 0;
        fixed (float* lut = s_q1_0Lut)
        {
            for (int b = 0; b < nBlocks; b++)
            {
                byte* block = rawWeights + (long)col * nBlocks * Q1_0_BlockBytes + b * Q1_0_BlockBytes;
                float* pIn = input + b * Q1_0_QK;
                int blockEnd = Math.Min(Q1_0_QK, inFeatures - b * Q1_0_QK);
                float d = HalfToFloat_Scalar(*(ushort*)block);
                byte* qs = block + 2;
                int fullBytes = blockEnd >> 3;
                var acc0 = Vector256<float>.Zero;
                var acc1 = Vector256<float>.Zero;
                int bi = 0;
                for (; bi + 1 < fullBytes; bi += 2)
                {
                    acc0 = Avx.Add(acc0, Avx.Multiply(Vector256.Load(lut + qs[bi] * 8), Vector256.LoadUnsafe(ref pIn[bi * 8])));
                    acc1 = Avx.Add(acc1, Avx.Multiply(Vector256.Load(lut + qs[bi + 1] * 8), Vector256.LoadUnsafe(ref pIn[(bi + 1) * 8])));
                }
                if (bi < fullBytes)
                {
                    acc0 = Avx.Add(acc0, Avx.Multiply(Vector256.Load(lut + qs[bi] * 8), Vector256.LoadUnsafe(ref pIn[bi * 8])));
                }
                float blockSum = MathHelpers.HSum256_Avx(Avx.Add(acc0, acc1));
                for (int i = fullBytes * 8; i < blockEnd; i++)
                {
                    int bit = (qs[i >> 3] >> (i & 7)) & 1;
                    blockSum += input[b * Q1_0_QK + i] * (bit != 0 ? 1f : -1f);
                }
                sum += d * blockSum;
            }
        }
        return (float)sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotQ1_0_FMA(float* input, byte* rawWeights, int col, int inFeatures)
        => VecDotQ1_0_AVX2(input, rawWeights, col, inFeatures);

    public static unsafe void QuantizedMatMulQ1_0_Serial_Scalar(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotQ1_0_Scalar, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulQ1_0_Parallel_Scalar(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotQ1_0_Scalar, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulQ1_0_Serial_AVX2(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotQ1_0_AVX2, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulQ1_0_Parallel_AVX2(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotQ1_0_AVX2, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulQ1_0_Serial_FMA(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotQ1_0_FMA, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulQ1_0_Parallel_FMA(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotQ1_0_FMA, input, rawWeights, output, M, K, N);

    public static void ReadQ1_0_Scalar(BinaryReader reader, Span<float> data, int n)
    {
        int nBlocks = (n + Q1_0_QK - 1) / Q1_0_QK;
        Span<byte> buf = stackalloc byte[Q1_0_BlockBytes];
        Span<float> tmp = stackalloc float[Q1_0_QK];
        for (int b = 0; b < nBlocks; b++)
        {
            int blockStart = b * Q1_0_QK;
            reader.Read(buf);
            unsafe
            {
                fixed (byte* pBuf = buf)
                fixed (float* pTmp = tmp)
                    DecodeQ1_0Block(pBuf, pTmp);
            }
            int valid = Math.Min(Q1_0_QK, n - blockStart);
            tmp[..valid].CopyTo(data.Slice(blockStart, valid));
        }
    }

    // ===== Q2_0 =====

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotQ2_0_Scalar(float* input, byte* rawWeights, int col, int inFeatures)
    {
        int nBlocks = (inFeatures + Q2_0_QK - 1) / Q2_0_QK;
        float* w = stackalloc float[Q2_0_QK];
        double sum = 0;
        for (int b = 0; b < nBlocks; b++)
        {
            byte* block = rawWeights + (long)col * nBlocks * Q2_0_BlockBytes + b * Q2_0_BlockBytes;
            DecodeQ2_0Block(block, w);
            int blockEnd = Math.Min(Q2_0_QK, inFeatures - b * Q2_0_QK);
            sum += VecDotDecoded_Scalar(input + b * Q2_0_QK, w, blockEnd);
        }
        return (float)sum;
    }

    public static unsafe float VecDotQ2_0_AVX2(float* input, byte* rawWeights, int col, int inFeatures)
    {
        int nBlocks = (inFeatures + Q2_0_QK - 1) / Q2_0_QK;
        double sum = 0;
        fixed (float* lut = s_q2_0Lut)
        {
            for (int b = 0; b < nBlocks; b++)
            {
                byte* block = rawWeights + (long)col * nBlocks * Q2_0_BlockBytes + b * Q2_0_BlockBytes;
                float* pIn = input + b * Q2_0_QK;
                int blockEnd = Math.Min(Q2_0_QK, inFeatures - b * Q2_0_QK);
                float d = HalfToFloat_Scalar(*(ushort*)block);
                byte* qs = block + 2;
                int fullBytes = blockEnd >> 2;
                var acc0 = Vector256<float>.Zero;
                int bi = 0;
                for (; bi + 1 < fullBytes; bi += 2)
                {
                    var w0 = Vector128.Load(lut + qs[bi] * 4);
                    var w1 = Vector128.Load(lut + qs[bi + 1] * 4);
                    acc0 = Avx.Add(acc0, Avx.Multiply(Vector256.Create(w0, w1), Vector256.LoadUnsafe(ref pIn[bi * 4])));
                }
                float blockSum = MathHelpers.HSum256_Avx(acc0);
                for (int i = bi * 4; i < blockEnd; i++)
                {
                    int q = (qs[i >> 2] >> ((i & 3) * 2)) & 3;
                    blockSum += pIn[i] * (q - 1);
                }
                sum += d * blockSum;
            }
        }
        return (float)sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotQ2_0_FMA(float* input, byte* rawWeights, int col, int inFeatures)
        => VecDotQ2_0_AVX2(input, rawWeights, col, inFeatures);

    public static unsafe void QuantizedMatMulQ2_0_Serial_Scalar(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotQ2_0_Scalar, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulQ2_0_Parallel_Scalar(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotQ2_0_Scalar, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulQ2_0_Serial_AVX2(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotQ2_0_AVX2, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulQ2_0_Parallel_AVX2(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotQ2_0_AVX2, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulQ2_0_Serial_FMA(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotQ2_0_FMA, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulQ2_0_Parallel_FMA(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotQ2_0_FMA, input, rawWeights, output, M, K, N);

    public static void ReadQ2_0_Scalar(BinaryReader reader, Span<float> data, int n)
    {
        int nBlocks = (n + Q2_0_QK - 1) / Q2_0_QK;
        Span<byte> buf = stackalloc byte[Q2_0_BlockBytes];
        Span<float> tmp = stackalloc float[Q2_0_QK];
        for (int b = 0; b < nBlocks; b++)
        {
            int blockStart = b * Q2_0_QK;
            reader.Read(buf);
            unsafe
            {
                fixed (byte* pBuf = buf)
                fixed (float* pTmp = tmp)
                    DecodeQ2_0Block(pBuf, pTmp);
            }
            int valid = Math.Min(Q2_0_QK, n - blockStart);
            tmp[..valid].CopyTo(data.Slice(blockStart, valid));
        }
    }

    // ===== TQ2_0 =====

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotTQ2_0_Scalar(float* input, byte* rawWeights, int col, int inFeatures)
    {
        int nBlocks = (inFeatures + TQ1_QK - 1) / TQ1_QK;
        float* w = stackalloc float[TQ1_QK];
        double sum = 0;
        for (int b = 0; b < nBlocks; b++)
        {
            byte* block = rawWeights + (long)col * nBlocks * TQ2_0_BlockBytes + b * TQ2_0_BlockBytes;
            DecodeTQ2_0Block(block, w);
            int blockEnd = Math.Min(TQ1_QK, inFeatures - b * TQ1_QK);
            sum += VecDotDecoded_Scalar(input + b * TQ1_QK, w, blockEnd);
        }
        return (float)sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotTQ2_0_AVX2(float* input, byte* rawWeights, int col, int inFeatures)
    {
        int nBlocks = (inFeatures + TQ1_QK - 1) / TQ1_QK;
        float* w = stackalloc float[TQ1_QK];
        double sum = 0;
        for (int b = 0; b < nBlocks; b++)
        {
            byte* block = rawWeights + (long)col * nBlocks * TQ2_0_BlockBytes + b * TQ2_0_BlockBytes;
            DecodeTQ2_0Block(block, w);
            int blockEnd = Math.Min(TQ1_QK, inFeatures - b * TQ1_QK);
            sum += DotFloatBlock_AVX2(input + b * TQ1_QK, w, blockEnd);
        }
        return (float)sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotTQ2_0_FMA(float* input, byte* rawWeights, int col, int inFeatures)
        => VecDotTQ2_0_AVX2(input, rawWeights, col, inFeatures);

    public static unsafe void QuantizedMatMulTQ2_0_Serial_Scalar(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotTQ2_0_Scalar, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulTQ2_0_Parallel_Scalar(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotTQ2_0_Scalar, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulTQ2_0_Serial_AVX2(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotTQ2_0_AVX2, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulTQ2_0_Parallel_AVX2(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotTQ2_0_AVX2, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulTQ2_0_Serial_FMA(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotTQ2_0_FMA, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulTQ2_0_Parallel_FMA(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotTQ2_0_FMA, input, rawWeights, output, M, K, N);

    public static void ReadTQ2_0_Scalar(BinaryReader reader, Span<float> data, int n)
    {
        int nBlocks = (n + TQ1_QK - 1) / TQ1_QK;
        Span<byte> buf = stackalloc byte[TQ2_0_BlockBytes];
        Span<float> tmp = stackalloc float[TQ1_QK];
        for (int b = 0; b < nBlocks; b++)
        {
            int blockStart = b * TQ1_QK;
            reader.Read(buf);
            unsafe
            {
                fixed (byte* pBuf = buf)
                fixed (float* pTmp = tmp)
                    DecodeTQ2_0Block(pBuf, pTmp);
            }
            int valid = Math.Min(TQ1_QK, n - blockStart);
            tmp[..valid].CopyTo(data.Slice(blockStart, valid));
        }
    }

    // ===== TQ1_0 =====

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotTQ1_0_Scalar(float* input, byte* rawWeights, int col, int inFeatures)
    {
        int nBlocks = (inFeatures + TQ1_QK - 1) / TQ1_QK;
        float* w = stackalloc float[TQ1_QK];
        double sum = 0;
        for (int b = 0; b < nBlocks; b++)
        {
            byte* block = rawWeights + (long)col * nBlocks * TQ1_0_BlockBytes + b * TQ1_0_BlockBytes;
            DecodeTQ1_0Block(block, w);
            int blockEnd = Math.Min(TQ1_QK, inFeatures - b * TQ1_QK);
            sum += VecDotDecoded_Scalar(input + b * TQ1_QK, w, blockEnd);
        }
        return (float)sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotTQ1_0_AVX2(float* input, byte* rawWeights, int col, int inFeatures)
    {
        int nBlocks = (inFeatures + TQ1_QK - 1) / TQ1_QK;
        float* w = stackalloc float[TQ1_QK];
        double sum = 0;
        for (int b = 0; b < nBlocks; b++)
        {
            byte* block = rawWeights + (long)col * nBlocks * TQ1_0_BlockBytes + b * TQ1_0_BlockBytes;
            DecodeTQ1_0Block(block, w);
            int blockEnd = Math.Min(TQ1_QK, inFeatures - b * TQ1_QK);
            sum += DotFloatBlock_AVX2(input + b * TQ1_QK, w, blockEnd);
        }
        return (float)sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotTQ1_0_FMA(float* input, byte* rawWeights, int col, int inFeatures)
        => VecDotTQ1_0_AVX2(input, rawWeights, col, inFeatures);

    public static unsafe void QuantizedMatMulTQ1_0_Serial_Scalar(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotTQ1_0_Scalar, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulTQ1_0_Parallel_Scalar(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotTQ1_0_Scalar, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulTQ1_0_Serial_AVX2(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotTQ1_0_AVX2, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulTQ1_0_Parallel_AVX2(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotTQ1_0_AVX2, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulTQ1_0_Serial_FMA(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotTQ1_0_FMA, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulTQ1_0_Parallel_FMA(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotTQ1_0_FMA, input, rawWeights, output, M, K, N);

    public static void ReadTQ1_0_Scalar(BinaryReader reader, Span<float> data, int n)
    {
        int nBlocks = (n + TQ1_QK - 1) / TQ1_QK;
        Span<byte> buf = stackalloc byte[TQ1_0_BlockBytes];
        Span<float> tmp = stackalloc float[TQ1_QK];
        for (int b = 0; b < nBlocks; b++)
        {
            int blockStart = b * TQ1_QK;
            reader.Read(buf);
            unsafe
            {
                fixed (byte* pBuf = buf)
                fixed (float* pTmp = tmp)
                    DecodeTQ1_0Block(pBuf, pTmp);
            }
            int valid = Math.Min(TQ1_QK, n - blockStart);
            tmp[..valid].CopyTo(data.Slice(blockStart, valid));
        }
    }

    // ===== PTQ1_0 =====

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotPTQ1_0_Scalar(float* input, byte* rawWeights, int col, int inFeatures)
    {
        int nBlocks = (inFeatures + PTQ1_QK - 1) / PTQ1_QK;
        float* w = stackalloc float[PTQ1_QK];
        double sum = 0;
        for (int b = 0; b < nBlocks; b++)
        {
            byte* block = rawWeights + (long)col * nBlocks * PTQ1_0_BlockBytes + b * PTQ1_0_BlockBytes;
            DecodePTQ1_0Block(block, w);
            int blockEnd = Math.Min(PTQ1_QK, inFeatures - b * PTQ1_QK);
            sum += VecDotDecoded_Scalar(input + b * PTQ1_QK, w, blockEnd);
        }
        return (float)sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotPTQ1_0_AVX2(float* input, byte* rawWeights, int col, int inFeatures)
    {
        int nBlocks = (inFeatures + PTQ1_QK - 1) / PTQ1_QK;
        float* w = stackalloc float[PTQ1_QK];
        double sum = 0;
        for (int b = 0; b < nBlocks; b++)
        {
            byte* block = rawWeights + (long)col * nBlocks * PTQ1_0_BlockBytes + b * PTQ1_0_BlockBytes;
            DecodePTQ1_0Block(block, w);
            int blockEnd = Math.Min(PTQ1_QK, inFeatures - b * PTQ1_QK);
            sum += DotFloatBlock_AVX2(input + b * PTQ1_QK, w, blockEnd);
        }
        return (float)sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotPTQ1_0_FMA(float* input, byte* rawWeights, int col, int inFeatures)
        => VecDotPTQ1_0_AVX2(input, rawWeights, col, inFeatures);

    public static unsafe void QuantizedMatMulPTQ1_0_Serial_Scalar(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotPTQ1_0_Scalar, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulPTQ1_0_Parallel_Scalar(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotPTQ1_0_Scalar, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulPTQ1_0_Serial_AVX2(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotPTQ1_0_AVX2, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulPTQ1_0_Parallel_AVX2(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotPTQ1_0_AVX2, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulPTQ1_0_Serial_FMA(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotPTQ1_0_FMA, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulPTQ1_0_Parallel_FMA(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotPTQ1_0_FMA, input, rawWeights, output, M, K, N);

    public static void ReadPTQ1_0_Scalar(BinaryReader reader, Span<float> data, int n)
    {
        int nBlocks = (n + PTQ1_QK - 1) / PTQ1_QK;
        Span<byte> buf = stackalloc byte[PTQ1_0_BlockBytes];
        Span<float> tmp = stackalloc float[PTQ1_QK];
        for (int b = 0; b < nBlocks; b++)
        {
            int blockStart = b * PTQ1_QK;
            reader.Read(buf);
            unsafe
            {
                fixed (byte* pBuf = buf)
                fixed (float* pTmp = tmp)
                    DecodePTQ1_0Block(pBuf, pTmp);
            }
            int valid = Math.Min(PTQ1_QK, n - blockStart);
            tmp[..valid].CopyTo(data.Slice(blockStart, valid));
        }
    }

    // ===== IQ1_S =====

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotIQ1_S_Scalar(float* input, byte* rawWeights, int col, int inFeatures)
    {
        int nBlocks = (inFeatures + IQ1_QK - 1) / IQ1_QK;
        float* w = stackalloc float[IQ1_QK];
        double sum = 0;
        fixed (sbyte* grid = QuantizationGrids.IQ1S_Grid)
        {
            for (int b = 0; b < nBlocks; b++)
            {
                byte* block = rawWeights + (long)col * nBlocks * IQ1_S_BlockBytes + b * IQ1_S_BlockBytes;
                DecodeIQ1_SBlock(block, w, grid);
                int blockEnd = Math.Min(IQ1_QK, inFeatures - b * IQ1_QK);
                sum += VecDotDecoded_Scalar(input + b * IQ1_QK, w, blockEnd);
            }
        }
        return (float)sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotIQ1_S_AVX2(float* input, byte* rawWeights, int col, int inFeatures)
    {
        int nBlocks = (inFeatures + IQ1_QK - 1) / IQ1_QK;
        float* w = stackalloc float[IQ1_QK];
        double sum = 0;
        fixed (sbyte* grid = QuantizationGrids.IQ1S_Grid)
        {
            for (int b = 0; b < nBlocks; b++)
            {
                byte* block = rawWeights + (long)col * nBlocks * IQ1_S_BlockBytes + b * IQ1_S_BlockBytes;
                DecodeIQ1_SBlock(block, w, grid);
                int blockEnd = Math.Min(IQ1_QK, inFeatures - b * IQ1_QK);
                sum += DotFloatBlock_AVX2(input + b * IQ1_QK, w, blockEnd);
            }
        }
        return (float)sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotIQ1_S_FMA(float* input, byte* rawWeights, int col, int inFeatures)
        => VecDotIQ1_S_AVX2(input, rawWeights, col, inFeatures);

    public static unsafe void QuantizedMatMulIQ1_S_Serial_Scalar(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotIQ1_S_Scalar, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulIQ1_S_Parallel_Scalar(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotIQ1_S_Scalar, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulIQ1_S_Serial_AVX2(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotIQ1_S_AVX2, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulIQ1_S_Parallel_AVX2(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotIQ1_S_AVX2, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulIQ1_S_Serial_FMA(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotIQ1_S_FMA, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulIQ1_S_Parallel_FMA(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotIQ1_S_FMA, input, rawWeights, output, M, K, N);

    public static unsafe void ReadIQ1_S_Scalar(BinaryReader reader, Span<float> data, int n)
    {
        int nBlocks = (n + IQ1_QK - 1) / IQ1_QK;
        Span<byte> buf = stackalloc byte[IQ1_S_BlockBytes];
        Span<float> tmp = stackalloc float[IQ1_QK];
        fixed (sbyte* grid = QuantizationGrids.IQ1S_Grid)
        {
            for (int b = 0; b < nBlocks; b++)
            {
                int blockStart = b * IQ1_QK;
                reader.Read(buf);
                unsafe
                {
                    fixed (byte* pBuf = buf)
                    fixed (float* pTmp = tmp)
                        DecodeIQ1_SBlock(pBuf, pTmp, grid);
                }
                int valid = Math.Min(IQ1_QK, n - blockStart);
                tmp[..valid].CopyTo(data.Slice(blockStart, valid));
            }
        }
    }

    // ===== IQ1_M =====

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotIQ1_M_Scalar(float* input, byte* rawWeights, int col, int inFeatures)
    {
        int nBlocks = (inFeatures + IQ1_QK - 1) / IQ1_QK;
        float* w = stackalloc float[IQ1_QK];
        double sum = 0;
        fixed (sbyte* grid = QuantizationGrids.IQ1S_Grid)
        {
            for (int b = 0; b < nBlocks; b++)
            {
                byte* block = rawWeights + (long)col * nBlocks * IQ1_M_BlockBytes + b * IQ1_M_BlockBytes;
                DecodeIQ1_MBlock(block, w, grid);
                int blockEnd = Math.Min(IQ1_QK, inFeatures - b * IQ1_QK);
                sum += VecDotDecoded_Scalar(input + b * IQ1_QK, w, blockEnd);
            }
        }
        return (float)sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotIQ1_M_AVX2(float* input, byte* rawWeights, int col, int inFeatures)
    {
        int nBlocks = (inFeatures + IQ1_QK - 1) / IQ1_QK;
        float* w = stackalloc float[IQ1_QK];
        double sum = 0;
        fixed (sbyte* grid = QuantizationGrids.IQ1S_Grid)
        {
            for (int b = 0; b < nBlocks; b++)
            {
                byte* block = rawWeights + (long)col * nBlocks * IQ1_M_BlockBytes + b * IQ1_M_BlockBytes;
                DecodeIQ1_MBlock(block, w, grid);
                int blockEnd = Math.Min(IQ1_QK, inFeatures - b * IQ1_QK);
                sum += DotFloatBlock_AVX2(input + b * IQ1_QK, w, blockEnd);
            }
        }
        return (float)sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe float VecDotIQ1_M_FMA(float* input, byte* rawWeights, int col, int inFeatures)
        => VecDotIQ1_M_AVX2(input, rawWeights, col, inFeatures);

    public static unsafe void QuantizedMatMulIQ1_M_Serial_Scalar(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotIQ1_M_Scalar, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulIQ1_M_Parallel_Scalar(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotIQ1_M_Scalar, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulIQ1_M_Serial_AVX2(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotIQ1_M_AVX2, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulIQ1_M_Parallel_AVX2(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotIQ1_M_AVX2, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulIQ1_M_Serial_FMA(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Serial_Wrapper(VecDotIQ1_M_FMA, input, rawWeights, output, M, K, N);
    public static unsafe void QuantizedMatMulIQ1_M_Parallel_FMA(float* input, byte* rawWeights, float* output, int M, int K, int N)
        => QuantizedMatMul_Parallel_Wrapper(VecDotIQ1_M_FMA, input, rawWeights, output, M, K, N);

    public static unsafe void ReadIQ1_M_Scalar(BinaryReader reader, Span<float> data, int n)
    {
        int nBlocks = (n + IQ1_QK - 1) / IQ1_QK;
        Span<byte> buf = stackalloc byte[IQ1_M_BlockBytes];
        Span<float> tmp = stackalloc float[IQ1_QK];
        fixed (sbyte* grid = QuantizationGrids.IQ1S_Grid)
        {
            for (int b = 0; b < nBlocks; b++)
            {
                int blockStart = b * IQ1_QK;
                reader.Read(buf);
                unsafe
                {
                    fixed (byte* pBuf = buf)
                    fixed (float* pTmp = tmp)
                        DecodeIQ1_MBlock(pBuf, pTmp, grid);
                }
                int valid = Math.Min(IQ1_QK, n - blockStart);
                tmp[..valid].CopyTo(data.Slice(blockStart, valid));
            }
        }
    }
}
