using JigSawDotNet;
using System.Runtime.Intrinsics;

namespace SharpMind.Core.Quantization;

public unsafe delegate float VecDotFn(float* input, byte* rawWeights, int col, int inFeatures);
public unsafe delegate void QuantizedMatMulFn(float* input, byte* rawWeights, float* output, int M, int K, int N);
public abstract class QuantizationOps
{
    private const string NS = $"{nameof(SharpMind)}.{nameof(Core)}.{nameof(Quantization)}.{nameof(QuantizationKernels)}";
    private const string MH = $"{nameof(SharpMind)}.{nameof(Core)}.{nameof(MathHelpers)}";

    /// <summary>
    /// Byte count for GGUF/ggml-layout tensors. Quant blocks run along the row
    /// dimension (ne[0], which <c>GgufLoader</c> stores as <c>Shape[0]</c>) and each row is
    /// padded up to a whole number of blocks, so the total is
    /// <c>ceil(rowLen / blockSize) * blockBytes * rows</c>.
    /// </summary>
    /// <remarks>
    /// The row length and the remaining dims must be kept distinct. A flat
    /// <c>ceil(totalElements / blockSize)</c> over-counts whenever the row length is not
    /// block-aligned, and treating the LAST dim as the row is wrong for any rank &gt; 2
    /// such as a fused [in, out, experts] MoE stack, whose last dim is the expert axis.
    /// </remarks>
    public static long GetRawTensorByteCount(int[] shape, QuantDType dtype)
        => GetByteCount(shape, dtype, rowPadded: true);

    /// <summary>
    /// Elements covered by one quantization block: 256 for the K-quants and the
    /// 256-element ternary/importance formats, 32 for the legacy block formats,
    /// and 1 for F32/F16/BF16 and the integer raw types.
    /// </summary>
    public static int GetBlockSize(QuantDType dtype) => dtype switch
    {
        QuantDType.Q4_0 or QuantDType.Q4_1 or QuantDType.Q5_0 or QuantDType.Q5_1
            or QuantDType.Q8_0 or QuantDType.Q8_1 or QuantDType.IQ4_NL
            or QuantDType.MXFP4 => 32,
        QuantDType.Q2_0 => 64,
        QuantDType.Q1_0 or QuantDType.PTQ1_0 => 128,
        QuantDType.Q2_K or QuantDType.Q2_K_S
            or QuantDType.Q3_K or QuantDType.Q3_K_S or QuantDType.Q3_K_M or QuantDType.Q3_K_L
            or QuantDType.Q4_K or QuantDType.Q4_K_S or QuantDType.Q4_K_M
            or QuantDType.Q5_K or QuantDType.Q5_K_S or QuantDType.Q5_K_M
            or QuantDType.Q6_K or QuantDType.Q6_K_S or QuantDType.Q8_K
            or QuantDType.TQ2_0 or QuantDType.TQ1_0
            or QuantDType.IQ1_S or QuantDType.IQ1_M or QuantDType.IQ4_XS
            or QuantDType.IQ2_XXS or QuantDType.IQ2_XS or QuantDType.IQ3_XXS
            or QuantDType.IQ2_S or QuantDType.IQ3_S => 256,
        _ => 1,
    };

    /// <summary>
    /// Byte count for SMM tensors. SMM is written by <see cref="TensorQuantizer"/>, which
    /// emits blocks back-to-back over the flattened buffer (<c>values.Length / 32</c>
    /// blocks) rather than padding each row, so a non-row-multiple dim consumes no
    /// padding. Only row-independent dtypes (F32/F16/BF16/I8/I16/I32) give the same
    /// answer either way; every block and K-quant differs when the total is not a
    /// multiple of the block size.
    /// </summary>
    public static long GetFlatTensorByteCount(int[] shape, QuantDType dtype)
        => GetByteCount(shape, dtype, rowPadded: false);

    private static long GetByteCount(int[] shape, QuantDType dtype, bool rowPadded)
    {
        long totalElements = 1;
        foreach (int d in shape) totalElements *= d;

        if (!rowPadded)
        {
            return dtype switch
            {
                QuantDType.Q3_K or QuantDType.Q3_K_S or QuantDType.Q3_K_M or QuantDType.Q3_K_L
                    => ((totalElements + 255) / 256) * 110,
                QuantDType.Q4_K or QuantDType.Q4_K_S or QuantDType.Q4_K_M
                    => ((totalElements + 255) / 256) * 144,
                QuantDType.Q5_K or QuantDType.Q5_K_S or QuantDType.Q5_K_M
                    => ((totalElements + 255) / 256) * 176,
                QuantDType.Q6_K or QuantDType.Q6_K_S
                    => ((totalElements + 255) / 256) * 210,
                QuantDType.Q2_K or QuantDType.Q2_K_S
                    => ((totalElements + 255) / 256) * 84,
                QuantDType.Q8_K
                    => ((totalElements + 255) / 256) * 292,
                QuantDType.Q8_0 => GetFlatBlockByteCount(shape, 32, 34),
                QuantDType.Q8_1 => GetFlatBlockByteCount(shape, 32, 36),
                QuantDType.Q5_0 => GetFlatBlockByteCount(shape, 32, 22),
                QuantDType.Q5_1 => GetFlatBlockByteCount(shape, 32, 24),
                QuantDType.Q4_0 => GetFlatBlockByteCount(shape, 32, 18),
                QuantDType.IQ4_NL => GetFlatBlockByteCount(shape, 32, 18),
                QuantDType.MXFP4 => GetFlatBlockByteCount(shape, 32, 17),
                QuantDType.Q4_1 => GetFlatBlockByteCount(shape, 32, 20),
                QuantDType.TQ2_0 => GetFlatBlockByteCount(shape, 256, 66),
                QuantDType.TQ1_0 => GetFlatBlockByteCount(shape, 256, 54),
                QuantDType.Q1_0 => GetFlatBlockByteCount(shape, 128, 18),
                QuantDType.Q2_0 => GetFlatBlockByteCount(shape, 64, 18),
                QuantDType.PTQ1_0 => GetFlatBlockByteCount(shape, 128, 28),
                QuantDType.IQ1_S => GetFlatBlockByteCount(shape, 256, 50),
                QuantDType.IQ1_M => GetFlatBlockByteCount(shape, 256, 56),
                QuantDType.IQ4_XS => GetFlatBlockByteCount(shape, 256, 136),
                QuantDType.IQ2_XXS => GetFlatBlockByteCount(shape, 256, 66),
                QuantDType.IQ2_XS => GetFlatBlockByteCount(shape, 256, 74),
                QuantDType.IQ3_XXS => GetFlatBlockByteCount(shape, 256, 98),
                QuantDType.IQ2_S => GetFlatBlockByteCount(shape, 256, 82),
                QuantDType.IQ3_S => GetFlatBlockByteCount(shape, 256, 110),
                _ => GetRawTensorByteCount(shape, dtype),
            };
        }

        return dtype switch
        {
            QuantDType.F32 => totalElements * 4,
            QuantDType.F16 => totalElements * 2,
            QuantDType.BF16 => totalElements * 2,
            QuantDType.Q3_K or QuantDType.Q3_K_S or QuantDType.Q3_K_M or QuantDType.Q3_K_L
                => GetBlockQuantByteCount(shape, 256, 110),
            QuantDType.Q4_K or QuantDType.Q4_K_S or QuantDType.Q4_K_M
                => GetBlockQuantByteCount(shape, 256, 144),
            QuantDType.Q5_K or QuantDType.Q5_K_S or QuantDType.Q5_K_M
                => GetBlockQuantByteCount(shape, 256, 176),
            QuantDType.Q6_K or QuantDType.Q6_K_S
                => GetBlockQuantByteCount(shape, 256, 210),
            QuantDType.Q2_K or QuantDType.Q2_K_S
                => GetBlockQuantByteCount(shape, 256, 84),
            QuantDType.Q8_K
                => GetBlockQuantByteCount(shape, 256, 292),
            QuantDType.Q8_0
                => GetBlockQuantByteCount(shape, 32, 34),
            QuantDType.Q8_1
                => GetBlockQuantByteCount(shape, 32, 36),
            QuantDType.Q5_0
                => GetBlockQuantByteCount(shape, 32, 22),
            QuantDType.Q5_1
                => GetBlockQuantByteCount(shape, 32, 24),
            QuantDType.Q4_0
                => GetBlockQuantByteCount(shape, 32, 18),
            QuantDType.IQ4_NL
                => GetBlockQuantByteCount(shape, 32, 18),
            QuantDType.MXFP4
                => GetBlockQuantByteCount(shape, 32, 17),
            QuantDType.Q4_1
                => GetBlockQuantByteCount(shape, 32, 20),
            QuantDType.I8 => totalElements * 1,
            QuantDType.I16 => totalElements * 2,
            QuantDType.I32 => totalElements * 4,
            QuantDType.TQ2_0 => GetBlockQuantByteCount(shape, 256, 66),
            QuantDType.TQ1_0 => GetBlockQuantByteCount(shape, 256, 54),
            QuantDType.Q1_0 => GetBlockQuantByteCount(shape, 128, 18),
            QuantDType.Q2_0 => GetBlockQuantByteCount(shape, 64, 18),
            QuantDType.PTQ1_0 => GetBlockQuantByteCount(shape, 128, 28),
            QuantDType.IQ1_S => GetBlockQuantByteCount(shape, 256, 50),
            QuantDType.IQ1_M => GetBlockQuantByteCount(shape, 256, 56),
            QuantDType.IQ4_XS => GetBlockQuantByteCount(shape, 256, 136),
            QuantDType.IQ2_XXS => GetBlockQuantByteCount(shape, 256, 66),
            QuantDType.IQ2_XS => GetBlockQuantByteCount(shape, 256, 74),
            QuantDType.IQ3_XXS => GetBlockQuantByteCount(shape, 256, 98),
            QuantDType.IQ2_S => GetBlockQuantByteCount(shape, 256, 82),
            QuantDType.IQ3_S => GetBlockQuantByteCount(shape, 256, 110),
            _ => throw new ArgumentOutOfRangeException(nameof(dtype), dtype, null)
        };
    }

    /// <summary>
    /// Row-padded block count for GGUF/ggml layout. See
    /// <see cref="GetRawTensorByteCount"/> for why the row dim has to be Shape[0].
    /// </summary>
    private static long GetFlatBlockByteCount(int[] shape, int blockSize, int blockBytes)
    {
        long totalElements = 1;
        foreach (int d in shape) totalElements *= d;
        return ((totalElements + blockSize - 1) / blockSize) * blockBytes;
    }

    private static long GetBlockQuantByteCount(int[] shape, int blockSize, int blockBytes)
    {
        if (shape.Length == 0) return blockBytes;

        int rowLength = shape[0];
        long rows = 1;
        for (int i = 1; i < shape.Length; i++)
            rows *= shape[i];

        return ((rowLength + blockSize - 1) / blockSize) * (long)blockBytes * rows;
    }
    public void ReadFor(QuantDType dType, BinaryReader reader, Span<float> data, int n)
    {
        switch (dType)
        {
            case QuantDType.F32: ReadF32(reader, data, n); break;
            case QuantDType.F16: ReadF16(reader, data, n); break;
            case QuantDType.BF16: ReadBF16(reader, data, n); break;
            case QuantDType.Q4_0: ReadQ4_0(reader, data, n); break;
            case QuantDType.Q4_1: ReadQ4_1(reader, data, n); break;
            case QuantDType.Q5_0: ReadQ5_0(reader, data, n); break;
            case QuantDType.Q5_1: ReadQ5_1(reader, data, n); break;
            case QuantDType.Q8_0: ReadQ8_0(reader, data, n); break;
            case QuantDType.Q8_1: ReadQ8_1(reader, data, n); break;
            case QuantDType.IQ4_NL: ReadQ4_NL(reader, data, n); break;
            case QuantDType.MXFP4: ReadMXFP4(reader, data, n); break;
            case QuantDType.IQ4_XS: ReadIQ4_XS(reader, data, n); break;
            case QuantDType.IQ2_XXS: ReadIQ2_XXS(reader, data, n); break;
            case QuantDType.IQ2_XS: ReadIQ2_XS(reader, data, n); break;
            case QuantDType.IQ3_XXS: ReadIQ3_XXS(reader, data, n); break;
            case QuantDType.IQ2_S: ReadIQ2_S(reader, data, n); break;
            case QuantDType.IQ3_S: ReadIQ3_S(reader, data, n); break;
            case QuantDType.Q2_K:
            case QuantDType.Q2_K_S: ReadQ2K(reader, data, n); break;
            case QuantDType.Q3_K:
            case QuantDType.Q3_K_S:
            case QuantDType.Q3_K_M:
            case QuantDType.Q3_K_L: ReadQ3K(reader, data, n); break;
            case QuantDType.Q4_K:
            case QuantDType.Q4_K_S:
            case QuantDType.Q4_K_M: ReadQ4K(reader, data, n); break;
            case QuantDType.Q5_K:
            case QuantDType.Q5_K_S:
            case QuantDType.Q5_K_M: ReadQ5K(reader, data, n); break;
            case QuantDType.Q6_K:
            case QuantDType.Q6_K_S: ReadQ6K(reader, data, n); break;
            case QuantDType.Q8_K: ReadQ8K(reader, data, n); break;
            case QuantDType.I8: ReadI8(reader, data, n); break;
            case QuantDType.I16: ReadI16(reader, data, n); break;
            case QuantDType.I32: ReadI32(reader, data, n); break;
            case QuantDType.IQ1_S: ReadIQ1_S(reader, data, n); break;
            case QuantDType.IQ1_M: ReadIQ1_M(reader, data, n); break;
            case QuantDType.TQ1_0: ReadTQ1_0(reader, data, n); break;
            case QuantDType.TQ2_0: ReadTQ2_0(reader, data, n); break;
            case QuantDType.Q1_0: ReadQ1_0(reader, data, n); break;
            case QuantDType.Q2_0: ReadQ2_0(reader, data, n); break;
            case QuantDType.PTQ1_0: ReadPTQ1_0(reader, data, n); break;
            default:
                throw new ArgumentOutOfRangeException(nameof(dType), dType, null);
        }
    }
    public unsafe float VecDotFor(QuantDType dType, float* input, byte* rawWeights, int col, int inFeatures) => VecDotOpFor(dType)(input, rawWeights, col, inFeatures);
    public unsafe VecDotFn VecDotOpFor(QuantDType dType) => dType switch
    {
        QuantDType.F32 => VecDotF32,
        QuantDType.F16 => VecDotF16,
        QuantDType.BF16 => VecDotBF16,
        QuantDType.Q4_0 => VecDotQ4_0,
        QuantDType.Q4_1 => VecDotQ4_1,
        QuantDType.Q5_0 => VecDotQ5_0,
        QuantDType.Q5_1 => VecDotQ5_1,
        QuantDType.Q8_0 => VecDotQ8_0,
        QuantDType.Q8_1 => VecDotQ8_1,
        QuantDType.IQ4_NL => VecDotQ4_NL,
        QuantDType.MXFP4 => VecDotMXFP4,
        QuantDType.IQ4_XS => VecDotIQ4_XS,
        QuantDType.IQ2_XXS => VecDotIQ2_XXS,
        QuantDType.IQ2_XS => VecDotIQ2_XS,
        QuantDType.IQ3_XXS => VecDotIQ3_XXS,
        QuantDType.IQ2_S => VecDotIQ2_S,
        QuantDType.IQ3_S => VecDotIQ3_S,
        QuantDType.Q2_K or QuantDType.Q2_K_S => VecDotQ2K,
        QuantDType.Q3_K or QuantDType.Q3_K_S or QuantDType.Q3_K_M or QuantDType.Q3_K_L => VecDotQ3K,
        QuantDType.Q4_K or QuantDType.Q4_K_S or QuantDType.Q4_K_M => VecDotQ4K,
        QuantDType.Q5_K or QuantDType.Q5_K_S or QuantDType.Q5_K_M => VecDotQ5K,
        QuantDType.Q6_K or QuantDType.Q6_K_S => VecDotQ6K,
        QuantDType.Q8_K => VecDotQ8K,
        QuantDType.I8 => VecDotI8,
        QuantDType.I16 => VecDotI16,
        QuantDType.I32 => VecDotI32,
        QuantDType.IQ1_S => VecDotIQ1_S,
        QuantDType.IQ1_M => VecDotIQ1_M,
        QuantDType.TQ1_0 => VecDotTQ1_0,
        QuantDType.TQ2_0 => VecDotTQ2_0,
        QuantDType.Q1_0 => VecDotQ1_0,
        QuantDType.Q2_0 => VecDotQ2_0,
        QuantDType.PTQ1_0 => VecDotPTQ1_0,
        _ => throw new ArgumentOutOfRangeException(nameof(dType), dType, null),
    };

    public unsafe void QuantizedMatMulFor(QuantDType dType, float* input, byte* rawWeights, float* output, int M, int K, int N) => QuantizedMatMulOpFor(dType)(input, rawWeights, output, M, K, N);

    public unsafe QuantizedMatMulFn QuantizedMatMulOpFor(QuantDType dType) => dType switch
    {
        QuantDType.F32 => QuantizedMatMulF32,
        QuantDType.F16 => QuantizedMatMulF16,
        QuantDType.BF16 => QuantizedMatMulBF16,
        QuantDType.Q4_0 => QuantizedMatMulQ4_0,
        QuantDType.Q4_1 => QuantizedMatMulQ4_1,
        QuantDType.Q5_0 => QuantizedMatMulQ5_0,
        QuantDType.Q5_1 => QuantizedMatMulQ5_1,
        QuantDType.Q8_0 => QuantizedMatMulQ8_0,
        QuantDType.Q8_1 => QuantizedMatMulQ8_1,
        QuantDType.IQ4_NL => QuantizedMatMulQ4_NL,
        QuantDType.MXFP4 => QuantizedMatMulMXFP4,
        QuantDType.IQ4_XS => QuantizedMatMulIQ4_XS,
        QuantDType.IQ2_XXS => QuantizedMatMulIQ2_XXS,
        QuantDType.IQ2_XS => QuantizedMatMulIQ2_XS,
        QuantDType.IQ3_XXS => QuantizedMatMulIQ3_XXS,
        QuantDType.IQ2_S => QuantizedMatMulIQ2_S,
        QuantDType.IQ3_S => QuantizedMatMulIQ3_S,
        QuantDType.Q2_K or QuantDType.Q2_K_S => QuantizedMatMulQ2K,
        QuantDType.Q3_K or QuantDType.Q3_K_S or QuantDType.Q3_K_M or QuantDType.Q3_K_L => QuantizedMatMulQ3K,
        QuantDType.Q4_K or QuantDType.Q4_K_S or QuantDType.Q4_K_M => QuantizedMatMulQ4K,
        QuantDType.Q5_K or QuantDType.Q5_K_S or QuantDType.Q5_K_M => QuantizedMatMulQ5K,
        QuantDType.Q6_K or QuantDType.Q6_K_S => QuantizedMatMulQ6K,
        QuantDType.Q8_K => QuantizedMatMulQ8K,
        QuantDType.I8 => QuantizedMatMulI8,
        QuantDType.I16 => QuantizedMatMulI16,
        QuantDType.I32 => QuantizedMatMulI32,
        QuantDType.IQ1_S => QuantizedMatMulIQ1_S,
        QuantDType.IQ1_M => QuantizedMatMulIQ1_M,
        QuantDType.TQ1_0 => QuantizedMatMulTQ1_0,
        QuantDType.TQ2_0 => QuantizedMatMulTQ2_0,
        QuantDType.Q1_0 => QuantizedMatMulQ1_0,
        QuantDType.Q2_0 => QuantizedMatMulQ2_0,
        QuantDType.PTQ1_0 => QuantizedMatMulPTQ1_0,
        _ => throw new ArgumentOutOfRangeException(nameof(dType), dType, null),
    };

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotQ3K, true, null,
        "q3k_fma", $"{NS}.{nameof(QuantizationKernels.VecDotQ3K_FMA)}",
        "q3k_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotQ3K_AVX2)}",
        "q3k_sse", $"{NS}.{nameof(QuantizationKernels.VecDotQ3K_Scalar)}",
        "q3k_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotQ3K_Scalar)}")]
    public abstract unsafe float VecDotQ3K(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotQ4K, true, null,
        "q4k_fma", $"{NS}.{nameof(QuantizationKernels.VecDotQ4K_FMA)}",
        "q4k_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotQ4K_AVX2)}",
        "q4k_arm64", $"{NS}.{nameof(QuantizationKernels.VecDotQ4K_Arm64)}",
        "q4k_sse", $"{NS}.{nameof(QuantizationKernels.VecDotQ4K_Scalar)}",
        "q4k_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotQ4K_Scalar)}")]
    public abstract unsafe float VecDotQ4K(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotQ5K, true, null,
        "q5k_fma", $"{NS}.{nameof(QuantizationKernels.VecDotQ5K_FMA)}",
        "q5k_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotQ5K_AVX2)}",
        "q5k_sse", $"{NS}.{nameof(QuantizationKernels.VecDotQ5K_Scalar)}",
        "q5k_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotQ5K_Scalar)}")]
    public abstract unsafe float VecDotQ5K(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotQ6K, true, null,
        "q6k_fma", $"{NS}.{nameof(QuantizationKernels.VecDotQ6K_FMA)}",
        "q6k_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotQ6K_AVX2)}",
        "q6k_arm64", $"{NS}.{nameof(QuantizationKernels.VecDotQ6K_Arm64)}",
        "q6k_sse", $"{NS}.{nameof(QuantizationKernels.VecDotQ6K_Scalar)}",
        "q6k_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotQ6K_Scalar)}")]
    public abstract unsafe float VecDotQ6K(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotQ8_0, true, null,
        "q8_0_fma", $"{NS}.{nameof(QuantizationKernels.VecDotQ8_0_FMA)}",
        "q8_0_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotQ8_0_AVX2)}",
        "q8_0_arm64", $"{NS}.{nameof(QuantizationKernels.VecDotQ8_0_Arm64)}",
        "q8_0_sse", $"{NS}.{nameof(QuantizationKernels.VecDotQ8_0_SSE)}",
        "q8_0_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotQ8_0_Scalar)}")]
    public abstract unsafe float VecDotQ8_0(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulQ8_0, true, null,
        "qmatmul_q8_0_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Serial_FMA)}",
        "qmatmul_q8_0_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Parallel_FMA)}",
        "qmatmul_q8_0_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Serial_AVX2)}",
        "qmatmul_q8_0_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Parallel_AVX2)}",
        "qmatmul_q8_0_serial_arm64", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Serial_Arm64)}",
        "qmatmul_q8_0_parallel_arm64", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Parallel_Arm64)}",
        "qmatmul_q8_0_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Serial_Scalar)}",
        "qmatmul_q8_0_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Parallel_Scalar)}",
        "qmatmul_q8_0_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Serial_Scalar)}",
        "qmatmul_q8_0_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulQ8_0(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulQ5_0, true, null,
        "qmatmul_q5_0_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Serial_FMA)}",
        "qmatmul_q5_0_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Parallel_FMA)}",
        "qmatmul_q5_0_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Serial_AVX2)}",
        "qmatmul_q5_0_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Parallel_AVX2)}",
        "qmatmul_q5_0_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Serial_Scalar)}",
        "qmatmul_q5_0_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Parallel_Scalar)}",
        "qmatmul_q5_0_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Serial_Scalar)}",
        "qmatmul_q5_0_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulQ5_0(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulQ6K, true, null,
        "qmatmul_q6k_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Serial_FMA)}",
        "qmatmul_q6k_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Parallel_FMA)}",
        "qmatmul_q6k_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Serial_AVX2)}",
        "qmatmul_q6k_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Parallel_AVX2)}",
        "qmatmul_q6k_serial_arm64", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Serial_Arm64)}",
        "qmatmul_q6k_parallel_arm64", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Parallel_Arm64)}",
        "qmatmul_q6k_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Serial_Scalar)}",
        "qmatmul_q6k_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Parallel_Scalar)}",
        "qmatmul_q6k_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Serial_Scalar)}",
        "qmatmul_q6k_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulQ6K(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotQ4_0, true, null,
        "q4_0_fma", $"{NS}.{nameof(QuantizationKernels.VecDotQ4_0_FMA)}",
        "q4_0_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotQ4_0_AVX2)}",
        "q4_0_sse", $"{NS}.{nameof(QuantizationKernels.VecDotQ4_0_SSE)}",
        "q4_0_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotQ4_0_Scalar)}")]
    public abstract unsafe float VecDotQ4_0(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulQ4_0, true, null,
        "qmatmul_q4_0_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Serial_FMA)}",
        "qmatmul_q4_0_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Parallel_FMA)}",
        "qmatmul_q4_0_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Serial_AVX2)}",
        "qmatmul_q4_0_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Parallel_AVX2)}",
        "qmatmul_q4_0_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Serial_SSE)}",
        "qmatmul_q4_0_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Parallel_SSE)}",
        "qmatmul_q4_0_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Serial_Scalar)}",
        "qmatmul_q4_0_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulQ4_0(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotQ4_1, true, null,
        "q4_1_fma", $"{NS}.{nameof(QuantizationKernels.VecDotQ4_1_FMA)}",
        "q4_1_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotQ4_1_AVX2)}",
        "q4_1_sse", $"{NS}.{nameof(QuantizationKernels.VecDotQ4_1_SSE)}",
        "q4_1_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotQ4_1_Scalar)}")]
    public abstract unsafe float VecDotQ4_1(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulQ4_1, true, null,
        "qmatmul_q4_1_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Serial_FMA)}",
        "qmatmul_q4_1_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Parallel_FMA)}",
        "qmatmul_q4_1_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Serial_AVX2)}",
        "qmatmul_q4_1_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Parallel_AVX2)}",
        "qmatmul_q4_1_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Serial_SSE)}",
        "qmatmul_q4_1_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Parallel_SSE)}",
        "qmatmul_q4_1_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Serial_Scalar)}",
        "qmatmul_q4_1_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulQ4_1(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotQ5_0, true, null,
        "q5_0_fma", $"{NS}.{nameof(QuantizationKernels.VecDotQ5_0_FMA)}",
        "q5_0_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotQ5_0_AVX2)}",
        "q5_0_sse", $"{NS}.{nameof(QuantizationKernels.VecDotQ5_0_Scalar)}",
        "q5_0_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotQ5_0_Scalar)}")]
    public abstract unsafe float VecDotQ5_0(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotQ5_1, true, null,
        "q5_1_fma", $"{NS}.{nameof(QuantizationKernels.VecDotQ5_1_FMA)}",
        "q5_1_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotQ5_1_AVX2)}",
        "q5_1_sse", $"{NS}.{nameof(QuantizationKernels.VecDotQ5_1_Scalar)}",
        "q5_1_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotQ5_1_Scalar)}")]
    public abstract unsafe float VecDotQ5_1(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotQ4_NL,
        "q4_nl_fma", $"{NS}.{nameof(QuantizationKernels.VecDotQ4_NL_FMA)}",
        "q4_nl_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotQ4_NL_AVX2)}",
        "q4_nl_sse", $"{NS}.{nameof(QuantizationKernels.VecDotQ4_NL_Scalar)}",
        "q4_nl_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotQ4_NL_Scalar)}")]
    public abstract unsafe float VecDotQ4_NL(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotMXFP4, true, null,
        "mxfp4_fma", $"{NS}.{nameof(QuantizationKernels.VecDotMXFP4_FMA)}",
        "mxfp4_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotMXFP4_AVX2)}",
        "mxfp4_arm64", $"{NS}.{nameof(QuantizationKernels.VecDotMXFP4_Arm64)}",
        "mxfp4_sse", $"{NS}.{nameof(QuantizationKernels.VecDotMXFP4_Scalar)}",
        "mxfp4_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotMXFP4_Scalar)}")]
    public abstract unsafe float VecDotMXFP4(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotIQ4_XS, true, null,
        "iq4_xs_fma", $"{NS}.{nameof(QuantizationKernels.VecDotIQ4_XS_FMA)}",
        "iq4_xs_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotIQ4_XS_AVX2)}",
        "iq4_xs_arm64", $"{NS}.{nameof(QuantizationKernels.VecDotIQ4_XS_Arm64)}",
        "iq4_xs_sse", $"{NS}.{nameof(QuantizationKernels.VecDotIQ4_XS_Scalar)}",
        "iq4_xs_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotIQ4_XS_Scalar)}")]
    public abstract unsafe float VecDotIQ4_XS(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotIQ2_XXS, true, null,
        "iq2_xxs_fma", $"{NS}.{nameof(QuantizationKernels.VecDotIQ2_XXS_Scalar)}",
        "iq2_xxs_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotIQ2_XXS_Scalar)}",
        "iq2_xxs_sse", $"{NS}.{nameof(QuantizationKernels.VecDotIQ2_XXS_Scalar)}",
        "iq2_xxs_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotIQ2_XXS_Scalar)}")]
    public abstract unsafe float VecDotIQ2_XXS(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotIQ2_XS, true, null,
        "iq2_xs_fma", $"{NS}.{nameof(QuantizationKernels.VecDotIQ2_XS_Scalar)}",
        "iq2_xs_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotIQ2_XS_Scalar)}",
        "iq2_xs_sse", $"{NS}.{nameof(QuantizationKernels.VecDotIQ2_XS_Scalar)}",
        "iq2_xs_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotIQ2_XS_Scalar)}")]
    public abstract unsafe float VecDotIQ2_XS(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotIQ3_XXS, true, null,
        "iq3_xxs_fma", $"{NS}.{nameof(QuantizationKernels.VecDotIQ3_XXS_Scalar)}",
        "iq3_xxs_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotIQ3_XXS_Scalar)}",
        "iq3_xxs_sse", $"{NS}.{nameof(QuantizationKernels.VecDotIQ3_XXS_Scalar)}",
        "iq3_xxs_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotIQ3_XXS_Scalar)}")]
    public abstract unsafe float VecDotIQ3_XXS(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotIQ2_S, true, null,
        "iq2_s_fma", $"{NS}.{nameof(QuantizationKernels.VecDotIQ2_S_Scalar)}",
        "iq2_s_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotIQ2_S_Scalar)}",
        "iq2_s_sse", $"{NS}.{nameof(QuantizationKernels.VecDotIQ2_S_Scalar)}",
        "iq2_s_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotIQ2_S_Scalar)}")]
    public abstract unsafe float VecDotIQ2_S(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotIQ3_S, true, null,
        "iq3_s_fma", $"{NS}.{nameof(QuantizationKernels.VecDotIQ3_S_Scalar)}",
        "iq3_s_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotIQ3_S_Scalar)}",
        "iq3_s_sse", $"{NS}.{nameof(QuantizationKernels.VecDotIQ3_S_Scalar)}",
        "iq3_s_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotIQ3_S_Scalar)}")]
    public abstract unsafe float VecDotIQ3_S(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotQ8_1, true, null,
        "q8_1_fma", $"{NS}.{nameof(QuantizationKernels.VecDotQ8_1_FMA)}",
        "q8_1_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotQ8_1_AVX2)}",
        "q8_1_sse", $"{NS}.{nameof(QuantizationKernels.VecDotQ8_1_SSE)}",
        "q8_1_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotQ8_1_Scalar)}")]
    public abstract unsafe float VecDotQ8_1(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotQ2K, true, null,
        "q2k_fma", $"{NS}.{nameof(QuantizationKernels.VecDotQ2K_FMA)}",
        "q2k_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotQ2K_AVX2)}",
        "q2k_sse", $"{NS}.{nameof(QuantizationKernels.VecDotQ2K_Scalar)}",
        "q2k_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotQ2K_Scalar)}")]
    public abstract unsafe float VecDotQ2K(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotQ8K, true, null,
        "q8k_fma", $"{NS}.{nameof(QuantizationKernels.VecDotQ8K_FMA)}",
        "q8k_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotQ8K_AVX2)}",
        "q8k_sse", $"{NS}.{nameof(QuantizationKernels.VecDotQ8K_SSE)}",
        "q8k_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotQ8K_Scalar)}")]
    public abstract unsafe float VecDotQ8K(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotF32, true, null,
        "f32_fma", $"{NS}.{nameof(QuantizationKernels.VecDotF32_FMA)}",
        "f32_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotF32_FMA)}",
        "f32_sse", $"{NS}.{nameof(QuantizationKernels.VecDotF32_Scalar)}",
        "f32_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotF32_Scalar)}")]
    public abstract unsafe float VecDotF32(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotF16, true, null,
        "f16_fma", $"{NS}.{nameof(QuantizationKernels.VecDotF16_FMA)}",
        "f16_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotF16_FMA)}",
        "f16_sse", $"{NS}.{nameof(QuantizationKernels.VecDotF16_Scalar)}",
        "f16_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotF16_Scalar)}")]
    public abstract unsafe float VecDotF16(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotBF16, true, null,
        "bf16_fma", $"{NS}.{nameof(QuantizationKernels.VecDotBF16_FMA)}",
        "bf16_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotBF16_FMA)}",
        "bf16_sse", $"{NS}.{nameof(QuantizationKernels.VecDotBF16_Scalar)}",
        "bf16_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotBF16_Scalar)}")]
    public abstract unsafe float VecDotBF16(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotI8, true, null,
        "i8_fma", $"{NS}.{nameof(QuantizationKernels.VecDotI8_FMA)}",
        "i8_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotI8_FMA)}",
        "i8_sse", $"{NS}.{nameof(QuantizationKernels.VecDotI8_Scalar)}",
        "i8_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotI8_Scalar)}")]
    public abstract unsafe float VecDotI8(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotI16, true, null,
        "i16_fma", $"{NS}.{nameof(QuantizationKernels.VecDotI16_FMA)}",
        "i16_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotI16_FMA)}",
        "i16_sse", $"{NS}.{nameof(QuantizationKernels.VecDotI16_Scalar)}",
        "i16_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotI16_Scalar)}")]
    public abstract unsafe float VecDotI16(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotI32, true, null,
        "i32_fma", $"{NS}.{nameof(QuantizationKernels.VecDotI32_FMA)}",
        "i32_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotI32_FMA)}",
        "i32_sse", $"{NS}.{nameof(QuantizationKernels.VecDotI32_Scalar)}",
        "i32_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotI32_Scalar)}")]
    public abstract unsafe float VecDotI32(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotIQ1_S, true, null,
        "iq1_s_fma", $"{NS}.{nameof(QuantizationKernels.VecDotIQ1_S_FMA)}",
        "iq1_s_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotIQ1_S_AVX2)}",
        "iq1_s_sse", $"{NS}.{nameof(QuantizationKernels.VecDotIQ1_S_Scalar)}",
        "iq1_s_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotIQ1_S_Scalar)}")]
    public abstract unsafe float VecDotIQ1_S(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotIQ1_M, true, null,
        "iq1_m_fma", $"{NS}.{nameof(QuantizationKernels.VecDotIQ1_M_FMA)}",
        "iq1_m_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotIQ1_M_AVX2)}",
        "iq1_m_sse", $"{NS}.{nameof(QuantizationKernels.VecDotIQ1_M_Scalar)}",
        "iq1_m_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotIQ1_M_Scalar)}")]
    public abstract unsafe float VecDotIQ1_M(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotTQ1_0, true, null,
        "tq1_0_fma", $"{NS}.{nameof(QuantizationKernels.VecDotTQ1_0_FMA)}",
        "tq1_0_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotTQ1_0_AVX2)}",
        "tq1_0_sse", $"{NS}.{nameof(QuantizationKernels.VecDotTQ1_0_Scalar)}",
        "tq1_0_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotTQ1_0_Scalar)}")]
    public abstract unsafe float VecDotTQ1_0(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotTQ2_0, true, null,
        "tq2_0_fma", $"{NS}.{nameof(QuantizationKernels.VecDotTQ2_0_FMA)}",
        "tq2_0_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotTQ2_0_AVX2)}",
        "tq2_0_sse", $"{NS}.{nameof(QuantizationKernels.VecDotTQ2_0_Scalar)}",
        "tq2_0_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotTQ2_0_Scalar)}")]
    public abstract unsafe float VecDotTQ2_0(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotQ1_0, true, null,
        "q1_0_fma", $"{NS}.{nameof(QuantizationKernels.VecDotQ1_0_FMA)}",
        "q1_0_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotQ1_0_AVX2)}",
        "q1_0_sse", $"{NS}.{nameof(QuantizationKernels.VecDotQ1_0_Scalar)}",
        "q1_0_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotQ1_0_Scalar)}")]
    public abstract unsafe float VecDotQ1_0(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotQ2_0, true, null,
        "q2_0_fma", $"{NS}.{nameof(QuantizationKernels.VecDotQ2_0_FMA)}",
        "q2_0_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotQ2_0_AVX2)}",
        "q2_0_sse", $"{NS}.{nameof(QuantizationKernels.VecDotQ2_0_Scalar)}",
        "q2_0_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotQ2_0_Scalar)}")]
    public abstract unsafe float VecDotQ2_0(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyVecDotPTQ1_0, true, null,
        "ptq1_0_fma", $"{NS}.{nameof(QuantizationKernels.VecDotPTQ1_0_FMA)}",
        "ptq1_0_avx2", $"{NS}.{nameof(QuantizationKernels.VecDotPTQ1_0_AVX2)}",
        "ptq1_0_sse", $"{NS}.{nameof(QuantizationKernels.VecDotPTQ1_0_Scalar)}",
        "ptq1_0_scalar", $"{NS}.{nameof(QuantizationKernels.VecDotPTQ1_0_Scalar)}")]
    public abstract unsafe float VecDotPTQ1_0(float* input, byte* rawWeights, int col, int inFeatures);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulQ2K, true, null,
        "qmatmul_q2k_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Serial_FMA)}",
        "qmatmul_q2k_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Parallel_FMA)}",
        "qmatmul_q2k_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Serial_AVX2)}",
        "qmatmul_q2k_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Parallel_AVX2)}",
        "qmatmul_q2k_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Serial_Scalar)}",
        "qmatmul_q2k_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Parallel_Scalar)}",
        "qmatmul_q2k_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Serial_Scalar)}",
        "qmatmul_q2k_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulQ2K(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulQ3K, true, null,
        "qmatmul_q3k_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Serial_FMA)}",
        "qmatmul_q3k_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Parallel_FMA)}",
        "qmatmul_q3k_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Serial_AVX2)}",
        "qmatmul_q3k_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Parallel_AVX2)}",
        "qmatmul_q3k_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Serial_Scalar)}",
        "qmatmul_q3k_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Parallel_Scalar)}",
        "qmatmul_q3k_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Serial_Scalar)}",
        "qmatmul_q3k_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulQ3K(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulQ4K, true, null,
        "qmatmul_q4k_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Serial_FMA)}",
        "qmatmul_q4k_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Parallel_FMA)}",
        "qmatmul_q4k_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Serial_AVX2)}",
        "qmatmul_q4k_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Parallel_AVX2)}",
        "qmatmul_q4k_serial_arm64", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Serial_Arm64)}",
        "qmatmul_q4k_parallel_arm64", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Parallel_Arm64)}",
        "qmatmul_q4k_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Serial_Scalar)}",
        "qmatmul_q4k_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Parallel_Scalar)}",
        "qmatmul_q4k_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Serial_Scalar)}",
        "qmatmul_q4k_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulQ4K(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulQ5K, true, null,
        "qmatmul_q5k_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Serial_FMA)}",
        "qmatmul_q5k_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Parallel_FMA)}",
        "qmatmul_q5k_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Serial_AVX2)}",
        "qmatmul_q5k_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Parallel_AVX2)}",
        "qmatmul_q5k_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Serial_Scalar)}",
        "qmatmul_q5k_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Parallel_Scalar)}",
        "qmatmul_q5k_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Serial_Scalar)}",
        "qmatmul_q5k_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulQ5K(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulQ8K, true, null,
        "qmatmul_q8k_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Serial_FMA)}",
        "qmatmul_q8k_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Parallel_FMA)}",
        "qmatmul_q8k_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Serial_AVX2)}",
        "qmatmul_q8k_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Parallel_AVX2)}",
        "qmatmul_q8k_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Serial_SSE)}",
        "qmatmul_q8k_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Parallel_SSE)}",
        "qmatmul_q8k_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Serial_Scalar)}",
        "qmatmul_q8k_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulQ8K(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulQ8_1, true, null,
        "qmatmul_q8_1_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Serial_FMA)}",
        "qmatmul_q8_1_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Parallel_FMA)}",
        "qmatmul_q8_1_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Serial_AVX2)}",
        "qmatmul_q8_1_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Parallel_AVX2)}",
        "qmatmul_q8_1_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Serial_SSE)}",
        "qmatmul_q8_1_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Parallel_SSE)}",
        "qmatmul_q8_1_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Serial_Scalar)}",
        "qmatmul_q8_1_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulQ8_1(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulQ5_1, true, null,
        "qmatmul_q5_1_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Serial_FMA)}",
        "qmatmul_q5_1_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Parallel_FMA)}",
        "qmatmul_q5_1_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Serial_AVX2)}",
        "qmatmul_q5_1_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Parallel_AVX2)}",
        "qmatmul_q5_1_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Serial_Scalar)}",
        "qmatmul_q5_1_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Parallel_Scalar)}",
        "qmatmul_q5_1_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Serial_Scalar)}",
        "qmatmul_q5_1_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulQ5_1(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulQ4_NL, true, null,
        "qmatmul_q4_nl_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Serial_FMA)}",
        "qmatmul_q4_nl_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Parallel_FMA)}",
        "qmatmul_q4_nl_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Serial_AVX2)}",
        "qmatmul_q4_nl_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Parallel_AVX2)}",
        "qmatmul_q4_nl_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Serial_Scalar)}",
        "qmatmul_q4_nl_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Parallel_Scalar)}",
        "qmatmul_q4_nl_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Serial_Scalar)}",
        "qmatmul_q4_nl_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulQ4_NL(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulMXFP4, true, null,
        "qmatmul_mxfp4_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Serial_FMA)}",
        "qmatmul_mxfp4_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Parallel_FMA)}",
        "qmatmul_mxfp4_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Serial_AVX2)}",
        "qmatmul_mxfp4_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Parallel_AVX2)}",
        "qmatmul_mxfp4_serial_arm64", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Serial_Arm64)}",
        "qmatmul_mxfp4_parallel_arm64", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Parallel_Arm64)}",
        "qmatmul_mxfp4_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Serial_Scalar)}",
        "qmatmul_mxfp4_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Parallel_Scalar)}",
        "qmatmul_mxfp4_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Serial_Scalar)}",
        "qmatmul_mxfp4_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulMXFP4(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulIQ4_XS, true, null,
        "qmatmul_iq4_xs_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Serial_FMA)}",
        "qmatmul_iq4_xs_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Parallel_FMA)}",
        "qmatmul_iq4_xs_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Serial_AVX2)}",
        "qmatmul_iq4_xs_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Parallel_AVX2)}",
        "qmatmul_iq4_xs_serial_arm64", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Serial_Arm64)}",
        "qmatmul_iq4_xs_parallel_arm64", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Parallel_Arm64)}",
        "qmatmul_iq4_xs_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Serial_Scalar)}",
        "qmatmul_iq4_xs_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Parallel_Scalar)}",
        "qmatmul_iq4_xs_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Serial_Scalar)}",
        "qmatmul_iq4_xs_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulIQ4_XS(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulIQ2_XXS, true, null,
        "qmatmul_iq2_xxs_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XXS_Serial_Scalar)}",
        "qmatmul_iq2_xxs_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XXS_Parallel_Scalar)}",
        "qmatmul_iq2_xxs_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XXS_Serial_Scalar)}",
        "qmatmul_iq2_xxs_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XXS_Parallel_Scalar)}",
        "qmatmul_iq2_xxs_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XXS_Serial_Scalar)}",
        "qmatmul_iq2_xxs_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XXS_Parallel_Scalar)}",
        "qmatmul_iq2_xxs_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XXS_Serial_Scalar)}",
        "qmatmul_iq2_xxs_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XXS_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulIQ2_XXS(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulIQ2_XS, true, null,
        "qmatmul_iq2_xs_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XS_Serial_Scalar)}",
        "qmatmul_iq2_xs_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XS_Parallel_Scalar)}",
        "qmatmul_iq2_xs_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XS_Serial_Scalar)}",
        "qmatmul_iq2_xs_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XS_Parallel_Scalar)}",
        "qmatmul_iq2_xs_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XS_Serial_Scalar)}",
        "qmatmul_iq2_xs_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XS_Parallel_Scalar)}",
        "qmatmul_iq2_xs_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XS_Serial_Scalar)}",
        "qmatmul_iq2_xs_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XS_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulIQ2_XS(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulIQ3_XXS, true, null,
        "qmatmul_iq3_xxs_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_XXS_Serial_Scalar)}",
        "qmatmul_iq3_xxs_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_XXS_Parallel_Scalar)}",
        "qmatmul_iq3_xxs_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_XXS_Serial_Scalar)}",
        "qmatmul_iq3_xxs_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_XXS_Parallel_Scalar)}",
        "qmatmul_iq3_xxs_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_XXS_Serial_Scalar)}",
        "qmatmul_iq3_xxs_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_XXS_Parallel_Scalar)}",
        "qmatmul_iq3_xxs_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_XXS_Serial_Scalar)}",
        "qmatmul_iq3_xxs_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_XXS_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulIQ3_XXS(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulIQ2_S, true, null,
        "qmatmul_iq2_s_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_S_Serial_Scalar)}",
        "qmatmul_iq2_s_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_S_Parallel_Scalar)}",
        "qmatmul_iq2_s_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_S_Serial_Scalar)}",
        "qmatmul_iq2_s_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_S_Parallel_Scalar)}",
        "qmatmul_iq2_s_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_S_Serial_Scalar)}",
        "qmatmul_iq2_s_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_S_Parallel_Scalar)}",
        "qmatmul_iq2_s_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_S_Serial_Scalar)}",
        "qmatmul_iq2_s_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_S_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulIQ2_S(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulIQ3_S, true, null,
        "qmatmul_iq3_s_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_S_Serial_Scalar)}",
        "qmatmul_iq3_s_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_S_Parallel_Scalar)}",
        "qmatmul_iq3_s_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_S_Serial_Scalar)}",
        "qmatmul_iq3_s_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_S_Parallel_Scalar)}",
        "qmatmul_iq3_s_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_S_Serial_Scalar)}",
        "qmatmul_iq3_s_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_S_Parallel_Scalar)}",
        "qmatmul_iq3_s_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_S_Serial_Scalar)}",
        "qmatmul_iq3_s_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_S_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulIQ3_S(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulF32, true, null,
        "qmatmul_f32_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulF32_Serial_FMA)}",
        "qmatmul_f32_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulF32_Parallel_FMA)}",
        "qmatmul_f32_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulF32_Serial_FMA)}",
        "qmatmul_f32_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulF32_Parallel_FMA)}",
        "qmatmul_f32_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulF32_Serial_Scalar)}",
        "qmatmul_f32_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulF32_Parallel_Scalar)}",
        "qmatmul_f32_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulF32_Serial_Scalar)}",
        "qmatmul_f32_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulF32_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulF32(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulF16, true, null,
        "qmatmul_f16_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulF16_Serial_FMA)}",
        "qmatmul_f16_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulF16_Parallel_FMA)}",
        "qmatmul_f16_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulF16_Serial_FMA)}",
        "qmatmul_f16_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulF16_Parallel_FMA)}",
        "qmatmul_f16_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulF16_Serial_Scalar)}",
        "qmatmul_f16_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulF16_Parallel_Scalar)}",
        "qmatmul_f16_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulF16_Serial_Scalar)}",
        "qmatmul_f16_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulF16_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulF16(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulBF16, true, null,
        "qmatmul_bf16_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Serial_FMA)}",
        "qmatmul_bf16_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Parallel_FMA)}",
        "qmatmul_bf16_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Serial_FMA)}",
        "qmatmul_bf16_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Parallel_FMA)}",
        "qmatmul_bf16_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Serial_Scalar)}",
        "qmatmul_bf16_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Parallel_Scalar)}",
        "qmatmul_bf16_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Serial_Scalar)}",
        "qmatmul_bf16_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulBF16(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulI8, true, null,
        "qmatmul_i8_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI8_Serial_FMA)}",
        "qmatmul_i8_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI8_Parallel_FMA)}",
        "qmatmul_i8_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI8_Serial_FMA)}",
        "qmatmul_i8_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI8_Parallel_FMA)}",
        "qmatmul_i8_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI8_Serial_Scalar)}",
        "qmatmul_i8_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI8_Parallel_Scalar)}",
        "qmatmul_i8_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI8_Serial_Scalar)}",
        "qmatmul_i8_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI8_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulI8(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulI16, true, null,
        "qmatmul_i16_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI16_Serial_FMA)}",
        "qmatmul_i16_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI16_Parallel_FMA)}",
        "qmatmul_i16_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI16_Serial_FMA)}",
        "qmatmul_i16_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI16_Parallel_FMA)}",
        "qmatmul_i16_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI16_Serial_Scalar)}",
        "qmatmul_i16_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI16_Parallel_Scalar)}",
        "qmatmul_i16_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI16_Serial_Scalar)}",
        "qmatmul_i16_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI16_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulI16(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulI32, true, null,
        "qmatmul_i32_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI32_Serial_FMA)}",
        "qmatmul_i32_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI32_Parallel_FMA)}",
        "qmatmul_i32_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI32_Serial_FMA)}",
        "qmatmul_i32_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI32_Parallel_FMA)}",
        "qmatmul_i32_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI32_Serial_Scalar)}",
        "qmatmul_i32_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI32_Parallel_Scalar)}",
        "qmatmul_i32_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI32_Serial_Scalar)}",
        "qmatmul_i32_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulI32_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulI32(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulIQ1_S, true, null,
        "qmatmul_iq1_s_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_S_Serial_FMA)}",
        "qmatmul_iq1_s_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_S_Parallel_FMA)}",
        "qmatmul_iq1_s_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_S_Serial_AVX2)}",
        "qmatmul_iq1_s_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_S_Parallel_AVX2)}",
        "qmatmul_iq1_s_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_S_Serial_Scalar)}",
        "qmatmul_iq1_s_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_S_Parallel_Scalar)}",
        "qmatmul_iq1_s_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_S_Serial_Scalar)}",
        "qmatmul_iq1_s_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_S_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulIQ1_S(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulIQ1_M, true, null,
        "qmatmul_iq1_m_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_M_Serial_FMA)}",
        "qmatmul_iq1_m_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_M_Parallel_FMA)}",
        "qmatmul_iq1_m_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_M_Serial_AVX2)}",
        "qmatmul_iq1_m_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_M_Parallel_AVX2)}",
        "qmatmul_iq1_m_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_M_Serial_Scalar)}",
        "qmatmul_iq1_m_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_M_Parallel_Scalar)}",
        "qmatmul_iq1_m_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_M_Serial_Scalar)}",
        "qmatmul_iq1_m_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_M_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulIQ1_M(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulTQ1_0, true, null,
        "qmatmul_tq1_0_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulTQ1_0_Serial_FMA)}",
        "qmatmul_tq1_0_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulTQ1_0_Parallel_FMA)}",
        "qmatmul_tq1_0_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulTQ1_0_Serial_AVX2)}",
        "qmatmul_tq1_0_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulTQ1_0_Parallel_AVX2)}",
        "qmatmul_tq1_0_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulTQ1_0_Serial_Scalar)}",
        "qmatmul_tq1_0_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulTQ1_0_Parallel_Scalar)}",
        "qmatmul_tq1_0_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulTQ1_0_Serial_Scalar)}",
        "qmatmul_tq1_0_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulTQ1_0_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulTQ1_0(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulTQ2_0, true, null,
        "qmatmul_tq2_0_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulTQ2_0_Serial_FMA)}",
        "qmatmul_tq2_0_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulTQ2_0_Parallel_FMA)}",
        "qmatmul_tq2_0_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulTQ2_0_Serial_AVX2)}",
        "qmatmul_tq2_0_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulTQ2_0_Parallel_AVX2)}",
        "qmatmul_tq2_0_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulTQ2_0_Serial_Scalar)}",
        "qmatmul_tq2_0_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulTQ2_0_Parallel_Scalar)}",
        "qmatmul_tq2_0_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulTQ2_0_Serial_Scalar)}",
        "qmatmul_tq2_0_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulTQ2_0_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulTQ2_0(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulQ1_0, true, null,
        "qmatmul_q1_0_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ1_0_Serial_FMA)}",
        "qmatmul_q1_0_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ1_0_Parallel_FMA)}",
        "qmatmul_q1_0_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ1_0_Serial_AVX2)}",
        "qmatmul_q1_0_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ1_0_Parallel_AVX2)}",
        "qmatmul_q1_0_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ1_0_Serial_Scalar)}",
        "qmatmul_q1_0_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ1_0_Parallel_Scalar)}",
        "qmatmul_q1_0_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ1_0_Serial_Scalar)}",
        "qmatmul_q1_0_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ1_0_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulQ1_0(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulQ2_0, true, null,
        "qmatmul_q2_0_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ2_0_Serial_FMA)}",
        "qmatmul_q2_0_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ2_0_Parallel_FMA)}",
        "qmatmul_q2_0_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ2_0_Serial_AVX2)}",
        "qmatmul_q2_0_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ2_0_Parallel_AVX2)}",
        "qmatmul_q2_0_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ2_0_Serial_Scalar)}",
        "qmatmul_q2_0_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ2_0_Parallel_Scalar)}",
        "qmatmul_q2_0_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ2_0_Serial_Scalar)}",
        "qmatmul_q2_0_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulQ2_0_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulQ2_0(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyQuantizedMatMulPTQ1_0, true, null,
        "qmatmul_ptq1_0_serial_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulPTQ1_0_Serial_FMA)}",
        "qmatmul_ptq1_0_parallel_fma", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulPTQ1_0_Parallel_FMA)}",
        "qmatmul_ptq1_0_serial_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulPTQ1_0_Serial_AVX2)}",
        "qmatmul_ptq1_0_parallel_avx2", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulPTQ1_0_Parallel_AVX2)}",
        "qmatmul_ptq1_0_serial_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulPTQ1_0_Serial_Scalar)}",
        "qmatmul_ptq1_0_parallel_sse", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulPTQ1_0_Parallel_Scalar)}",
        "qmatmul_ptq1_0_serial_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulPTQ1_0_Serial_Scalar)}",
        "qmatmul_ptq1_0_parallel_scalar", $"{NS}.{nameof(QuantizationKernels.QuantizedMatMulPTQ1_0_Parallel_Scalar)}")]
    public abstract unsafe void QuantizedMatMulPTQ1_0(float* input, byte* rawWeights, float* output, int M, int K, int N);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadQ8_0, true, null,
        "read_q8_0_fma", $"{NS}.{nameof(QuantizationKernels.ReadQ8_0_Scalar)}",
        "read_q8_0_avx2", $"{NS}.{nameof(QuantizationKernels.ReadQ8_0_Scalar)}",
        "read_q8_0_sse", $"{NS}.{nameof(QuantizationKernels.ReadQ8_0_Scalar)}",
        "read_q8_0_scalar", $"{NS}.{nameof(QuantizationKernels.ReadQ8_0_Scalar)}")]
    public abstract void ReadQ8_0(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadQ4_0, true, null,
        "read_q4_0_fma", $"{NS}.{nameof(QuantizationKernels.ReadQ4_0_Scalar)}",
        "read_q4_0_avx2", $"{NS}.{nameof(QuantizationKernels.ReadQ4_0_Scalar)}",
        "read_q4_0_sse", $"{NS}.{nameof(QuantizationKernels.ReadQ4_0_Scalar)}",
        "read_q4_0_scalar", $"{NS}.{nameof(QuantizationKernels.ReadQ4_0_Scalar)}")]
    public abstract void ReadQ4_0(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadQ4_1, true, null,
        "read_q4_1_fma", $"{NS}.{nameof(QuantizationKernels.ReadQ4_1_Scalar)}",
        "read_q4_1_avx2", $"{NS}.{nameof(QuantizationKernels.ReadQ4_1_Scalar)}",
        "read_q4_1_sse", $"{NS}.{nameof(QuantizationKernels.ReadQ4_1_Scalar)}",
        "read_q4_1_scalar", $"{NS}.{nameof(QuantizationKernels.ReadQ4_1_Scalar)}")]
    public abstract void ReadQ4_1(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadQ5_0, true, null,
        "read_q5_0_fma", $"{NS}.{nameof(QuantizationKernels.ReadQ5_0_Scalar)}",
        "read_q5_0_avx2", $"{NS}.{nameof(QuantizationKernels.ReadQ5_0_Scalar)}",
        "read_q5_0_sse", $"{NS}.{nameof(QuantizationKernels.ReadQ5_0_Scalar)}",
        "read_q5_0_scalar", $"{NS}.{nameof(QuantizationKernels.ReadQ5_0_Scalar)}")]
    public abstract void ReadQ5_0(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadQ5_1, true, null,
        "read_q5_1_fma", $"{NS}.{nameof(QuantizationKernels.ReadQ5_1_Scalar)}",
        "read_q5_1_avx2", $"{NS}.{nameof(QuantizationKernels.ReadQ5_1_Scalar)}",
        "read_q5_1_sse", $"{NS}.{nameof(QuantizationKernels.ReadQ5_1_Scalar)}",
        "read_q5_1_scalar", $"{NS}.{nameof(QuantizationKernels.ReadQ5_1_Scalar)}")]
    public abstract void ReadQ5_1(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadQ8_1, true, null,
        "read_q8_1_fma", $"{NS}.{nameof(QuantizationKernels.ReadQ8_1_Scalar)}",
        "read_q8_1_avx2", $"{NS}.{nameof(QuantizationKernels.ReadQ8_1_Scalar)}",
        "read_q8_1_sse", $"{NS}.{nameof(QuantizationKernels.ReadQ8_1_Scalar)}",
        "read_q8_1_scalar", $"{NS}.{nameof(QuantizationKernels.ReadQ8_1_Scalar)}")]
    public abstract void ReadQ8_1(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadQ4_NL, true, null,
        "read_q4_nl_fma", $"{NS}.{nameof(QuantizationKernels.ReadQ4_NL_Scalar)}",
        "read_q4_nl_avx2", $"{NS}.{nameof(QuantizationKernels.ReadQ4_NL_Scalar)}",
        "read_q4_nl_sse", $"{NS}.{nameof(QuantizationKernels.ReadQ4_NL_Scalar)}",
        "read_q4_nl_scalar", $"{NS}.{nameof(QuantizationKernels.ReadQ4_NL_Scalar)}")]
    public abstract void ReadQ4_NL(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadMXFP4, true, null,
        "read_mxfp4_fma", $"{NS}.{nameof(QuantizationKernels.ReadMXFP4_Scalar)}",
        "read_mxfp4_avx2", $"{NS}.{nameof(QuantizationKernels.ReadMXFP4_Scalar)}",
        "read_mxfp4_sse", $"{NS}.{nameof(QuantizationKernels.ReadMXFP4_Scalar)}",
        "read_mxfp4_scalar", $"{NS}.{nameof(QuantizationKernels.ReadMXFP4_Scalar)}")]
    public abstract void ReadMXFP4(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadIQ4_XS, true, null,
        "read_iq4_xs_fma", $"{NS}.{nameof(QuantizationKernels.ReadIQ4_XS_Scalar)}",
        "read_iq4_xs_avx2", $"{NS}.{nameof(QuantizationKernels.ReadIQ4_XS_Scalar)}",
        "read_iq4_xs_sse", $"{NS}.{nameof(QuantizationKernels.ReadIQ4_XS_Scalar)}",
        "read_iq4_xs_scalar", $"{NS}.{nameof(QuantizationKernels.ReadIQ4_XS_Scalar)}")]
    public abstract void ReadIQ4_XS(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadIQ2_XXS, true, null,
        "read_iq2_xxs_fma", $"{NS}.{nameof(QuantizationKernels.ReadIQ2_XXS_Scalar)}",
        "read_iq2_xxs_avx2", $"{NS}.{nameof(QuantizationKernels.ReadIQ2_XXS_Scalar)}",
        "read_iq2_xxs_sse", $"{NS}.{nameof(QuantizationKernels.ReadIQ2_XXS_Scalar)}",
        "read_iq2_xxs_scalar", $"{NS}.{nameof(QuantizationKernels.ReadIQ2_XXS_Scalar)}")]
    public abstract void ReadIQ2_XXS(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadIQ2_XS, true, null,
        "read_iq2_xs_fma", $"{NS}.{nameof(QuantizationKernels.ReadIQ2_XS_Scalar)}",
        "read_iq2_xs_avx2", $"{NS}.{nameof(QuantizationKernels.ReadIQ2_XS_Scalar)}",
        "read_iq2_xs_sse", $"{NS}.{nameof(QuantizationKernels.ReadIQ2_XS_Scalar)}",
        "read_iq2_xs_scalar", $"{NS}.{nameof(QuantizationKernels.ReadIQ2_XS_Scalar)}")]
    public abstract void ReadIQ2_XS(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadIQ3_XXS, true, null,
        "read_iq3_xxs_fma", $"{NS}.{nameof(QuantizationKernels.ReadIQ3_XXS_Scalar)}",
        "read_iq3_xxs_avx2", $"{NS}.{nameof(QuantizationKernels.ReadIQ3_XXS_Scalar)}",
        "read_iq3_xxs_sse", $"{NS}.{nameof(QuantizationKernels.ReadIQ3_XXS_Scalar)}",
        "read_iq3_xxs_scalar", $"{NS}.{nameof(QuantizationKernels.ReadIQ3_XXS_Scalar)}")]
    public abstract void ReadIQ3_XXS(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadIQ2_S, true, null,
        "read_iq2_s_fma", $"{NS}.{nameof(QuantizationKernels.ReadIQ2_S_Scalar)}",
        "read_iq2_s_avx2", $"{NS}.{nameof(QuantizationKernels.ReadIQ2_S_Scalar)}",
        "read_iq2_s_sse", $"{NS}.{nameof(QuantizationKernels.ReadIQ2_S_Scalar)}",
        "read_iq2_s_scalar", $"{NS}.{nameof(QuantizationKernels.ReadIQ2_S_Scalar)}")]
    public abstract void ReadIQ2_S(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadIQ3_S, true, null,
        "read_iq3_s_fma", $"{NS}.{nameof(QuantizationKernels.ReadIQ3_S_Scalar)}",
        "read_iq3_s_avx2", $"{NS}.{nameof(QuantizationKernels.ReadIQ3_S_Scalar)}",
        "read_iq3_s_sse", $"{NS}.{nameof(QuantizationKernels.ReadIQ3_S_Scalar)}",
        "read_iq3_s_scalar", $"{NS}.{nameof(QuantizationKernels.ReadIQ3_S_Scalar)}")]
    public abstract void ReadIQ3_S(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadQ2K, true, null,
        "read_q2k_fma", $"{NS}.{nameof(QuantizationKernels.ReadQ2K_Scalar)}",
        "read_q2k_avx2", $"{NS}.{nameof(QuantizationKernels.ReadQ2K_Scalar)}",
        "read_q2k_sse", $"{NS}.{nameof(QuantizationKernels.ReadQ2K_Scalar)}",
        "read_q2k_scalar", $"{NS}.{nameof(QuantizationKernels.ReadQ2K_Scalar)}")]
    public abstract void ReadQ2K(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadQ3K, true, null,
        "read_q3k_fma", $"{NS}.{nameof(QuantizationKernels.ReadQ3_K_Scalar)}",
        "read_q3k_avx2", $"{NS}.{nameof(QuantizationKernels.ReadQ3_K_Scalar)}",
        "read_q3k_sse", $"{NS}.{nameof(QuantizationKernels.ReadQ3_K_Scalar)}",
        "read_q3k_scalar", $"{NS}.{nameof(QuantizationKernels.ReadQ3_K_Scalar)}")]
    public abstract void ReadQ3K(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadQ4K, true, null,
        "read_q4k_fma", $"{NS}.{nameof(QuantizationKernels.ReadQ4K_Scalar)}",
        "read_q4k_avx2", $"{NS}.{nameof(QuantizationKernels.ReadQ4K_Scalar)}",
        "read_q4k_sse", $"{NS}.{nameof(QuantizationKernels.ReadQ4K_Scalar)}",
        "read_q4k_scalar", $"{NS}.{nameof(QuantizationKernels.ReadQ4K_Scalar)}")]
    public abstract void ReadQ4K(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadQ5K, true, null,
        "read_q5k_fma", $"{NS}.{nameof(QuantizationKernels.ReadQ5_K_Scalar)}",
        "read_q5k_avx2", $"{NS}.{nameof(QuantizationKernels.ReadQ5_K_Scalar)}",
        "read_q5k_sse", $"{NS}.{nameof(QuantizationKernels.ReadQ5_K_Scalar)}",
        "read_q5k_scalar", $"{NS}.{nameof(QuantizationKernels.ReadQ5_K_Scalar)}")]
    public abstract void ReadQ5K(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadQ6K, true, null,
        "read_q6k_fma", $"{NS}.{nameof(QuantizationKernels.ReadQ6K_Scalar)}",
        "read_q6k_avx2", $"{NS}.{nameof(QuantizationKernels.ReadQ6K_Scalar)}",
        "read_q6k_sse", $"{NS}.{nameof(QuantizationKernels.ReadQ6K_Scalar)}",
        "read_q6k_scalar", $"{NS}.{nameof(QuantizationKernels.ReadQ6K_Scalar)}")]
    public abstract void ReadQ6K(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadQ8K, true, null,
        "read_q8k_fma", $"{NS}.{nameof(QuantizationKernels.ReadQ8K_Scalar)}",
        "read_q8k_avx2", $"{NS}.{nameof(QuantizationKernels.ReadQ8K_Scalar)}",
        "read_q8k_sse", $"{NS}.{nameof(QuantizationKernels.ReadQ8K_Scalar)}",
        "read_q8k_scalar", $"{NS}.{nameof(QuantizationKernels.ReadQ8K_Scalar)}")]
    public abstract void ReadQ8K(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadF32, true, null,
        "read_f32_fma", $"{NS}.{nameof(QuantizationKernels.ReadF32_Scalar)}",
        "read_f32_avx2", $"{NS}.{nameof(QuantizationKernels.ReadF32_Scalar)}",
        "read_f32_sse", $"{NS}.{nameof(QuantizationKernels.ReadF32_Scalar)}",
        "read_f32_scalar", $"{NS}.{nameof(QuantizationKernels.ReadF32_Scalar)}")]
    public abstract void ReadF32(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadF16, true, null,
        "read_f16_fma", $"{NS}.{nameof(QuantizationKernels.ReadF16_F16C)}",
        "read_f16_avx2", $"{NS}.{nameof(QuantizationKernels.ReadF16_F16C)}",
        "read_f16_sse", $"{NS}.{nameof(QuantizationKernels.ReadF16_Scalar)}",
        "read_f16_scalar", $"{NS}.{nameof(QuantizationKernels.ReadF16_Scalar)}")]
    public abstract void ReadF16(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadBF16, true, null,
        "read_bf16_fma", $"{NS}.{nameof(QuantizationKernels.ReadBF16_Scalar)}",
        "read_bf16_avx2", $"{NS}.{nameof(QuantizationKernels.ReadBF16_Scalar)}",
        "read_bf16_sse", $"{NS}.{nameof(QuantizationKernels.ReadBF16_Scalar)}",
        "read_bf16_scalar", $"{NS}.{nameof(QuantizationKernels.ReadBF16_Scalar)}")]
    public abstract void ReadBF16(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadI8, true, null,
        "read_i8_fma", $"{NS}.{nameof(QuantizationKernels.ReadI8_Scalar)}",
        "read_i8_avx2", $"{NS}.{nameof(QuantizationKernels.ReadI8_Scalar)}",
        "read_i8_sse", $"{NS}.{nameof(QuantizationKernels.ReadI8_Scalar)}",
        "read_i8_scalar", $"{NS}.{nameof(QuantizationKernels.ReadI8_Scalar)}")]
    public abstract void ReadI8(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadI16, true, null,
        "read_i16_fma", $"{NS}.{nameof(QuantizationKernels.ReadI16_Scalar)}",
        "read_i16_avx2", $"{NS}.{nameof(QuantizationKernels.ReadI16_Scalar)}",
        "read_i16_sse", $"{NS}.{nameof(QuantizationKernels.ReadI16_Scalar)}",
        "read_i16_scalar", $"{NS}.{nameof(QuantizationKernels.ReadI16_Scalar)}")]
    public abstract void ReadI16(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadI32, true, null,
        "read_i32_fma", $"{NS}.{nameof(QuantizationKernels.ReadI32_Scalar)}",
        "read_i32_avx2", $"{NS}.{nameof(QuantizationKernels.ReadI32_Scalar)}",
        "read_i32_sse", $"{NS}.{nameof(QuantizationKernels.ReadI32_Scalar)}",
        "read_i32_scalar", $"{NS}.{nameof(QuantizationKernels.ReadI32_Scalar)}")]
    public abstract void ReadI32(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadIQ1_S, true, null,
        "read_iq1_s_fma", $"{NS}.{nameof(QuantizationKernels.ReadIQ1_S_Scalar)}",
        "read_iq1_s_avx2", $"{NS}.{nameof(QuantizationKernels.ReadIQ1_S_Scalar)}",
        "read_iq1_s_sse", $"{NS}.{nameof(QuantizationKernels.ReadIQ1_S_Scalar)}",
        "read_iq1_s_scalar", $"{NS}.{nameof(QuantizationKernels.ReadIQ1_S_Scalar)}")]
    public abstract void ReadIQ1_S(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadIQ1_M, true, null,
        "read_iq1_m_fma", $"{NS}.{nameof(QuantizationKernels.ReadIQ1_M_Scalar)}",
        "read_iq1_m_avx2", $"{NS}.{nameof(QuantizationKernels.ReadIQ1_M_Scalar)}",
        "read_iq1_m_sse", $"{NS}.{nameof(QuantizationKernels.ReadIQ1_M_Scalar)}",
        "read_iq1_m_scalar", $"{NS}.{nameof(QuantizationKernels.ReadIQ1_M_Scalar)}")]
    public abstract void ReadIQ1_M(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadTQ1_0, true, null,
        "read_tq1_0_fma", $"{NS}.{nameof(QuantizationKernels.ReadTQ1_0_Scalar)}",
        "read_tq1_0_avx2", $"{NS}.{nameof(QuantizationKernels.ReadTQ1_0_Scalar)}",
        "read_tq1_0_sse", $"{NS}.{nameof(QuantizationKernels.ReadTQ1_0_Scalar)}",
        "read_tq1_0_scalar", $"{NS}.{nameof(QuantizationKernels.ReadTQ1_0_Scalar)}")]
    public abstract void ReadTQ1_0(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadTQ2_0, true, null,
        "read_tq2_0_fma", $"{NS}.{nameof(QuantizationKernels.ReadTQ2_0_Scalar)}",
        "read_tq2_0_avx2", $"{NS}.{nameof(QuantizationKernels.ReadTQ2_0_Scalar)}",
        "read_tq2_0_sse", $"{NS}.{nameof(QuantizationKernels.ReadTQ2_0_Scalar)}",
        "read_tq2_0_scalar", $"{NS}.{nameof(QuantizationKernels.ReadTQ2_0_Scalar)}")]
    public abstract void ReadTQ2_0(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadQ1_0, true, null,
        "read_q1_0_fma", $"{NS}.{nameof(QuantizationKernels.ReadQ1_0_Scalar)}",
        "read_q1_0_avx2", $"{NS}.{nameof(QuantizationKernels.ReadQ1_0_Scalar)}",
        "read_q1_0_sse", $"{NS}.{nameof(QuantizationKernels.ReadQ1_0_Scalar)}",
        "read_q1_0_scalar", $"{NS}.{nameof(QuantizationKernels.ReadQ1_0_Scalar)}")]
    public abstract void ReadQ1_0(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadQ2_0, true, null,
        "read_q2_0_fma", $"{NS}.{nameof(QuantizationKernels.ReadQ2_0_Scalar)}",
        "read_q2_0_avx2", $"{NS}.{nameof(QuantizationKernels.ReadQ2_0_Scalar)}",
        "read_q2_0_sse", $"{NS}.{nameof(QuantizationKernels.ReadQ2_0_Scalar)}",
        "read_q2_0_scalar", $"{NS}.{nameof(QuantizationKernels.ReadQ2_0_Scalar)}")]
    public abstract void ReadQ2_0(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyReadPTQ1_0, true, null,
        "read_ptq1_0_fma", $"{NS}.{nameof(QuantizationKernels.ReadPTQ1_0_Scalar)}",
        "read_ptq1_0_avx2", $"{NS}.{nameof(QuantizationKernels.ReadPTQ1_0_Scalar)}",
        "read_ptq1_0_sse", $"{NS}.{nameof(QuantizationKernels.ReadPTQ1_0_Scalar)}",
        "read_ptq1_0_scalar", $"{NS}.{nameof(QuantizationKernels.ReadPTQ1_0_Scalar)}")]
    public abstract void ReadPTQ1_0(BinaryReader reader, Span<float> data, int n);

    [PuzzleCornerPiece(QuantizationKeys.KeyHSum256, true, null,
        "hsum_fma", $"{MH}.{nameof(MathHelpers.HSum256_Avx)}",
        "hsum_avx2", $"{MH}.{nameof(MathHelpers.HSum256_Avx)}",
        "hsum_sse3", $"{MH}.{nameof(MathHelpers.HSum256_Sse3)}",
        "hsum_sse", $"{MH}.{nameof(MathHelpers.HSum256_Sse3)}",
        "hsum_scalar", $"{MH}.{nameof(MathHelpers.HSum256_Scalar)}")]
    public abstract float HSum256(Vector256<float> v);

    [PuzzleCornerPiece(QuantizationKeys.KeyHalfToFloat, true, null,
        "halftofloat_fma", $"{NS}.{nameof(QuantizationKernels.HalfToFloat_F16C)}",
        "halftofloat_avx2", $"{NS}.{nameof(QuantizationKernels.HalfToFloat_F16C)}",
        "halftofloat_sse", $"{NS}.{nameof(QuantizationKernels.HalfToFloat_Scalar)}",
        "halftofloat_scalar", $"{NS}.{nameof(QuantizationKernels.HalfToFloat_Scalar)}")]
    public abstract float HalfToFloat(ushort half);

    [PuzzleCornerPiece(QuantizationKeys.KeyFloatToHalf, true, null,
        "floattohalf_fma", $"{NS}.{nameof(QuantizationKernels.FloatToHalf_F16C)}",
        "floattohalf_avx2", $"{NS}.{nameof(QuantizationKernels.FloatToHalf_F16C)}",
        "floattohalf_sse", $"{NS}.{nameof(QuantizationKernels.FloatToHalf_Scalar)}",
        "floattohalf_scalar", $"{NS}.{nameof(QuantizationKernels.FloatToHalf_Scalar)}")]
    public abstract ushort FloatToHalf(float f);

    [PuzzleCornerPiece(QuantizationKeys.KeyGetScaleMinK4_Scale, true, null,
        "getscalemink4_scale_fma", $"{NS}.{nameof(QuantizationKernels.GetScaleMinK4_Scale_Scalar)}",
        "getscalemink4_scale_avx2", $"{NS}.{nameof(QuantizationKernels.GetScaleMinK4_Scale_Scalar)}",
        "getscalemink4_scale_sse", $"{NS}.{nameof(QuantizationKernels.GetScaleMinK4_Scale_Scalar)}",
        "getscalemink4_scale_scalar", $"{NS}.{nameof(QuantizationKernels.GetScaleMinK4_Scale_Scalar)}")]
    public abstract unsafe byte GetScaleMinK4_Scale(int j, byte* scales);

    [PuzzleCornerPiece(QuantizationKeys.KeyGetScaleMinK4_Min, true, null,
        "getscalemink4_min_fma", $"{NS}.{nameof(QuantizationKernels.GetScaleMinK4_Min_Scalar)}",
        "getscalemink4_min_avx2", $"{NS}.{nameof(QuantizationKernels.GetScaleMinK4_Min_Scalar)}",
        "getscalemink4_min_sse", $"{NS}.{nameof(QuantizationKernels.GetScaleMinK4_Min_Scalar)}",
        "getscalemink4_min_scalar", $"{NS}.{nameof(QuantizationKernels.GetScaleMinK4_Min_Scalar)}")]
    public abstract unsafe byte GetScaleMinK4_Min(int j, byte* scales);
}
