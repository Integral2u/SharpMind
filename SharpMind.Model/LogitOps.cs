using JigSawDotNet;
using SharpMind.Core;
using SharpMind.Core.Memory;
using SharpMind.Core.Quantization;
using SharpMind.Core.Tensors;

namespace SharpMind.Model;

/// <param name="projectionWeight">The float weight, read only when <paramref name="rawWeight"/> is null.</param>
public abstract class LogitOps(Tensor<float>? projectionWeight, byte[]? rawWeight) : IDisposable
{
    private const string QKernels = $"{nameof(SharpMind)}.{nameof(Core)}.{nameof(SharpMind.Core.Quantization)}.{nameof(QuantizationKernels)}";

    protected readonly Tensor<float>? ProjectionWeight = projectionWeight;
    protected readonly byte[]? RawWeight = rawWeight;
    private readonly Q8_0WideWeights.Cache _wide = new();
    private readonly Q4KWideWeights.Cache _wideQ4K = new();
    private readonly Q6KWideWeights.Cache _wideQ6K = new();
    private WideByteWeights? _wideByte;
    private bool _wideByteTried;
    private bool _disposed;

    /// <summary>Set by <see cref="LogitOpsFactory"/> when the selected kernel is the parallel FMA Q8_0 one.</summary>
    public bool WideAllowed { get; internal set; }

    [PuzzleCornerPiece(SharpMindConfig.KeyLogit, true, null,
        "q8_0_serial_fma",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Serial_FMA)}",
        "q8_0_parallel_fma",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Parallel_FMA)}",
        "q8_0_serial_avx2",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Serial_AVX2)}",
        "q8_0_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Parallel_AVX2)}",
        "q8_0_serial_sse",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Serial_Scalar)}",
        "q8_0_parallel_sse",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Parallel_Scalar)}",
        "q8_0_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Serial_Scalar)}",
        "q8_0_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Parallel_Scalar)}",
        "q5_0_serial_fma",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Serial_FMA)}",
        "q5_0_parallel_fma",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Parallel_FMA)}",
        "q5_0_serial_avx2",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Serial_AVX2)}",
        "q5_0_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Parallel_AVX2)}",
        "q5_0_serial_sse",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Serial_Scalar)}",
        "q5_0_parallel_sse",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Parallel_Scalar)}",
        "q5_0_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Serial_Scalar)}",
        "q5_0_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Parallel_Scalar)}",
        "q6k_serial_fma",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Serial_FMA)}",
        "q6k_parallel_fma",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Parallel_FMA)}",
        "q6k_serial_avx2",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Serial_AVX2)}",
        "q6k_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Parallel_AVX2)}",
        "q6k_serial_sse",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Serial_Scalar)}",
        "q6k_parallel_sse",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Parallel_Scalar)}",
        "q6k_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Serial_Scalar)}",
        "q6k_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Parallel_Scalar)}",
        "q4_0_serial_fma",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Serial_FMA)}",
        "q4_0_parallel_fma",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Parallel_FMA)}",
        "q4_0_serial_avx2",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Serial_AVX2)}",
        "q4_0_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Parallel_AVX2)}",
        "q4_0_serial_sse",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Serial_SSE)}",
        "q4_0_parallel_sse",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Parallel_SSE)}",
        "q4_0_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Serial_Scalar)}",
        "q4_0_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Parallel_Scalar)}",
        "q4_1_serial_fma",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Serial_FMA)}",
        "q4_1_parallel_fma",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Parallel_FMA)}",
        "q4_1_serial_avx2",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Serial_AVX2)}",
        "q4_1_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Parallel_AVX2)}",
        "q4_1_serial_sse",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Serial_SSE)}",
        "q4_1_parallel_sse",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Parallel_SSE)}",
        "q4_1_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Serial_Scalar)}",
        "q4_1_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Parallel_Scalar)}",
        "q2k_serial_fma",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Serial_FMA)}",
        "q2k_parallel_fma",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Parallel_FMA)}",
        "q2k_serial_avx2",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Serial_AVX2)}",
        "q2k_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Parallel_AVX2)}",
        "q2k_serial_sse",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Serial_Scalar)}",
        "q2k_parallel_sse",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Parallel_Scalar)}",
        "q2k_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Serial_Scalar)}",
        "q2k_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Parallel_Scalar)}",
        "q3k_serial_fma",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Serial_FMA)}",
        "q3k_parallel_fma",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Parallel_FMA)}",
        "q3k_serial_avx2",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Serial_AVX2)}",
        "q3k_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Parallel_AVX2)}",
        "q3k_serial_sse",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Serial_Scalar)}",
        "q3k_parallel_sse",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Parallel_Scalar)}",
        "q3k_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Serial_Scalar)}",
        "q3k_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Parallel_Scalar)}",
        "q4k_serial_fma",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Serial_FMA)}",
        "q4k_parallel_fma",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Parallel_FMA)}",
        "q4k_serial_avx2",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Serial_AVX2)}",
        "q4k_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Parallel_AVX2)}",
        "q4k_serial_sse",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Serial_Scalar)}",
        "q4k_parallel_sse",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Parallel_Scalar)}",
        "q4k_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Serial_Scalar)}",
        "q4k_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Parallel_Scalar)}",
        "q5k_serial_fma",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Serial_FMA)}",
        "q5k_parallel_fma",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Parallel_FMA)}",
        "q5k_serial_avx2",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Serial_AVX2)}",
        "q5k_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Parallel_AVX2)}",
        "q5k_serial_sse",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Serial_Scalar)}",
        "q5k_parallel_sse",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Parallel_Scalar)}",
        "q5k_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Serial_Scalar)}",
        "q5k_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Parallel_Scalar)}",
        "q8k_serial_fma",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Serial_FMA)}",
        "q8k_parallel_fma",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Parallel_FMA)}",
        "q8k_serial_avx2",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Serial_AVX2)}",
        "q8k_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Parallel_AVX2)}",
        "q8k_serial_sse",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Serial_SSE)}",
        "q8k_parallel_sse",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Parallel_SSE)}",
        "q8k_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Serial_Scalar)}",
        "q8k_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Parallel_Scalar)}",
        "q8_1_serial_fma",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Serial_FMA)}",
        "q8_1_parallel_fma",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Parallel_FMA)}",
        "q8_1_serial_avx2",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Serial_AVX2)}",
        "q8_1_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Parallel_AVX2)}",
        "q8_1_serial_sse",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Serial_SSE)}",
        "q8_1_parallel_sse",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Parallel_SSE)}",
        "q8_1_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Serial_Scalar)}",
        "q8_1_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Parallel_Scalar)}",
        "q5_1_serial_fma",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Serial_FMA)}",
        "q5_1_parallel_fma",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Parallel_FMA)}",
        "q5_1_serial_avx2",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Serial_AVX2)}",
        "q5_1_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Parallel_AVX2)}",
        "q5_1_serial_sse",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Serial_Scalar)}",
        "q5_1_parallel_sse",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Parallel_Scalar)}",
        "q5_1_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Serial_Scalar)}",
        "q5_1_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Parallel_Scalar)}",
        "q4_nl_serial_fma",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Serial_FMA)}",
        "q4_nl_parallel_fma",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Parallel_FMA)}",
        "q4_nl_serial_avx2",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Serial_AVX2)}",
        "q4_nl_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Parallel_AVX2)}",
        "q4_nl_serial_sse",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Serial_Scalar)}",
        "q4_nl_parallel_sse",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Parallel_Scalar)}",
        "q4_nl_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Serial_Scalar)}",
        "q4_nl_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Parallel_Scalar)}",
        "mxfp4_serial_fma",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Serial_FMA)}",
        "mxfp4_parallel_fma",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Parallel_FMA)}",
        "mxfp4_serial_avx2",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Serial_AVX2)}",
        "mxfp4_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Parallel_AVX2)}",
        "mxfp4_serial_arm64",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Serial_Arm64)}",
        "mxfp4_parallel_arm64",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Parallel_Arm64)}",
        "mxfp4_serial_sse",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Serial_Scalar)}",
        "mxfp4_parallel_sse",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Parallel_Scalar)}",
        "mxfp4_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Serial_Scalar)}",
        "mxfp4_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Parallel_Scalar)}",
        "q4k_serial_arm64",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Serial_Arm64)}",
        "q4k_parallel_arm64",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Parallel_Arm64)}",
        "q6k_serial_arm64",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Serial_Arm64)}",
        "q6k_parallel_arm64",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Parallel_Arm64)}",
        "q8_0_serial_arm64",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Serial_Arm64)}",
        "q8_0_parallel_arm64", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Parallel_Arm64)}",
        "iq4_xs_serial_fma",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Serial_FMA)}",
        "iq4_xs_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Parallel_FMA)}",
        "iq4_xs_serial_avx2",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Serial_AVX2)}",
        "iq4_xs_parallel_avx2",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Parallel_AVX2)}",
        "iq4_xs_serial_arm64", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Serial_Arm64)}",
        "iq4_xs_parallel_arm64",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Parallel_Arm64)}",
        "iq4_xs_serial_sse",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Serial_Scalar)}",
        "iq4_xs_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Parallel_Scalar)}",
        "iq4_xs_serial_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Serial_Scalar)}",
        "iq4_xs_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Parallel_Scalar)}",
        "iq1_s_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_S_Serial_FMA)}",
        "iq1_s_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_S_Parallel_FMA)}",
        "iq1_s_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_S_Serial_AVX2)}",
        "iq1_s_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_S_Parallel_AVX2)}",
        "iq1_s_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_S_Serial_Scalar)}",
        "iq1_s_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_S_Parallel_Scalar)}",
        "iq1_s_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_S_Serial_Scalar)}",
        "iq1_s_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_S_Parallel_Scalar)}",
        "iq1_m_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_M_Serial_FMA)}",
        "iq1_m_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_M_Parallel_FMA)}",
        "iq1_m_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_M_Serial_AVX2)}",
        "iq1_m_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_M_Parallel_AVX2)}",
        "iq1_m_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_M_Serial_Scalar)}",
        "iq1_m_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_M_Parallel_Scalar)}",
        "iq1_m_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_M_Serial_Scalar)}",
        "iq1_m_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ1_M_Parallel_Scalar)}",
        "tq1_0_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulTQ1_0_Serial_FMA)}",
        "tq1_0_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulTQ1_0_Parallel_FMA)}",
        "tq1_0_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulTQ1_0_Serial_AVX2)}",
        "tq1_0_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulTQ1_0_Parallel_AVX2)}",
        "tq1_0_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulTQ1_0_Serial_Scalar)}",
        "tq1_0_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulTQ1_0_Parallel_Scalar)}",
        "tq1_0_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulTQ1_0_Serial_Scalar)}",
        "tq1_0_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulTQ1_0_Parallel_Scalar)}",
        "iq2_xxs_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XXS_Serial_Scalar)}",
        "iq2_xxs_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XXS_Parallel_Scalar)}",
        "iq2_xxs_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XXS_Serial_Scalar)}",
        "iq2_xxs_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XXS_Parallel_Scalar)}",
        "iq2_xxs_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XXS_Serial_Scalar)}",
        "iq2_xxs_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XXS_Parallel_Scalar)}",
        "iq2_xxs_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XXS_Serial_Scalar)}",
        "iq2_xxs_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XXS_Parallel_Scalar)}",
        "iq2_xs_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XS_Serial_Scalar)}",
        "iq2_xs_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XS_Parallel_Scalar)}",
        "iq2_xs_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XS_Serial_Scalar)}",
        "iq2_xs_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XS_Parallel_Scalar)}",
        "iq2_xs_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XS_Serial_Scalar)}",
        "iq2_xs_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XS_Parallel_Scalar)}",
        "iq2_xs_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XS_Serial_Scalar)}",
        "iq2_xs_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_XS_Parallel_Scalar)}",
        "iq3_xxs_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_XXS_Serial_Scalar)}",
        "iq3_xxs_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_XXS_Parallel_Scalar)}",
        "iq3_xxs_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_XXS_Serial_Scalar)}",
        "iq3_xxs_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_XXS_Parallel_Scalar)}",
        "iq3_xxs_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_XXS_Serial_Scalar)}",
        "iq3_xxs_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_XXS_Parallel_Scalar)}",
        "iq3_xxs_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_XXS_Serial_Scalar)}",
        "iq3_xxs_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_XXS_Parallel_Scalar)}",
        "iq2_s_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_S_Serial_Scalar)}",
        "iq2_s_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_S_Parallel_Scalar)}",
        "iq2_s_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_S_Serial_Scalar)}",
        "iq2_s_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_S_Parallel_Scalar)}",
        "iq2_s_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_S_Serial_Scalar)}",
        "iq2_s_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_S_Parallel_Scalar)}",
        "iq2_s_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_S_Serial_Scalar)}",
        "iq2_s_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ2_S_Parallel_Scalar)}",
        "iq3_s_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_S_Serial_Scalar)}",
        "iq3_s_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_S_Parallel_Scalar)}",
        "iq3_s_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_S_Serial_Scalar)}",
        "iq3_s_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_S_Parallel_Scalar)}",
        "iq3_s_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_S_Serial_Scalar)}",
        "iq3_s_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_S_Parallel_Scalar)}",
        "iq3_s_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_S_Serial_Scalar)}",
        "iq3_s_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ3_S_Parallel_Scalar)}",
        "q1_0_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ1_0_Serial_FMA)}",
        "q1_0_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ1_0_Parallel_FMA)}",
        "q1_0_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ1_0_Serial_AVX2)}",
        "q1_0_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ1_0_Parallel_AVX2)}",
        "q1_0_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ1_0_Serial_Scalar)}",
        "q1_0_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ1_0_Parallel_Scalar)}",
        "q1_0_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ1_0_Serial_Scalar)}",
        "q1_0_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ1_0_Parallel_Scalar)}",
        "q2_0_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2_0_Serial_FMA)}",
        "q2_0_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2_0_Parallel_FMA)}",
        "q2_0_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2_0_Serial_AVX2)}",
        "q2_0_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2_0_Parallel_AVX2)}",
        "q2_0_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2_0_Serial_Scalar)}",
        "q2_0_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2_0_Parallel_Scalar)}",
        "q2_0_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2_0_Serial_Scalar)}",
        "q2_0_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2_0_Parallel_Scalar)}",
        "tq2_0_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulTQ2_0_Serial_FMA)}",
        "tq2_0_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulTQ2_0_Parallel_FMA)}",
        "tq2_0_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulTQ2_0_Serial_AVX2)}",
        "tq2_0_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulTQ2_0_Parallel_AVX2)}",
        "tq2_0_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulTQ2_0_Serial_Scalar)}",
        "tq2_0_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulTQ2_0_Parallel_Scalar)}",
        "tq2_0_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulTQ2_0_Serial_Scalar)}",
        "tq2_0_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulTQ2_0_Parallel_Scalar)}",
        "ptq1_0_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulPTQ1_0_Serial_FMA)}",
        "ptq1_0_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulPTQ1_0_Parallel_FMA)}",
        "ptq1_0_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulPTQ1_0_Serial_AVX2)}",
        "ptq1_0_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulPTQ1_0_Parallel_AVX2)}",
        "ptq1_0_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulPTQ1_0_Serial_Scalar)}",
        "ptq1_0_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulPTQ1_0_Parallel_Scalar)}",
        "ptq1_0_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulPTQ1_0_Serial_Scalar)}",
        "ptq1_0_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulPTQ1_0_Parallel_Scalar)}",
        "f32_serial_fma",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF32_Serial_FMA)}",
        "f32_parallel_fma",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF32_Parallel_FMA)}",
        "f32_serial_avx2",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF32_Serial_FMA)}",
        "f32_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF32_Parallel_FMA)}",
        "f32_serial_sse",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF32_Serial_Scalar)}",
        "f32_parallel_sse",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF32_Parallel_Scalar)}",
        "f32_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF32_Serial_Scalar)}",
        "f32_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF32_Parallel_Scalar)}",
        "f16_serial_fma",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF16_Serial_FMA)}",
        "f16_parallel_fma",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF16_Parallel_FMA)}",
        "f16_serial_avx2",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF16_Serial_FMA)}",
        "f16_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF16_Parallel_FMA)}",
        "f16_serial_sse",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF16_Serial_Scalar)}",
        "f16_parallel_sse",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF16_Parallel_Scalar)}",
        "f16_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF16_Serial_Scalar)}",
        "f16_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF16_Parallel_Scalar)}",
        "bf16_serial_fma",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Serial_FMA)}",
        "bf16_parallel_fma",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Parallel_FMA)}",
        "bf16_serial_avx2",   $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Serial_FMA)}",
        "bf16_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Parallel_FMA)}",
        "bf16_serial_sse",    $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Serial_Scalar)}",
        "bf16_parallel_sse",  $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Parallel_Scalar)}",
        "bf16_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Serial_Scalar)}",
        "bf16_parallel_scalar",$"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Parallel_Scalar)}")]
    public unsafe abstract void ProjectFn(float* input, byte* rawWeights, float* output, int M, int K, int N);

    /// <summary>Quantization format of <see cref="RawWeight"/>, set by the factory.</summary>
    public QuantDType? RawDtype { get; internal set; }

    public unsafe Tensor<float> Project(Tensor<float> input, int M, int K, int N, IWorkspace? workspace = null)
    {
        var tLmHead = DecodeProfiler.Begin();
        var result = workspace != null
            ? workspace.Rent<float>([M, N])
            : new Tensor<float>(M, N);

        int paddedK = K;
        Tensor<float>? padded = null;
        if (RawWeight is not null && RawDtype is { } dtype)
        {
            int block = QuantizationOps.GetBlockSize(dtype);
            int candidate = block <= 1 ? K : (K + block - 1) / block * block;
            long rowPaddedBytes = QuantizationOps.GetRawTensorByteCount([K, N], dtype);
            long flatBytes = QuantizationOps.GetFlatTensorByteCount([K, N], dtype);
            if (candidate > K && rowPaddedBytes > flatBytes && RawWeight.Length >= rowPaddedBytes)
            {
                paddedK = candidate;
                padded = workspace != null
                    ? workspace.Rent<float>([M, paddedK])
                    : new Tensor<float>(M, paddedK);
                for (int row = 0; row < M; row++)
                {
                    Span<float> destination = padded.RowSpan(row);
                    input.RowSpan(row).CopyTo(destination);
                    destination[K..].Clear();
                }
            }
        }

        try
        {
            fixed (float* pOutput = result.Data)
            {
                if (padded is not null)
                {
                    fixed (float* pInput = padded.Data)
                    fixed (byte* pRaw = RawWeight!)
                    {
                        ProjectFn(pInput, pRaw, pOutput, M, paddedK, N);
                    }
                }
                else
                {
                    fixed (float* pInput = input.Data)
                    {
                        bool projected = false;
                        bool q4kByte = RawDtype is QuantDType.Q4_K or QuantDType.Q4_K_S or
                                QuantDType.Q4_K_M &&
                            WideByteWeights.Allowed(RawDtype!.Value);
                        if (WideAllowed && RawWeight != null)
                        {
                            if (RawDtype is QuantDType.Q8_0 && Q8_0WideWeights.Enabled &&
                                _wide.Get(RawWeight, K, N) is { } wide &&
                                wide.InFeatures == K && wide.OutFeatures == N)
                            {
                                wide.MatMul(pInput, pOutput, M);
                                projected = true;
                            }
                            else if (q4kByte &&
                                     TryWideByte(pInput, pOutput, M, K, N, RawDtype!.Value))
                            {
                                projected = true;
                            }
                            else if (RawDtype is QuantDType.Q4_K or QuantDType.Q4_K_S or QuantDType.Q4_K_M &&
                                     Q4KWideWeights.Enabled &&
                                     _wideQ4K.Get(RawWeight, K, N) is { } wide4 &&
                                     wide4.InFeatures == K && wide4.OutFeatures == N)
                            {
                                wide4.MatMul(pInput, pOutput, M);
                                projected = true;
                            }
                            else if (RawDtype is QuantDType.Q6_K or QuantDType.Q6_K_S &&
                                     Q6KWideWeights.Enabled &&
                                     _wideQ6K.Get(RawWeight, K, N) is { } wide6 &&
                                     wide6.InFeatures == K && wide6.OutFeatures == N)
                            {
                                wide6.MatMul(pInput, pOutput, M);
                                projected = true;
                            }
                            else if (RawDtype is { } byteDtype &&
                                     WideByteWeights.Allowed(byteDtype) &&
                                     TryWideByte(pInput, pOutput, M, K, N, byteDtype))
                            {
                                projected = true;
                            }
                        }

                        if (!projected && RawWeight != null)
                        {
                            fixed (byte* pRaw = RawWeight)
                            {
                                ProjectFn(pInput, pRaw, pOutput, M, K, N);
                            }
                        }
                        else if (!projected)
                        {
                            ProjectFn(pInput, (byte*)ProjectionWeight!.DataPtr, pOutput, M, K, N);
                        }
                    }
                }
            }
        }
        finally
        {
            if (padded is not null && workspace is null) padded.Dispose();
        }

        DecodeProfiler.Mark(DecodeStage.LmHead, tLmHead);
        return result;
    }

    private unsafe bool TryWideByte(float* input, float* output, int M, int K, int N,
        QuantDType dtype)
    {
        if (RawWeight is null) return false;
        if (!_wideByteTried)
        {
            _wideByte = WideByteWeights.TryCreate(RawWeight, K, N, dtype);
            _wideByteTried = true;
        }

        if (_wideByte is not { } wide) return false;
        wide.MatMul(input, output, M);
        return true;
    }

    /// <summary>Builds the head's wide repack before the first token.</summary>
    internal void PrebuildWide(int K, int N)
    {
        if (!WideAllowed || RawWeight is null || RawDtype is not { } dtype) return;

        if (dtype == QuantDType.Q8_0 && Q8_0WideWeights.Enabled)
        {
            _wide.Get(RawWeight, K, N);
            return;
        }

        if (dtype is QuantDType.Q4_K or QuantDType.Q4_K_S or QuantDType.Q4_K_M &&
            Q4KWideWeights.Enabled)
        {
            if (WideByteWeights.Allowed(dtype))
            {
                if (_wideByte is null && !_wideByteTried)
                {
                    _wideByte = WideByteWeights.TryCreate(RawWeight, K, N, dtype);
                    _wideByteTried = true;
                }
                if (_wideByte is not null) return;
            }
            _wideQ4K.Get(RawWeight, K, N);
            return;
        }

        if (dtype is QuantDType.Q6_K or QuantDType.Q6_K_S &&
            Q6KWideWeights.Enabled)
        {
            _wideQ6K.Get(RawWeight, K, N);
            return;
        }

        if (WideByteWeights.Allowed(dtype) && _wideByte is null && !_wideByteTried)
        {
            _wideByte = WideByteWeights.TryCreate(RawWeight, K, N, dtype);
            _wideByteTried = true;
        }
    }

    /// <summary>
    /// Releases the wide copies the head cached and returns their bytes to the
    /// process-wide repack budget. The raw/float weights are borrowed, not owned.
    /// </summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _wideByte?.Dispose();
        _wideByte = null;
        _wide.Clear();
        _wideQ4K.Clear();
        _wideQ6K.Clear();
        GC.SuppressFinalize(this);
    }
}
