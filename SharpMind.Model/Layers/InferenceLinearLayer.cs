using JigSawDotNet;
using SharpMind.Core;
using SharpMind.Core.Memory;
using SharpMind.Core.Quantization;
using SharpMind.Core.Tensors;

namespace SharpMind.Model.Layers;

public abstract class InferenceLinearLayer : LinearLayer
{
    private const string QKernels = $"{nameof(SharpMind)}.{nameof(Core)}.{nameof(SharpMind.Core.Quantization)}.{nameof(QuantizationKernels)}";

    public byte[]? RawQuantizedData { get; set; }
    public readonly QuantDType QuantDtype;

    /// <summary>
    /// Input row length the kernels should use. This is <see cref="LinearLayer.InFeatures"/>
    /// except for a row-padded K-quant/block tensor whose row length is not block-aligned;
    /// the forward pads each input row to this length so the existing flat kernels read the
    /// GGUF row-padded blocks correctly.
    /// </summary>
    public int PaddedInFeatures { get; }

    /// <summary>True when the raw weight buffer is GGUF row-padded rather than flat.</summary>
    public bool RowPaddedKQuant { get; private set; }

    private readonly Q8_0WideWeights.Cache _wide = new();
    private readonly Q4KWideWeights.Cache _wideQ4K = new();
    private readonly Q6KWideWeights.Cache _wideQ6K = new();
    private Q8_0WideWeights? _wideDirect;
    private Q4KWideWeights? _wideQ4KDirect;
    private Q6KWideWeights? _wideQ6KDirect;
    private WideByteWeights? _wideByte;
    private bool _wideOnly;
    private bool _wideQ8Tried;
    private bool _wideQ4KTried;
    private bool _wideQ6KTried;
    private bool _wideByteTried;

    /// <summary>
    /// Set by <see cref="LinearLayerFactory"/> when the selected kernel has a wide
    /// stand-in (the parallel FMA Q8_0 or Q4_K kernel); serial or lower-tier
    /// selections keep their kernel.
    /// </summary>
    public bool WideAllowed { get; internal set; }

    /// <summary>Whether the repacked wide copy (and its raw source) is currently cached.</summary>
    internal bool HasCachedWide => _wideDirect is not null || _wide.HasSlot;

    /// <summary>Whether a Q4_K repack is currently cached.</summary>
    internal bool HasCachedQ4KWide => _wideQ4KDirect is not null || _wideQ4K.HasSlot;

    /// <summary>Whether a Q6_K repack is currently cached.</summary>
    internal bool HasCachedQ6KWide => _wideQ6KDirect is not null || _wideQ6K.HasSlot;

    /// <summary>Whether the generic byte repack is currently cached.</summary>
    internal bool HasCachedWideByte => _wideByte is not null;

    /// <summary>
    /// Turns the Q8_0 wide stand-in off for this layer and drops any repack. Streaming reloads
    /// raw buffers every token; the wide copy is rebuilt per reload (the Cache is keyed on the
    /// raw array instance) at several MiB of pinned LOH per tensor, so the standard parallel
    /// kernel is the lower-memory choice there. Full/resident mode builds the copy once.
    /// </summary>
    internal void SuppressWide()
    {
        WideAllowed = false;
        DisposeWideInstances();
    }

    private void DisposeWideInstances()
    {
        _wideDirect?.Dispose();
        _wideQ4KDirect?.Dispose();
        _wideQ6KDirect?.Dispose();
        _wideByte?.Dispose();
        _wideDirect = null;
        _wideQ4KDirect = null;
        _wideQ6KDirect = null;
        _wideByte = null;
        _wideOnly = false;
        _wideQ8Tried = false;
        _wideQ4KTried = false;
        _wideQ6KTried = false;
        _wideByteTried = false;
        _wide.Clear();
        _wideQ4K.Clear();
        _wideQ6K.Clear();
    }

    protected InferenceLinearLayer(string name, int inFeatures, int outFeatures, bool bias, Tensor<float>? weight, Tensor<float>? biasTensor, QuantDType quantDType)
        // Forward reads RawQuantizedData, never the float weight, so a null weight
        // (quantized-resident loading) must not materialise a full F32 copy —
        // that second copy is what put a 7B out of reach and OOM'd a 14B at load.
        : base(name, inFeatures, outFeatures, bias, weight, biasTensor, allocateFullWeight: false)
    {
        QuantDtype = quantDType;
        int block = QuantizationOps.GetBlockSize(quantDType);
        PaddedInFeatures = block <= 1 ? inFeatures : (inFeatures + block - 1) / block * block;
    }

    [PuzzleCornerPiece(SharpMindConfig.KeyLinear, true, null,
        "q8_0_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Serial_FMA)}",
        "q8_0_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Parallel_FMA)}",
        "q8_0_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Serial_AVX2)}",
        "q8_0_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Parallel_AVX2)}",
        "q8_0_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Serial_Scalar)}",
        "q8_0_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Parallel_Scalar)}",
        "q8_0_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Serial_Scalar)}",
        "q8_0_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Parallel_Scalar)}",
        "q5_0_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Serial_FMA)}",
        "q5_0_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Parallel_FMA)}",
        "q5_0_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Serial_AVX2)}",
        "q5_0_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Parallel_AVX2)}",
        "q5_0_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Serial_Scalar)}",
        "q5_0_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Parallel_Scalar)}",
        "q5_0_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Serial_Scalar)}",
        "q5_0_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_0_Parallel_Scalar)}",
        "q6k_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Serial_FMA)}",
        "q6k_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Parallel_FMA)}",
        "q6k_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Serial_AVX2)}",
        "q6k_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Parallel_AVX2)}",
        "q6k_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Serial_Scalar)}",
        "q6k_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Parallel_Scalar)}",
        "q6k_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Serial_Scalar)}",
        "q6k_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Parallel_Scalar)}",
        "q4_0_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Serial_FMA)}",
        "q4_0_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Parallel_FMA)}",
        "q4_0_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Serial_AVX2)}",
        "q4_0_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Parallel_AVX2)}",
        "q4_0_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Serial_SSE)}",
        "q4_0_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Parallel_SSE)}",
        "q4_0_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Serial_Scalar)}",
        "q4_0_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_0_Parallel_Scalar)}",
        "q4_1_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Serial_FMA)}",
        "q4_1_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Parallel_FMA)}",
        "q4_1_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Serial_AVX2)}",
        "q4_1_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Parallel_AVX2)}",
        "q4_1_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Serial_SSE)}",
        "q4_1_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Parallel_SSE)}",
        "q4_1_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Serial_Scalar)}",
        "q4_1_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_1_Parallel_Scalar)}",
        "q2k_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Serial_FMA)}",
        "q2k_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Parallel_FMA)}",
        "q2k_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Serial_AVX2)}",
        "q2k_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Parallel_AVX2)}",
        "q2k_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Serial_Scalar)}",
        "q2k_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Parallel_Scalar)}",
        "q2k_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Serial_Scalar)}",
        "q2k_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ2K_Parallel_Scalar)}",
        "q3k_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Serial_FMA)}",
        "q3k_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Parallel_FMA)}",
        "q3k_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Serial_AVX2)}",
        "q3k_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Parallel_AVX2)}",
        "q3k_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Serial_Scalar)}",
        "q3k_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Parallel_Scalar)}",
        "q3k_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Serial_Scalar)}",
        "q3k_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ3K_Parallel_Scalar)}",
        "q4k_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Serial_FMA)}",
        "q4k_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Parallel_FMA)}",
        "q4k_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Serial_AVX2)}",
        "q4k_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Parallel_AVX2)}",
        "q4k_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Serial_Scalar)}",
        "q4k_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Parallel_Scalar)}",
        "q4k_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Serial_Scalar)}",
        "q4k_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Parallel_Scalar)}",
        "q5k_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Serial_FMA)}",
        "q5k_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Parallel_FMA)}",
        "q5k_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Serial_AVX2)}",
        "q5k_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Parallel_AVX2)}",
        "q5k_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Serial_Scalar)}",
        "q5k_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Parallel_Scalar)}",
        "q5k_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Serial_Scalar)}",
        "q5k_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5K_Parallel_Scalar)}",
        "q8k_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Serial_FMA)}",
        "q8k_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Parallel_FMA)}",
        "q8k_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Serial_AVX2)}",
        "q8k_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Parallel_AVX2)}",
        "q8k_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Serial_SSE)}",
        "q8k_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Parallel_SSE)}",
        "q8k_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Serial_Scalar)}",
        "q8k_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8K_Parallel_Scalar)}",
        "q8_1_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Serial_FMA)}",
        "q8_1_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Parallel_FMA)}",
        "q8_1_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Serial_AVX2)}",
        "q8_1_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Parallel_AVX2)}",
        "q8_1_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Serial_SSE)}",
        "q8_1_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Parallel_SSE)}",
        "q8_1_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Serial_Scalar)}",
        "q8_1_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_1_Parallel_Scalar)}",
        "q5_1_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Serial_FMA)}",
        "q5_1_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Parallel_FMA)}",
        "q5_1_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Serial_AVX2)}",
        "q5_1_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Parallel_AVX2)}",
        "q5_1_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Serial_Scalar)}",
        "q5_1_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Parallel_Scalar)}",
        "q5_1_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Serial_Scalar)}",
        "q5_1_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ5_1_Parallel_Scalar)}",
        "q4_nl_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Serial_FMA)}",
        "q4_nl_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Parallel_FMA)}",
        "q4_nl_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Serial_AVX2)}",
        "q4_nl_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Parallel_AVX2)}",
        "q4_nl_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Serial_Scalar)}",
        "q4_nl_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Parallel_Scalar)}",
        "q4_nl_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Serial_Scalar)}",
        "q4_nl_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4_NL_Parallel_Scalar)}",
        "mxfp4_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Serial_FMA)}",
        "mxfp4_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Parallel_FMA)}",
        "mxfp4_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Serial_AVX2)}",
        "mxfp4_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Parallel_AVX2)}",
        "mxfp4_serial_arm64", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Serial_Arm64)}",
        "mxfp4_parallel_arm64", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Parallel_Arm64)}",
        "mxfp4_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Serial_Scalar)}",
        "mxfp4_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Parallel_Scalar)}",
        "mxfp4_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Serial_Scalar)}",
        "mxfp4_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulMXFP4_Parallel_Scalar)}",
        "q4k_serial_arm64", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Serial_Arm64)}",
        "q4k_parallel_arm64", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ4K_Parallel_Arm64)}",
        "q6k_serial_arm64", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Serial_Arm64)}",
        "q6k_parallel_arm64", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ6K_Parallel_Arm64)}",
        "q8_0_serial_arm64", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Serial_Arm64)}",
        "q8_0_parallel_arm64", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulQ8_0_Parallel_Arm64)}",
        "iq4_xs_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Serial_FMA)}",
        "iq4_xs_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Parallel_FMA)}",
        "iq4_xs_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Serial_AVX2)}",
        "iq4_xs_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Parallel_AVX2)}",
        "iq4_xs_serial_arm64", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Serial_Arm64)}",
        "iq4_xs_parallel_arm64", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Parallel_Arm64)}",
        "iq4_xs_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Serial_Scalar)}",
        "iq4_xs_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Parallel_Scalar)}",
        "iq4_xs_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Serial_Scalar)}",
        "iq4_xs_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulIQ4_XS_Parallel_Scalar)}",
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
        "f32_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF32_Serial_FMA)}",
        "f32_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF32_Parallel_FMA)}",
        "f32_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF32_Serial_FMA)}",
        "f32_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF32_Parallel_FMA)}",
        "f32_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF32_Serial_Scalar)}",
        "f32_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF32_Parallel_Scalar)}",
        "f32_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF32_Serial_Scalar)}",
        "f32_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF32_Parallel_Scalar)}",
        "f16_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF16_Serial_FMA)}",
        "f16_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF16_Parallel_FMA)}",
        "f16_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF16_Serial_FMA)}",
        "f16_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF16_Parallel_FMA)}",
        "f16_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF16_Serial_Scalar)}",
        "f16_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF16_Parallel_Scalar)}",
        "f16_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF16_Serial_Scalar)}",
        "f16_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulF16_Parallel_Scalar)}",
        "bf16_serial_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Serial_FMA)}",
        "bf16_parallel_fma", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Parallel_FMA)}",
        "bf16_serial_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Serial_FMA)}",
        "bf16_parallel_avx2", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Parallel_FMA)}",
        "bf16_serial_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Serial_Scalar)}",
        "bf16_parallel_sse", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Parallel_Scalar)}",
        "bf16_serial_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Serial_Scalar)}",
        "bf16_parallel_scalar", $"{QKernels}.{nameof(QuantizationKernels.QuantizedMatMulBF16_Parallel_Scalar)}")]
    public unsafe abstract void QuantizedMatMulFn(float* input, byte* rawWeights, float* output, int M, int K, int N);

    /// <summary>
    /// Float fallback for layers whose weights stay F32 (MoE routers, and any other
    /// unquantized tensor). <paramref name="w"/> is [K, N] row-major, so element (i, o)
    /// lives at w[i * N + o] — the layout <see cref="LoadWeightTransposed"/> produces.
    /// </summary>
    private static unsafe void FloatMatMul(float* input, float* w, float* output, int M, int K, int N)
    {
        for (int r = 0; r < M; r++)
        {
            float* x = input + (long)r * K;
            float* y = output + (long)r * N;
            new Span<float>(y, N).Clear();
            for (int i = 0; i < K; i++)
            {
                float xi = x[i];
                if (xi == 0f) continue;
                float* wRow = w + (long)i * N;
                for (int o = 0; o < N; o++) y[o] += xi * wRow[o];
            }
        }
    }

    public override unsafe Tensor<float> Forward(Tensor<float> input, IWorkspace? workspace = null)
    {
        ThrowIfDisposed();
        // The Matmul bucket: every linear projection in the decode step (q/k/v/o, FFN,
        // MoE router and expert weights) runs through here; the lm head does not.
        var tMatmul = DecodeProfiler.Begin();
        bool needReshape = input.Rank > 2;
        int batchSize = input.ElementCount / input.Shape[^1];
        using var flatView = needReshape ? input.Reshape(batchSize, InFeatures) : null;
        var flat = flatView ?? input;

        int m = flat.ElementCount / InFeatures;
        Tensor<float> result = workspace != null
            ? workspace.Rent<float>([m, OutFeatures])
            : new Tensor<float>(m, OutFeatures);

        var tKernel = DecodeProfiler.Begin();
        try
        {
            if (_wideOnly)
            {
                RunWideOnly(flat, result, m);
            }
            else if (RawQuantizedData is not null)
            {
                if (!RowPaddedKQuant && WideAllowed &&
                    TryWide(RawQuantizedData, flat, result, m))
                {
                    // The repacked integer kernel handled the whole tile.
                }
                else if (RowPaddedKQuant)
                {
                    // A GGUF K-quant row is padded up to a whole block. The flat kernels
                    // index blocks as col * K / blockSize, so feed them the padded K and a
                    // matching zero-padded input row: the extra products are zero and the
                    // block offsets line up with the file layout.
                    Tensor<float> padded = workspace != null
                        ? workspace.Rent<float>([m, PaddedInFeatures])
                        : new Tensor<float>(m, PaddedInFeatures);
                    try
                    {
                        for (int row = 0; row < m; row++)
                        {
                            Span<float> destination = padded.RowSpan(row);
                            flat.RowSpan(row).CopyTo(destination);
                            destination[InFeatures..].Clear();
                        }

                        fixed (byte* pRaw = RawQuantizedData)
                        {
                            QuantizedMatMulFn(
                                padded.DataPtr, pRaw, result.DataPtr, m, PaddedInFeatures, OutFeatures);
                        }
                    }
                    finally
                    {
                        if (workspace is null) padded.Dispose();
                    }
                }
                else
                {
                    fixed (byte* pRaw = RawQuantizedData)
                    {
                        QuantizedMatMulFn(flat.DataPtr, pRaw, result.DataPtr, m, InFeatures, OutFeatures);
                    }
                }
            }
            else if (QuantDtype == QuantDType.F32 && _weight.ElementCount == (long)InFeatures * OutFeatures)
            {
                // An F32 weight must not be handed to a quantized kernel: every
                // QuantizedMatMulFn reinterprets its input as (fp16 scale, int8 x 32)
                // blocks, so an F32 router like Qwen2-MoE's ffn_gate_inp came out as
                // garbage — a near-uniform softmax that routed every token to the wrong
                // experts. Do the multiply in float instead, using the same
                // [inFeatures, outFeatures] layout the loader writes (row i, column o).
                fixed (float* pWeight = _weight.Data)
                {
                    FloatMatMul(flat.DataPtr, pWeight, result.DataPtr, m, InFeatures, OutFeatures);
                }
            }
            else
            {
                throw new InvalidOperationException(
                    $"[{Name}] RawQuantizedData is null and no float fallback available " +
                    $"(dtype={QuantDtype}, weightElements={_weight.ElementCount}, " +
                    $"expected={(long)InFeatures * OutFeatures}). " +
                    $"The forward pass cannot proceed without weight data.");
            }
        }
        finally
        {
            DecodeProfiler.Mark(DecodeStage.Kernel, tKernel);
        }

        if (_bias is not null)
            AddBiasInPlace(result, batchSize);
        if (needReshape)
        {
            Span<int> outDims = stackalloc int[input.Rank];
            input.Shape.CopyDims(outDims[..^1]);
            outDims[^1] = OutFeatures;
            var reshaped = result.Reshape(outDims);
            result.Dispose();
            DecodeProfiler.Mark(DecodeStage.Matmul, tMatmul);
            return reshaped;
        }
        DecodeProfiler.Mark(DecodeStage.Matmul, tMatmul);
        return result;
    }

    /// <summary>
    /// Prepares this layer's wide repack for the fused Q/K/V path and returns it when the
    /// repack covers complete eight-row groups (no tail rows). Mirrors <see cref="TryWide"/>
    /// precedence, but only accepts the complete-group forms the fused dispatch can index.
    /// </summary>
    internal bool TryPrepareWideFusion(out WideQkvPart part)
    {
        part = default;
        if (!WideAllowed) return false;
        QuantDType dtype = QuantDtype;

        if (dtype == QuantDType.Q8_0 && Q8_0WideWeights.Enabled)
        {
            if (_wideDirect is { } direct8)
            {
                part = WideQkvPart.ForQ8_0(direct8);
                return true;
            }
            if (RawQuantizedData is not { } raw || RowPaddedKQuant || OutFeatures % 8 != 0)
                return false;
            if (!_wideQ8Tried)
            {
                _wideQ8Tried = true;
                _wideDirect = Q8_0WideWeights.TryCreate(raw, InFeatures, OutFeatures, keepSource: false);
            }
            if (_wideDirect is { } created8)
            {
                MarkWideOnly(raw);
                part = WideQkvPart.ForQ8_0(created8);
                return true;
            }
            return false;
        }

        if (dtype is QuantDType.Q4_K or QuantDType.Q4_K_S or QuantDType.Q4_K_M &&
            Q4KWideWeights.Enabled)
        {
            if (WideByteWeights.Allowed(dtype))
            {
                if (_wideByte is null && !_wideByteTried && RawQuantizedData is { } rawByte)
                {
                    _wideByte = WideByteWeights.TryCreate(rawByte, InFeatures, OutFeatures, dtype);
                    _wideByteTried = true;
                }
                if (_wideByte is { } byteQ4)
                {
                    if (RawQuantizedData is { } rawRelease) MarkWideOnly(rawRelease);
                    part = WideQkvPart.ForWideByte(byteQ4);
                    return true;
                }
            }
            if (_wideQ4KDirect is { } direct4)
            {
                part = WideQkvPart.ForQ4K(direct4);
                return true;
            }
            if (RawQuantizedData is not { } raw || RowPaddedKQuant || OutFeatures % 8 != 0)
                return false;
            if (!_wideQ4KTried)
            {
                _wideQ4KTried = true;
                _wideQ4KDirect = Q4KWideWeights.TryCreate(raw, InFeatures, OutFeatures, keepSource: false);
            }
            if (_wideQ4KDirect is { } created4)
            {
                MarkWideOnly(raw);
                part = WideQkvPart.ForQ4K(created4);
                return true;
            }
            return false;
        }

        if (dtype is QuantDType.Q6_K or QuantDType.Q6_K_S && Q6KWideWeights.Enabled)
        {
            if (_wideQ6KDirect is { } direct6)
            {
                part = WideQkvPart.ForQ6K(direct6);
                return true;
            }
            if (RawQuantizedData is not { } raw || RowPaddedKQuant || OutFeatures % 8 != 0)
                return false;
            if (!_wideQ6KTried)
            {
                _wideQ6KTried = true;
                _wideQ6KDirect = Q6KWideWeights.TryCreate(raw, InFeatures, OutFeatures, keepSource: false);
            }
            if (_wideQ6KDirect is { } created6)
            {
                MarkWideOnly(raw);
                part = WideQkvPart.ForQ6K(created6);
                return true;
            }
            return false;
        }

        if (WideByteWeights.Allowed(dtype))
        {
            if (_wideByte is { } directByte)
            {
                part = WideQkvPart.ForWideByte(directByte);
                return true;
            }
            if (RawQuantizedData is not { } raw || RowPaddedKQuant)
                return false;
            if (!_wideByteTried)
            {
                _wideByteTried = true;
                _wideByte = WideByteWeights.TryCreate(raw, InFeatures, OutFeatures, dtype);
            }
            if (_wideByte is { } createdByte)
            {
                MarkWideOnly(raw);
                part = WideQkvPart.ForWideByte(createdByte);
                return true;
            }
        }

        return false;
    }

    /// <summary>Adds this layer's bias to <paramref name="result"/> in place, if it has one.</summary>
    internal void AddBiasIfPresent(Tensor<float> result, int rows)
    {
        if (_bias is not null) AddBiasInPlace(result, rows);
    }

    /// <summary>
    /// Runs the repacked integer kernel for this layer's dtype, if one exists and
    /// its shape is supported. The raw bytes stay the fallback for tail rows and
    /// for shapes the repack refuses.
    /// </summary>
    private unsafe bool TryWide(byte[] raw, Tensor<float> flat, Tensor<float> result, int m)
    {
        // Every wide kernel groups eight output rows, so the repack covers all rows
        // only when N is a multiple of eight; otherwise the raw tensor serves the tail.
        bool completeGroups = OutFeatures % 8 == 0;

        if (QuantDtype == QuantDType.Q8_0 && Q8_0WideWeights.Enabled)
        {
            if (!_wideQ8Tried)
            {
                _wideQ8Tried = true;
                if (completeGroups)
                    _wideDirect = Q8_0WideWeights.TryCreate(
                        raw, InFeatures, OutFeatures, keepSource: false);
            }
            if (_wideDirect is { } directQ8)
            {
                directQ8.MatMul(flat.DataPtr, result.DataPtr, m);
                MarkWideOnly(raw);
                return true;
            }
            if (_wide.Get(raw, InFeatures, OutFeatures) is { } q8)
            {
                q8.MatMul(flat.DataPtr, result.DataPtr, m);
                return true;
            }
        }

        if (QuantDtype is QuantDType.Q4_K or QuantDType.Q4_K_S or QuantDType.Q4_K_M &&
            Q4KWideWeights.Enabled)
        {
            // Opt-in byte mode runs Q4_K through the generic kernel. It is tried
            // first so a budget refusal falls through to the smaller packed copy.
            if (WideByteWeights.Allowed(QuantDtype))
            {
                if (!_wideByteTried)
                {
                    _wideByte = WideByteWeights.TryCreate(
                        raw, InFeatures, OutFeatures, QuantDtype);
                    _wideByteTried = true;
                }
                if (_wideByte is { } q4Byte)
                {
                    q4Byte.MatMul(flat.DataPtr, result.DataPtr, m);
                    MarkWideOnly(raw);
                    return true;
                }
            }

            if (!_wideQ4KTried)
            {
                _wideQ4KTried = true;
                if (completeGroups)
                    _wideQ4KDirect = Q4KWideWeights.TryCreate(
                        raw, InFeatures, OutFeatures, keepSource: false);
            }
            if (_wideQ4KDirect is { } directQ4)
            {
                directQ4.MatMul(flat.DataPtr, result.DataPtr, m);
                MarkWideOnly(raw);
                return true;
            }
            if (_wideQ4K.Get(raw, InFeatures, OutFeatures) is { } q4)
            {
                q4.MatMul(flat.DataPtr, result.DataPtr, m);
                return true;
            }
        }

        if (QuantDtype is QuantDType.Q6_K or QuantDType.Q6_K_S &&
            Q6KWideWeights.Enabled)
        {
            if (!_wideQ6KTried)
            {
                _wideQ6KTried = true;
                if (completeGroups)
                    _wideQ6KDirect = Q6KWideWeights.TryCreate(
                        raw, InFeatures, OutFeatures, keepSource: false);
            }
            if (_wideQ6KDirect is { } directQ6)
            {
                directQ6.MatMul(flat.DataPtr, result.DataPtr, m);
                MarkWideOnly(raw);
                return true;
            }
            if (_wideQ6K.Get(raw, InFeatures, OutFeatures) is { } q6)
            {
                q6.MatMul(flat.DataPtr, result.DataPtr, m);
                return true;
            }
        }

        if (WideByteWeights.Allowed(QuantDtype))
        {
            if (!_wideByteTried)
            {
                _wideByte = WideByteWeights.TryCreate(
                    raw, InFeatures, OutFeatures, QuantDtype);
                _wideByteTried = true;
            }

            if (_wideByte is { } wideByte)
            {
                wideByte.MatMul(flat.DataPtr, result.DataPtr, m);
                MarkWideOnly(raw);
                return true;
            }
        }

        return false;
    }

    private unsafe void RunWideOnly(Tensor<float> flat, Tensor<float> result, int m)
    {
        if (_wideDirect is { } q8)
        {
            q8.MatMul(flat.DataPtr, result.DataPtr, m);
            return;
        }
        if (_wideQ4KDirect is { } q4)
        {
            q4.MatMul(flat.DataPtr, result.DataPtr, m);
            return;
        }
        if (_wideQ6KDirect is { } q6)
        {
            q6.MatMul(flat.DataPtr, result.DataPtr, m);
            return;
        }
        if (_wideByte is { } wideByte)
        {
            wideByte.MatMul(flat.DataPtr, result.DataPtr, m);
            return;
        }
        throw new InvalidOperationException(
            $"[{Name}] wide-only path has no repacked weights.");
    }

    /// <summary>
    /// The repack covers every row, so the layer can run from it alone. Drop the
    /// raw reference and let the binder release the owning block's reference too.
    /// </summary>
    private void MarkWideOnly(byte[] raw)
    {
        _wideOnly = true;
        RawQuantizedData = null;
        RawReleaseCallback?.Invoke(raw);
    }

    /// <summary>
    /// Builds the wide repack ahead of the first token so prefill does not pay
    /// for it. Only complete eight-row groups are built here; tail rows stay lazy.
    /// </summary>
    internal override void PrebuildWide()
    {
        if (!WideAllowed || RawQuantizedData is not { } raw) return;

        bool completeGroups = OutFeatures % 8 == 0;

        if (QuantDtype == QuantDType.Q8_0 && Q8_0WideWeights.Enabled)
        {
            if (completeGroups && _wideDirect is null)
                _wideDirect = Q8_0WideWeights.TryCreate(
                    raw, InFeatures, OutFeatures, keepSource: false);
            if (_wideDirect is not null)
            {
                MarkWideOnly(raw);
                return;
            }
            _wide.Get(raw, InFeatures, OutFeatures);
            return;
        }

        if (QuantDtype is QuantDType.Q4_K or QuantDType.Q4_K_S or QuantDType.Q4_K_M &&
            Q4KWideWeights.Enabled)
        {
            if (WideByteWeights.Allowed(QuantDtype))
            {
                if (_wideByte is null)
                    _wideByte = WideByteWeights.TryCreate(
                        raw, InFeatures, OutFeatures, QuantDtype);
                if (_wideByte is not null)
                {
                    MarkWideOnly(raw);
                    return;
                }
            }

            if (completeGroups && _wideQ4KDirect is null)
                _wideQ4KDirect = Q4KWideWeights.TryCreate(
                    raw, InFeatures, OutFeatures, keepSource: false);
            if (_wideQ4KDirect is not null)
            {
                MarkWideOnly(raw);
                return;
            }
            _wideQ4K.Get(raw, InFeatures, OutFeatures);
            return;
        }

        if (QuantDtype is QuantDType.Q6_K or QuantDType.Q6_K_S &&
            Q6KWideWeights.Enabled)
        {
            if (completeGroups && _wideQ6KDirect is null)
                _wideQ6KDirect = Q6KWideWeights.TryCreate(
                    raw, InFeatures, OutFeatures, keepSource: false);
            if (_wideQ6KDirect is not null)
            {
                MarkWideOnly(raw);
                return;
            }
            _wideQ6K.Get(raw, InFeatures, OutFeatures);
            return;
        }

        if (WideByteWeights.Allowed(QuantDtype))
        {
            if (_wideByte is null)
                _wideByte = WideByteWeights.TryCreate(
                    raw, InFeatures, OutFeatures, QuantDtype);
            if (_wideByte is not null) MarkWideOnly(raw);
        }
    }

public override void FreeFloatWeight()
    {
        // A wide-only layer released its raw bytes after a complete repack, so the
        // repack is now its only copy. Streaming still has to drop it here, or the
        // freed layer keeps its whole weight payload (and the global budget) alive.
        if (_wideOnly)
        {
            DisposeWideInstances();
            if (_ownsWeight)
                _weight.Dispose();
            _weight = new Tensor<float>(InFeatures, 1);
            _ownsWeight = true;
            return;
        }

        // F32/F16 tensors (e.g. MoE router `ffn_gate_inp`, Qwen shared-expert
        // `ffn_gate_inp_shexp`) have no raw quantized payload — the float tensor IS the
        // only copy. Freeing it left the layer holding an InFeatures-sized placeholder,
        // so the forward pass died with "weightElements=2048, expected=122880".
        if (RawQuantizedData is null)
            return;

        // Drop the repack and the raw source it roots. Streaming frees and reloads a layer
        // every forward; without this the freed layer's whole Q8_0 payload (and the ~6%
        // wider repack) stayed rooted in the cache, so a streaming load ended up holding
        // every layer's weights at once - more than a full load. The next reload installs
        // a fresh raw array and rebuilds. See Q8_0WideWeights.Cache.Clear.
        DisposeWideInstances();
        if (_ownsWeight)
            _weight.Dispose();
        _weight = new Tensor<float>(InFeatures, 1);
        _ownsWeight = true;
    }

    protected override void OnDispose()
    {
        DisposeWideInstances();
        base.OnDispose();
    }

    public override void SetRawWeight(byte[]? rawData)
    {
        // Check on arrival, not at the first matmul. The same mismatch used to
        // surface deep inside a forward pass after the model had "loaded"
        // successfully, which reads as a runtime failure rather than what it is:
        // a model whose tensor shapes do not match the architecture we derived
        // from its config. Forward keeps its own guard as defence in depth.
        if (rawData is not null)
        {
            // GGUF stores ne[0] (the quantised row, K) first, so the shape is [InFeatures,
            // OutFeatures]. Passing [OutFeatures, InFeatures] happened to agree while the
            // byte-count formula ignored which dim was the row, and diverged as soon as
            // the row length was not block-aligned.
            long expectedBytes = QuantizationOps.GetRawTensorByteCount([InFeatures, OutFeatures], QuantDtype);
            long flatBytes = QuantizationOps.GetFlatTensorByteCount([InFeatures, OutFeatures], QuantDtype);
            if (rawData.Length != expectedBytes && rawData.Length != flatBytes)
                throw new NotSupportedException(
                    $"[{Name}] weight shape does not match this architecture: dtype={QuantDtype}, " +
                    $"K={InFeatures}, N={OutFeatures} expects {expectedBytes} bytes (row-padded) or " +
                    $"{flatBytes} bytes (flat) but the model provides {rawData.Length}. The file's " +
                    "tensor size does not match the layer dimensions derived from the model config, " +
                    "so loading it would produce garbage or read past the buffer.");

            RowPaddedKQuant = expectedBytes > flatBytes && rawData.Length == expectedBytes;
        }
        else
        {
            RowPaddedKQuant = false;
        }

        RawQuantizedData = rawData;
        DisposeWideInstances();
    }
}
