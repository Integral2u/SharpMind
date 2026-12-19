using SharpMind.Core.Memory;
using SharpMind.Core.Tensors;
using SharpMind.Model.Layers.Attention;
using SharpMind.Model.Layers.DeltaNet;
using SharpMind.Model.Layers.Ffn;

namespace SharpMind.Model.Layers;

/// <summary>
/// One physical transformer block inside SenseNova-Loop's looped mHC interval.
/// It applies the two-stream (or four-stream) residual routing around the
/// attention/DeltaNet and FFN sublayers while reusing the ordinary inner
/// block pieces and per-visit cache supplied by <c>DecoderArch</c>.
///
/// Shape flow matches the reference <c>MHCDecoderLayer</c>:
/// <list type="bullet">
/// <item>first mHC block: expand hidden [.., H] to [.., streams*H] by copying
/// the same hidden into every stream;</item>
/// <item>middle blocks: input is already the flattened streams [.., streams*H];</item>
/// <item>last mHC block: reduce streams by their mean back to [.., H].</item>
/// </list>
/// A repeated visit to the first mHC block enters again from the reduced [.., H]
/// produced by the last block, exactly like the reference forward loop.
/// </summary>
internal sealed class MhcTransformerBlock : TransformerBlock
{
    private readonly MhcRouter _mhcAttn;
    private readonly MhcRouter _mhcFfn;
    private readonly int _hidden;
    private readonly int _streams;
    private readonly bool _isStart;
    private readonly bool _isEnd;
    private IActivationHook? _hook;

    public MhcTransformerBlock(
        int layerIdx,
        AttentionLayer? attention,
        DeltaNetLayer? deltaNet,
        FfnLayer ffn,
        NormLayer norm1,
        NormLayer norm2,
        MhcRouter mhcAttn,
        MhcRouter mhcFfn,
        int hiddenDim,
        int streams,
        bool isStart,
        bool isEnd)
        : base(layerIdx, attention, ffn, norm1, norm2, postAttnNorm: null, postFfnNorm: null,
            shortConv: null, postNormResidual: false, perLayer: null, outScale: null, deltaNet: deltaNet)
    {
        _mhcAttn = mhcAttn;
        _mhcFfn = mhcFfn;
        _hidden = hiddenDim;
        _streams = streams;
        _isStart = isStart;
        _isEnd = isEnd;
    }

    public override void SetActivationHook(IActivationHook? hook) => _hook = hook;

    public override Tensor<float> Forward(
        Tensor<float> x, IKVCache? cache, int positionOffset, bool causal,
        IWorkspace? workspace, int windowSize, Tensor<float>? perLayerInputs)
    {
        ThrowIfDisposed();
        int hidden = _hidden;
        int streams = _streams;
        int total = streams * hidden;
        int rows;
        if (x.Rank == 2)
        {
            rows = x.Shape[0];
        }
        else if (x.Rank == 3)
        {
            rows = checked(x.Shape[0] * x.Shape[1]);
        }
        else
        {
            throw new InvalidOperationException($"mHC block expects a rank-2 or rank-3 tensor, got rank {x.Rank}.");
        }

        int inputLast = x.Shape[^1];
        int expectedInput = _isStart ? hidden : total;
        if (inputLast != expectedInput)
            throw new InvalidOperationException(
                $"mHC block {_layerIdx} expected last dimension {expectedInput} " +
                $"({(_isStart ? "entering loop block" : "inside stream block")}), got {inputLast}.");

        Tensor<float> residual;
        if (_isStart)
        {
            residual = NewLike(x, total);
            var src = x.Data;
            var dst = residual.Data;
            for (int r = 0; r < rows; r++)
            {
                var row = src.Slice(r * hidden, hidden);
                for (int s = 0; s < streams; s++)
                    row.CopyTo(dst.Slice(r * total + s * hidden, hidden));
            }
        }
        else
        {
            residual = x;
        }

        // ---- attention / DeltaNet branch ----
        var attnInput = NewLike(x, hidden);
        var postAttn = new float[rows * streams];
        var mixAttn = new float[rows * streams * streams];
        _mhcAttn.Route(residual.Data, rows, attnInput.Data, postAttn, mixAttn);
        _hook?.OnPreAttention(_layerIdx, attnInput);

        var normed1 = _norm1.Forward(attnInput, workspace);
        attnInput.Dispose();
        var attnOut = FirstBranch(normed1, cache, positionOffset, causal, workspace, windowSize);
        normed1.Dispose();
        _hook?.OnPostAttention(_layerIdx, attnOut);
        MergeStreams(residual, rows, hidden, streams, attnOut.Data, postAttn, mixAttn);
        attnOut.Dispose();

        // ---- FFN branch ----
        var ffnInput = NewLike(x, hidden);
        var postFfn = new float[rows * streams];
        var mixFfn = new float[rows * streams * streams];
        _mhcFfn.Route(residual.Data, rows, ffnInput.Data, postFfn, mixFfn);

        var normed2 = _norm2.Forward(ffnInput, workspace);
        ffnInput.Dispose();
        var ffnOut = _ffn.Forward(normed2, workspace);
        normed2.Dispose();
        _hook?.OnPostFFN(_layerIdx, ffnOut);
        MergeStreams(residual, rows, hidden, streams, ffnOut.Data, postFfn, mixFfn);
        ffnOut.Dispose();

        Tensor<float> output;
        if (_isEnd)
        {
            output = NewLike(x, hidden);
            var src = residual.Data;
            var dst = output.Data;
            float invStreams = 1f / streams;
            for (int r = 0; r < rows; r++)
            {
                for (int d = 0; d < hidden; d++)
                {
                    float sum = 0f;
                    for (int s = 0; s < streams; s++)
                        sum += src[r * total + s * hidden + d];
                    dst[r * hidden + d] = sum * invStreams;
                }
            }
            // When a single layer is both start and end, residual was our own
            // expansion rather than the caller's input; release it here.
            if (!ReferenceEquals(residual, x)) residual.Dispose();
        }
        else
        {
            output = residual;
        }

        return ApplyPerLayerTail(output, perLayerInputs, workspace);
    }

    private static Tensor<float> NewLike(Tensor<float> source, int lastDim)
    {
        return source.Rank == 2
            ? new Tensor<float>(source.Shape[0], lastDim)
            : new Tensor<float>(source.Shape[0], source.Shape[1], lastDim);
    }

    private static void MergeStreams(
        Tensor<float> residual, int rows, int hidden, int streams,
        ReadOnlySpan<float> branch, ReadOnlySpan<float> post, ReadOnlySpan<float> mix)
    {
        int total = streams * hidden;
        int mixSize = streams * streams;
        var rowCopy = new float[total];
        var data = residual.Data;
        for (int r = 0; r < rows; r++)
        {
            data.Slice(r * total, total).CopyTo(rowCopy);
            var branchRow = branch.Slice(r * hidden, hidden);
            for (int a = 0; a < streams; a++)
            {
                float postA = post[r * streams + a];
                var mixRow = mix.Slice((r * streams + a) * streams, streams);
                int outBase = r * total + a * hidden;
                for (int d = 0; d < hidden; d++)
                {
                    float mixed = 0f;
                    for (int b = 0; b < streams; b++)
                        mixed += mixRow[b] * rowCopy[b * hidden + d];
                    data[outBase + d] = mixed + postA * branchRow[d];
                }
            }
        }
    }
}
