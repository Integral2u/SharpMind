using SharpMind.Core.Quantization;
using SharpMind.Core.Tensors;
using SharpMind.Core.Training;
using SharpMind.Model.Config;
using SharpMind.Model.Layers;

namespace SharpMind.Model.Arch;

// DecoderArch — causal, autoregressive (GPT, LLaMA, Mistral)

/// <summary>
/// Decoder-only architecture. Each token attends only to itself and
/// tokens before it (causal mask). Used by all autoregressive LLMs.
/// </summary>
public sealed class DecoderArch : IArchitecture
{
    private readonly TransformerBlock[] _blocks;
    private readonly ModelConfig? _config;
    private readonly int _slidingWindowSize;
    private bool _disposed;
    
    private readonly List<Tensor<float>> _cachedInputs = [];

    public DecoderArch(IEnumerable<TransformerBlock> blocks, int slidingWindowSize = 0)
    {
        ArgumentNullException.ThrowIfNull(blocks);
        _blocks = [.. blocks];
        _slidingWindowSize = slidingWindowSize;
        if (_blocks.Length == 0)
            throw new ArgumentException("DecoderArch requires at least one block.", nameof(blocks));
    }

    /// <summary>
    /// Constructs the decoder from the model config so each block applies the
    /// per-layer sliding window: 0 (full causal) on full-attention layers,
    /// <see cref="ModelConfig.SlidingWindowSize"/> on sliding-window layers.
    /// </summary>
    public DecoderArch(IEnumerable<TransformerBlock> blocks, ModelConfig config)
    {
        ArgumentNullException.ThrowIfNull(blocks);
        ArgumentNullException.ThrowIfNull(config);
        _blocks = [.. blocks];
        _config = config;
        _slidingWindowSize = config.SlidingWindowSize;
        if (_blocks.Length == 0)
            throw new ArgumentException("DecoderArch requires at least one block.", nameof(blocks));
    }

    public int NumLayers => _config?.NumLogicalLayers ?? _blocks.Length;
    public TransformerBlock[] Blocks => _blocks;

    /// <summary>
    /// Shared final norm applied at loop boundaries of a looped model when
    /// <see cref="ModelConfig.SkipLoopFinalNorm"/> is false. Transformer wires
    /// its final norm here; the final loop's norm remains the usual end pass.
    /// </summary>
    public NormLayer? LoopNorm { get; set; }

    /// <summary>Optional callback invoked before each block during Forward.
    /// Used by streaming load mode to ensure the next layer's weights are
    /// loaded and the previous layer's weights are freed.</summary>
    public Action<int>? BeforeBlock { get; set; }

    /// <summary>Layer indices skipped entirely; the residual stream passes through.</summary>
    public IReadOnlySet<int>? SkipLayers { get; set; }

    public IEnumerable<Parameter> Parameters()
    {
        foreach (var block in _blocks)
            foreach (var p in block.Parameters())
                yield return p;
    }

    public bool LoadWeight(string name, ReadOnlySpan<float> data)
    {
        // Extract layer index from name - GGUF uses patterns like blk.7, layer.7, blk.7.attn_
        int layerIdx = -1;
        var match7 = RegexGenerated.LayerIndexDot7Regex.Match(name);// Regex.Match(name, @"\.(\d+)\.");  // .7. pattern
        if (!match7.Success)
            match7 = RegexGenerated.LayerIndexBlkDot7Regex.Match(name);// Regex.Match(name, @"blk\.(\d+)");   // blk.7 pattern
        if (!match7.Success)
            match7 = RegexGenerated.LayerIndexLayerDot7Regex.Match(name);// Regex.Match(name, @"layer_(\d+)"); // layer_7 pattern
        if (match7.Success && int.TryParse(match7.Groups[1].Value, out var idx))
            layerIdx = idx;
        
        // Route to correct block - if index matches, load directly
        if (layerIdx >= 0 && layerIdx < _blocks.Length)
        {
            return _blocks[layerIdx].LoadWeight(name, data);
        }
        
        // Try to find by component name prefix - e.g., "blk.7.attn_q" -> layer 7
        for (int i = 0; i < _blocks.Length; i++)
        {
            if (name.Contains($".{i}.", StringComparison.OrdinalIgnoreCase) || name.Contains($"blk.{i}", StringComparison.OrdinalIgnoreCase) || name.Contains($"layer_{i}", StringComparison.OrdinalIgnoreCase))
            {
                if (_blocks[i].LoadWeight(name, data)) return true;
            }
        }
        
        // Fallback to first block
        if (_blocks.Length > 0)
            return _blocks[0].LoadWeight(name, data);
            
        return false;
    }

    public bool SetRawWeight(string name, byte[] rawData, QuantDType dtype)
    {
        int layerIdx = -1;
        var match7 = RegexGenerated.LayerIndexDot7Regex.Match(name);// Regex.Match(name, @"\.(\d+)\.");
        if (!match7.Success)
            match7 = RegexGenerated.LayerIndexBlkDot7Regex.Match(name);// Regex.Match(name, @"blk\.(\d+)");
        if (!match7.Success)
            match7 = RegexGenerated.LayerIndexLayerDot7Regex.Match(name);// Regex.Match(name, @"layer_(\d+)");
        if (match7.Success && int.TryParse(match7.Groups[1].Value, out var idx))
            layerIdx = idx;

        if (layerIdx >= 0 && layerIdx < _blocks.Length)
            return _blocks[layerIdx].SetRawWeight(name, rawData, dtype);

        for (int i = 0; i < _blocks.Length; i++)
        {
            if (name.Contains($".{i}.", StringComparison.OrdinalIgnoreCase) || name.Contains($"blk.{i}", StringComparison.OrdinalIgnoreCase) || name.Contains($"layer_{i}", StringComparison.OrdinalIgnoreCase))
            {
                if (_blocks[i].SetRawWeight(name, rawData, dtype)) return true;
            }
        }

        if (_blocks.Length > 0)
            return _blocks[0].SetRawWeight(name, rawData, dtype);
        return false;
    }

    /// <summary>
    /// Passes hidden states through all blocks with causal masking.
    /// <paramref name="positionOffset"/> supports KV-cache decode:
    /// set to the current cache length to correctly encode positions.
    /// </summary>
    public Tensor<float> Forward(Tensor<float> hiddenStates, int positionOffset = 0, SharpMind.Core.Memory.IWorkspace? workspace = null)
    {
        return Forward(hiddenStates, [], positionOffset, workspace);
    }

    public Tensor<float> Forward(Tensor<float> hiddenStates, IKVCache[] caches, int positionOffset = 0, SharpMind.Core.Memory.IWorkspace? workspace = null, Tensor<float>? perLayerInputs = null)
    {
        ThrowIfDisposed();

        int physCount = _blocks.Length;
        bool isLooped = _config?.IsLooped ?? false;
        int logicalCount = _config?.NumLogicalLayers ?? physCount;
        if (isLooped && caches is { Length: > 0 } && caches.Length < logicalCount)
            throw new ArgumentException(
                $"Looped model needs {logicalCount} KV cache slots for {physCount} physical layers; got {caches.Length}.",
                nameof(caches));

        var current = hiddenStates;
        bool rewindScratch = isLooped && workspace is not null;

        for (int il = 0; il < logicalCount; il++)
        {
            int phys = _config is not null ? _config.PhysicalLayerIndex(il) : il;

            if (SkipLayers?.Contains(il) != true)
            {
                long scratchOffset = rewindScratch ? workspace!.UsedBytes : 0;

                BeforeBlock?.Invoke(il);

                int layerWindow = _config?.WindowSizeForLayer(phys)
                    ?? (_slidingWindowSize > 0 ? _slidingWindowSize : 0);
                // KV-sharing layers (gemma4) read another layer's cache instead of
                // their own; the source layer keeps the same attention geometry, so
                // the head dims line up. In a whole-stack looped model a shared
                // source maps to the same loop's logical slot.
                IKVCache? layerCache = null;
                if (caches is { Length: > 0 })
                {
                    int cacheIndex = il;
                    if (_config is not null && _config.HasSharedKv)
                    {
                        if (_config.HasPartialLoop)
                            throw new NotSupportedException(
                                "KV-sharing across a partial loop interval is not supported.");
                        int sourcePhys = _config.KvSourceLayer(phys);
                        cacheIndex = isLooped
                            ? (il / physCount) * physCount + sourcePhys
                            : sourcePhys;
                    }
                    if ((uint)cacheIndex < (uint)caches.Length)
                        layerCache = caches[cacheIndex];
                }
                var next = _blocks[phys].Forward(current, layerCache, positionOffset, causal: true, workspace: workspace, windowSize: layerWindow, perLayerInputs: perLayerInputs);

                // Block scratch is dead once Forward returns: ordinary blocks
                // mutate the residual in place, while mHC blocks may expand or
                // reduce the residual into a fresh tensor. Rewind so loops reuse
                // one layer's workspace instead of sizing for every logical layer.
                if (rewindScratch)
                    workspace!.Restore(scratchOffset);

                if (!ReferenceEquals(next, current) &&
                    !ReferenceEquals(current, hiddenStates) && il > 0)
                    current.Dispose();

                current = next;
            }

            // Ouro / Nanbeige: apply the shared output norm after every full-stack
            // loop except the final one, which Transformer's usual final norm covers.
            // Partial loops such as SenseNova-Loop apply it only after all visits.
            if (isLooped && _config is not null && _config.IsWholeStackLoop &&
                !_config.SkipLoopFinalNorm &&
                (il + 1) % physCount == 0 && il + 1 < logicalCount)
            {
                var loopNorm = LoopNorm
                    ?? throw new InvalidOperationException("Looped decoder requires its final norm for loop-boundary normalization.");
                loopNorm.ForwardInPlace(current);
            }
        }

        return current;
    }

    public void Backward(Tensor<float> dOutput)
    {
        ThrowIfDisposed();
        DisposeCache();
    }
    
    private void DisposeCache()
    {
        foreach (var t in _cachedInputs)
            t.Dispose();
        _cachedInputs.Clear();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        DisposeCache();
        foreach (var b in _blocks) b.Dispose();
    }

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, nameof(DecoderArch));
}
