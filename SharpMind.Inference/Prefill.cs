using SharpMind.Core.Memory;
using SharpMind.Core.Tensors;
using SharpMind.Model;

namespace SharpMind.Inference;

/// <summary>
/// Shared chunked-prefill helper for the token generators.
///
/// Each generator sizes its <see cref="Core.Memory.Workspace"/> with
/// <see cref="Core.Memory.Workspace.CalculateRequiredSize"/>, which budgets for at
/// most <c>min(MaxSeqLen, 128)</c> prefill tokens. The generators used to send the
/// entire prompt to <see cref="Transformer.ForwardLastLogits"/> in one call, so a
/// prompt longer than that overflowed the workspace's bump allocator. The
/// <c>OutOfMemoryException</c> then travelled up to ChatSession's catch-all and
/// surfaced as an empty reply with no stream at all.
/// </summary>
public static class Prefill
{
    /// <summary>
    /// Legacy conservative prompt-token cap fed to a single
    /// <see cref="Transformer.ForwardLastLogits"/> call. Adaptive chunking starts
    /// from the model's workspace budget and caps at <see cref="MaxAutoChunkLength"/>;
    /// this value remains the fallback for non-contiguous KV caches and explicit caps.
    /// </summary>
    public const int MaxChunkLength = 64;

    /// <summary>
    /// Upper bound on an adaptive prefill chunk, matching
    /// <see cref="Core.Memory.Workspace.PrefillSizingTokens"/>, the token count the
    /// workspace sizing formula budgets for.
    /// </summary>
    public const int MaxAutoChunkLength = Core.Memory.Workspace.PrefillSizingTokens;

    /// <summary>
    /// Picks a prefill chunk size from the workspace's actual capacity and the model's
    /// per-token workspace estimate. The estimate already carries headroom, and this
    /// leaves another 25% unused so a prefill cannot overflow a workspace that was
    /// sized by <see cref="Core.Memory.Workspace.CalculateRequiredSize"/>. A
    /// non-contiguous KV cache keeps the old 64-token cap because its temporary K/V
    /// copy is not part of the per-token estimate. A positive
    /// <paramref name="requestedChunkLength"/> is an upper cap, not a demand.
    /// </summary>
    internal static int ResolveChunkLength(
        Transformer model,
        Core.Memory.IWorkspace workspace,
        IKVCache[]? caches,
        int requestedChunkLength = 0)
    {
        var config = model.Config;
        int cap = requestedChunkLength > 0 ? requestedChunkLength : MaxAutoChunkLength;
        cap = Math.Min(cap, MaxAutoChunkLength);

        if (caches is { Length: > 0 })
        {
            for (int i = 0; i < caches.Length; i++)
            {
                if (!caches[i].IsContiguous)
                {
                    cap = Math.Min(cap, MaxChunkLength);
                    break;
                }
            }
        }

        cap = Math.Min(cap, Math.Max(1, config.MaxSeqLen));
        if (cap <= 1) return 1;

        int workspaceLayers = Math.Max(1, config.IsLooped ? 1 : config.NumLogicalLayers);
        long perTokenBytes = Core.Memory.Workspace.EstimatePrefillTokenBytes(
            config.HiddenDim, config.FfnDim, workspaceLayers);
        long fixedBytes = (long)config.VocabSize * sizeof(float) + 4096;
        long usable = workspace.CapacityBytes - fixedBytes;
        if (usable <= 0 || perTokenBytes <= 0) return 1;

        long fit = usable * 3 / 4 / perTokenBytes;
        int resolved = (int)Math.Min(cap, Math.Min(fit, int.MaxValue));
        return Math.Max(1, resolved);
    }

    /// <summary>
    /// Runs <paramref name="promptIds"/> through the model in chunks of at most the
    /// resolved chunk length (adaptive by default, <see cref="MaxAutoChunkLength"/> at
    /// most), accumulating the KV cache.
    /// Returns the logits for the last prompt token, valid until the caller resets
    /// <paramref name="workspace"/>.
    ///
    /// <paramref name="maxChunkLength"/> optionally caps the chunk size (0 = adaptive).
    ///
    /// Chunking is numerically identical to a single-shot prefill: each chunk starts
    /// at the current cache length, so positions (learned embeddings, RoPE, KV slots)
    /// advance exactly as they would for the whole prompt at once. Every chunk but the
    /// last goes through <see cref="Transformer.ForwardFill"/>, which skips the
    /// vocabulary projection; only the final chunk goes through
    /// <see cref="Transformer.ForwardLastLogits"/>.
    ///
    /// When <paramref name="progress"/> is supplied it is invoked once per finished
    /// chunk with the overall fraction of the prompt prefilled so far (in
    /// <c>0..1</c>), on the calling thread. Useful for surfacing "Prefilling NN%"
    /// during the (potentially slow) first turn.
    ///
    /// <paramref name="startPosition"/> is the absolute position of the first prompt
    /// token. Omit it when the cache holds the full conversation prefix; pass the
    /// tracked position when sliding-window trimming has made cache length diverge
    /// from the absolute position.
    ///
    /// <paramref name="chunkCompleted"/> runs after each chunk's forward while the
    /// model's hidden states for that chunk are still valid. It receives the
    /// chunk's start (relative to <paramref name="promptIds"/>), length, and
    /// absolute position. A draft head uses it to fill its cache over the prompt
    /// without re-reading the trunk.
    /// </summary>
    public static Tensor<float> ForwardLastLogitsChunked(
        Transformer model,
        IKVCache[] caches,
        int[] promptIds,
        Core.Memory.IWorkspace workspace,
        Action<double>? progress = null,
        int? startPosition = null,
        Action<int, int, int>? chunkCompleted = null,
        int maxChunkLength = 0)
    {
        if (promptIds.Length == 0)
            throw new ArgumentException("Prompt produced no token IDs; cannot prefill.", nameof(promptIds));

        int chunkLength = ResolveChunkLength(model, workspace, caches, maxChunkLength);

        // RoPE (and learned positional embeddings) index the absolute conversation
        // position, which no longer equals cache length once a sliding-window trim
        // has dropped early rows. Callers that track that position pass it in;
        // otherwise the historical "position == cache length" rule applies.
        int position = startPosition ?? caches[0].Length;
        int positionLimit = model.Config.MaxPosition;
        if (position < 0 || (long)position + promptIds.Length > positionLimit)
        {
            throw new InvalidOperationException(
                $"Prompt positions {position}..{position + promptIds.Length - 1} exceed the model's " +
                $"context window of {positionLimit} positions. Reduce the prompt length.");
        }

        // A single chunk that fits goes straight through. One that would overflow the
        // cache takes the loop below, which trims first, like any longer prompt.
        if (promptIds.Length <= chunkLength && caches[0].Length + promptIds.Length <= caches[0].MaxSeqLen)
        {
            workspace.Reset();
            var result = RunChunk(model, caches, promptIds, 0, promptIds.Length, project: true, workspace, position)!;
            try
            {
                chunkCompleted?.Invoke(0, promptIds.Length, position);
                return result;
            }
            catch
            {
                result.Dispose();
                throw;
            }
        }

        Tensor<float>? logits = null;
        try
        {
            int processed = 0;
            int len = 0;
            for (int start = 0; start < promptIds.Length; start += len)
            {
                len = Math.Min(chunkLength, promptIds.Length - start);

                // Sliding-window safety: when the next chunk would overflow
                // the KV cache, trim to half capacity so there is room to
                // continue without throwing. This discards early prompt tokens
                // the window can no longer hold — correct for SWA models.
                if (caches[0].Length + len > caches[0].MaxSeqLen)
                {
                    int keep = Math.Max(1, caches[0].MaxSeqLen / 2);
                    for (int i = 0; i < caches.Length; i++)
                        caches[i].TrimToLast(keep);
                }

                // Cap chunk length to remaining capacity after any trim.
                int available = caches[0].MaxSeqLen - caches[0].Length;
                if (len > available) len = available;
                if (len <= 0) break;

                workspace.Reset();
                bool last = start + len >= promptIds.Length;
                logits = RunChunk(model, caches, promptIds, start, len, project: last, workspace, position + start);
                chunkCompleted?.Invoke(start, len, position + start);
                processed += len;
                progress?.Invoke((double)processed / promptIds.Length);
            }
            // Only the last chunk projects, so a cache that fills up before it leaves no logits.
            return logits ?? throw new InvalidOperationException("The KV cache has no room left for the rest of the prompt.");
        }
        catch
        {
            logits?.Dispose();
            throw;
        }
    }

    private static Tensor<float>? RunChunk(
        Transformer model,
        IKVCache[] caches,
        int[] promptIds,
        int start,
        int len,
        bool project,
        Core.Memory.IWorkspace workspace,
        int position)
    {
        using var chunkInput = workspace.Rent<int>([1, len]);
        promptIds.AsSpan(start, len).CopyTo(chunkInput.Data);
        if (!project)
        {
            model.ForwardFill(chunkInput, caches, position, workspace);
            return null;
        }
        return model.ForwardLastLogits(chunkInput, caches, position, workspace);
    }
}
