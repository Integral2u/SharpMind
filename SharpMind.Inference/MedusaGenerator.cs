// Medusa-style speculative decoding generator.
//
// Core idea:
//   Ordinary autoregressive decoding processes one token per forward pass.
//   Medusa-style speculative decoding trains K small "draft heads" that each
//   predict a token at a different future offset from a *single* hidden state.
//   All K+1 draft tokens (the LM head's own greedy choice + K head predictions)
//   are then verified in ONE forward pass.  If the model agrees with the heads,
//   multiple tokens are accepted per forward pass instead of one.
//
// Verification pattern:
//   Round start:  logits predict token at position P  (cache length = P)
//     1.  greedy = argmax(logits)  →  token_0 at position P
//     2.  Medusa heads from normed hidden state at position P-1
//         →  token_1 (head 0), token_2 (head 1), ..., token_K (head K-1)
//     3.  Draft = [token_0, token_1, ..., token_K]  (length K+1)
//     4.  Forward(draft, startPos=P) processes all K+1 tokens as a batch:
//           verif_logits[i] predicts what comes AFTER draft[i]
//           (i.e. the token at position P+i+1)
//     5.  Verify:
//           accepted = 1  (token_0 is the LM head's own greedy choice, always accepted)
//           for i = 0..K-1:
//             if argmax(verif_logits[i]) == draft[i+1] → accepted++
//             else break
//     6.  Emit draft[0 .. accepted-1]  (positions P .. P+accepted-1)
//     7.  Prepare next round:
//           IF accepted == K+1 (all accepted):
//             bonus = argmax(verif_logits[K])   ← "free" extra token
//             emit bonus
//             ForwardLastLogits(bonus)          ← clean state for next round
//           ELSE:
//             Trim KV cache to P + accepted     ← discard rejected suffixes
//             Next round's logits = verif_logits[accepted-1]
//             Next round's hidden state = norm(_cachedHidden row accepted-1)
//
// Why this helps:
//   Without Medusa:  M tokens → M forward passes (one per token).
//   With Medusa:     If M ≤ K+1 accepted, only 1 batch forward is needed.
//                    If M = K+1, we also get a bonus token "for free",
//                    totalling K+2 tokens for 2 forward passes.
//
//   In the ideal case (well-trained heads, acceptance near K+1):
//     Speedup ≈ (K+2) / 2   (e.g. 5/2 = 2.5× for K=3)
//
//   When acceptance is low, Medusa still produces correct output because
//   every rejected token is caught by validation — correctness is identical
//   to greedy decoding, with only throughput affected.
//
// Current limitations / known issues:
//   - Heads are randomly initialised — calibration must be run separately
//     (MedusaHeads.Calibrate) before the generator produces speedups.
//   - The "bonus" all-accepted path does one extra ForwardLastLogits to
//     reset the hidden state; this slightly dilutes the peak speedup.
//   - Sliding window (TrimToLast) is used when the KV cache fills, but
//     Medusa interacts poorly with very short windows — the draft tokens
//     may reference positions that were trimmed out of attention range.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpMind.Core.Memory;
using SharpMind.Core.Tensors;
using SharpMind.Model;
using SharpMind.Model.Config;
using SharpMind.Model.Layers;

namespace SharpMind.Inference;

/// <summary>Per-generation Medusa acceptance counters.</summary>
/// <param name="Rounds">Verification rounds run.</param>
/// <param name="DraftTokensProposed">Head-predicted tokens offered for verification (token0 excluded).</param>
/// <param name="DraftTokensAccepted">Head-predicted tokens the trunk agreed with.</param>
/// <param name="BonusTokens">Extra tokens emitted after a fully accepted round.</param>
/// <param name="DecodeForwards">Trunk forwards after prefill, including replays and bonus steps.</param>
/// <param name="GeneratedTokens">Tokens emitted by this generation.</param>
public readonly record struct MedusaStats(
    int Rounds,
    int DraftTokensProposed,
    int DraftTokensAccepted,
    int BonusTokens,
    int DecodeForwards,
    int GeneratedTokens)
{
    /// <summary>Accepted head predictions divided by proposed head predictions.</summary>
    public double DraftAcceptanceRate =>
        DraftTokensProposed == 0 ? 0 : (double)DraftTokensAccepted / DraftTokensProposed;

    /// <summary>Trunk forwards per emitted token; lower is better.</summary>
    public double ForwardsPerToken =>
        GeneratedTokens == 0 ? 0 : (double)DecodeForwards / GeneratedTokens;
}

public sealed class MedusaGenerator<T> : IGenerator<T> where T : IKVCacheBuilder, new()
{
    public string Name { get; init; } = "Medusa";
    public IReadOnlyList<IKVCache> Caches => _caches;

    /// <summary>Acceptance and forward counters for the last generation.</summary>
    public MedusaStats Stats { get; private set; }

    /// <summary>Calibration result of the heads, or null when they were not calibrated.</summary>
    public MedusaCalibrationResult? Calibration => _medusaHeads.LastCalibration;
    private readonly Transformer _model;
    private readonly Tokenization.Tokenizer _tokenizer;
    private readonly IKVCache[] _caches;
    private readonly Random _defaultRng;
    private readonly IWorkspace _workspace;
    private readonly MedusaHeads _medusaHeads;
    /// <summary>Recurrent caches cannot rewind; roll a rejected round back via snapshot + replay.</summary>
    private readonly bool _replayOnRollback;

    // _normedHiddenScratch caches the RMS-normed hidden state that feeds the Medusa heads.
    // It is refilled every round from _cachedHidden (maintained by Transformer) after
    // verifying and accepting a prefix.  We keep a float[] copy rather than a Tensor
    // because the Medusa heads' Predict() takes a Span<float> and we need the normed
    // values to survive workspace resets.
    private readonly float[] _normedHiddenScratch;

    // Scratch buffer for the K+1 draft tokens.  Index 0 = LM head greedy choice,
    // indices 1..K = Medusa head predictions.  The Predict() call writes directly
    // into slots 1..K.
    private readonly int[] _draftScratch;
    /// <summary>Absolute position of the next token; diverges from cache length after a trim.</summary>
    private int _position;
    /// <summary>Token ids resident in the caches, when the generator can vouch for them.</summary>
    private List<int>? _cacheTokens;
    /// <summary>Ids emitted by the current generation.</summary>
    private List<int>? _generatedIds;
    private float[]? _maskScratch;
    private bool _disposed;
    private readonly bool _addBos;
    private readonly bool _addEos;

    /// <summary>
    /// Optional progress callback for the chunked prefill phase: invoked once per
    /// chunk with the overall fraction (0..1) of the prompt prefilled so far.
    /// See <see cref="Prefill.ForwardLastLogitsChunked"/>.
    /// </summary>
    public Action<double>? PrefillProgress { get; set; }

    /// <summary>Invoked once for every token appended to <see cref="CurrentGeneratedIds"/>.</summary>
    public Action<int>? OnTokenGenerated;

    public MedusaGenerator(
        Transformer model,
        Tokenization.Tokenizer tokenizer,
        bool addBos, bool addEos,
        MedusaHeads medusaHeads,
        IKVCache[]? caches = null,
        int? seed = null,
        int? maxCacheLen = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(medusaHeads);
        _addBos = addBos;
        _addEos = addEos;
        _model = model;
        _tokenizer = tokenizer;
        _medusaHeads = medusaHeads;
        
        if (caches != null)
        {
            _caches = caches;
        }
        else
        {
            int numLayers = model.Config.NumLogicalLayers;
            int maxSeqLen = ModelConfig.ComputeMaxCacheLength(model.Config, maxCacheLen);
            int numKvHeads = model.Config.NumKvHeads;

            _caches = new IKVCache[numLayers];
            for (int i = 0; i < numLayers; i++)
            {
                int phys = model.Config.PhysicalLayerIndex(i);
                _caches[i] = model.Config.IsShortConvLayer(phys)
                    ? new ShortConvCache(model.Config.ShortConvCacheLength - 1, model.Config.HiddenDim, 1, maxSeqLen)
                    : model.Config.IsRecurrentLayer(phys)
                        ? new DeltaNetCache(model.Config.SsmConvKernel, model.Config.SsmConvDim,
                            model.Config.SsmTimeStepRank, model.Config.SsmStateSize,
                            model.Config.SsmValueHeadDim, 1, maxSeqLen)
                        : model.Config.IsMla
                            ? new T().CreateMlaKvCache(1, maxSeqLen,
                                model.Config.KvLoraRank + model.Config.MlaRopeHeadDim)
                            : new T().CreateKVCache(1, numKvHeads, maxSeqLen, model.Config.HeadDimForLayer(phys));
            }
        }

        // Looped blocks rewind their scratch after each logical layer, so their
        // workspace only needs one layer's budget (see DecoderArch.Forward).
        int workspaceLayers = model.Config.IsLooped ? 1 : model.Config.NumLogicalLayers;
        _workspace = MemoryHelpers.CreateWorkspace(
            Workspace.CalculateRequiredSize(
                model.Config.HiddenDim, model.Config.FfnDim, model.Config.VocabSize,
                workspaceLayers, model.Config.MaxSeqLen));

        _defaultRng = seed.HasValue ? new Random(seed.Value) : Random.Shared;
        _normedHiddenScratch = new float[model.Config.HiddenDim];
        _draftScratch = new int[medusaHeads.NumHeads + 1];
        _position = _caches[0].Length;
        _cacheTokens = _caches[0].Length == 0 ? [] : null;
        foreach (var cache in _caches)
            if (!cache.SupportsTruncate) { _replayOnRollback = true; break; }
    }

    // IGenerator<T> implementation

    public async IAsyncEnumerable<string> GenerateAsync(
        string prompt,
        SamplingConfig? sampling = null,
        GenerationConfig? generation = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        int[] promptIds = _tokenizer.Encode(prompt, _addBos, _addEos);
        if (promptIds.Length == 0)
            throw new InvalidOperationException("Prompt produced no token IDs; cannot generate.");
        await foreach (var fragment in GenerateCoreAsync(promptIds, sampling, generation, cancellationToken))
            yield return fragment;
    }

    public async IAsyncEnumerable<string> GenerateFromTokensAsync(
        int[] promptIds,
        SamplingConfig? sampling = null,
        GenerationConfig? generation = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        if (promptIds.Length == 0)
            throw new InvalidOperationException("Prompt produced no token IDs; cannot generate.");
        await foreach (var fragment in GenerateCoreAsync(promptIds, sampling, generation, cancellationToken))
            yield return fragment;
    }

    // Core generation loop

    private async IAsyncEnumerable<string> GenerateCoreAsync(
        int[] promptIds,
        SamplingConfig? sampling,
        GenerationConfig? generation,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        await Task.CompletedTask;
        ThrowIfDisposed();
        Stats = default;

        var sampleCfg = sampling ?? SamplingConfig.Greedy;
        var genCfg = generation ?? GenerationConfig.Default;
        sampleCfg.Constraint?.Reset();
        var constraint = sampleCfg.Constraint;

        var rateTracker = new TokenRateTracker(windowSize: 10);
        rateTracker.Start();

        int hiddenDim = _model.Config.HiddenDim;
        int vocabSize = _model.Config.VocabSize;
        int numHeads = _medusaHeads.NumHeads;
        int draftLen = numHeads + 1; // LM-head greedy + K head predictions

        if (_maskScratch is null || _maskScratch.Length < vocabSize)
            _maskScratch = new float[vocabSize];
        float[] mask = _maskScratch;
        bool grammarDead = false;

        // Prefill
        // Process the full prompt (in chunks that fit the workspace; see
        // Prefill). After this, the KV cache has promptLen entries and
        // logitsTensor predicts the very next token.
        int posOffset = _position;
        if (_cacheTokens is not null && _cacheTokens.Count != _caches[0].Length) _cacheTokens = null;
        if (_cacheTokens is not null && _caches[0].Length + promptIds.Length > _caches[0].MaxSeqLen)
            _cacheTokens = null;
        Tensor<float>? logitsTensor = Prefill.ForwardLastLogitsChunked(
            _model, _caches, promptIds, _workspace, PrefillProgress, startPosition: posOffset);
        _cacheTokens?.AddRange(promptIds);

        try
        {
            int promptLen = promptIds.Length;
            var generatedIds = _generatedIds = new List<int>(genCfg.MaxNewTokens);
            var decodedSoFar = new System.Text.StringBuilder();
            var rng = sampleCfg.Seed.HasValue
                ? new Random(sampleCfg.Seed.Value)
                : _defaultRng;

            _position = posOffset + promptLen;
            int maxPosition = _model.Config.MaxPosition;
            int[] scratchOne = new int[1];

            // Extract the normed hidden state for the last prompt position.
            // After a chunked prefill _cachedHidden holds only the last prefill
            // chunk [1, chunkLen, H] pre-norm, so the last prompt token is its
            // final row; RefillNormedHidden copies that row, norms it, and stores
            // it into _normedHiddenScratch for the first Medusa prediction.
            RefillNormedHidden((_model.LastCachedHidden?.Shape[1] ?? 1) - 1);

            // Decode loop
            while (generatedIds.Count < genCfg.MaxNewTokens)
            {
                cancellationToken.ThrowIfCancellationRequested();

                ReadOnlySpan<float> curLogits = logitsTensor.Data[..vocabSize];
                GeneratorDiagnostics.PrintTopLogits(_tokenizer, generatedIds.Count, curLogits);

                // Use the slots that are left: fewer heads when the context tail or
                // the token budget is short. A bonus step only runs when both the
                // context and MaxNewTokens have room for one more token.
                int remaining = maxPosition - _position;
                int canEmit = genCfg.MaxNewTokens - generatedIds.Count;
                if (remaining <= 0 || canEmit <= 0) break;
                int roundDrafts = Math.Min(draftLen, Math.Min(remaining, canEmit));
                int roundHeads = roundDrafts - 1;
                bool bonusCanFit = _position + roundDrafts < maxPosition
                    && generatedIds.Count + roundDrafts < genCfg.MaxNewTokens;
                int cacheSlots = roundDrafts + (bonusCanFit ? 1 : 0);

                // 1. Greedy sample: the LM head's best guess for the next token.
                //    This is always the first draft token.
                int token0;
                if (constraint is not null)
                {
                    curLogits.CopyTo(mask.AsSpan(0, vocabSize));
                    Span<float> t0Logits = mask.AsSpan(0, vocabSize);
                    constraint.Apply(t0Logits);
                    if (constraint.IsDead)
                    {
                        grammarDead = true;
                        break;
                    }
                    token0 = Sampler.Sample(t0Logits, SamplingConfig.Greedy, rng);
                    // token_0 is always accepted, so advance the grammar cursor now.
                    constraint.Accept(token0);
                }
                else
                {
                    token0 = Sampler.Sample(curLogits, SamplingConfig.Greedy, rng);
                }
                _draftScratch[0] = token0;

                // 2. Run the Medusa draft heads.  Each head is a small MLP
                //    (Linear + SiLU + shared LM-head projection) that predicts
                //    a token at a different future offset from the *same* normed
                //    hidden state.  Predictions go into _draftScratch[1..K].
                if (roundHeads > 0)
                {
                    _medusaHeads.Predict(
                        _normedHiddenScratch,
                        _draftScratch.AsSpan(1, roundHeads));
                }

                // Keep trim at round boundaries so the snapshot and batch forward
                // never straddle a moved prefix. The round needs its slots free.
                if (_caches[0].Length + cacheSlots > _caches[0].MaxSeqLen)
                {
                    int keep = genCfg is { SlidingWindowSize: > 0 }
                        ? genCfg.SlidingWindowSize
                        : _caches[0].MaxSeqLen / 2;
                    keep = Math.Min(keep, Math.Max(1, _caches[0].MaxSeqLen - cacheSlots));
                    if (keep >= _caches[0].MaxSeqLen)
                        keep = Math.Max(1, _caches[0].MaxSeqLen / 2);
                    for (int i = 0; i < _caches.Length; i++)
                        _caches[i].TrimToLast(keep);
                    _cacheTokens = null;
                }

                // 3. Snapshot cache length before verification so we can trim
                //    back if some draft tokens are rejected.
                int cacheLenBefore = _caches[0].Length;
                int posBefore = _position;
                object?[]? rollbackSnapshots = null;
                if (_replayOnRollback && roundDrafts > 1)
                {
                    rollbackSnapshots = new object?[_caches.Length];
                    for (int i = 0; i < _caches.Length; i++)
                        rollbackSnapshots[i] = _caches[i].Snapshot();
                }

                // 4. Batch-forward this round's draft tokens.
                //    Forward(draft) extends the KV cache by roundDrafts positions
                //    and returns logits [1, roundDrafts, V].
                Tensor<float> prevLogits = logitsTensor;
                logitsTensor = null;
                _workspace.Reset();
                using var draftInput = _workspace.Rent<int>([1, roundDrafts]);
                for (int i = 0; i < roundDrafts; i++)
                    draftInput.Data[i] = _draftScratch[i];
                var verifLogits = _model.Forward(
                    draftInput, _caches, _position, _workspace);
                prevLogits.Dispose();

                // 5. Verify the draft prefix.
                //    verif_logits[0].argmax should equal draft[1] (head 0's prediction)
                //    verif_logits[1].argmax should equal draft[2] (head 1's prediction)
                //    ...
                //    verif_logits[K-1].argmax should equal draft[K] (head K-1's prediction)
                //
                //    token_0 is always accepted because it was the LM head's own
                //    greedy choice; verification begins at offset 0.
                //
                //    If a head's prediction disagrees with the model, all subsequent
                //    draft tokens are rejected.  This guarantees that the output is
                //    *identical* to greedy decoding — Medusa only changes throughput.
                int accepted = 1;
                for (int i = 0; i < roundHeads; i++)
                {
                    ReadOnlySpan<float> verifSlice =
                        verifLogits.Data.Slice(i * vocabSize, vocabSize);
                    int verifGreedy;
                    if (constraint is not null)
                    {
                        verifSlice.CopyTo(mask.AsSpan(0, vocabSize));
                        Span<float> vLogits = mask.AsSpan(0, vocabSize);
                        constraint.Apply(vLogits);
                        if (constraint.IsDead)
                        {
                            grammarDead = true;
                            break;
                        }
                        verifGreedy = Sampler.Sample(vLogits, SamplingConfig.Greedy, rng);
                    }
                    else
                    {
                        verifGreedy = Sampler.Sample(verifSlice, SamplingConfig.Greedy, rng);
                    }
                    if (verifGreedy == _draftScratch[i + 1])
                    {
                        accepted++;
                        constraint?.Accept(_draftScratch[i + 1]);
                    }
                    else
                    {
                        break;
                    }
                }

                Stats = Stats with
                {
                    Rounds = Stats.Rounds + 1,
                    DraftTokensProposed = Stats.DraftTokensProposed + roundHeads,
                    DraftTokensAccepted = Stats.DraftTokensAccepted + Math.Max(0, accepted - 1),
                    DecodeForwards = Stats.DecodeForwards + 1,
                };

                // 6. Emit accepted tokens one-by-one (needed for streaming).
                bool stopHit = false;
                for (int i = 0; i < accepted; i++)
                {
                    int tid = _draftScratch[i];
                    generatedIds.Add(tid);
                    Stats = Stats with { GeneratedTokens = Stats.GeneratedTokens + 1 };
                    OnTokenGenerated?.Invoke(tid);
                    rateTracker.RecordToken();
                    TimeToFirstToken = rateTracker.TimeToFirstToken;
                    TokensPerSecond = rateTracker.RollingTokensPerSecond;
                    CumulativeTokensPerSecond = rateTracker.CumulativeTokensPerSecond;

                    scratchOne[0] = tid;
                    string fragment = _tokenizer.Decode(
                        scratchOne.AsSpan(0, 1), skipSpecials: true).Replace("\uFFFD", "");
                    decodedSoFar.Append(fragment);

                    ReadOnlySpan<char> decoded = decodedSoFar.ToString().AsSpan();
                    int stopAt = int.MaxValue;
                    foreach (string stop in genCfg.StopStrings)
                    {
                        int idx = decoded.IndexOf(stop.AsSpan());
                        if (idx >= 0)
                        {
                            stopHit = true;
                            if (idx < stopAt) stopAt = idx;
                        }
                    }

                    if (stopHit)
                    {
                        // Keep the fragment text that precedes the stop string.
                        int fragStart = decodedSoFar.Length - fragment.Length;
                        int keep = Math.Clamp(stopAt - fragStart, 0, fragment.Length);
                        fragment = keep < fragment.Length ? fragment[..keep] : fragment;
                        decodedSoFar.Length = fragStart + keep;
                    }

                    if (genCfg.Stream && fragment.Length > 0)
                        yield return fragment;

                    if (stopHit || genCfg.StopTokenIds.Contains(tid))
                        break;
                }
                // A stop can leave the unverified draft suffix in the cache; the
                // resident ids are no longer a clean prefix, so stop vouching.
                if (stopHit) { _cacheTokens = null; break; }
                if (generatedIds.Count > 0 &&
                    genCfg.StopTokenIds.Contains(generatedIds[^1]))
                {
                    _cacheTokens = null;
                    break;
                }
                if (grammarDead) { _cacheTokens = null; break; }

                // 7. Prepare the starting state for the next round.
                //    Two cases depending on whether all K+1 draft tokens were accepted.
                if (accepted == roundDrafts)
                {
                    if (_cacheTokens is not null)
                        for (int i = 0; i < roundDrafts; i++) _cacheTokens.Add(_draftScratch[i]);

                    // The context tail may have room for the drafts but not the bonus.
                    if (!bonusCanFit)
                    {
                        _position += roundDrafts;
                        break;
                    }

                    // All accepted: emit the bonus token
                    // verif_logits[K] predicts what comes after the last draft
                    // token (draft[K]).  We sample this greedily as the "bonus"
                    // — an un-verified token that we accept optimistically.
                    // (This is the standard speculative-decoding bonus step.)
                    int bonus;
                    if (constraint is not null)
                    {
                        verifLogits.Data.Slice(roundHeads * vocabSize, vocabSize)
                            .CopyTo(mask.AsSpan(0, vocabSize));
                        Span<float> bonusLogits = mask.AsSpan(0, vocabSize);
                        constraint.Apply(bonusLogits);
                        if (constraint.IsDead)
                            break;
                        bonus = Sampler.Sample(bonusLogits, SamplingConfig.Greedy, rng);
                        constraint.Accept(bonus);
                    }
                    else
                    {
                        bonus = Sampler.Sample(
                            verifLogits.Data.Slice(roundHeads * vocabSize, vocabSize),
                            SamplingConfig.Greedy, rng);
                    }
                    generatedIds.Add(bonus);
                    Stats = Stats with
                    {
                        BonusTokens = Stats.BonusTokens + 1,
                        DecodeForwards = Stats.DecodeForwards + 1,
                        GeneratedTokens = Stats.GeneratedTokens + 1,
                    };
                    OnTokenGenerated?.Invoke(bonus);
                    rateTracker.RecordToken();
                    TimeToFirstToken = rateTracker.TimeToFirstToken;
                    TokensPerSecond = rateTracker.RollingTokensPerSecond;
                    CumulativeTokensPerSecond = rateTracker.CumulativeTokensPerSecond;

                    scratchOne[0] = bonus;
                    string bonusFragment = _tokenizer.Decode(
                        scratchOne.AsSpan(0, 1), skipSpecials: true).Replace("\uFFFD", "");
                    decodedSoFar.Append(bonusFragment);

                    if (genCfg.Stream && bonusFragment.Length > 0)
                        yield return bonusFragment;

                    if (genCfg.StopTokenIds.Contains(bonus))
                        break;

                    // Sliding window: if the KV cache is full, keep only the
                    // last windowSize (or maxSeqLen/2) positions.
                    if (_caches[0].IsFull)
                    {
                        int keep = genCfg is { SlidingWindowSize: > 0 }
                            ? genCfg.SlidingWindowSize
                            : _caches[0].MaxSeqLen / 2;
                        if (keep >= _caches[0].MaxSeqLen)
                            keep = Math.Max(1, _caches[0].MaxSeqLen / 2);
                        for (int i = 0; i < _caches.Length; i++)
                            _caches[i].TrimToLast(keep);
                        _cacheTokens = null;
                    }

                    _position += roundDrafts;

                    // The bonus token was sampled but never forwarded through
                    // the model.  We need a clean hidden + KV state for the
                    // next round, so we do a single ForwardLastLogits step.
                    // This extra pass slightly reduces the peak speedup, but
                    // it guarantees correct hidden state for the next Medusa
                    // prediction.
                    Tensor<float>? bonusPrev = verifLogits;
                    verifLogits = null;
                    _workspace.Reset();
                    using var bonusInput = _workspace.Rent<int>([1, 1]);
                    bonusInput.Data[0] = bonus;
                    logitsTensor = _model.ForwardLastLogits(
                        bonusInput, _caches, _position, _workspace);
                    bonusPrev.Dispose();
                    _position++;
                    _cacheTokens?.Add(bonus);

                    // After single-token ForwardLastLogits, _cachedHidden is
                    // [1, 1, H] and already final-normed (ForwardInPlace).
                    // We copy directly into _normedHiddenScratch.
                    var ch = _model.LastCachedHidden;
                    ch?.Data[..hiddenDim].CopyTo(_normedHiddenScratch);
                }
                else
                {
                    // Partial acceptance: trim and re-extract state
                    int lastAcceptedIdx = accepted - 1;

                    // Remove the rejected suffix from every layer's KV cache.
                    // After Forward(draft), the cache was extended by draftLen
                    // positions; keeping only cacheLenBefore + accepted entries
                    // discards the unverified suffix.
                    var nextLogits = new Tensor<float>(1, vocabSize);
                    verifLogits.Data.Slice(lastAcceptedIdx * vocabSize, vocabSize)
                        .CopyTo(nextLogits.Data);

                    bool replayed = false;
                    if (_replayOnRollback && rollbackSnapshots is not null)
                    {
                        // Recurrent state cannot be truncated: restore the round-start
                        // snapshot, then replay the accepted tokens so both KV and
                        // short-conv state describe the accepted prefix.
                        for (int i = 0; i < _caches.Length; i++)
                            _caches[i].Restore(rollbackSnapshots[i]);
                        _position = posBefore;
                        if (accepted > 0)
                        {
                            _workspace.Reset();
                            using var replayInput = _workspace.Rent<int>([1, accepted]);
                            _draftScratch.AsSpan(0, accepted).CopyTo(replayInput.Data);
                            _model.ForwardFill(replayInput, _caches, _position, _workspace);
                            Stats = Stats with { DecodeForwards = Stats.DecodeForwards + 1 };
                            _position += accepted;
                        }
                        replayed = true;
                    }
                    else
                    {
                        for (int i = 0; i < _caches.Length; i++)
                            _caches[i].Truncate(cacheLenBefore + accepted);
                    }

                    if (_cacheTokens is not null)
                        for (int i = 0; i < accepted; i++) _cacheTokens.Add(_draftScratch[i]);

                    // Sliding window check (same as above).
                    if (_caches[0].IsFull)
                    {
                        int keep = genCfg is { SlidingWindowSize: > 0 }
                            ? genCfg.SlidingWindowSize
                            : _caches[0].MaxSeqLen / 2;
                        if (keep >= _caches[0].MaxSeqLen)
                            keep = Math.Max(1, _caches[0].MaxSeqLen / 2);
                        for (int i = 0; i < _caches.Length; i++)
                            _caches[i].TrimToLast(keep);
                        _cacheTokens = null;
                    }

                    // The next round's starting logits come from the last accepted
                    // position's verification logits.  These predict what token
                    // follows the last accepted token — exactly what we need to
                    // start the next draft.
                    //
                    // We MUST copy the data out of verifLogits (a workspace-rented
                    // tensor) because the workspace will be Reset on the next round.
                    logitsTensor = nextLogits;
                    verifLogits.Dispose();

                    // Re-norm the hidden state row for the last accepted position.
                    // _cachedHidden after Forward(draft) is [1, draftLen, H]
                    // pre-norm arch output.  We copy row (lastAcceptedIdx),
                    // apply final RMSNorm, and store in _normedHiddenScratch
                    // for the next Medusa prediction.
                    //
                    // Important correctness note: the hidden state at this row
                    // was computed with *only* the accepted prefix as context
                    // (causal masking prevents later positions from influencing
                    // earlier ones).  The rejected suffix does NOT pollute it.
                    RefillNormedHidden(replayed ? accepted - 1 : lastAcceptedIdx);

                    _position = posBefore + accepted;
                }
            }

            // Non-streaming: yield the full decoded text at the end.
            if (!genCfg.Stream)
            {
                string full = _tokenizer.Decode(
                    CollectionsMarshal.AsSpan(generatedIds), skipSpecials: true).Replace("\uFFFD", "");
                if (full.Length > 0)
                    yield return full;
            }
        }
        finally
        {
            logitsTensor?.Dispose();
        }
    }

    // Helpers

    /// <summary>
    /// Copies row <paramref name="rowIndex"/> from the model's cached hidden
    /// state (Transformer.LastCachedHidden), applies the final RMSNorm, and
    /// stores the result into <see cref="_normedHiddenScratch"/>.
    ///
    /// This is needed because:
    ///   - After Forward(draft):  _cachedHidden is pre-norm arch output.
    ///   - After ForwardLastLogits (single-token): it is already normed.
    ///   - After prefill: it is pre-norm.
    ///
    /// We always re-norm because applying RMSNorm twice is extremely close
    /// to applying it once (the second norm's denominator ≈ 1), and the
    /// tiny deviation only affects Medusa-head accuracy (i.e. throughput),
    /// never output correctness (which is guaranteed by verification).
    /// </summary>
    private void RefillNormedHidden(int rowIndex)
    {
        var cachedHidden = _model.LastCachedHidden;
        if (cachedHidden == null) return;
        int hiddenDim = _model.Config.HiddenDim;

        // Extract the pre-norm row
        cachedHidden.Data.Slice(rowIndex * hiddenDim, hiddenDim)
            .CopyTo(_normedHiddenScratch);

        // Apply RMSNorm via a temp tensor (ForwardInPlace modifies in-place)
        using var normTemp = new Tensor<float>(1, hiddenDim);
        _normedHiddenScratch.CopyTo(normTemp.Data);
        _model.FinalNorm.ForwardInPlace(normTemp);
        normTemp.Data.CopyTo(_normedHiddenScratch);
    }

    // Cache management & disposal

    public void ResetCache()
    {
        for (int i = 0; i < _caches.Length; i++)
            _caches[i].Reset();
        _position = 0;
        _cacheTokens = [];
    }

    public void TruncateCache(int length)
    {
        for (int i = 0; i < _caches.Length; i++)
            _caches[i].Truncate(length);
        if (_cacheTokens is not null && _cacheTokens.Count > length)
            _cacheTokens.RemoveRange(length, _cacheTokens.Count - length);
        _position = length;
    }

    public IReadOnlyList<int>? CacheTokens => _cacheTokens;
    public IReadOnlyList<int>? CurrentGeneratedIds => _generatedIds;

    public void SetCacheTokens(IReadOnlyList<int> tokens)
    {
        _cacheTokens = [.. tokens];
        _position = tokens.Count;
    }

    public float CacheFillRatio => (float)_caches[0].Length / _caches[0].MaxSeqLen;

    public float? TokensPerSecond { get; private set; }
    public float? CumulativeTokensPerSecond { get; private set; }
    public float? TimeToFirstToken { get; private set; }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _medusaHeads.Dispose();
        for (int i = 0; i < _caches.Length; i++)
            _caches[i].Dispose();
        _workspace.Dispose();
    }

    private void ThrowIfDisposed() =>
        ObjectDisposedException.ThrowIf(_disposed, nameof(MedusaGenerator<>));
}
