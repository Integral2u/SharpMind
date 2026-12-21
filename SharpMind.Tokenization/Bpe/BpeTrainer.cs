using SharpMind.Tokenization.PreTokeniser;
using SharpMind.Tokenization.Serialisation;
using SharpMind.Tokenization.Vocab;

namespace SharpMind.Tokenization.Bpe;

/// <summary>
/// Trains a BPE vocabulary from a text corpus.
/// Keeps incremental pair counts and a priority queue so each merge only revisits
/// the words that contain the chosen pair.
/// </summary>
public sealed class BpeTrainer
{
    private readonly int _targetVocabSize;
    private readonly int _minFrequency;
    private readonly IPreTokeniser _preTokeniser;
    private readonly SpecialTokens _specials;
    private readonly bool _byteLevel;

    public BpeTrainer(
        int targetVocabSize,
        int minFrequency = 2,
        IPreTokeniser? preTokeniser = null,
        SpecialTokens? specials = null,
        bool byteLevel = true)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(targetVocabSize);
        _targetVocabSize = targetVocabSize;
        _minFrequency = minFrequency;
        _preTokeniser = preTokeniser ?? new Gpt2PreTokeniser();
        _specials = specials ?? new SpecialTokens();
        _byteLevel = byteLevel;
    }

    public async Task<BpeModel> TrainAsync(
        IAsyncEnumerable<string> documents,
        CancellationToken cancellationToken = default)
    {
        var wordFreqs = await CountWordsAsync(documents, cancellationToken);
        return RunBpe(wordFreqs);
    }

    /// <summary>
    /// Grows an existing BPE model by continuing its greedy merge process over a
    /// (possibly larger) corpus, appending only NEW merges up to
    /// <paramref name="newTargetVocabSize"/>.
    ///
    /// The existing model's base vocabulary (specials + byte tokens) and merge
    /// rules are preserved verbatim - their IDs are NOT renumbered - so a model
    /// trained against the old vocabulary stays valid: every old token keeps its
    /// ID and new tokens occupy the previously-unused IDs above the old vocab
    /// size. This is what makes it safe to expand a checkpoint's embedding table
    /// (old rows keep their meaning, only new rows are added).
    ///
    /// The corpus is split with <paramref name="existing"/>'s own pre-tokeniser, not this trainer's:
    /// new merges are only useful on the words the grown tokenizer will see at encode time. The
    /// GGUF names (<see cref="BpeModel.GgufPreTokenizer"/>, <see cref="BpeModel.GgufTokenizerModel"/>)
    /// carry over. A SentencePiece model (by <c>tokenizer.ggml.model</c>, by scores or by a standalone ?
    /// token: its merges are ranked by score) cannot be grown this way and throws.
    ///
    /// Returns the grown model, or the original when no growth is possible
    /// (already at/above the target, or no merge clears <c>minFrequency</c>).
    /// </summary>
    public async Task<BpeModel> GrowAsync(
        BpeModel existing,
        IAsyncEnumerable<string> documents,
        int newTargetVocabSize,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(existing);
        if (newTargetVocabSize <= existing.Vocab.Size) return existing;
        if (existing.IsCharMode)
            throw new InvalidOperationException(
                "Cannot grow a character-level tokenizer - it has no merge rules.");
        bool? sentencePiece = GgufConverter.SentencePieceFromModel(existing.GgufTokenizerModel);
        if (sentencePiece == true
            || (sentencePiece is null && (existing.TokenScores is not null || existing.Vocab.Contains("\u2581"))))
            throw new InvalidOperationException(
                "Cannot grow a SentencePiece tokenizer: its merges are ranked by score, and appended merges have none.");

        var wordFreqs = await CountWordsAsync(documents, cancellationToken, existing.PreTokeniser);

        // Start from an exact copy of the existing vocabulary. Its layout (specials,
        // optional byte tokens, then learned merges) is preserved verbatim, so every
        // old token keeps its ID no matter how this trainer was configured - growing
        // a non-byte-level tokenizer with a default (byte-level) trainer must not
        // inject 256 tokens ahead of the old ones and renumber them.
        var vocab = new Vocabulary(existing.Vocab.AllTokens, existing.Vocab.Specials);
        var merges = new List<MergeRule>();
        var state = new MergeState(wordFreqs, vocab, _byteLevel);

        // Replay the existing merges in rank order. This must reproduce the old
        // segmentation exactly; if a rule references a token the base vocab can't
        // hold, abort rather than corrupt the mapping.
        foreach (var rule in existing.Merges.OrderBy(m => m.Rank))
        {
            if (!vocab.Contains(rule.Merged))
                throw new InvalidOperationException(
                    $"Cannot grow tokenizer: existing merge '{rule.Left} {rule.Right}' " +
                    $"produces unknown token '{rule.Merged}'. The tokenizer is not growable.");
            merges.Add(new MergeRule(rule.Left, rule.Right, rule.Merged, rule.Rank));
            state.ApplyRule(rule.Left, rule.Right, rule.Merged);
        }

        // Continue the greedy loop, appending new merges only. Loop on actual size
        // (not a fixed merge count) so a pair that resolves to an already-known
        // token does not eat into the growth budget.
        while (vocab.Size < newTargetVocabSize)
        {
            if (!state.TryTakeBest(_minFrequency, out long pairKey)) break;
            state.GetPairStrings(pairKey, out string left, out string right);
            string merged = left + right;

            // A pair whose merged token already exists in the (loaded) vocab must
            // not be re-added; resolve the pair and try the next-best one instead
            // of stalling.
            if (vocab.Contains(merged))
            {
                state.ApplyMergePair(pairKey, state.Intern(merged));
                continue;
            }

            vocab.AddToken(merged);
            int mergedId = state.Intern(merged);
            merges.Add(new MergeRule(left, right, merged, merges.Count));
            state.ApplyMergePair(pairKey, mergedId);
        }

        return new BpeModel(vocab, merges, existing.PreTokeniser, sentencePiece: sentencePiece)
        {
            GgufPreTokenizer = existing.GgufPreTokenizer,
            GgufTokenizerModel = existing.GgufTokenizerModel,
        };
    }

    /// <summary>
    /// Runs the greedy BPE merge process over the FULL corpus and reports how
    /// many tokens each additional merge saves, so a caller can pick the smallest
    /// vocabulary that captures the useful compression. Nothing is persisted; the
    /// returned analysis is advisory.
    /// </summary>
    public async Task<BpeGrowthAnalysis> AnalyseAsync(
        IAsyncEnumerable<string> documents,
        int maxProbeVocabSize,
        CancellationToken cancellationToken = default)
    {
        var wordFreqs = await CountWordsAsync(documents, cancellationToken);

        var vocab = new Vocabulary(_specials, addByteTokens: _byteLevel);
        var state = new MergeState(wordFreqs, vocab, _byteLevel);

        int totalWordOccurrences = wordFreqs.Values.Sum();
        long tokensNow = state.CountTokens();
        long baseline = tokensNow;

        var steps = new List<MergeSaving>(Math.Max(0, maxProbeVocabSize - vocab.Size));
        long pendingSaved = 0;
        while (vocab.Size < maxProbeVocabSize)
        {
            if (!state.TryTakeBest(_minFrequency, out long pairKey, out int count)) break;
            state.GetPairStrings(pairKey, out string left, out string right);
            string merged = left + right;

            if (vocab.Contains(merged))
            {
                state.ApplyMergePair(pairKey, state.Intern(merged));
                tokensNow -= count;
                pendingSaved += count;
                continue;
            }

            vocab.AddToken(merged);
            int mergedId = state.Intern(merged);
            state.ApplyMergePair(pairKey, mergedId);
            tokensNow -= count;
            long saved = pendingSaved + count;
            pendingSaved = 0;
            steps.Add(new MergeSaving(vocab.Size - 1, merged, count, saved, tokensNow));
        }

        return new BpeGrowthAnalysis(
            baseVocabSize: vocab.Size - steps.Count,
            finalVocabSize: vocab.Size,
            totalWordOccurrences: totalWordOccurrences,
            baselineTokens: baseline,
            finalTokens: tokensNow,
            steps: steps);
    }

    private BpeModel RunBpe(Dictionary<string, int> wordFreqs)
    {
        var vocab = new Vocabulary(_specials, addByteTokens: _byteLevel);
        var merges = new List<MergeRule>();

        if (_targetVocabSize <= vocab.Size)
            return new BpeModel(vocab, merges, _preTokeniser);

        var state = new MergeState(wordFreqs, vocab, _byteLevel);
        while (vocab.Size < _targetVocabSize)
        {
            if (!state.TryTakeBest(_minFrequency, out long pairKey)) break;
            state.GetPairStrings(pairKey, out string left, out string right);
            string merged = left + right;

            // A merge whose concatenation is already a token in the vocabulary
            // (e.g. a special token or a token produced by another split) must not
            // add a duplicate entry or burn a slot of the target size: apply it so
            // the pair is resolved, then continue on actual vocab size.
            if (vocab.Contains(merged))
            {
                state.ApplyMergePair(pairKey, state.Intern(merged));
                continue;
            }

            vocab.AddToken(merged);
            int mergedId = state.Intern(merged);
            merges.Add(new MergeRule(left, right, merged, merges.Count));
            state.ApplyMergePair(pairKey, mergedId);
        }
        return new BpeModel(vocab, merges, _preTokeniser);
    }

    private async Task<Dictionary<string, int>> CountWordsAsync(
        IAsyncEnumerable<string> documents,
        CancellationToken cancellationToken,
        IPreTokeniser? preTokeniser = null)
    {
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        await foreach (string doc in documents.WithCancellation(cancellationToken))
        {
            foreach (string word in (preTokeniser ?? _preTokeniser).PreTokenise(doc))
            {
                counts[word] = counts.GetValueOrDefault(word) + 1;
            }
        }
        return counts;
    }

    /// <summary>
    /// Incremental greedy BPE state over a pre-tokenised corpus: token arrays per
    /// unique word, pair counts, an inverted pair-to-words index and a lazy
    /// priority queue of pair counts (highest count, then lexicographically
    /// smallest concatenation, matching the old full-rescan tie-break).
    /// </summary>
    private sealed class MergeState
    {
        private readonly List<int[]> _tokens = [];
        private readonly List<int> _lengths = [];
        private readonly List<int> _freqs = [];
        private readonly int[] _seen;

        private readonly Dictionary<long, int> _pairCounts = [];
        private readonly Dictionary<long, List<int>> _pairWords = [];
        private readonly PriorityQueue<HeapEntry, HeapEntry> _heap;
        private readonly HashSet<long> _touched = [];
        private readonly List<long> _oldPairs = [];
        private readonly List<long> _newPairs = [];
        private readonly List<int> _affected = [];

        private readonly Dictionary<string, int> _tokenIds = new(StringComparer.Ordinal);
        private readonly List<string> _tokenStrings = [];

        private int _stamp;

        public MergeState(Dictionary<string, int> wordFreqs, Vocabulary vocab, bool byteLevel)
        {
            foreach (string token in vocab.AllTokens)
                Intern(token);

            int[]? byteIds = null;
            if (byteLevel)
            {
                byteIds = new int[256];
                for (int b = 0; b < 256; b++)
                    byteIds[b] = Intern(Vocabulary.ByteTokenString(b));
            }
            var charIds = new Dictionary<char, int>();

            int wordCount = wordFreqs.Count;
            _seen = new int[wordCount];
            _tokens.Capacity = wordCount;
            _lengths.Capacity = wordCount;
            _freqs.Capacity = wordCount;

            int wordIndex = 0;
            foreach (var (word, freq) in wordFreqs)
            {
                int[] ids;
                if (byteIds is not null)
                {
                    byte[] utf8 = System.Text.Encoding.UTF8.GetBytes(word);
                    ids = new int[utf8.Length];
                    for (int i = 0; i < utf8.Length; i++)
                        ids[i] = byteIds[utf8[i]];
                }
                else
                {
                    ids = new int[word.Length];
                    for (int i = 0; i < word.Length; i++)
                    {
                        char ch = word[i];
                        if (!charIds.TryGetValue(ch, out int id))
                        {
                            id = Intern(ch.ToString());
                            charIds[ch] = id;
                        }
                        ids[i] = id;
                    }
                }

                _tokens.Add(ids);
                _lengths.Add(ids.Length);
                _freqs.Add(freq);

                _oldPairs.Clear();
                for (int i = 0; i < ids.Length - 1; i++)
                {
                    long key = Pack(ids[i], ids[i + 1]);
                    if (_pairCounts.TryGetValue(key, out int count))
                    {
                        _pairCounts[key] = count + freq;
                    }
                    else
                    {
                        _pairCounts[key] = freq;
                        _pairWords[key] = [];
                    }
                    if (!ContainsPairKey(_oldPairs, key))
                    {
                        _oldPairs.Add(key);
                        _pairWords[key].Add(wordIndex);
                    }
                }
                wordIndex++;
            }

            _heap = new PriorityQueue<HeapEntry, HeapEntry>(new HeapComparer(this));
            foreach (var (key, count) in _pairCounts)
                _heap.Enqueue(new HeapEntry(key, count), new HeapEntry(key, count));
        }

        public int Intern(string token)
        {
            if (_tokenIds.TryGetValue(token, out int id)) return id;
            id = _tokenStrings.Count;
            _tokenStrings.Add(token);
            _tokenIds[token] = id;
            return id;
        }

        public long CountTokens()
        {
            long total = 0;
            for (int i = 0; i < _lengths.Count; i++)
                total += (long)_lengths[i] * _freqs[i];
            return total;
        }

        public void GetPairStrings(long pairKey, out string left, out string right)
        {
            left = _tokenStrings[(int)(pairKey >> 32)];
            right = _tokenStrings[(int)pairKey];
        }

        /// <summary>Picks the best merge, skipping stale heap entries.</summary>
        public bool TryTakeBest(int minFrequency, out long pairKey)
        {
            while (_heap.TryDequeue(out HeapEntry entry, out _))
            {
                if (!_pairCounts.TryGetValue(entry.PairKey, out int current)) continue;
                if (current != entry.Count) continue;
                if (current < minFrequency) break;
                pairKey = entry.PairKey;
                return true;
            }
            pairKey = 0;
            return false;
        }

        /// <summary>Picks the best merge and returns its pair frequency.</summary>
        public bool TryTakeBest(int minFrequency, out long pairKey, out int count)
        {
            while (_heap.TryDequeue(out HeapEntry entry, out _))
            {
                if (!_pairCounts.TryGetValue(entry.PairKey, out int current)) continue;
                if (current != entry.Count) continue;
                if (current < minFrequency) break;
                pairKey = entry.PairKey;
                count = current;
                return true;
            }
            pairKey = 0;
            count = 0;
            return false;
        }

        /// <summary>Applies an existing rule during Grow replay; a no-op when the pair is absent.</summary>
        public void ApplyRule(string left, string right, string merged)
        {
            long key = Pack(Intern(left), Intern(right));
            if (!_pairCounts.ContainsKey(key)) return;
            ApplyMergePair(key, Intern(merged));
        }

        /// <summary>
        /// Applies the chosen pair everywhere it occurs: replaces non-overlapping
        /// occurrences with <paramref name="mergedId"/>, updates pair counts and
        /// the inverted index only for the words that actually changed, and queues
        /// the changed pair counts.
        /// </summary>
        public void ApplyMergePair(long pairKey, int mergedId)
        {
            if (!_pairWords.Remove(pairKey, out var words)) return;
            _pairCounts.Remove(pairKey);

            int left = (int)(pairKey >> 32);
            int right = (int)pairKey;

            _stamp++;
            _affected.Clear();
            foreach (int wi in words)
            {
                if (_seen[wi] == _stamp) continue;
                _seen[wi] = _stamp;
                _affected.Add(wi);
            }

            _touched.Clear();
            foreach (int wi in _affected)
            {
                int[] tokens = _tokens[wi];
                int len = _lengths[wi];

                bool hasPair = false;
                for (int i = 0; i < len - 1; i++)
                {
                    if (tokens[i] == left && tokens[i + 1] == right) { hasPair = true; break; }
                }
                if (!hasPair) continue; // stale inverted-index entry

                int freq = _freqs[wi];

                // Remove this word's contribution under its old tokenisation.
                _oldPairs.Clear();
                for (int i = 0; i < len - 1; i++)
                {
                    long key = Pack(tokens[i], tokens[i + 1]);
                    if (key == pairKey) continue; // the chosen pair's count was already removed above
                    int remaining = _pairCounts[key] - freq;
                    if (remaining <= 0)
                    {
                        _pairCounts.Remove(key);
                        _pairWords.Remove(key);
                    }
                    else
                    {
                        _pairCounts[key] = remaining;
                    }
                    _touched.Add(key);
                    if (!ContainsPairKey(_oldPairs, key)) _oldPairs.Add(key);
                }

                // Rewrite the token array with every non-overlapping occurrence merged.
                int write = 0;
                for (int read = 0; read < len;)
                {
                    if (read + 1 < len && tokens[read] == left && tokens[read + 1] == right)
                    {
                        tokens[write++] = mergedId;
                        read += 2;
                    }
                    else
                    {
                        tokens[write++] = tokens[read++];
                    }
                }
                _lengths[wi] = write;

                // Add the contribution under the new tokenisation.
                _newPairs.Clear();
                for (int i = 0; i < write - 1; i++)
                {
                    long key = Pack(tokens[i], tokens[i + 1]);
                    if (key == pairKey) continue;
                    if (_pairCounts.TryGetValue(key, out int count))
                    {
                        _pairCounts[key] = count + freq;
                    }
                    else
                    {
                        _pairCounts[key] = freq;
                        _pairWords[key] = [];
                    }
                    _touched.Add(key);
                    if (!ContainsPairKey(_newPairs, key)) _newPairs.Add(key);
                }

                foreach (long key in _newPairs)
                {
                    var list = _pairWords[key];
                    if (list.Count == 0 || !ContainsPairKey(_oldPairs, key))
                        list.Add(wi);
                }
            }

            foreach (long key in _touched)
            {
                if (_pairCounts.TryGetValue(key, out int count))
                    _heap.Enqueue(new HeapEntry(key, count), new HeapEntry(key, count));
            }

            // Keep the lazy heap from accumulating stale entries across many merges.
            if (_heap.Count > _pairCounts.Count * 4 + 65_536)
            {
                _heap.Clear();
                foreach (var (key, count) in _pairCounts)
                    _heap.Enqueue(new HeapEntry(key, count), new HeapEntry(key, count));
            }
        }

        private static long Pack(int left, int right) => ((long)left << 32) | (uint)right;

        private static bool ContainsPairKey(List<long> list, long key)
        {
            for (int i = 0; i < list.Count; i++)
                if (list[i] == key) return true;
            return false;
        }

        private readonly record struct HeapEntry(long PairKey, int Count);

        private sealed class HeapComparer(MergeState state) : IComparer<HeapEntry>
        {
            public int Compare(HeapEntry x, HeapEntry y)
            {
                // PriorityQueue is a min-heap: higher count sorts first, then the
                // ordinal-smaller left+right concatenation (old FindBestPair order).
                int c = y.Count.CompareTo(x.Count);
                if (c != 0) return c;
                c = state.ComparePairMerges(x.PairKey, y.PairKey);
                if (c != 0) return c;
                return state.ComparePairTokens(x.PairKey, y.PairKey);
            }
        }

        private int ComparePairMerges(long a, long b)
        {
            int la = (int)(a >> 32), ra = (int)a;
            int lb = (int)(b >> 32), rb = (int)b;
            return CompareConcat(_tokenStrings[la], _tokenStrings[ra], _tokenStrings[lb], _tokenStrings[rb]);
        }

        private int ComparePairTokens(long a, long b)
        {
            int c = string.CompareOrdinal(_tokenStrings[(int)(a >> 32)], _tokenStrings[(int)(b >> 32)]);
            return c != 0 ? c : string.CompareOrdinal(_tokenStrings[(int)a], _tokenStrings[(int)b]);
        }

        private static int CompareConcat(string a1, string b1, string a2, string b2)
        {
            int n1a = a1.Length, n2a = a2.Length;
            int len1 = n1a + b1.Length, len2 = n2a + b2.Length;
            int n = Math.Min(len1, len2);
            for (int k = 0; k < n; k++)
            {
                char c1 = k < n1a ? a1[k] : b1[k - n1a];
                char c2 = k < n2a ? a2[k] : b2[k - n2a];
                if (c1 != c2) return c1 < c2 ? -1 : 1;
            }
            return len1.CompareTo(len2);
        }
    }
}
