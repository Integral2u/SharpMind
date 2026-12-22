using SharpMind.Tokenization;
using SharpMind.Tokenization.Bpe;
using SharpMind.Tokenization.PreTokeniser;
using SharpMind.Tokenization.Vocab;
using Xunit;

namespace SharpMind.Tests.Tokenization;

/// <summary>
/// Covers the greedy BPE trainer: target-size invariants when a merge produces an
/// already-known token, parity of the incremental pair-count implementation with a
/// brute-force reference, and larger-corpus completion.
/// </summary>
public sealed class BpeTrainerTests
{
    private static async IAsyncEnumerable<string> Docs(params string[] documents)
    {
        foreach (string document in documents)
        {
            await Task.Yield();
            yield return document;
        }
    }

    [Fact]
    public async Task Train_AlreadyKnownMergedToken_DoesNotBurnTargetSlots()
    {
        // "ab" is already in the vocabulary as a special token. The most frequent
        // byte/char pair (a, b) merges to "ab", so the trainer must resolve that
        // pair without adding a duplicate token or a redundant merge rule, and
        // keep going until the vocab actually reaches the target size.
        var specials = new SpecialTokens(new SpecialTokensConfig { Additional = ["ab"] });
        int baseSize = specials.All.Count; // 4 default specials + "ab"
        var trainer = new BpeTrainer(
            targetVocabSize: baseSize + 2,
            minFrequency: 1,
            preTokeniser: new WhitespacePreTokeniser(),
            specials: specials,
            byteLevel: false);

        var model = await trainer.TrainAsync(Docs("ab ab ab ab xyz xyz xyz"));

        Assert.Equal(baseSize + 2, model.Vocab.Size);
        Assert.Equal(2, model.Merges.Count);
        Assert.DoesNotContain(model.Merges, m => m.Merged == "ab");
        Assert.Contains(model.Vocab.AllTokens, t => t == "xy");
        Assert.Contains(model.Vocab.AllTokens, t => t == "xyz");

        // No duplicate entries in the vocabulary.
        Assert.Equal(model.Vocab.Size, model.Vocab.AllTokens.Distinct(StringComparer.Ordinal).Count());
    }

    [Fact]
    public async Task Train_Analyse_TargetSizeInvariantWithDuplicateMerge()
    {
        var specials = new SpecialTokens(new SpecialTokensConfig { Additional = ["ab"] });
        int baseSize = specials.All.Count;
        var trainer = new BpeTrainer(
            targetVocabSize: baseSize + 2,
            minFrequency: 1,
            preTokeniser: new WhitespacePreTokeniser(),
            specials: specials,
            byteLevel: false);

        var analysis = await trainer.AnalyseAsync(Docs("ab ab ab ab xyz xyz xyz"), baseSize + 2);

        Assert.Equal(baseSize + 2, analysis.FinalVocabSize);
        Assert.Equal(2, analysis.Steps.Count);
        Assert.DoesNotContain(analysis.Steps, s => s.Merged == "ab");
        Assert.Equal(analysis.BaselineTokens - analysis.FinalTokens, analysis.Steps.Sum(s => s.TokensSaved));
    }

    public static IEnumerable<object[]> ParityCases()
    {
        yield return [false, 60, 1, "whitespace", new[] { "the quick brown fox jumps over the lazy dog", "the quick red fox runs fast", "hello world hello world hello" }];
        yield return [true, 285, 1, "whitespace", new[] { "the quick brown fox jumps over the lazy dog", "the quick red fox runs fast", "hello world hello world hello" }];
        yield return [true, 300, 1, "gpt2", new[] { "int main() { return 0; } // comment", "for (int i = 0; i < 10; i++) { sum += i; }" }];
        yield return [true, 285, 1, "gpt2", new[] { "héllo wörld héllo wörld", "naïve café résumé naïve café" }];
        yield return [false, 55, 2, "whitespace", new[] { "repeat repeat repeat unique unique only once", "repeat repeat another phrase" }];
    }

    [Theory]
    [MemberData(nameof(ParityCases))]
    public async Task Train_MatchesBruteForceReference(
        bool byteLevel, int target, int minFrequency, string pretokeniser, string[] documents)
    {
        IPreTokeniser pre = pretokeniser == "whitespace"
            ? new WhitespacePreTokeniser()
            : new Gpt2PreTokeniser();
        var trainer = new BpeTrainer(target, minFrequency, pre, byteLevel: byteLevel);

        var actual = await trainer.TrainAsync(Docs(documents));
        var expected = ReferenceTrain(documents, target, minFrequency, byteLevel, pre);

        Assert.Equal(expected.Merges.Count, actual.Merges.Count);
        for (int i = 0; i < expected.Merges.Count; i++)
        {
            var e = expected.Merges[i];
            var a = actual.Merges[i];
            Assert.Equal(e.Left, a.Left);
            Assert.Equal(e.Right, a.Right);
            Assert.Equal(e.Merged, a.Merged);
            Assert.Equal(e.Rank, a.Rank);
        }
        Assert.Equal(expected.Tokens, actual.Vocab.AllTokens);

        // The encoder built from the result still round-trips byte-level text.
        if (actual.Merges.Count > 0 && pretokeniser == "gpt2")
        {
            var tok = new Tokenizer(actual);
            foreach (string document in documents)
                Assert.Equal(document, tok.Decode(tok.Encode(document, addBos: false, addEos: false)));
        }
    }

    [Fact]
    public async Task Train_LargerCorpus_ReachesTargetQuickly()
    {
        // ~40k word occurrences over 2k distinct words: exercises incremental
        // counts/inverted index and the lazy heap across ~1k merges.
        var rng = new Random(1234);
        string[] syllables = ["ba", "be", "bi", "bo", "bu", "ka", "ke", "ki", "ko", "ku", "la", "le", "li", "lo", "lu", "ma", "me", "mi", "mo", "mu"];
        var words = new HashSet<string>(StringComparer.Ordinal);
        while (words.Count < 2000)
        {
            string word = syllables[rng.Next(syllables.Length)] + syllables[rng.Next(syllables.Length)] + syllables[rng.Next(syllables.Length)];
            if (rng.Next(3) == 0) word += "s";
            words.Add(word);
        }
        var wordList = words.ToArray();
        var docs = new List<string>(200);
        for (int d = 0; d < 200; d++)
        {
            var sb = new System.Text.StringBuilder();
            for (int w = 0; w < 200; w++)
            {
                if (w > 0) sb.Append(' ');
                sb.Append(wordList[rng.Next(wordList.Length)]);
            }
            docs.Add(sb.ToString());
        }

        var trainer = new BpeTrainer(
            targetVocabSize: 1200,
            minFrequency: 2,
            preTokeniser: new WhitespacePreTokeniser(),
            byteLevel: false);
        var model = await trainer.TrainAsync(Docs([.. docs]));

        Assert.Equal(1200, model.Vocab.Size);
        Assert.Equal(model.Vocab.Size, model.Vocab.AllTokens.Distinct(StringComparer.Ordinal).Count());
        Assert.True(model.Merges.Count <= model.Vocab.Size - 4);
        Assert.Equal(model.Merges.Count, model.Merges.Select(m => m.Merged).Distinct(StringComparer.Ordinal).Count());
    }

    private static (List<MergeRule> Merges, List<string> Tokens) ReferenceTrain(
        string[] documents, int target, int minFrequency, bool byteLevel, IPreTokeniser pre)
    {
        var wordFreqs = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (string doc in documents)
            foreach (string word in pre.PreTokenise(doc))
                wordFreqs[word] = wordFreqs.GetValueOrDefault(word) + 1;

        var vocab = new Vocabulary(new SpecialTokens(), addByteTokens: byteLevel);
        var wordTokens = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        foreach (string word in wordFreqs.Keys)
            wordTokens[word] = byteLevel
                ? Vocabulary.ByteTokenise(word).ToList()
                : [.. word.Select(c => c.ToString())];

        var merges = new List<MergeRule>();
        while (vocab.Size < target)
        {
            var counts = new Dictionary<(string Left, string Right), int>();
            foreach (var (word, tokens) in wordTokens)
            {
                int freq = wordFreqs[word];
                for (int i = 0; i < tokens.Count - 1; i++)
                {
                    var pair = (tokens[i], tokens[i + 1]);
                    counts[pair] = counts.GetValueOrDefault(pair) + freq;
                }
            }
            if (counts.Count == 0) break;

            (string Left, string Right, int Count) best = (string.Empty, string.Empty, 0);
            foreach (var ((left, right), count) in counts)
            {
                if (count > best.Count
                    || (count == best.Count && ComparePair(left, right, best.Left, best.Right) < 0))
                    best = (left, right, count);
            }
            if (best.Count < minFrequency) break;

            string merged = best.Left + best.Right;
            Apply(wordTokens, best.Left, best.Right, merged);
            if (vocab.Contains(merged)) continue;

            vocab.AddToken(merged);
            merges.Add(new MergeRule(best.Left, best.Right, merged, merges.Count));
        }

        return (merges, vocab.AllTokens.ToList());
    }

    private static int ComparePair(string left1, string right1, string left2, string right2)
    {
        int c = string.CompareOrdinal(left1 + right1, left2 + right2);
        if (c != 0) return c;
        c = string.CompareOrdinal(left1, left2);
        return c != 0 ? c : string.CompareOrdinal(right1, right2);
    }

    private static void Apply(Dictionary<string, List<string>> wordTokens, string left, string right, string merged)
    {
        foreach (var tokens in wordTokens.Values)
        {
            for (int i = 0; i < tokens.Count - 1;)
            {
                if (tokens[i] == left && tokens[i + 1] == right)
                {
                    tokens[i] = merged;
                    tokens.RemoveAt(i + 1);
                }
                else
                {
                    i++;
                }
            }
        }
    }
}
