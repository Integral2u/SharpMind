using System.Text;

namespace ModelSmoke;

/// <summary>Word-level checks that are forgiving about case and punctuation.</summary>
internal static class TextScoring
{
    public static string Normalize(string? text)
    {
        if (string.IsNullOrEmpty(text)) return "";
        var builder = new StringBuilder(text.Length);
        bool space = false;
        foreach (char c in text)
        {
            if (char.IsLetterOrDigit(c))
            {
                if (space && builder.Length > 0) builder.Append(' ');
                builder.Append(char.ToLowerInvariant(c));
                space = false;
            }
            else
            {
                space = true;
            }
        }
        return builder.ToString();
    }

    public static IReadOnlyList<string> Tokens(string text) =>
        Normalize(text).Split(' ', StringSplitOptions.RemoveEmptyEntries);

    /// <summary>True when every expected phrase appears as a whole word sequence.</summary>
    public static bool ContainsAll(string? text, IReadOnlyList<string> expected)
    {
        if (expected.Count == 0) return true;
        IReadOnlyList<string> output = Tokens(text ?? "");
        foreach (string phrase in expected)
        {
            IReadOnlyList<string> wanted = Tokens(phrase);
            if (wanted.Count == 0) continue;
            if (!ContainsSequence(output, wanted)) return false;
        }
        return true;
    }

    /// <summary>Word error rate against a reference transcript.</summary>
    public static double WordErrorRate(string? reference, string? hypothesis)
    {
        IReadOnlyList<string> referenceWords = Tokens(reference ?? "");
        IReadOnlyList<string> hypothesisWords = Tokens(hypothesis ?? "");
        if (referenceWords.Count == 0) return hypothesisWords.Count == 0 ? 0 : 1;

        var previous = new int[hypothesisWords.Count + 1];
        var current = new int[hypothesisWords.Count + 1];
        for (int j = 0; j <= hypothesisWords.Count; j++) previous[j] = j;

        for (int i = 1; i <= referenceWords.Count; i++)
        {
            current[0] = i;
            for (int j = 1; j <= hypothesisWords.Count; j++)
            {
                int cost = string.Equals(referenceWords[i - 1], hypothesisWords[j - 1],
                    StringComparison.Ordinal) ? 0 : 1;
                current[j] = Math.Min(
                    Math.Min(previous[j] + 1, current[j - 1] + 1),
                    previous[j - 1] + cost);
            }
            (previous, current) = (current, previous);
        }
        return previous[hypothesisWords.Count] / (double)referenceWords.Count;
    }

    private static bool ContainsSequence(IReadOnlyList<string> haystack, IReadOnlyList<string> needle)
    {
        for (int start = 0; start + needle.Count <= haystack.Count; start++)
        {
            bool match = true;
            for (int i = 0; i < needle.Count; i++)
            {
                if (!string.Equals(haystack[start + i], needle[i], StringComparison.Ordinal))
                {
                    match = false;
                    break;
                }
            }
            if (match) return true;
        }
        return false;
    }
}
