namespace SharpMind.Model.Asr;

/// <summary>
/// A decoded word with its position in the stream. Times are seconds from the
/// start of the stream and cover the encoder frames that produced the word, so
/// they are stable once the word is returned.
/// </summary>
public readonly record struct NemotronWord(string Text, double StartSeconds, double EndSeconds);

/// <summary>
/// Groups SentencePiece tokens (U+2581 marks a word start) into words and maps
/// their encoder frames to seconds.
/// </summary>
internal static class NemotronWordBuilder
{
    public static List<NemotronWord> Build(
        IReadOnlyList<int> tokens,
        IReadOnlyList<int> tokenFrames,
        IReadOnlyList<string> vocab,
        double secondsPerFrame)
    {
        var words = new List<NemotronWord>();
        var text = new System.Text.StringBuilder();
        double start = 0;
        double end = 0;
        int count = Math.Min(tokens.Count, tokenFrames.Count);

        void Flush()
        {
            if (text.Length == 0) return;
            words.Add(new NemotronWord(text.ToString(), start, end));
            text.Clear();
        }

        bool pendingStart = false;
        for (int i = 0; i < count; i++)
        {
            int id = tokens[i];
            if (id < 0 || id >= vocab.Count) continue;
            string piece = vocab[id];
            if (piece.Length == 0) continue;
            if (piece.Length >= 2 && piece[0] == '<' && piece[^1] == '>') continue;

            bool startsWord = piece[0] == '\u2581';
            string value = startsWord ? piece[1..] : piece;

            double frameStart = tokenFrames[i] * secondsPerFrame;
            double frameEnd = (tokenFrames[i] + 1) * secondsPerFrame;

            // The model sometimes emits U+2581 as its own token, so a marker
            // with no text still opens the next word.
            if (startsWord)
            {
                Flush();
                start = frameStart;
                pendingStart = true;
            }
            else if (!pendingStart && text.Length == 0)
            {
                start = frameStart;
            }

            if (value.Length == 0)
            {
                end = frameEnd;
                continue;
            }

            text.Append(value);
            end = frameEnd;
            pendingStart = false;
        }

        Flush();
        return words;
    }
}
