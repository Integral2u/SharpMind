namespace SharpMind.Model.Audio;

/// <summary>
/// Metadata encoded in a ZONOS3 projector's predefined voice name, e.g.
/// <c>Savannah_en-American_F_1</c> or <c>Haoran_zh-energetic_M_1</c>.
/// The name is <c>{display}_{language-variant}_{F|M}_{index}</c>; the variant
/// is optional and the remaining fields are null when the name does not match
/// that shape.
/// </summary>
public sealed record Zonos3VoiceInfo(
    string Name,
    string? Language,
    string? Variant,
    char? Gender,
    int? Index)
{
    /// <summary>Parses a projector voice key. Unknown shapes keep the full key as <see cref="Name"/>.</summary>
    public static Zonos3VoiceInfo Parse(string voiceName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(voiceName);

        int indexSep = voiceName.LastIndexOf('_');
        int genderSep = indexSep > 0 ? voiceName.LastIndexOf('_', indexSep - 1) : -1;
        int tagSep = genderSep > 0 ? voiceName.LastIndexOf('_', genderSep - 1) : -1;
        if (tagSep <= 0)
            return new Zonos3VoiceInfo(voiceName, null, null, null, null);

        string name = voiceName[..tagSep].Trim();
        string tag = voiceName[(tagSep + 1)..genderSep].Trim();
        string genderText = voiceName[(genderSep + 1)..indexSep].Trim();
        string indexText = voiceName[(indexSep + 1)..].Trim();
        if (name.Length == 0)
            return new Zonos3VoiceInfo(voiceName, null, null, null, null);

        int dash = tag.IndexOf('-');
        string? language = dash >= 0 ? tag[..dash] : tag;
        string? variant = dash >= 0 && dash + 1 < tag.Length ? tag[(dash + 1)..] : null;
        if (string.IsNullOrEmpty(language)) language = null;

        char? gender = genderText.Length == 1 && genderText[0] is 'F' or 'f' or 'M' or 'm'
            ? char.ToUpperInvariant(genderText[0])
            : null;
        int? index = int.TryParse(indexText, out int parsed) ? parsed : null;

        return new Zonos3VoiceInfo(name, language, variant, gender, index);
    }
}
