namespace SharpMind.Core
{
    /// <summary>
    /// Marks a tool parameter whose value is supplied by the host, not by the
    /// model. The parameter is hidden from the tool schema; at call time the
    /// host's secret resolver maps <see cref="KeyName"/> to a value (or null).
    /// <para>
    /// Only <see cref="string"/> parameters are supported. The host decides
    /// where the value comes from (for example a vault); no lookup happens by
    /// default, so the parameter gets null unless a resolver is installed.
    /// </para>
    /// </summary>
    [AttributeUsage(AttributeTargets.Parameter)]
    public sealed class ToolSecretAttribute(string keyName) : Attribute
    {
        /// <summary>Logical key the host maps to a stored secret.</summary>
        public string KeyName { get; } = keyName;
    }
}
