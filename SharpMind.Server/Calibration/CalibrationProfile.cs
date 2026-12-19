namespace SharpMind.Server.Calibration;

/// <summary>
/// One server configuration to measure. The generator is fixed to the hosted
/// Standard generator; Medusa is deliberately absent and speculative decoding
/// needs a configured draft model.
/// </summary>
public sealed record CalibrationCandidate(
    string Generator,
    string KvCache,
    int MaxConcurrent,
    int MaxQueued,
    bool ChatBatching);

/// <summary>One measured candidate on the host. All timings are wall-clock.</summary>
public sealed record CalibrationSample(
    string Generator,
    string KvCache,
    int MaxConcurrent,
    int MaxQueued,
    bool ChatBatching,
    bool Loaded,
    string? Error,
    double? ColdStartSeconds,
    int CompletionTokens,
    double TokensPerSecond,
    double MedianLatencyMs,
    double P95LatencyMs,
    long RssBytes,
    bool ToolCallPass,
    bool QualityPass,
    int SuccessCount,
    int RejectedCount,
    string SampleText);

/// <summary>
/// The result the inference server reports to the director. The director
/// stores this against <see cref="ProfileKey"/>; future deploys of the same key
/// pass the recommended arguments directly and skip calibration.
/// </summary>
public sealed record CalibrationProfile(
    string ProfileKey,
    string Provider,
    string InstanceType,
    string Gpu,
    string Architecture,
    string CpuClass,
    int ProcessorCount,
    long MemoryBytes,
    string ModelId,
    string ModelSha256,
    string EngineVersion,
    string Generator,
    string KvCache,
    int MaxConcurrent,
    int MaxQueued,
    bool ChatBatching,
    int PrefixCacheMb,
    int? MaxCacheLen,
    double MeasuredTokensPerSecond,
    double MedianLatencyMs,
    double P95LatencyMs,
    long RssBytes,
    bool ToolCallPass,
    bool QualityPass,
    string SelectionReason,
    DateTimeOffset CalibratedAt,
    IReadOnlyList<CalibrationSample> Measurements);

/// <summary>Inputs for a calibration run on the target host.</summary>
public sealed record CalibrationRequest(
    string ModelsDir,
    string ModelId,
    string ModelPath,
    string Provider = "unknown",
    string InstanceType = "unknown",
    string Gpu = "none",
    string? OutputPath = null,
    string? ReportUrl = null,
    string? ReportToken = null,
    int BasePort = 18080,
    int LoadTimeoutSeconds = 300,
    int RequestTimeoutSeconds = 300,
    int MaxTokens = 48,
    double P95BudgetMs = 4000,
    double MemoryHeadroom = 0.70);
