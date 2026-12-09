namespace MQ.DB.Models;

public class BenchmarkResult
{
    /// <summary>Content identity of the artifact and evaluation that produced these metrics.
    /// Legacy files without this envelope are deliberately not reusable.</summary>
    public BenchmarkEvidenceManifest? Evidence { get; set; }
    /// <summary>Observed elapsed stage times; process totals include model loading and fallback attempts.</summary>
    public Dictionary<string, double> StageMilliseconds { get; set; } = new(StringComparer.Ordinal);
    public LlamaBenchMetrics? LlamaBench { get; set; }

    public Dictionary<string, PplMetrics> Perplexity { get; set; } =
        new(StringComparer.OrdinalIgnoreCase);

    /// <summary>
    /// Persisted into bench_metrics.json so disk-only reuse can still sync DB later
    /// even if the temporary GGUF has already been deleted.
    /// </summary>
    public ulong? ModelSizeBytes { get; set; }
}

public sealed class BenchmarkEvidenceManifest
{
    public int SchemaVersion { get; set; } = 1;
    public string IdentityHash { get; set; } = string.Empty;
    public string RecipeHash { get; set; } = string.Empty;
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public string? QualifiedPayloadIdentity { get; set; }
    public string? QualifiedRestorationIdentity { get; set; }
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public string? NormalizedConstructionPolicyHash { get; set; }
    public string NativeSourceSha256 { get; set; } = string.Empty;
    public string EvaluatorHash { get; set; } = string.Empty;
    public string ExecutionPolicyHash { get; set; } = string.Empty;
    /// <summary>CPU thread budget supplied to quantization concurrency planning, not process elapsed work.</summary>
    public int QuantizerThreadCount { get; set; }
    public int ScratchWriterCapacity { get; set; }
    public bool ImatrixApplied { get; set; }
    public string ModelSha256 { get; set; } = string.Empty;
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public SelectedGraphBenchmarkEvidence? SelectedGraph { get; set; }
    public string? EquivalentSourceEvidenceHash { get; set; }
    public int TokenTarget { get; set; }
    public bool SaveLogits { get; set; }
    public bool CompareLogits { get; set; }
    public bool AllowIndependentGpuTopology { get; set; }
    public Dictionary<string, BenchmarkDomainEvidence> Domains { get; set; } = new(StringComparer.Ordinal);
}

public sealed record SelectedGraphBenchmarkEvidence(
    string RecipeSha256, string EvaluationSha256, Guid ObservationId, long ProjectedSerializedBytes,
    [property: System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    string? ConstructionSha256 = null);

public sealed class BenchmarkDomainEvidence
{
    public string CorpusSha256 { get; set; } = string.Empty;
    public string ReferenceDefinitionHash { get; set; } = string.Empty;
    public string? ReferenceLogitsSha256 { get; set; }
}
