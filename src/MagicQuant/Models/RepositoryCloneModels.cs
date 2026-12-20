using System.Text.Json.Serialization;

namespace MagicQuant.Models;

public sealed class MagicQuantCloneManifest
{
    public int SchemaVersion { get; set; } = 1;
    public DateTime GeneratedUtc { get; set; } = DateTime.UtcNow;
    public string Generator { get; set; } = "MagicQuant";
    public string? SourceRepository { get; set; }
    public string? SourceJson { get; set; }
    public string? SourceModelId { get; set; }
    public string? SourceArchitectureFamily { get; set; }
    public string? Notes { get; set; }

    public List<MagicQuantCloneArtifact> Artifacts { get; set; } = new();
}

public sealed class MagicQuantCloneArtifact
{
    public string? ExactRecipeSha256 { get; set; }
    public string FileName { get; set; } = string.Empty;
    public string DisplayName { get; set; } = string.Empty;
    public string ShortName { get; set; } = string.Empty;
    public string Provider { get; set; } = string.Empty;
    public string QuantFamily { get; set; } = string.Empty;
    public string BaseQuant { get; set; } = "Q8_0";
    public bool IsHybrid { get; set; }
    public bool UsedImatrix { get; set; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public System.Text.Json.JsonElement? ComponentQualification { get; set; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public SourceTensorPreservation? SourcePreservation { get; set; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public System.Text.Json.JsonElement? SourcePreservationFootprint { get; set; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public CompetitiveSourceReplay? CompetitiveSourceReplay { get; set; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string[]? OriginalTensorNames { get; set; }

    public double? SourceKld { get; set; }
    public double? SourcePpl { get; set; }
    public double? SourcePplDeltaPercent { get; set; }
    public ulong? SourceSizeBytes { get; set; }
    public double? SourceSizeGB { get; set; }
    public double? SourceSizeGiB { get; set; }

    /// <summary>
    /// Exact tensor-name -> final GGUF quant type map read from the exported artifact.
    /// This is the real clone payload.
    /// </summary>
    public Dictionary<string, string> TensorTypes { get; set; } = new(StringComparer.Ordinal);
}

public sealed record SourceTensorPreservation(
    string AuthoritativeSourceSha256, IReadOnlyList<string> ExactNames,
    [property: System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    IReadOnlyList<string>? ExactComponentNames = null);

public sealed record CompetitiveSourceReplay(
    string AuthoritativeSourceSha256, IReadOnlyDictionary<string, CompetitiveTensorLayout> Tensors,
    IReadOnlyList<string> RecipeKeys);

public sealed record CompetitiveTensorLayout(string SourceFormat, string TargetFormat, long EncodedBytes);

public sealed class CloneArtifactBuildRecord
{
    public MagicQuantCloneArtifact ManifestArtifact { get; init; } = default!;
    public string OutputPath { get; init; } = string.Empty;
    public ulong ActualSizeBytes { get; set; }
    public ulong? MeasuredComponentBytes { get; init; }
    public string? ResourceObjectiveIdentity { get; init; }
    internal Services.ModelResourceFootprint? ResourceFootprint { get; init; }
    public double? Kld { get; set; }
    public double? Ppl { get; set; }
    public double? PplDeltaPercent { get; set; }
    public string? ArtifactSha256 { get; set; }
    public string? EvidenceIdentityHash { get; set; }
    public double BuildSeconds { get; set; }
    public double EvaluationSeconds { get; set; }
}
