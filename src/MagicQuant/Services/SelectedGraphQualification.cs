using System.Text.Json;

namespace MagicQuant.Services;

/// <summary>An exact paired route allowed to score an effective recipe without a standalone candidate file.</summary>
internal sealed record SelectedGraphQualification(int SchemaVersion, TensorGraphEvaluationContract Selected,
    TensorGraphEvaluationContract Ordinary, QualifiedGraphConstruction? Construction = null)
{
    public static async Task<SelectedGraphQualification> ReadAsync(string path, CancellationToken ct)
    {
        await using var file = File.OpenRead(path);
        var result = await JsonSerializer.DeserializeAsync<SelectedGraphQualification>(file, cancellationToken: ct);
        return result is { SchemaVersion: 1, Selected: not null, Ordinary: not null }
            ? result : throw new InvalidDataException("Unknown selected graph qualification format.");
    }

    public void Verify(TensorInventoryStore store, TensorGraphEvaluationContract actual)
    {
        if (Selected != actual ||
            Ordinary != Selected with
            {
                Route = TensorGraphEvaluationRoute.FreshOrdinary,
                SettingsSha256 = Ordinary.SettingsSha256,
            } ||
            Selected.Route != TensorGraphEvaluationRoute.FreshSelected)
            throw new InvalidDataException("The evaluation does not match its exact paired graph qualification.");

        var ordinary = store.FindEvaluations(Ordinary, intentionalRepeat: false);
        var selected = store.FindEvaluations(Selected, intentionalRepeat: false);
        if (ordinary.Count < 2 || selected.Count < 2 ||
            ordinary.Concat(selected).Select(observation => observation.Trace.TraceSha256).Distinct().Count() != 1 ||
            (Construction is { } construction &&
             (!construction.HasStandaloneProof ||
              ordinary.Any(observation => observation.StandaloneArtifactSha256 != construction.StandaloneArtifactSha256))))
            throw new InvalidDataException("Selected graph qualification needs repeatable, matching ordinary and selected traces.");
    }
}


internal sealed record QualifiedGraphConstruction(string NativeSourceSha256, string NativeInvocationSha256,
    string? StandaloneArtifactSha256 = null, string? CarrierMetadataSha256 = null)
{
    internal bool HasStandaloneProof =>
        StandaloneArtifactSha256 is { Length: 64 } artifact && artifact.All(Uri.IsHexDigit) &&
        CarrierMetadataSha256 is { Length: 64 } metadata && metadata.All(Uri.IsHexDigit);

    internal bool MatchesInvocation(QualifiedGraphConstruction observed) =>
        NativeSourceSha256 == observed.NativeSourceSha256 && NativeInvocationSha256 == observed.NativeInvocationSha256;

    public static async Task<QualifiedGraphConstruction> IdentifyAsync(string nativeSourceSha256, string policy,
        IReadOnlyList<string> arguments, int threads, CancellationToken ct)
    {
        var canonical = arguments.ToArray();
        for (int i = 0; i + 1 < canonical.Length; i++)
            if (canonical[i] == "--imatrix")
            {
                canonical[i + 1] = await BenchmarkEvidenceService.HashFileAsync(canonical[i + 1], ct);
                i++;
            }
        string runtime = await BenchmarkEvidenceService.ToolchainHashAsync("llama-quantize", ct);
        return new(nativeSourceSha256, BenchmarkEvidenceService.HashJson(new
        {
            Version = 1, Policy = policy, Arguments = canonical, Threads = threads, Toolchain = runtime,
        }));
    }
}
