using System.Text.Json;

namespace MagicQuant.Services;

/// <summary>An exact paired route allowed to score an effective recipe without a standalone candidate file.</summary>
internal sealed record SelectedGraphQualification(int SchemaVersion, TensorGraphEvaluationContract Selected,
    TensorGraphEvaluationContract Ordinary, QualifiedGraphConstruction? Construction = null)
{
    public static async Task<IReadOnlyList<SelectedGraphQualification>> ReadSetAsync(string path, CancellationToken ct)
    {
        await using var file = File.OpenRead(path);
        using var json = await JsonDocument.ParseAsync(file, cancellationToken: ct);
        var root = json.RootElement;
        SelectedGraphQualification?[]? entries = root.ValueKind == JsonValueKind.Array
            ? root.Deserialize<SelectedGraphQualification?[]>()
            : [root.Deserialize<SelectedGraphQualification>()];
        if (entries is not { Length: > 0 } ||
            entries.Any(entry => entry is not { SchemaVersion: 1, Selected: not null, Ordinary: not null }))
            throw new InvalidDataException("Unknown selected graph qualification format.");

        var receipts = entries.Select(entry => entry!).ToArray();
        if (receipts.GroupBy(receipt => WithoutPlacement(receipt.Selected)).Any(group => group.Count() > 1) ||
            receipts.GroupBy(receipt => receipt.Selected.RecipeSha256, StringComparer.Ordinal)
                .Any(group => group.Select(receipt => receipt.Construction).Distinct().Count() > 1) ||
            receipts.Where(receipt => receipt.Construction is { HasStandaloneProof: true })
                .GroupBy(receipt => (receipt.Construction!.NativeSourceSha256, receipt.Construction.NativeInvocationSha256))
                .Any(group => group.Select(receipt => receipt.Selected.RecipeSha256).Distinct().Count() > 1))
            throw new InvalidDataException("Selected graph qualifications must identify unambiguous evaluation routes and native invocations.");
        return receipts;
    }

    internal static TensorGraphEvaluationContract WithoutPlacement(TensorGraphEvaluationContract contract) =>
        contract with { ExecutionPlacement = string.Empty };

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
        IReadOnlyList<string> arguments, int threads, CancellationToken ct) =>
        (await DescribeAsync(policy, arguments, threads, ct)).BindSource(nativeSourceSha256);

    internal static async Task<NativeConstructionInvocation> DescribeAsync(string policy,
        IReadOnlyList<string> arguments, int threads, CancellationToken ct)
    {
        var canonical = arguments.ToArray();
        for (int i = 0; i + 1 < canonical.Length; i++)
            if (canonical[i] == "--imatrix")
            {
                canonical[i + 1] = await BenchmarkEvidenceService.HashGraphInputAsync(canonical[i + 1], ct);
                i++;
            }
        string runtime = await BenchmarkEvidenceService.ToolchainHashAsync("llama-quantize", ct, exactFileIdentity: true);
        return new(policy, canonical, threads, runtime);
    }
}

internal sealed record NativeConstructionInvocation(string Policy, IReadOnlyList<string> Arguments, int Threads, string Toolchain)
{
    public QualifiedGraphConstruction BindSource(string nativeSourceSha256) =>
        new(nativeSourceSha256, BenchmarkEvidenceService.HashJson(new
        {
            Version = 1, Policy, Arguments, Threads, Toolchain,
        }));
}
