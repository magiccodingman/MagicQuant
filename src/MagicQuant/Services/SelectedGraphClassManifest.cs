using System.Text.Json;

namespace MagicQuant.Services;

internal sealed record SelectedGraphClassWitness(SelectedGraphQualification Pair,
    NativeConstructionInvocation Invocation);

internal sealed record SelectedGraphClassCandidate(string ClassSha256, string NativeSourceSha256,
    string NativeMetadataSha256, NativeConstructionInvocation Invocation);

/// <summary>Retained paired observations and native construction inputs for a composition class.</summary>
internal sealed record SelectedGraphClassManifest(int SchemaVersion, string Architecture, string ImatrixSha256,
    string QuantizerToolchainSha256, IReadOnlyList<SelectedGraphClassWitness> Witnesses)
{
    public string Identify() => BenchmarkEvidenceService.HashJson(this);

    public static async Task<SelectedGraphClassManifest> ReadAsync(string path, CancellationToken ct)
    {
        await using var stream = File.OpenRead(path);
        return await JsonSerializer.DeserializeAsync<SelectedGraphClassManifest>(stream, cancellationToken: ct)
            ?? throw new InvalidDataException("Selected execution class manifest is empty.");
    }

    internal SelectedGraphExecutionClass Qualify(TensorInventoryStore store)
    {
        if ((SchemaVersion, Architecture) is not ((1, "lfm3") or (2, "qwen4exp")) || !IsDigest(ImatrixSha256) ||
            !IsDigest(QuantizerToolchainSha256) || Witnesses is not { Count: >= 2 })
            throw new InvalidDataException("Invalid or unsupported selected execution class manifest.");

        var paired = new List<SelectedGraphQualification>(Witnesses.Count);
        foreach (var witness in Witnesses)
        {
            if (witness?.Pair is not { SchemaVersion: 1, Selected: not null, Ordinary: not null } pair ||
                pair.Construction is not { HasStandaloneProof: true } construction ||
                witness.Invocation is not { } invocation || !MatchesEncoder(invocation) ||
                !construction.MatchesInvocation(invocation.BindSource(construction.NativeSourceSha256)))
                throw new InvalidDataException("An execution class witness does not match its native construction inputs.");
            paired.Add(pair);
        }
        return SelectedGraphExecutionClass.Qualify(store, paired);
    }

    internal bool MatchesEncoder(NativeConstructionInvocation invocation)
    {
        if (invocation.Toolchain != QuantizerToolchainSha256 || invocation.Arguments == null)
            return false;
        int option = -1;
        for (int i = 0; i < invocation.Arguments.Count; i++)
        {
            if (invocation.Arguments[i] != "--imatrix")
                continue;
            if (option >= 0)
                return false;
            option = i;
        }
        return option >= 0 && option + 1 < invocation.Arguments.Count &&
            invocation.Arguments[option + 1] == ImatrixSha256;
    }

    internal SelectedGraphClassWitness? FindStandaloneControl(TensorRecipe recipe, SelectedGraphClassCandidate candidate)
    {
        if (candidate.ClassSha256 != Identify() || candidate.NativeSourceSha256 != recipe.PrimarySourceSha256 ||
            !MatchesEncoder(candidate.Invocation))
            return null;

        // This control scores an already verified output. Different native argument
        // spelling is safe only after the live composition proves the same output.
        var matching = Witnesses.Where(witness => witness.Pair.Selected.RecipeSha256 == recipe.Sha256 &&
            witness.Pair.Construction is { HasStandaloneProof: true } proof &&
            proof.NativeSourceSha256 == recipe.PrimarySourceSha256 &&
            proof.CarrierMetadataSha256 == candidate.NativeMetadataSha256).Take(2).ToArray();
        return matching.Length == 1 ? matching[0] : null;
    }

    private static bool IsDigest(string? value) => value is { Length: 64 } && value.All(Uri.IsHexDigit);
}
