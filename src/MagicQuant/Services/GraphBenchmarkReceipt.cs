using MQ.DB.Models;

namespace MagicQuant.Services;

internal sealed record ProductionGraphConstruction(string NativeSourceSha256, string NativeMetadataSha256,
    NativeConstructionInvocation Invocation);

/// <summary>Connects a selected observation to the ordinary discovery evidence envelope.</summary>
internal sealed record GraphBenchmarkReceipt(TensorGraphEvaluationContract Contract, Guid ObservationId,
    TensorRecipeLayout Layout, QualifiedGraphConstruction? Construction = null,
    SelectedGraphClassCandidate? Composition = null, ProductionGraphConstruction? Production = null)
{
    internal const string FileName = "selected-graph-benchmark.json";

    public SelectedGraphBenchmarkEvidence Bind(BenchmarkEvidenceManifest manifest, string domain)
    {
        if (Contract.Route != TensorGraphEvaluationRoute.FreshSelected ||
            Contract.RuntimeToolchainSha256 != manifest.EvaluatorHash ||
            (Construction != null && (!Construction.HasStandaloneProof || Construction.NativeSourceSha256 != manifest.NativeSourceSha256)) ||
            (Composition != null && (Construction != null || Composition.NativeSourceSha256 != manifest.NativeSourceSha256 ||
                !manifest.ImatrixApplied || Composition.NativeMetadataSha256 is not { Length: 64 })) ||
            (Production != null && (Construction != null || Composition != null ||
                Production.NativeSourceSha256 != manifest.NativeSourceSha256 ||
                Production.NativeMetadataSha256 != Layout.ProjectedMetadataSha256 ||
                Production.NativeMetadataSha256 is not { Length: 64 })) ||
            !manifest.CompareLogits || manifest.SaveLogits || !string.IsNullOrEmpty(manifest.ModelSha256) ||
            manifest.Domains.Count != 1 || !manifest.Domains.TryGetValue(domain, out var input) ||
            input.CorpusSha256 != Contract.CorpusSha256 || input.ReferenceLogitsSha256 != Contract.ReferenceSha256 ||
            ObservationId == Guid.Empty || Layout.TensorPayloadBytes <= 0 || Layout.SerializedBytes <= Layout.TensorPayloadBytes)
            throw new InvalidDataException("Selected benchmark receipt does not match the scientific benchmark envelope.");

        return new(Contract.RecipeSha256, Contract.Identify().Sha256, ObservationId, Layout.SerializedBytes,
            Production != null ? BenchmarkEvidenceService.HashJson(Production) :
            Composition != null ? BenchmarkEvidenceService.HashJson(Composition) :
            Construction == null ? null : BenchmarkEvidenceService.HashJson(Construction));
    }

    public TensorGraphObservation VerifyObservation(TensorInventoryStore store, string nativeSourceSha256, out TensorRecipe recipe)
    {
        recipe = store.ReadRecipe(Contract.RecipeSha256)
            ?? throw new InvalidDataException("Selected benchmark recipe is missing from the tensor inventory.");
        if ((recipe.PrimarySourceSha256 != nativeSourceSha256 &&
             (Construction is not { HasStandaloneProof: true } proof || proof.NativeSourceSha256 != nativeSourceSha256)) ||
            recipe.Entries.Sum(entry => entry.Length) != Layout.TensorPayloadBytes)
            throw new InvalidDataException("Selected benchmark recipe does not match the native source and layout.");
        return store.FindEvaluations(Contract, intentionalRepeat: false)
            .SingleOrDefault(entry => entry.ObservationId == ObservationId)
            ?? throw new InvalidDataException("Selected benchmark observation is missing from the tensor inventory.");
    }
}
