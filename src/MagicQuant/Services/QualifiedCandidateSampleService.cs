using MagicQuant.Models;
using MagicQuant.Runtime;
using MQ.DB.Models;
using MQ.DB;

namespace MagicQuant.Services;

/// <summary>One bounded construction and measurement, with durable evidence outside the leased GGUF.</summary>
internal sealed class QualifiedCandidateSampleService(QuantizationService quantizer, BenchmarkService benchmarker)
{
    internal static HybridQuant CreateCandidate(BaselineQuants carrier, string? restoreGroup, string? restoreScheme) =>
        CreateCandidateWithRestorations(carrier, restoreGroup == null ? [] : [restoreGroup], restoreScheme);

    internal static HybridQuant CreateCandidateWithRestorations(
        BaselineQuants carrier, IReadOnlyCollection<string> restoreGroups, string? restoreScheme)
    {
        var candidate = HybridQuant.CreatePureBaseline(carrier);
        if (restoreGroups.Count == 0)
            return candidate;
        if (restoreGroups.Distinct(StringComparer.OrdinalIgnoreCase).Count() != restoreGroups.Count)
            throw new InvalidDataException("Qualified rehearsal restoration groups must be distinct.");
        var scheme = restoreScheme switch
        {
            "BF16" => TensorWeightScheme.BF16,
            "F16" => TensorWeightScheme.F16,
            "F32" when TensorWeightScheme.GetCurrentNativePrecisionScheme() == TensorWeightScheme.F32 => TensorWeightScheme.F32,
            _ => throw new InvalidDataException($"Unsupported qualified restoration scheme '{restoreScheme}'.")
        };
        foreach (string name in restoreGroups)
        {
            var group = TReg.All.SingleOrDefault(group => string.Equals(group.Name, name, StringComparison.OrdinalIgnoreCase))
                ?? throw new InvalidDataException($"Unknown qualified rehearsal restoration group '{name}'.");
            candidate.SetExactOverride(group, scheme);
        }
        return candidate;
    }

    internal async Task RunAuthoritativeAsync(
        HybridQuant quant, ModelResourceFootprint sourceFootprint, string evidenceRoot, string corpusPath,
        string referenceLogitsDirectory, long maximumArtifactBytes, long? maximumOptimizationBytes,
        int tokenTarget, CancellationToken ct)
    {
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(ct, RunCancellation.Token);
        ct = linked.Token;
        using var cancellationScope = RunCancellation.Use(ct);
        long serializedCeiling = DiscoveryResourceObjective.ResolveSerializedCeiling(
            maximumArtifactBytes, maximumOptimizationBytes, sourceFootprint.ExcludedComponentBytes);
        string directory = Path.Combine(Path.GetFullPath(evidenceRoot), "authoritative-rehearsal", Guid.NewGuid().ToString("N"));
        var prerequisites = await BenchmarkEvidenceService.CreateAsync(quant, string.Empty, directory, referenceLogitsDirectory,
            ["general"], tokenTarget, allowIndependentGpuTopology: false, ct: ct,
            corpusOverrides: new Dictionary<string, string> { ["general"] = corpusPath });
        int offloadLayers = await BenchmarkService.ResolveQualifiedReferenceOffloadAsync(prerequisites, referenceLogitsDirectory, ct);
        string? appliedImatrix = prerequisites.ImatrixApplied
            ? await ImatrixIdentityService.EnsureActiveImatrixIdentityHashAsync(ct)
            : null;
        VerifyExpectedImatrix(Config.Current.QualifiedRehearsal?.ExpectedAppliedImatrixSha256, appliedImatrix);

        var (lease, footprint) = await quantizer.BuildAuthoritativeRehearsalLeaseAsync(quant, serializedCeiling, ct);
        await using var artifactLifetime = lease;
        if (PathSafety.Contains(lease.LeaseDirectory, directory))
            throw new InvalidOperationException("Authoritative rehearsal evidence must be retained outside the candidate lease.");
        if (footprint.ExcludedComponentBytes != sourceFootprint.ExcludedComponentBytes)
            throw new InvalidDataException("The candidate does not preserve the authoritative component footprint.");

        var result = await benchmarker.RunQualifiedCandidateBenchmarkAsync(
            quant, lease.GgufPath, directory, referenceLogitsDirectory, corpusPath, tokenTarget, qualifiedPayloadIdentity: null);
        var evidence = result.Evidence ?? throw new InvalidDataException("Authoritative rehearsal is missing numerical evidence.");
        string? measuredImatrix = evidence.ImatrixApplied
            ? await ImatrixIdentityService.EnsureActiveImatrixIdentityHashAsync(ct)
            : null;
        if (!BenchmarkEvidenceService.IsCompatible(evidence, prerequisites) || measuredImatrix != appliedImatrix ||
            result.LlamaBench?.Ngl != offloadLayers)
            throw new InvalidDataException("Authoritative rehearsal inputs changed during construction or measurement.");

        var resource = SourcePreservationResourceReceipt.FromMeasurement(result, footprint);
        await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(directory, SourcePreservationResourceReceipt.FileName),
            resource, ct);
        string logPath = Path.Combine(directory, QualifiedRehearsalArchive.GeneralLogFile);
        await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(directory, "authoritative-rehearsal.json"), new
        {
            SchemaVersion = 1,
            Ownership = "authoritative-exact-source",
            resource.EvidenceIdentity,
            resource.ArtifactSha256,
            OffloadLayers = offloadLayers,
            AppliedImatrixSha256 = appliedImatrix,
            MaximumArtifactBytes = maximumArtifactBytes,
            MaximumOptimizationBytes = maximumOptimizationBytes,
            LogSha256 = await BenchmarkEvidenceService.HashFileAsync(logPath, ct),
            Loader = BenchmarkLogParser.ParseLoaderPlacement(File.ReadLines(logPath), Config.FreezeTensorNames)
        }, ct);
    }

    internal static void VerifyExpectedImatrix(string? expected, string? applied)
    {
        if (expected != null && !string.Equals(expected, applied, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("The candidate would not apply the explicitly pinned imatrix SHA-256.");
    }

    internal async Task<BenchmarkResult> RunAsync(
        HybridQuant quant, ComponentQualificationManifest qualification, string componentPath,
        string evidenceRoot, string corpusPath, string referenceLogitsDirectory,
        long maximumArtifactBytes, int tokenTarget, CancellationToken cancellationToken, ExternalComponentRecipe? donor = null,
        long? maximumOptimizationBytes = null, bool reuseCompatibleMeasurement = false,
        bool requireRetainedMeasurement = false)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tokenTarget);
        if (quant.BaseQuant.IsExternalRepositoryBaseline ||
            quant.Tensors.Select(tensor => tensor.ExactTensorScheme).Distinct().Count() > 1 ||
            quant.Tensors.Any(tensor => tensor.OverrideMode != HybridTensorOverrideMode.ExactTensorScheme) ||
            (donor != null && quant.Tensors.Count != 0))
            throw new InvalidOperationException("The qualified rehearsal accepts exact group restorations to a common precision on a built-in candidate.");
        var restorations = quant.Tensors.OrderBy(tensor => tensor.TGroup.Name, StringComparer.Ordinal).ToArray();
        if (!File.Exists(corpusPath))
            throw new FileNotFoundException("Qualified candidate corpus is missing.", corpusPath);
        if (!Directory.Exists(referenceLogitsDirectory))
            throw new DirectoryNotFoundException("Qualified candidate reference logits are missing.");
        BenchmarkService.EnsureQualifiedCandidateBenchmarkRoute();

        using var linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, RunCancellation.Token);
        using var cancellationScope = RunCancellation.Use(linked.Token);
        var objective = new DiscoveryResourceObjective(DiscoveryResourceAxis.SerializedBytesExcludingFixedComponent, qualification);
        long serializedCeiling = objective.ResolveSerializedCeiling(maximumArtifactBytes, maximumOptimizationBytes);
        string directory = Path.Combine(Path.GetFullPath(evidenceRoot), objective.Identity, Guid.NewGuid().ToString("N"));
        string payloadIdentity = QualifiedCloneRequest.Identity(qualification);
        var prerequisites = await BenchmarkEvidenceService.CreateAsync(quant, string.Empty, directory, referenceLogitsDirectory,
            ["general"], tokenTarget, allowIndependentGpuTopology: false, ct: linked.Token,
            corpusOverrides: new Dictionary<string, string> { ["general"] = corpusPath }, qualifiedPayloadIdentity: payloadIdentity);

        int offloadLayers = await BenchmarkService.ResolveQualifiedReferenceOffloadAsync(
            prerequisites, referenceLogitsDirectory, linked.Token);
        string? appliedImatrix = prerequisites.ImatrixApplied
            ? await ImatrixIdentityService.EnsureActiveImatrixIdentityHashAsync(linked.Token)
            : null;
        if (prerequisites.ImatrixApplied && appliedImatrix == null)
            throw new InvalidDataException("Qualified construction requires the applied imatrix identity.");

        VerifyExpectedImatrix(Config.Current.QualifiedRehearsal?.ExpectedAppliedImatrixSha256, appliedImatrix);

        if (reuseCompatibleMeasurement || requireRetainedMeasurement)
        {
            var reused = await QualifiedRehearsalArchive.FindReusableAsync(Path.GetDirectoryName(directory)!,
                objective, payloadIdentity, TensorConfigIdentity.ToKey((TensorConfig)quant),
                donor == null ? null : BenchmarkEvidenceService.HashJson(donor), appliedImatrix, offloadLayers, serializedCeiling,
                identity => identity == null ? Task.FromResult(prerequisites) :
                    BenchmarkEvidenceService.CreateAsync(quant, string.Empty, directory, referenceLogitsDirectory,
                        ["general"], tokenTarget, allowIndependentGpuTopology: false, ct: linked.Token,
                        corpusOverrides: new Dictionary<string, string> { ["general"] = corpusPath },
                        qualifiedPayloadIdentity: payloadIdentity, normalizedRecipeIdentity: identity), linked.Token);
            if (reused is { } retained)
            {
                await QualifiedRehearsalArchive.WriteFrontierAsync(retained.Directory, qualification, objective, linked.Token);
                Console.WriteLine($"Reused qualified rehearsal evidence from {retained.Directory}");
                return retained.Result;
            }
        }

        if (requireRetainedMeasurement)
            throw new InvalidOperationException("No compatible retained qualified rehearsal measurement was found. No candidate was built or benchmarked.");

        var (lease, footprint, recipe) = await quantizer.BuildQualifiedRehearsalLeaseAsync(
            quant, componentPath, qualification, serializedCeiling, donor, linked.Token);
        await using var artifactLifetime = lease;
        if (PathSafety.Contains(lease.LeaseDirectory, directory))
            throw new InvalidOperationException("Qualified measurements must be retained outside the candidate lease.");

        string artifactSha256 = await BenchmarkEvidenceService.HashBenchmarkArtifactAsync(lease.GgufPath, linked.Token);
        var result = await benchmarker.RunQualifiedCandidateBenchmarkAsync(
            quant, lease.GgufPath, directory, referenceLogitsDirectory, corpusPath, tokenTarget, payloadIdentity, recipe?.Identity);
        var evidence = result.Evidence ?? throw new InvalidDataException("Qualified candidate benchmark lacks numerical evidence.");
        objective.ValidateAuthoritativeSource(evidence.NativeSourceSha256);
        if (!string.Equals(evidence.ModelSha256, artifactSha256, StringComparison.Ordinal) ||
            result.ModelSizeBytes != checked((ulong)footprint.SerializedBytes))
            throw new InvalidDataException("The qualified candidate benchmark does not match its serialized footprint.");

        string? measuredImatrix = evidence.ImatrixApplied
            ? await ImatrixIdentityService.EnsureActiveImatrixIdentityHashAsync(linked.Token)
            : null;
        if (prerequisites.ImatrixApplied != evidence.ImatrixApplied ||
            !string.Equals(appliedImatrix, measuredImatrix, StringComparison.Ordinal))
            throw new InvalidDataException("The applied imatrix changed during qualified construction or measurement.");

        string metricsHash = await BenchmarkEvidenceService.HashFileAsync(
            Path.Combine(directory, QualifiedRehearsalArchive.MetricsFile), linked.Token);
        string benchmarkLog = Path.Combine(directory, QualifiedRehearsalArchive.GeneralLogFile);
        string placementPath = Path.Combine(directory, QualifiedRehearsalArchive.PlacementFile);
        var placement = new QualifiedLoaderPlacementReceipt(evidence.IdentityHash, evidence.ModelSha256,
            await BenchmarkEvidenceService.HashFileAsync(benchmarkLog, linked.Token),
            result.LlamaBench!.Ngl ?? throw new InvalidDataException("Qualified benchmark has no GPU offload count."),
            BenchmarkLogParser.ParseLoaderPlacement(File.ReadLines(benchmarkLog), objective.ExcludedTensorNames));
        await BenchmarkEvidenceService.AtomicWriteAsync(placementPath, placement, linked.Token);
        string placementHash = await BenchmarkEvidenceService.HashFileAsync(placementPath, linked.Token);

        var receipt = new QualifiedSampleReceipt(1, lease.LeaseId, objective.Identity,
            payloadIdentity, evidence.IdentityHash, evidence.ModelSha256, metricsHash,
            quant.BaseQuant.Names[0], TensorConfigIdentity.ToKey((TensorConfig)quant),
            appliedImatrix,
            footprint.SerializedBytes, footprint.ExcludedComponentBytes, footprint.OptimizationBytes,
            footprint.NonComponentTensorPayloadBytes, footprint.SerializedOverheadBytes, recipe?.Identity,
            donor == null ? null : BenchmarkEvidenceService.HashJson(donor),
            restorations.Length == 1 ? restorations[0].TGroup.Name : null,
            restorations.FirstOrDefault()?.ExactTensorScheme?.Names[0], placementHash, maximumArtifactBytes, maximumOptimizationBytes,
            restorations.Length > 1 ? restorations.Select(tensor => tensor.TGroup.Name).ToArray() : null);
        if (recipe != null)
        {
            await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(directory, QualifiedRehearsalArchive.OriginalRecipeFile), donor!, linked.Token);
            await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(directory, QualifiedRehearsalArchive.NormalizedRecipeFile), recipe, linked.Token);
        }
        await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(directory, QualifiedRehearsalArchive.ReceiptFile), receipt, linked.Token);
        await QualifiedRehearsalArchive.WriteFrontierAsync(directory, qualification, objective, linked.Token);
        return result;
    }
}
