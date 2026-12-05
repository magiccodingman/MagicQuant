using System.Security.Cryptography;
using System.Text.Json;
using MagicQuant.Helpers;
using MagicQuant.Models;
using MQ.DB.Models;

namespace MagicQuant.Services;

internal sealed record QualifiedSampleReceipt(
    int SchemaVersion, Guid ScratchLeaseId, string ObjectiveIdentity, string PayloadIdentity,
    string EvidenceIdentityHash, string ArtifactSha256, string MetricsSha256,
    string Baseline, string ConfigKey, string? AppliedImatrixSha256,
    long SerializedBytes, long ExcludedComponentBytes, long OptimizationBytes,
    long? NonComponentTensorPayloadBytes, long? SerializedOverheadBytes,
    string? NormalizedRecipeIdentity = null, string? OriginalRecipeHash = null,
    string? RestoredGroup = null, string? RestoredScheme = null, string? PlacementReceiptSha256 = null,
    long? MaximumArtifactBytes = null, long? MaximumOptimizationBytes = null, string[]? RestoredGroups = null);

internal sealed record QualifiedLoaderPlacementReceipt(
    string BenchmarkEvidenceIdentity, string ArtifactSha256, string LogSha256, int OffloadLayers, LoaderPlacement Observations);

/// <summary>Replays comparable, retained measurements without reconstructing scratch artifacts.</summary>
internal static class QualifiedRehearsalArchive
{
    internal const string ReceiptFile = "qualified-resource-footprint.json";
    internal const string OriginalRecipeFile = "original-external-recipe.json";
    internal const string NormalizedRecipeFile = "normalized-external-recipe.json";
    internal const string PlacementFile = "qualified-loader-placement.json";
    internal const string GeneralLogFile = "perplexity_general.log";
    internal const string MetricsFile = "bench_metrics.json";

    internal static async Task<(string Directory, BenchmarkResult Result)?> FindReusableAsync(
        string root, DiscoveryResourceObjective objective, string payloadIdentity, string configKey,
        string? originalRecipeHash, string? imatrixIdentity, int offloadLayers, long serializedCeiling,
        Func<string?, Task<BenchmarkEvidenceManifest>> createExpectedEvidence, CancellationToken ct)
    {
        if (!Directory.Exists(root))
            return null;

        var directories = Directory.EnumerateDirectories(root)
            .Where(directory => File.Exists(Path.Combine(directory, ReceiptFile)))
            .OrderByDescending(directory => File.GetLastWriteTimeUtc(Path.Combine(directory, ReceiptFile)))
            .ThenBy(directory => directory, StringComparer.Ordinal);
        foreach (string directory in directories)
        {
            ct.ThrowIfCancellationRequested();
            var (receipt, result, _) = await ReadAsync(directory, ct);
            if (receipt.ObjectiveIdentity != objective.Identity || receipt.PayloadIdentity != payloadIdentity ||
                receipt.ConfigKey != configKey || receipt.OriginalRecipeHash != originalRecipeHash ||
                receipt.AppliedImatrixSha256 != imatrixIdentity || receipt.SerializedBytes > serializedCeiling ||
                receipt.PlacementReceiptSha256 == null || result.LlamaBench?.Ngl != offloadLayers)
                continue;

            var expected = await createExpectedEvidence(receipt.NormalizedRecipeIdentity);
            var evidence = result.Evidence!;
            if (!BenchmarkEvidenceService.IsCompatible(evidence, expected))
                continue;

            new MeasuredDiscoveryFootprints(objective).AddRetained(evidence, receipt, payloadIdentity);
            return (directory, result);
        }

        return null;
    }

    internal static async Task WriteFrontierAsync(
        string currentDirectory, ComponentQualificationManifest qualification,
        DiscoveryResourceObjective objective, CancellationToken ct, double? maximumSmallGainPercent = null)
    {
        currentDirectory = Path.TrimEndingDirectorySeparator(Path.GetFullPath(currentDirectory));
        double sizeGate = maximumSmallGainPercent ?? IsolationPruningConfig.BadTradeMaxSizeDeltaPercent;
        double nearGrowth = Config.SelectionNearBaselineMaxSizeGrowthPercent;
        double badTradeKldMultiplier = IsolationPruningConfig.BadTradeKldMultiplier;
        double spacingFraction = Config.SelectionMinimumNeighborGapFractionOfGlobalSpan;
        string root = Path.GetDirectoryName(currentDirectory)!;
        var current = await ReadAsync(currentDirectory, ct);
        if (!IsSameEvaluation(current.Result, current.Result))
            throw new InvalidDataException("The current qualified measurement lacks a comparable numerical route.");

        var footprints = new MeasuredDiscoveryFootprints(objective);
        var snapshots = new List<BenchmarkSnapshotRecord>();
        var reportByEvidence = new Dictionary<string, (QualifiedSampleReceipt Receipt, double? ReferencePpl, LoaderPlacement? Loader)>(StringComparer.Ordinal);

        var completedDirectories = Directory.EnumerateDirectories(root)
            .Where(directory => directory != currentDirectory && File.Exists(Path.Combine(directory, ReceiptFile)))
            .OrderBy(directory => File.GetLastWriteTimeUtc(Path.Combine(directory, ReceiptFile)))
            .ThenBy(directory => directory, StringComparer.Ordinal)
            .Append(currentDirectory);
        foreach (string directory in completedDirectories)
        {
            ct.ThrowIfCancellationRequested();
            var (receipt, result, loader) = directory == currentDirectory ? current : await ReadAsync(directory, ct);
            if (!IsSameEvaluation(result, current.Result) ||
                receipt.AppliedImatrixSha256 != current.Receipt.AppliedImatrixSha256)
                continue;

            var baseline = BaselineQuants.ResolveBuiltInStandardBaseline(receipt.Baseline)
                ?? throw new InvalidDataException("The qualified rehearsal receipt uses an unknown built-in baseline.");
            string[] groups = receipt.RestoredGroups ?? (receipt.RestoredGroup is string singleGroup ? [singleGroup] : []);
            var quant = QualifiedCandidateSampleService.CreateCandidateWithRestorations(baseline, groups, receipt.RestoredScheme);
            var config = (TensorConfig)quant;
            if (receipt.ConfigKey != TensorConfigIdentity.ToKey(config) ||
                result.Evidence!.QualifiedRestorationIdentity != BenchmarkEvidenceService.GetQualifiedRestorationIdentity(quant))
                throw new InvalidDataException("The qualified rehearsal receipt does not describe its recorded carrier.");

            footprints.AddRetained(result.Evidence!, receipt, QualifiedCloneRequest.Identity(qualification));
            reportByEvidence[receipt.EvidenceIdentityHash] = (receipt, result.Perplexity["general"].ReferencePpl, loader);
            snapshots.Add(new BenchmarkSnapshotRecord
            {
                EvidenceIdentityHash = receipt.EvidenceIdentityHash, Config = config, Quant = quant,
                NormalizedRecipeIdentity = receipt.NormalizedRecipeIdentity,
                DisplayName = receipt.NormalizedRecipeIdentity is string recipeIdentity
                    ? $"{baseline.Names[0]} (normalized recipe {recipeIdentity[..12]})"
                    : groups.Length > 0
                        ? $"{baseline.Names[0]} ({string.Join(", ", groups)} restored to {receipt.RestoredScheme})" : baseline.Names[0],
                SizeBytes = result.ModelSizeBytes!.Value,
                IsHybrid = groups.Length > 0,
                Kld = result.Perplexity["general"].Kld!.Value, Ppl = result.Perplexity["general"].Ppl
            });
        }

        // Replay the current observation last so repetition never selects the most optimistic result.
        var frontier = MeasuredFrontierArchive.Frontier(snapshots, footprints);
        var totalFrontier = MeasuredFrontierArchive.Frontier(snapshots);
        var measurements = MeasuredFrontierArchive.Measurements(snapshots);
        var finalEliminator = new FinalRealBenchmarkEliminationService();
        var totalSpaced = MeasuredSurvivorSpacing.Apply(
            totalFrontier, [], finalEliminator, spacingFraction);
        var objectiveSpaced = MeasuredSurvivorSpacing.Apply(
            frontier, [], finalEliminator, spacingFraction, footprints);
        var currentMeasurement = snapshots.Last();
        var sizeGates = measurements
            .Where(peer => peer.CandidateIdentity != currentMeasurement.CandidateIdentity)
            .Select(peer => CompareSizeGates(currentMeasurement, peer, footprints, objective, sizeGate, nearGrowth, badTradeKldMultiplier, reportByEvidence))
            .ToArray();

        var stockCarriers = measurements.Where(peer => !peer.IsHybrid && peer.NormalizedRecipeIdentity == null)
            .ToDictionary(peer => peer.Config.BaseQuant);
        var carrier = currentMeasurement.IsHybrid ? stockCarriers.GetValueOrDefault(currentMeasurement.Config.BaseQuant) : null;
        var transferChecks = carrier == null ? [] : CheckRestorationTransfer(currentMeasurement, carrier,
            measurements, stockCarriers, footprints).ToArray();
        var restorationAgainstCarrier = carrier == null ? null : new
        {
            CarrierEvidenceIdentity = carrier.EvidenceIdentityHash,
            RestoredEvidenceIdentity = currentMeasurement.EvidenceIdentityHash,
            CarrierOptimizationBytes = footprints.GetOptimizationBytes(carrier),
            RestoredOptimizationBytes = footprints.GetOptimizationBytes(currentMeasurement),
            DeltaOfReferenceKld = currentMeasurement.Kld - carrier.Kld
        };

        string contextIdentity = BenchmarkEvidenceService.HashJson(new
        {
            Schema = 7,
            Objective = objective.Identity,
            Current = currentMeasurement.EvidenceIdentityHash,
            current.Receipt.AppliedImatrixSha256,
            ComparableCount = snapshots.Count,
            SizeGate = sizeGate,
            NearAnchorGrowth = nearGrowth,
            BadTradeKldMultiplier = badTradeKldMultiplier,
            BadTradePplMultiplier = IsolationPruningConfig.BadTradePplMultiplier,
            SpacingFraction = spacingFraction,
            Measurements = measurements.OrderBy(row => row.CandidateIdentity, StringComparer.Ordinal).Select(row => new
            {
                Candidate = row.CandidateIdentity, row.EvidenceIdentityHash,
                Bytes = footprints.GetOptimizationBytes(row), row.Kld, row.Ppl,
                ReferencePpl = reportByEvidence[row.EvidenceIdentityHash!].ReferencePpl,
                reportByEvidence[row.EvidenceIdentityHash!].Receipt.NonComponentTensorPayloadBytes,
                reportByEvidence[row.EvidenceIdentityHash!].Receipt.SerializedOverheadBytes,
                reportByEvidence[row.EvidenceIdentityHash!].Receipt.PlacementReceiptSha256
            }).ToArray()
        });

        await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(currentDirectory, "qualified-frontier.json"), new
        {
            SchemaVersion = 7,
            ObjectiveIdentity = objective.Identity,
            DiscoveryContextIdentity = contextIdentity,
            current.Receipt.AppliedImatrixSha256,
            IsolationBadTradeRule = "KLD-only with combined KLD/PPL assessment when matched reference perplexity is available",
            ComparableMeasurements = snapshots.Count,
            ReferenceOffloadLayers = current.Result.LlamaBench!.Ngl,
            FixedComponentTensors = qualification.SelectedPayload!.Tensors.OrderBy(tensor => tensor.Key, StringComparer.Ordinal)
                .Select(tensor => new { Name = tensor.Key, tensor.Value.Shape, tensor.Value.Scheme, tensor.Value.ByteCount })
                .ToArray(),
            BadTradeSizeGateMaxPercent = sizeGate,
            NearAnchorMaxGrowthPercent = nearGrowth,
            BadTradeKldMultiplier = badTradeKldMultiplier,
            BadTradePplMultiplier = IsolationPruningConfig.BadTradePplMultiplier,
            SizeGatesAgainstCurrent = sizeGates,
            Spacing = new
            {
                MinimumNeighborGapFraction = spacingFraction,
                TotalSurvivorEvidenceIdentities = totalSpaced.Select(row => row.EvidenceIdentityHash).ToArray(),
                ObjectiveSurvivorEvidenceIdentities = objectiveSpaced.Select(row => row.EvidenceIdentityHash).ToArray()
            },
            RestorationAgainstCarrier = restorationAgainstCarrier,
            RestorationTransferChecks = transferChecks,
            RestorationInteraction = carrier == null ? null : MeasureRestorationInteraction(
                currentMeasurement, carrier, measurements, footprints),
            Frontier = frontier.Select(DescribeFrontierRow).ToArray(),
            TotalSerializedFrontier = totalFrontier.Select(DescribeFrontierRow).ToArray()
        }, ct);

        object DescribeFrontierRow(BenchmarkSnapshotRecord row) => new
        {
            row.DisplayName, ConfigKey = TensorConfigIdentity.ToKey(row.Config), row.NormalizedRecipeIdentity, row.EvidenceIdentityHash,
            SerializedBytes = row.SizeBytes, OptimizationBytes = footprints.GetOptimizationBytes(row),
            FixedComponentBytes = reportByEvidence[row.EvidenceIdentityHash!].Receipt.ExcludedComponentBytes,
            OtherTensorPayloadBytes = reportByEvidence[row.EvidenceIdentityHash!].Receipt.NonComponentTensorPayloadBytes,
            GgufOverheadBytes = reportByEvidence[row.EvidenceIdentityHash!].Receipt.SerializedOverheadBytes,
            ObservedLoaderModelBuffersMiB = reportByEvidence[row.EvidenceIdentityHash!].Loader?.ModelBuffers,
            ReportedComponentPlacement = reportByEvidence[row.EvidenceIdentityHash!].Loader?.Components,
            row.Kld, row.Ppl,
            ReferencePpl = reportByEvidence[row.EvidenceIdentityHash!].ReferencePpl
        };
    }

    private static IEnumerable<object> CheckRestorationTransfer(
        BenchmarkSnapshotRecord measuredTarget, BenchmarkSnapshotRecord targetCarrier,
        IReadOnlyList<BenchmarkSnapshotRecord> measurements, IReadOnlyDictionary<byte, BenchmarkSnapshotRecord> stockCarriers,
        MeasuredDiscoveryFootprints footprints)
    {
        var targetRestorations = RestorationAssignments(measuredTarget);
        ulong targetCarrierBytes = footprints.GetOptimizationBytes(targetCarrier);
        ulong measuredBytes = footprints.GetOptimizationBytes(measuredTarget);
        foreach (var measuredSource in measurements.Where(row => row.IsHybrid && row.Config.BaseQuant != measuredTarget.Config.BaseQuant))
        {
            if (!RestorationAssignments(measuredSource).SequenceEqual(targetRestorations) ||
                !stockCarriers.TryGetValue(measuredSource.Config.BaseQuant, out var sourceCarrier))
                continue;

            decimal sourceBytesDelta = (decimal)footprints.GetOptimizationBytes(measuredSource) - footprints.GetOptimizationBytes(sourceCarrier);
            decimal predictedBytes = targetCarrierBytes + sourceBytesDelta;
            double predictedKld = targetCarrier.Kld + (measuredSource.Kld - sourceCarrier.Kld);
            yield return new
            {
                SourceCarrierEvidenceIdentity = sourceCarrier.EvidenceIdentityHash,
                SourceRestorationEvidenceIdentity = measuredSource.EvidenceIdentityHash,
                TargetCarrierEvidenceIdentity = targetCarrier.EvidenceIdentityHash,
                TargetRestorationEvidenceIdentity = measuredTarget.EvidenceIdentityHash,
                PredictedOptimizationBytes = predictedBytes,
                MeasuredOptimizationBytes = measuredBytes,
                OptimizationBytesError = predictedBytes - measuredBytes,
                PredictedReferenceKld = predictedKld,
                MeasuredReferenceKld = measuredTarget.Kld,
                ReferenceKldError = predictedKld - measuredTarget.Kld
            };
        }
    }

    private static object? MeasureRestorationInteraction(
        BenchmarkSnapshotRecord joint, BenchmarkSnapshotRecord carrier,
        IReadOnlyList<BenchmarkSnapshotRecord> measurements, MeasuredDiscoveryFootprints footprints)
    {
        var assignments = RestorationAssignments(joint).ToArray();
        if (assignments.Length < 2)
            return null;

        var singles = measurements
            .Where(row => row.IsHybrid && row.Config.BaseQuant == joint.Config.BaseQuant && row.Quant.Tensors.Count == 1)
            .ToLookup(row => RestorationAssignments(row).Single());
        var matched = new List<BenchmarkSnapshotRecord>(assignments.Length);
        foreach (var assignment in assignments)
        {
            var witnesses = singles[assignment].ToArray();
            if (witnesses.Length != 1)
                return null;
            matched.Add(witnesses[0]);
        }

        ulong carrierBytes = footprints.GetOptimizationBytes(carrier);
        decimal additiveBytes = carrierBytes + matched.Sum(row => (decimal)footprints.GetOptimizationBytes(row) - carrierBytes);
        double additiveKld = carrier.Kld + matched.Sum(row => row.Kld - carrier.Kld);
        ulong jointBytes = footprints.GetOptimizationBytes(joint);
        return new
        {
            CarrierEvidenceIdentity = carrier.EvidenceIdentityHash,
            JointEvidenceIdentity = joint.EvidenceIdentityHash,
            SingleRestorationEvidenceIdentities = matched.Select(row => row.EvidenceIdentityHash).ToArray(),
            AdditiveOptimizationBytes = additiveBytes,
            MeasuredOptimizationBytes = jointBytes,
            OptimizationBytesInteraction = jointBytes - additiveBytes,
            AdditiveReferenceKld = additiveKld,
            MeasuredReferenceKld = joint.Kld,
            ReferenceKldInteraction = joint.Kld - additiveKld
        };
    }

    private static IEnumerable<(byte Group, TensorWeightScheme? Scheme)> RestorationAssignments(BenchmarkSnapshotRecord row) =>
        row.Quant.Tensors.OrderBy(tensor => tensor.TGroup.UniqueId)
            .Select(tensor => (tensor.TGroup.UniqueId, tensor.ExactTensorScheme));

    private static object CompareSizeGates(BenchmarkSnapshotRecord current, BenchmarkSnapshotRecord peer,
        MeasuredDiscoveryFootprints footprints, DiscoveryResourceObjective objective,
        double maximumPercent, double nearGrowth, double badTradeKldMultiplier,
        IReadOnlyDictionary<string, (QualifiedSampleReceipt Receipt, double? ReferencePpl, LoaderPlacement? Loader)> reportByEvidence)
    {
        var (anchor, candidate) = current.SizeBytes >= peer.SizeBytes ? (current, peer) : (peer, current);
        ulong anchorBytes = footprints.GetOptimizationBytes(anchor);
        ulong candidateBytes = footprints.GetOptimizationBytes(candidate);
        bool totalSmallGain = IsolationOptimizationService.HasSmallSizeGain(
            anchor.SizeBytes, candidate.SizeBytes, maximumPercent, out double totalGainPercent);
        bool objectiveSmallGain = IsolationOptimizationService.HasSmallSizeGain(
            anchorBytes, candidateBytes, maximumPercent, out double objectiveGainPercent);
        ulong totalNearLimit = DiscoveryResourceObjective.ResolveNearBaselineUpperBound(
            candidate.SizeBytes, anchor.SizeBytes, nearGrowth);
        ulong objectiveNearLimit = DiscoveryResourceObjective.ResolveNearBaselineUpperBound(
            candidate.SizeBytes, anchor.SizeBytes, nearGrowth, objective);
        double? referencePpl = reportByEvidence[anchor.EvidenceIdentityHash!].ReferencePpl;
        bool hasMatchedReferencePpl = referencePpl is double value && double.IsFinite(value) && value > 0 &&
                                      referencePpl == reportByEvidence[candidate.EvidenceIdentityHash!].ReferencePpl;
        bool? CombinedBadTrade(ulong baselineBytes, ulong testedBytes) => hasMatchedReferencePpl
            ? IsolationOptimizationService.ShouldEliminateAsBadTrade(baselineBytes, testedBytes, anchor.Kld, candidate.Kld,
                (anchor.Ppl / referencePpl!.Value - 1) * 100,
                (candidate.Ppl / referencePpl.Value - 1) * 100, maximumPercent, out _)
            : null;
        return new
        {
            MatchedReferencePpl = hasMatchedReferencePpl ? referencePpl : null,
            TotalCombinedBadTrade = CombinedBadTrade(anchor.SizeBytes, candidate.SizeBytes),
            ObjectiveCombinedBadTrade = CombinedBadTrade(anchorBytes, candidateBytes),
            AnchorEvidenceIdentity = anchor.EvidenceIdentityHash,
            CandidateEvidenceIdentity = candidate.EvidenceIdentityHash,
            TotalGainPercent = totalGainPercent,
            ObjectiveGainPercent = objectiveGainPercent,
            TotalSmallGain = totalSmallGain,
            ObjectiveSmallGain = objectiveSmallGain,
            TotalKldOnlyBadTrade = IsolationOptimizationService.IsKldOnlyBadTrade(
                anchor.SizeBytes, candidate.SizeBytes, anchor.Kld, candidate.Kld, maximumPercent, badTradeKldMultiplier, out _),
            ObjectiveKldOnlyBadTrade = IsolationOptimizationService.IsKldOnlyBadTrade(
                anchorBytes, candidateBytes, anchor.Kld, candidate.Kld, maximumPercent, badTradeKldMultiplier, out _),
            NearAnchorEvidenceIdentity = candidate.EvidenceIdentityHash,
            NearCandidateEvidenceIdentity = anchor.EvidenceIdentityHash,
            NearTotalSerializedCeiling = totalNearLimit,
            NearObjectiveSerializedCeiling = objectiveNearLimit,
            NearTotalSizeEligible = anchor.SizeBytes <= totalNearLimit,
            NearObjectiveSizeEligible = anchor.SizeBytes <= objectiveNearLimit
        };
    }

    internal static async Task<(QualifiedSampleReceipt Receipt, BenchmarkResult Result, LoaderPlacement? Loader)> ReadAsync(string directory, CancellationToken ct)
    {
        var receipt = JsonSerializer.Deserialize<QualifiedSampleReceipt>(
            await File.ReadAllTextAsync(Path.Combine(directory, ReceiptFile), ct))
            ?? throw new InvalidDataException("Qualified rehearsal receipt is empty.");
        byte[] metrics = await File.ReadAllBytesAsync(Path.Combine(directory, MetricsFile), ct);
        var result = JsonSerializer.Deserialize<BenchmarkResult>(metrics);
        if (receipt.SchemaVersion != 1 || receipt.ScratchLeaseId == Guid.Empty ||
            !string.Equals(receipt.MetricsSha256, Convert.ToHexStringLower(SHA256.HashData(metrics)), StringComparison.Ordinal) ||
            result?.Evidence is not { } evidence || evidence.IdentityHash != receipt.EvidenceIdentityHash ||
            evidence.QualifiedPayloadIdentity != receipt.PayloadIdentity ||
            evidence.ModelSha256 != receipt.ArtifactSha256 || evidence.SchemaVersion != BenchmarkEvidenceService.SchemaVersion ||
            evidence.Domains == null || evidence.Domains.Values.Any(domain => domain == null) ||
            evidence.IdentityHash != BenchmarkEvidenceService.ComputeIdentityHash(evidence) ||
            !BenchmarkEvidenceService.HasValidMetrics(result, ["general"], requireKld: true) ||
            !IsDigest(evidence.ModelSha256) || !IsDigest(evidence.RecipeHash) ||
            (evidence.ImatrixApplied ? !IsDigest(receipt.AppliedImatrixSha256) : receipt.AppliedImatrixSha256 != null) ||
            receipt.SerializedBytes <= 0 || result.ModelSizeBytes != (ulong)receipt.SerializedBytes ||
            (receipt.MaximumArtifactBytes is long artifactLimit && artifactLimit < receipt.SerializedBytes) ||
            (receipt.MaximumOptimizationBytes is long optimizationLimit && optimizationLimit < receipt.OptimizationBytes))
            throw new InvalidDataException("The retained benchmark and qualified footprint receipt do not agree.");

        LoaderPlacement? loader = null;
        if (receipt.PlacementReceiptSha256 is string placementHash)
        {
            string placementPath = Path.Combine(directory, PlacementFile);
            byte[] placementBytes = await File.ReadAllBytesAsync(placementPath, ct);
            var placement = JsonSerializer.Deserialize<QualifiedLoaderPlacementReceipt>(placementBytes);
            byte[] logBytes = await File.ReadAllBytesAsync(Path.Combine(directory, GeneralLogFile), ct);
            if (!string.Equals(placementHash, Convert.ToHexStringLower(SHA256.HashData(placementBytes)), StringComparison.Ordinal) ||
                placement?.BenchmarkEvidenceIdentity != receipt.EvidenceIdentityHash ||
                placement.ArtifactSha256 != receipt.ArtifactSha256 || placement.OffloadLayers != result.LlamaBench?.Ngl ||
                placement.LogSha256 != Convert.ToHexStringLower(SHA256.HashData(logBytes)))
                throw new InvalidDataException("The retained loader placement and benchmark evidence do not agree.");

            string verifiedLog = BenchmarkLogParser.StripAnsi(System.Text.Encoding.UTF8.GetString(logBytes));
            string[] verifiedLines = verifiedLog.Split('\n');
            if (BenchmarkLogParser.ReadActualOffloadLayers(verifiedLines) != placement.OffloadLayers)
                throw new InvalidDataException("The verified comparison log does not confirm the recorded offload route.");

            loader = BenchmarkLogParser.ParseLoaderPlacement(verifiedLines, placement.Observations.Components.Keys.ToArray());
            var general = result.Perplexity["general"];
            double? loggedReferencePpl = BenchmarkLogParser.ReadMatchedReferencePerplexity(verifiedLog);
            if (general.ReferencePpl is double recorded && recorded != loggedReferencePpl)
                throw new InvalidDataException("Retained reference perplexity does not match the verified comparison log.");
            general.ReferencePpl = loggedReferencePpl;
        }

        bool hasRestoration = receipt.RestoredGroup != null || receipt.RestoredGroups != null;
        if (hasRestoration != (receipt.RestoredScheme != null) ||
            (receipt.RestoredGroups != null && (receipt.RestoredGroups.Length < 2 || receipt.RestoredGroup != null)) ||
            (hasRestoration && receipt.NormalizedRecipeIdentity != null))
            throw new InvalidDataException("The qualified rehearsal receipt has incompatible restoration and donor identities.");

        if (receipt.NormalizedRecipeIdentity is string expectedIdentity)
        {
            var original = JsonSerializer.Deserialize<ExternalComponentRecipe>(
                await File.ReadAllTextAsync(Path.Combine(directory, OriginalRecipeFile), ct));
            var normalized = JsonSerializer.Deserialize<NormalizedComponentRecipe>(
                await File.ReadAllTextAsync(Path.Combine(directory, NormalizedRecipeFile), ct));
            if (!IsDigest(expectedIdentity) || original?.Eligibility != ComponentDonorEligibility.ComponentAndDiscovery ||
                !ComponentRecipeNormalization.HasValidOriginalIdentity(original) ||
                BenchmarkEvidenceService.HashJson(original) != receipt.OriginalRecipeHash || normalized?.EffectiveTensorAssignments is not { Count: > 0 } ||
                normalized.OriginalArtifactIdentity != original.OriginalArtifactIdentity ||
                normalized.Identity != expectedIdentity ||
                ComponentRecipeNormalization.ComputeIdentity(normalized.OriginalArtifactIdentity, receipt.PayloadIdentity,
                    normalized.EffectiveTensorAssignments) != expectedIdentity ||
                BaselineQuants.ResolveBuiltInStandardBaseline(receipt.Baseline) is not { } carrier ||
                BenchmarkEvidenceService.BindNormalizedRecipe(expectedIdentity, carrier.CanonicalKey, receipt.PayloadIdentity,
                    evidence.NormalizedConstructionPolicyHash) != evidence.RecipeHash)
                throw new InvalidDataException("The external rehearsal recipe does not match the retained numerical evidence.");
        }

        else if (receipt.OriginalRecipeHash != null || evidence.NormalizedConstructionPolicyHash != null)
            throw new InvalidDataException("The rehearsal receipt has an original recipe without a normalized comparison.");

        return (receipt, result, loader);
    }

    private static bool IsDigest(string? value) => value is { Length: 64 } && value.All(Uri.IsHexDigit);

    private static bool IsSameEvaluation(BenchmarkResult left, BenchmarkResult right)
    {
        var l = left.Evidence!;
        var r = right.Evidence!;
        return l.CompareLogits && r.CompareLogits && !l.SaveLogits && !r.SaveLogits &&
               l.NativeSourceSha256 == r.NativeSourceSha256 && l.QualifiedPayloadIdentity == r.QualifiedPayloadIdentity &&
               l.EvaluatorHash == r.EvaluatorHash &&
               l.ExecutionPolicyHash == r.ExecutionPolicyHash && l.TokenTarget == r.TokenTarget &&
               !l.AllowIndependentGpuTopology && !r.AllowIndependentGpuTopology && l.ImatrixApplied == r.ImatrixApplied &&
               left.LlamaBench?.Ngl is int leftNgl && leftNgl == right.LlamaBench?.Ngl &&
               l.Domains.TryGetValue("general", out var generalLeft) &&
               r.Domains.TryGetValue("general", out var generalRight) &&
               generalLeft.CorpusSha256 == generalRight.CorpusSha256 &&
               generalLeft.ReferenceDefinitionHash == generalRight.ReferenceDefinitionHash &&
               !string.IsNullOrEmpty(generalLeft.ReferenceLogitsSha256) &&
               generalLeft.ReferenceLogitsSha256 == generalRight.ReferenceLogitsSha256;
    }
}
