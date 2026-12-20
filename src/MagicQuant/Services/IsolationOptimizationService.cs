using MagicQuant.Helpers;
using MQ.DB;
using MQ.DB.Data;
using MQ.DB.Models;
using Microsoft.EntityFrameworkCore;

namespace MagicQuant.Services;

public sealed class IsolationOptimizationOptions
{
    public double MinMeaningfulGroupReductionRatio { get; set; } =
        IsolationPruningConfig.MinimumIsolationReductionToContinueRatio;

    public double MinMeaningfulBaseOnlyReductionRatio { get; set; } =
        IsolationPruningConfig.MinimumMeaningfulBaseOnlyReductionRatio;
}

public sealed class IsolationGroupDecision
{
    public string GroupName { get; set; } = string.Empty;
    public double BestReductionRatio { get; set; }

    public bool ExplicitQuantBanned { get; set; }
    public bool Bf16Suppressed { get; set; }

    public string? WinningCandidate { get; set; }
    public ulong? WinningSizeBytes { get; set; }
    public double? WinningKld { get; set; }
    public double? WinningPplDelta { get; set; }

    public List<string> Candidates { get; set; } = new();
}

public sealed class InitialIsolationAnalysisResult
{
    public List<byte> GroupsToContinue { get; set; } = new();
    public List<string> Notes { get; set; } = new();
    public List<IsolationGroupDecision> GroupDetails { get; set; } = new();
}

public sealed class IsolationOptimizationResult
{
    public int ExplicitQuantBannedGroups { get; set; }
    public int DominatedGroupCandidatesBanned { get; set; }
    public int HardDamageEliminations { get; set; }
    public int BadTradeEliminations { get; set; }
    public int FinalKldCleanupEliminations { get; set; }
    public int DisabledBaselines { get; set; }
    public int Bf16SuppressedGroups { get; set; }

    public int SynergySecondChanceReinstatements { get; set; }

    public List<string> Notes { get; set; } = new();
    public List<IsolationGroupDecision> GroupDetails { get; set; } = new();
    public List<IsolationBadTradeRecord> BadTradeDetails { get; set; } = new();
    public List<IsolationSynergySecondChanceRecord> SynergySecondChanceDetails { get; set; } = new();
    public IReadOnlyList<IsolationRescueCandidate> KldSizeRescueCandidates { get; set; } = Array.Empty<IsolationRescueCandidate>();
}

public sealed class IsolationBadTradeRecord
{
    public string Scope { get; set; } = string.Empty;
    public string? GroupName { get; set; }
    public string RemovedCandidate { get; set; } = string.Empty;
    public string AcceptedAnchor { get; set; } = string.Empty;
    public string Reason { get; set; } = string.Empty;
    public ulong RemovedSizeBytes { get; set; }
    public double RemovedSizeGB { get; set; }
    public double RemovedSizeGiB { get; set; }
    public double RemovedKld { get; set; }
    public double RemovedPplDeltaPercent { get; set; }
    public ulong AnchorSizeBytes { get; set; }
    public double AnchorSizeGB { get; set; }
    public double AnchorSizeGiB { get; set; }
    public double AnchorKld { get; set; }
    public double AnchorPplDeltaPercent { get; set; }
    public double SizeDeltaPercent { get; set; }
    public double? KldRatio { get; set; }
    public double? PplAbsRatio { get; set; }
}

public sealed class IsolationSynergySecondChanceRecord
{
    public string SynergyName { get; set; } = string.Empty;
    public string GroupName { get; set; } = string.Empty;
    public string PeerGroupName { get; set; } = string.Empty;
    public string RestoredCandidate { get; set; } = string.Empty;
    public string AcceptedAnchor { get; set; } = string.Empty;
    public string OriginalBadTradeReason { get; set; } = string.Empty;
    public string SecondChanceReason { get; set; } = string.Empty;
    public ulong RestoredSizeBytes { get; set; }
    public double RestoredKld { get; set; }
    public double RestoredPplDeltaPercent { get; set; }
    public ulong AnchorSizeBytes { get; set; }
    public double AnchorKld { get; set; }
    public double AnchorPplDeltaPercent { get; set; }
}

public class IsolationOptimizationService
{
    private readonly ulong _excludedComponentBytes;
    internal TensorInventoryStore? Inventory { get; init; }
    internal IReadOnlyCollection<string> ProtectedNames { get; init; } = [];

    public IsolationOptimizationService() { }

    internal IsolationOptimizationService(ulong excludedComponentBytes)
    {
        ArgumentOutOfRangeException.ThrowIfZero(excludedComponentBytes);
        _excludedComponentBytes = excludedComponentBytes;
    }

    public async Task<InitialIsolationAnalysisResult> AnalyzeInitialIsolationProbesAsync(
        RequiredSampleGenerationResult plan,
        IsolationOptimizationOptions? options = null,
        CancellationToken ct = default)
    {
        options ??= new IsolationOptimizationOptions();

        var result = new InitialIsolationAnalysisResult();

        var nativeBaseline = await LoadSnapshotAsync(
                                 HybridQuant.CreatePureBaseline(BaselineQuants.GetBF16Quant()), ct)
                             ?? throw new InvalidOperationException($"Required native exact baseline benchmark was not found for model '{Cache.CurrentModelId}'.");

        var carrierBaselineId = BaselineQuants.DiscoveryAnchor.UniqueId;

        var carrierBaseOnlyPlan = plan.Plans.First(x =>
            x.Kind == RequiredSampleKind.BaseOnlyIsolation &&
            x.TestedBaselineId == carrierBaselineId &&
            x.Key.StartsWith("carrier-baseonly:", StringComparison.Ordinal));

        var carrierBaseOnly = await LoadSnapshotAsync(carrierBaseOnlyPlan.Quant, ct)
                              ?? throw new InvalidOperationException($"Required carrier base-only benchmark was not found for model '{Cache.CurrentModelId}' and carrier '{BaselineQuants.DiscoveryAnchor.Names[0]}'.");

        var groupPlans = plan.Plans
            .Where(x => x.Kind == RequiredSampleKind.GroupIsolationProbe)
            .Where(x => x.TestedBaselineId == carrierBaselineId)
            .GroupBy(x => x.TargetGroupId!.Value)
            .OrderBy(x => x.Key)
            .ToList();

        foreach (var groupSet in groupPlans)
        {
            var group = TReg.All.First(x => x.UniqueId == groupSet.Key);
            var probe = groupSet.Single();

            var snap = await LoadSnapshotAsync(probe.Quant, ct);
            if (snap == null)
                continue;

            var candidate = BaselineQuants.FromId(probe.TestedCandidateId!.Value);
            var reduction = SizeReductionRatio(carrierBaseOnly.DecisionBytes, snap.DecisionBytes);
            var kld = GetAggregateKld(snap);
            var pplDelta = GetAggregatePplDeltaPercent(snap, nativeBaseline);

            var decision = new IsolationGroupDecision
            {
                GroupName = group.Name,
                BestReductionRatio = reduction,
                WinningCandidate = candidate.Names[0],
                WinningSizeBytes = snap.SizeBytes,
                WinningKld = kld,
                WinningPplDelta = pplDelta
            };

            decision.Candidates.Add(
                $"{candidate.Names[0]} | size={(snap.SizeBytes / 1024.0 / 1024.0):F2}MB | savings={reduction:P2} | kld={kld:G6} | pplΔ={pplDelta:F4}%");


            if (reduction < options.MinMeaningfulGroupReductionRatio)
            {
                result.Notes.Add($"Deferred '{group.Name}' at {reduction:P2} from '{candidate.Names[0]}'. Compare all available isolation maps before pruning.");
            }
            else
                result.Notes.Add($"Continuation enabled for '{group.Name}' at {reduction:P2}.");

            // The same samples were otherwise requested later as archival coverage.
            result.GroupsToContinue.Add(group.UniqueId);

            if (reduction >= IsolationPruningConfig.MinimumIsolationReductionToSuppressBf16Ratio)
            {
                RuntimeSearchSpace.SuppressBf16TensorChoice(group, phase: "InitialProbe", reason: "smallest probe savings exceeded BF16 suppression threshold");
                decision.Bf16Suppressed = true;

                result.Notes.Add(
                    $"Suppressed BF16 explicit candidate for '{group.Name}' because smallest baseline-candidate probe already saved {reduction:P2}.");
            }

            result.Notes.Add($"Early learned-scheme continuation pruning is disabled for '{group.Name}'. All compatible candidates remain available for later pipeline stages.");

            result.GroupDetails.Add(decision);
        }

        return result;
    }

    public async Task<IsolationOptimizationResult> AnalyzeAndApplyFinalAsync(
        RequiredSampleGenerationResult fullPlan,
        IsolationOptimizationOptions? options = null,
        CancellationToken ct = default)
    {
        options ??= new IsolationOptimizationOptions();

        var result = new IsolationOptimizationResult();

        var nativeBaseline = await LoadSnapshotAsync(
                                 HybridQuant.CreatePureBaseline(BaselineQuants.GetBF16Quant()), ct)
                             ?? throw new InvalidOperationException($"Required native exact baseline benchmark was not found for model '{Cache.CurrentModelId}'.");

        var carrierBaselineId = BaselineQuants.DiscoveryAnchor.UniqueId;

        var carrierBaseOnlyPlan = fullPlan.Plans.First(x =>
            x.Kind == RequiredSampleKind.BaseOnlyIsolation &&
            x.TestedBaselineId == carrierBaselineId &&
            x.Key.StartsWith("carrier-baseonly:", StringComparison.Ordinal));

        var carrierBaseOnly = await LoadSnapshotAsync(carrierBaseOnlyPlan.Quant, ct)
                              ?? throw new InvalidOperationException($"Required carrier base-only benchmark was not found for model '{Cache.CurrentModelId}' and carrier '{BaselineQuants.DiscoveryAnchor.Names[0]}'.");

        var groupPlans = fullPlan.Plans
            .Where(x => x.Kind == RequiredSampleKind.GroupIsolationProbe ||
                        x.Kind == RequiredSampleKind.GroupIsolationContinuation)
            .Where(x => x.TestedBaselineId == carrierBaselineId)
            .GroupBy(x => x.TargetGroupId!.Value)
            .OrderBy(x => x.Key)
            .ToList();

        var groupWorkItems = new List<GroupIsolationWorkItem>();
        var retainedBadTradeEliminations = new List<SynergyBadTradeElimination>();

        foreach (var groupSet in groupPlans)
        {
            var group = TReg.All.First(x => x.UniqueId == groupSet.Key);
            var candidates = new List<GroupCandidateEvaluation>();

            foreach (var item in groupSet)
            {
                var snap = await LoadSnapshotAsync(item.Quant, ct);
                if (snap == null)
                {
                    if (MagicQuantDiagnostics.ShouldLogGroup(group))
                        MagicQuantDiagnostics.Log("final-load", $"group={group.Name}(id={group.UniqueId}) candidate={BaselineQuants.FromId(item.TestedCandidateId!.Value).Names[0]} key={item.Key} loaded=no");
                    continue;
                }

                var candidateBaseline = BaselineQuants.FromId(item.TestedCandidateId!.Value);
                RuntimeSearchSpace.ClearLearnedBaselinePruneForGroupCandidate(group, candidateBaseline);

                candidates.Add(new GroupCandidateEvaluation
                {
                    Group = group,
                    CandidateBaseline = candidateBaseline,
                    GraphRecipe = snap.GraphRecipe,
                    SizeBytes = snap.SizeBytes,
                    DecisionBytes = snap.DecisionBytes,
                    SavingsRatio = SizeReductionRatio(carrierBaseOnly.DecisionBytes, snap.DecisionBytes),
                    Kld = GetAggregateKld(snap),
                    PplDeltaPercent = GetAggregatePplDeltaPercent(snap, nativeBaseline)
                });
                if (MagicQuantDiagnostics.ShouldLogGroup(group))
                {
                    var cb = candidates[^1];
                    var allowedNow = RuntimeSearchSpace.GetAllowedRealExplicitCombinationCandidatesForGroup(group).Any(x => x.UniqueId == cb.CandidateBaseline.UniqueId);
                    MagicQuantDiagnostics.Log("final-load", $"group={group.Name}(id={group.UniqueId}) candidate={cb.CandidateBaseline.Names[0]}(id={cb.CandidateBaseline.UniqueId}) loaded=yes sizeGB={(cb.SizeBytes / 1024d / 1024d / 1024d):F3} savings={cb.SavingsRatio:P2} kld={cb.Kld:G6} pplDelta={cb.PplDeltaPercent:F4}% highPrecision={IsHighPrecisionCandidate(cb.CandidateBaseline)} runtimeBanned={RuntimeSearchSpace.IsCombinationCandidateRuntimeBannedForGroup(group, cb.CandidateBaseline)} allowedNow={allowedNow} key={item.Key}");
                }
            }

            if (candidates.Count == 0)
                continue;

            var decision = new IsolationGroupDecision
            {
                GroupName = group.Name,
                BestReductionRatio = candidates.Max(x => x.SavingsRatio)
            };

            foreach (var candidate in candidates.ToList())
            {
                if (IsHighPrecisionCandidate(candidate.CandidateBaseline))
                    continue;

                bool hardFail =
                    candidate.PplDeltaPercent >= IsolationPruningConfig.MaximumIsolationPplDeltaPercent ||
                    candidate.Kld >= IsolationPruningConfig.MaximumIsolationKld;

                if (!hardFail)
                    continue;

                RuntimeSearchSpace.BanCombinationCandidateForGroup(group, candidate.CandidateBaseline, phase: "HardDamage", reason: $"kld={candidate.Kld:G6}, pplDelta={candidate.PplDeltaPercent:F4}%");
                result.HardDamageEliminations++;

                result.Notes.Add(
                    $"Hard damage elimination: '{candidate.CandidateBaseline.Names[0]}' removed for '{group.Name}' " +
                    $"(savings={candidate.SavingsRatio:P2}, KLD={candidate.Kld:G6}, PPLΔ={candidate.PplDeltaPercent:F4}%).");
            }

            candidates = FilterSurvivors(group, candidates);
            var eligible = GetActiveExplicitCandidates(group, candidates, phase: "EffectiveSavings");
            if (eligible.Count > 0)
            {
                var anchor = carrierBaseOnly.GraphRecipe is string key ? Inventory?.ReadRecipe(key) : null;
                var maps = new Dictionary<string, TensorRecipe?>();
                TensorRecipe? Lookup(string? hash)
                {
                    if (anchor == null || hash == null) return null;
                    if (!maps.TryGetValue(hash, out var recipe))
                        maps[hash] = recipe = Inventory!.ReadRecipe(hash);
                    return recipe;
                }

                var savings = IsolationOpportunity.Assess(group, carrierBaseOnly.DecisionBytes, anchor,
                    eligible.Select(x => (x.DecisionBytes, Lookup(x.GraphRecipe))).ToArray(),
                    ProtectedNames, options.MinMeaningfulGroupReductionRatio);
                result.Notes.Add($"{group.Name}: {savings.Reason}");
                for (int i = 0; i < eligible.Count; i++)
                {
                    if (!savings.Keep[i])
                        RuntimeSearchSpace.BanCombinationCandidateForGroup(group, eligible[i].CandidateBaseline,
                            phase: "EffectiveSavings", reason: savings.Reason);
                }
            }

            ApplyDominanceElimination(group, candidates, result);
            candidates = FilterSurvivors(group, candidates);
            ApplyBadTradeElimination(group, candidates, result, retainedBadTradeEliminations);

            groupWorkItems.Add(new GroupIsolationWorkItem
            {
                Group = group,
                Candidates = candidates,
                Decision = decision
            });
        }

        ApplySynergySecondChanceReview(groupWorkItems, retainedBadTradeEliminations, result);

        foreach (var workItem in groupWorkItems)
        {
            var group = workItem.Group;
            var decision = workItem.Decision;
            var candidates = FilterSurvivors(group, workItem.Candidates);

            ApplyFinalKldCleanupElimination(group, candidates, result);
            candidates = FilterSurvivors(group, candidates);
            ApplyEquivalentTruthElimination(group, candidates, result);

            candidates = FilterSurvivors(group, candidates)
                .OrderBy(x => x.Kld)
                .ThenBy(x => Math.Abs(x.PplDeltaPercent))
                .ThenByDescending(x => x.SavingsRatio)
                .ThenByDescending(x => EquivalentTruthSelectionHelper.GetBaselineSafetyRank(
                    x.CandidateBaseline,
                    isHybrid: false,
                    isExternalPureBaseline: x.CandidateBaseline.IsExternalRepositoryBaseline))
                .ThenBy(x => x.CandidateBaseline.Names[0], StringComparer.Ordinal)
                .ToList();

            if (candidates.Count == 0)
            {
                PopulateFinalGroupFlags(group, decision, result);
                result.GroupDetails.Add(decision);
                continue;
            }

            var winner = candidates.First();
            decision.WinningCandidate = winner.CandidateBaseline.Names[0];
            decision.WinningSizeBytes = winner.SizeBytes;
            decision.WinningKld = winner.Kld;
            decision.WinningPplDelta = winner.PplDeltaPercent;
            PopulateFinalGroupFlags(group, decision, result);

            foreach (var candidate in candidates.OrderBy(x => x.SizeBytes))
            {
                decision.Candidates.Add(
                    $"{candidate.CandidateBaseline.Names[0]} | size={(candidate.SizeBytes / 1024.0 / 1024.0):F2}MB | savings={candidate.SavingsRatio:P2} | kld={candidate.Kld:G6} | pplΔ={candidate.PplDeltaPercent:F4}%");
            }

            var survivorIds = candidates.Select(x => x.CandidateBaseline.UniqueId).ToHashSet();
            foreach (var banInfo in RuntimeSearchSpace.GetLearnedBaselineMissingPrunedCandidatesForGroup(group))
            {
                if (survivorIds.Contains(banInfo.Candidate.UniqueId))
                    continue;

                string expected = banInfo.ExpectedTensorWeightSchemeIds.Count == 0
                    ? "<none>"
                    : string.Join(", ", banInfo.ExpectedTensorWeightSchemeIds);
                string matched = banInfo.MatchedTensorWeightSchemeIds.Count == 0
                    ? "<none>"
                    : string.Join(", ", banInfo.MatchedTensorWeightSchemeIds);
                string missing = banInfo.MissingTensorWeightSchemeIds.Count == 0
                    ? "<none>"
                    : string.Join(", ", banInfo.MissingTensorWeightSchemeIds);

                decision.Candidates.Add(
                    $"[pruned-early] {banInfo.Candidate.Names[0]} removed by learned candidate/group scheme matching " +
                    $"(expected schemes: {expected}; matched: {matched}; missing: {missing}).");
            }

            result.GroupDetails.Add(decision);
        }

        // Retain the bounded, favorable size/KLD exclusions as evidence. No runtime
        // bans are changed; only the opt-in selection stage may test local swaps.
        result.KldSizeRescueCandidates = IsolationRescuePlanner.Select(
            retainedBadTradeEliminations
                .Where(x => RuntimeSearchSpace.IsCombinationCandidateRuntimeBannedForGroup(x.Group, x.Removed.CandidateBaseline))
                .Where(x => !groupWorkItems.First(w => w.Group.UniqueId == x.Group.UniqueId).Candidates.Any(other =>
                    other.CandidateBaseline.UniqueId != x.Removed.CandidateBaseline.UniqueId &&
                    IsolationRescuePlanner.IsSizeKldImprovement(other.SizeBytes, other.Kld,
                        x.Removed.SizeBytes, x.Removed.Kld, IsolationPruningConfig.FloatingPointEpsilon)))
                .Select(x => new IsolationRescueCandidate
                {
                    GroupId = x.Group.UniqueId,
                    GroupName = x.Group.Name,
                    CandidateBaselineId = x.Removed.CandidateBaseline.UniqueId,
                    CandidateName = x.Removed.CandidateBaseline.Names[0],
                    AnchorBaselineId = x.Anchor.CandidateBaseline.UniqueId,
                    AnchorName = x.Anchor.CandidateBaseline.Names[0],
                    CandidateSizeBytes = x.Removed.SizeBytes,
                    CandidateKld = x.Removed.Kld,
                    AnchorSizeBytes = x.Anchor.SizeBytes,
                    AnchorKld = x.Anchor.Kld,
                    CandidatePplDeltaPercent = x.Removed.PplDeltaPercent,
                    AnchorPplDeltaPercent = x.Anchor.PplDeltaPercent,
                    AbsolutePplDeltaRatio = DiagnosticRatio(Math.Abs(x.Removed.PplDeltaPercent),
                        Math.Abs(x.Anchor.PplDeltaPercent)),
                    OriginalRemovalReason = x.Reason
                }),
            Config.Current.IsolationPruning.KldSizeRescueMaxCandidatesPerGroup,
            IsolationPruningConfig.FloatingPointEpsilon);
        result.Notes.Add($"Retained {result.KldSizeRescueCandidates.Count} isolated size/KLD rescue candidate(s); global bans unchanged; contextual testing enabled={Config.Current.IsolationPruning.KldSizeRescueEnabled}.");

        var baseOnlyPlans = fullPlan.Plans
            .Where(x => x.Kind == RequiredSampleKind.BaseOnlyIsolation)
            .Where(x => x.Key.StartsWith("baseonly:", StringComparison.Ordinal))
            .ToList();

        var baseBaselineCandidates = new List<BaseBaselineEvaluation>();

        foreach (var item in baseOnlyPlans)
        {
            var baseline = BaselineQuants.FromId(item.TestedBaselineId!.Value);
            if (!baseline.IsCombinationCarrierCandidate)
                continue;

            // IMPORTANT:
            // Base-combination carrier isolation must primarily reason from the base-only blanket
            // snapshot for the tested carrier, where known groups are forced back to native/BF16
            // and only uncovered tensors remain exposed to the base quant choice.
            //
            // If a model's group coverage effectively captures everything meaningful, these
            // base-only snapshots should tie or nearly tie across carriers. Pure fully-quantized
            // baseline artifacts are still useful as reference context, but they must not be used
            // as the primary pruning metric here because that would conflate fully-quantized
            // baseline quality/size with uncovered-tensor-only carrier isolation truth.
            var baseOnlySnap = await LoadSnapshotAsync(item.Quant, ct);
            var pureSnap = await LoadSnapshotAsync(HybridQuant.CreatePureBaseline(baseline), ct);
            var snap = baseOnlySnap ?? pureSnap;
            if (snap == null)
                continue;

            var usedBaseOnly = baseOnlySnap != null;
            var usedPureFallback = !usedBaseOnly && pureSnap != null;

            baseBaselineCandidates.Add(new BaseBaselineEvaluation
            {
                Baseline = baseline,
                SizeBytes = snap.SizeBytes,
                DecisionBytes = snap.DecisionBytes,
                SavingsRatio = SizeReductionRatio(nativeBaseline.DecisionBytes, snap.DecisionBytes),
                Kld = GetAggregateKld(snap),
                PplDeltaPercent = GetAggregatePplDeltaPercent(snap, nativeBaseline),
                UsedBaseOnlySnapshot = usedBaseOnly,
                UsedPureFallback = usedPureFallback,
                PureBaselineSizeBytes = pureSnap?.SizeBytes,
                PureBaselineKld = pureSnap == null ? null : GetAggregateKld(pureSnap),
                PureBaselinePplDeltaPercent = pureSnap == null ? null : GetAggregatePplDeltaPercent(pureSnap, nativeBaseline)
            });

            if (usedPureFallback)
            {
                result.Notes.Add(
                    $"Carrier '{baseline.Names[0]}' fell back to pure-baseline metrics because a base-only isolation snapshot was not found.");
            }
            else if (pureSnap != null)
            {
                result.Notes.Add(
                    $"Carrier '{baseline.Names[0]}' is using base-only isolation metrics for pruning/display; pure-baseline metrics are retained only as reference context.");
            }
        }

        ApplyBaseBaselineReductionPruning(baseBaselineCandidates, options, result);
        ApplyBaseBaselineDominanceElimination(baseBaselineCandidates, result);
        ApplyBaseBaselineBadTradeElimination(baseBaselineCandidates, result);
        AppendBaseCombinationCarrierDecision(baseBaselineCandidates, result);

        result.ExplicitQuantBannedGroups = RuntimeSearchSpace.GetGroupsWithExplicitQuantBanned().Count;
        result.Bf16SuppressedGroups = result.GroupDetails.Count(x => x.Bf16Suppressed);

        return result;
    }

    private static void AppendLearnedPrunedCandidates(TensorGroup group, IsolationGroupDecision decision)
    {
        var learnedPruned = RuntimeSearchSpace.GetLearnedBaselineMissingPrunedCandidatesForGroup(group);
        if (learnedPruned.Count == 0)
            return;

        foreach (var ban in learnedPruned.OrderBy(x => x.Candidate.ExplicitCandidateSortOrder).ThenBy(x => x.Candidate.UniqueId))
        {
            decision.Candidates.Add(
                $"[pruned-early] {ban.Candidate.Names[0]} removed by learned-baseline mapping for this group " +
                $"(no matching tensor weights in baseline(s): {FormatSchemeNames(ban.ExpectedTensorWeightSchemeIds)})." );
        }
    }

    private static void AppendBaseCombinationCarrierDecision(
        List<BaseBaselineEvaluation> candidates,
        IsolationOptimizationResult result)
    {
        if (candidates.Count == 0)
            return;

        var decision = new IsolationGroupDecision
        {
            GroupName = "base_combination_carriers"
        };

        var ordered = candidates
            .OrderByDescending(x => x.SavingsRatio)
            .ThenBy(x => x.Kld)
            .ThenBy(x => Math.Abs(x.PplDeltaPercent))
            .ThenByDescending(x => x.Baseline.BitRange)
            .ThenBy(x => x.Baseline.Names[0], StringComparer.Ordinal)
            .ToList();

        var winner = ordered
            .Where(x => !RuntimeSearchSpace.IsCombinationBaselineDisabled(x.Baseline))
            .OrderBy(x => x.Kld)
            .ThenBy(x => Math.Abs(x.PplDeltaPercent))
            .ThenByDescending(x => x.Baseline.BitRange)
            .ThenBy(x => x.Baseline.Names[0], StringComparer.Ordinal)
            .FirstOrDefault();

        if (winner != null)
        {
            decision.BestReductionRatio = winner.SavingsRatio;
            decision.WinningCandidate = winner.Baseline.Names[0];
            decision.WinningSizeBytes = winner.SizeBytes;
            decision.WinningKld = winner.Kld;
            decision.WinningPplDelta = winner.PplDeltaPercent;
        }

        foreach (var candidate in ordered)
        {
            var state = RuntimeSearchSpace.IsCombinationBaselineDisabled(candidate.Baseline) ? "DISABLED" : "ACTIVE";
            var source = candidate.UsedBaseOnlySnapshot ? "base-only" : (candidate.UsedPureFallback ? "pure-fallback" : "unknown");
            var line =
                $"{candidate.Baseline.Names[0]} | size={(candidate.SizeBytes / 1024.0 / 1024.0):F2}MB | savings={candidate.SavingsRatio:P2} | kld={candidate.Kld:G6} | pplΔ={candidate.PplDeltaPercent:F4}% | source={source} | state={state}";

            if (candidate.PureBaselineSizeBytes.HasValue && candidate.UsedBaseOnlySnapshot)
            {
                line +=
                    $" | pure-ref={(candidate.PureBaselineSizeBytes.Value / 1024.0 / 1024.0):F2}MB / kld={candidate.PureBaselineKld:G6} / pplΔ={candidate.PureBaselinePplDeltaPercent:F4}%";
            }

            decision.Candidates.Add(line);
        }

        foreach (var note in result.Notes.Where(x => x.Contains("combination baseline", StringComparison.OrdinalIgnoreCase) || x.Contains("carrier anchor", StringComparison.OrdinalIgnoreCase)).Distinct())
        {
            decision.Candidates.Add($"[pruned-final] {note}");
        }

        result.GroupDetails.Add(decision);
    }

    private static string FormatSchemeNames(IEnumerable<byte> schemeIds)
    {
        var names = schemeIds
            .Distinct()
            .Select(id => TensorWeightScheme.All.FirstOrDefault(x => x.UniqueId == id)?.Names[0] ?? id.ToString())
            .ToList();

        return names.Count == 0 ? "<none>" : string.Join(", ", names);
    }

    private static bool IsHighPrecisionCandidate(BaselineQuants candidate)
        => BaselineQuants.IsNativeExactAlias(candidate);

    private static void PopulateFinalGroupFlags(TensorGroup group, IsolationGroupDecision decision, IsolationOptimizationResult result)
    {
        var (explicitAllowed, bf16Allowed) = RuntimeSearchSpace.GetFinalAllowedQuantFamiliesForGroup(group);

        decision.ExplicitQuantBanned = !explicitAllowed;
        decision.Bf16Suppressed = !bf16Allowed;

        if (!explicitAllowed && !bf16Allowed)
        {
            result.Notes.Add(
                $"[invariant-warning] Invalid final quant-family state for '{group.Name}': neither explicit candidate nor BF16 is allowed.");
        }
    }

    private static List<GroupCandidateEvaluation> FilterSurvivors(TensorGroup group, List<GroupCandidateEvaluation> candidates)
    {
        return candidates
            .Where(x => IsHighPrecisionCandidate(x.CandidateBaseline) ||
                        !RuntimeSearchSpace.IsCombinationCandidateRuntimeBannedForGroup(group, x.CandidateBaseline))
            .ToList();
    }

    private static void ApplyDominanceElimination(TensorGroup group, List<GroupCandidateEvaluation> candidates, IsolationOptimizationResult result)
    {
        var explicitCandidates = GetActiveExplicitCandidates(group, candidates, phase: "Dominance");

        for (int i = 0; i < explicitCandidates.Count; i++)
        {
            for (int j = 0; j < explicitCandidates.Count; j++)
            {
                if (i == j)
                    continue;

                var a = explicitCandidates[i];
                var b = explicitCandidates[j];

                bool sameOrSmaller = a.SizeBytes <= b.SizeBytes;
                bool kldNoWorse = a.Kld <= b.Kld + IsolationPruningConfig.FloatingPointEpsilon;
                bool pplNoWorse = Math.Abs(a.PplDeltaPercent) <= Math.Abs(b.PplDeltaPercent) + IsolationPruningConfig.FloatingPointEpsilon;

                bool strictlyBetter =
                    a.Kld + IsolationPruningConfig.FloatingPointEpsilon < b.Kld ||
                    Math.Abs(a.PplDeltaPercent) + IsolationPruningConfig.FloatingPointEpsilon < Math.Abs(b.PplDeltaPercent) ||
                    a.SizeBytes < b.SizeBytes;

                if (sameOrSmaller && kldNoWorse && pplNoWorse && strictlyBetter)
                {
                    if (!RuntimeSearchSpace.IsCombinationCandidateRuntimeBannedForGroup(group, b.CandidateBaseline))
                    {
                        RuntimeSearchSpace.BanCombinationCandidateForGroup(group, b.CandidateBaseline, phase: "Dominance", reason: $"dominated by {a.CandidateBaseline.Names[0]}");
                        result.DominatedGroupCandidatesBanned++;

                        result.Notes.Add(
                            $"Dominance elimination: '{b.CandidateBaseline.Names[0]}' removed for '{group.Name}' because '{a.CandidateBaseline.Names[0]}' was same-size-or-smaller and no worse on KLD/PPL.");
                    }
                }
            }
        }
    }

    private static void ApplyBadTradeElimination(
        TensorGroup group,
        List<GroupCandidateEvaluation> candidates,
        IsolationOptimizationResult result,
        List<SynergyBadTradeElimination>? retainedBadTradeEliminations = null)
    {
        var activeCandidates = GetActiveExplicitCandidates(group, candidates, phase: "BadTrade");
        if (activeCandidates.Count <= 1)
            return;

        var sizeBuckets = BuildSizeBuckets(activeCandidates);
        if (sizeBuckets.Count == 0)
            return;

        var acceptedAnchor = SelectBestBucketSurvivor(sizeBuckets[0]);
        if (acceptedAnchor == null)
            return;

        for (int i = 1; i < sizeBuckets.Count; i++)
        {
            var bucketSurvivors = new List<GroupCandidateEvaluation>();

            foreach (var candidate in sizeBuckets[i])
            {
                if (RuntimeSearchSpace.IsCombinationCandidateRuntimeBannedForGroup(group, candidate.CandidateBaseline))
                    continue;

                if (ShouldEliminateAsBadTrade(acceptedAnchor, candidate, out var reason))
                {
                    RuntimeSearchSpace.BanCombinationCandidateForGroup(group, candidate.CandidateBaseline, phase: "BadTrade", reason: reason);
                    result.BadTradeEliminations++;
                    result.BadTradeDetails.Add(CreateBadTradeRecord(
                        scope: "group",
                        groupName: group.Name,
                        removedName: candidate.CandidateBaseline.Names[0],
                        anchorName: acceptedAnchor.CandidateBaseline.Names[0],
                        reason: reason,
                        removedSizeBytes: candidate.SizeBytes,
                        removedKld: candidate.Kld,
                        removedPplDeltaPercent: candidate.PplDeltaPercent,
                        anchorSizeBytes: acceptedAnchor.SizeBytes,
                        anchorKld: acceptedAnchor.Kld,
                        anchorPplDeltaPercent: acceptedAnchor.PplDeltaPercent,
                        sizeDeltaPercent: SizeReductionRatio(acceptedAnchor.DecisionBytes, candidate.DecisionBytes) * 100));

                    retainedBadTradeEliminations?.Add(new SynergyBadTradeElimination
                    {
                        Group = group,
                        Removed = candidate,
                        Anchor = acceptedAnchor,
                        Reason = reason
                    });

                    result.Notes.Add(
                        $"Bad trade elimination: '{candidate.CandidateBaseline.Names[0]}' removed vs accepted anchor '{acceptedAnchor.CandidateBaseline.Names[0]}' for '{group.Name}'. {reason}");
                    continue;
                }

                bucketSurvivors.Add(candidate);
            }

            var promotedAnchor = SelectBestBucketSurvivor(bucketSurvivors);
            if (promotedAnchor != null)
                acceptedAnchor = promotedAnchor;
        }
    }


    private static void ApplySynergySecondChanceReview(
        IReadOnlyList<GroupIsolationWorkItem> groupWorkItems,
        IReadOnlyList<SynergyBadTradeElimination> badTradeEliminations,
        IsolationOptimizationResult result)
    {
        if (groupWorkItems.Count == 0 || badTradeEliminations.Count == 0)
            return;

        var workByGroupId = groupWorkItems.ToDictionary(x => x.Group.UniqueId);
        var activeCandidateIdsByGroup = groupWorkItems.ToDictionary(
            x => x.Group.UniqueId,
            x => FilterSurvivors(x.Group, x.Candidates)
                .Where(c => !IsHighPrecisionCandidate(c.CandidateBaseline))
                .Select(c => c.CandidateBaseline.UniqueId)
                .ToHashSet());

        var restoredKeys = new HashSet<(byte GroupId, byte CandidateId)>();

        foreach (var synergy in TensorGroupSynergies.All)
        {
            var members = synergy.Groups
                .Where(g => workByGroupId.ContainsKey(g.UniqueId))
                .ToList();

            if (members.Count < 2)
                continue;

            foreach (var eliminated in badTradeEliminations
                         .Where(x => synergy.Contains(x.Group))
                         .OrderBy(x => x.Group.UniqueId)
                         .ThenBy(x => x.Removed.CandidateBaseline.UniqueId))
            {
                var group = eliminated.Group;
                var candidate = eliminated.Removed;
                var candidateId = candidate.CandidateBaseline.UniqueId;

                if (!RuntimeSearchSpace.IsCombinationCandidateRuntimeBannedForGroup(group, candidate.CandidateBaseline))
                    continue;

                if (!restoredKeys.Add((group.UniqueId, candidateId)))
                    continue;

                var peer = members
                    .Where(g => g.UniqueId != group.UniqueId)
                    .FirstOrDefault(g => activeCandidateIdsByGroup.TryGetValue(g.UniqueId, out var ids) && ids.Contains(candidateId));

                if (peer == null)
                    continue;

                if (ShouldEliminateAsBadTradeIgnoringPpl(eliminated.Anchor, candidate, out var kldOnlyReason))
                {
                    result.Notes.Add(
                        $"Synergy second-chance rejected: '{candidate.CandidateBaseline.Names[0]}' remained removed for '{group.Name}' even though it survived in '{peer.Name}' under synergy '{synergy.Name}'. {kldOnlyReason}");
                    continue;
                }

                string restoreReason =
                    $"synergy '{synergy.Name}' second chance because '{candidate.CandidateBaseline.Names[0]}' survived in peer group '{peer.Name}' and the original bad-trade decision does not survive KLD-only review vs anchor '{eliminated.Anchor.CandidateBaseline.Names[0]}'";

                if (!RuntimeSearchSpace.UnbanCombinationCandidateForGroup(
                        group,
                        candidate.CandidateBaseline,
                        phase: "SynergySecondChance",
                        reason: restoreReason))
                {
                    continue;
                }

                if (activeCandidateIdsByGroup.TryGetValue(group.UniqueId, out var groupIds))
                    groupIds.Add(candidateId);

                result.SynergySecondChanceReinstatements++;
                result.SynergySecondChanceDetails.Add(new IsolationSynergySecondChanceRecord
                {
                    SynergyName = synergy.Name,
                    GroupName = group.Name,
                    PeerGroupName = peer.Name,
                    RestoredCandidate = candidate.CandidateBaseline.Names[0],
                    AcceptedAnchor = eliminated.Anchor.CandidateBaseline.Names[0],
                    OriginalBadTradeReason = eliminated.Reason,
                    SecondChanceReason = restoreReason,
                    RestoredSizeBytes = candidate.SizeBytes,
                    RestoredKld = candidate.Kld,
                    RestoredPplDeltaPercent = candidate.PplDeltaPercent,
                    AnchorSizeBytes = eliminated.Anchor.SizeBytes,
                    AnchorKld = eliminated.Anchor.Kld,
                    AnchorPplDeltaPercent = eliminated.Anchor.PplDeltaPercent
                });

                result.Notes.Add(
                    $"Synergy second-chance restored: '{candidate.CandidateBaseline.Names[0]}' restored for '{group.Name}' because it survived in peer group '{peer.Name}' under synergy '{synergy.Name}', and KLD-only bad-trade review did not eliminate it vs anchor '{eliminated.Anchor.CandidateBaseline.Names[0]}'.");
            }
        }
    }

    private static bool ShouldEliminateAsBadTradeIgnoringPpl(
        GroupCandidateEvaluation anchor,
        GroupCandidateEvaluation candidate,
        out string reason)
    {
        reason = string.Empty;

        if (!IsKldOnlyBadTrade(anchor.DecisionBytes, candidate.DecisionBytes, anchor.Kld, candidate.Kld,
                IsolationPruningConfig.BadTradeMaxSizeDeltaPercent, IsolationPruningConfig.BadTradeKldMultiplier,
                out double sizeDeltaPercent))
            return false;

        double kldRatio = anchor.Kld <= IsolationPruningConfig.FloatingPointEpsilon
            ? double.PositiveInfinity
            : candidate.Kld / anchor.Kld;

        reason =
            $"Reason: small size gain ({sizeDeltaPercent:F2}%) but disproportionate KLD damage after PPL was ignored for synergy review (KLD x{kldRatio:F2}).";

        return true;
    }


    private static void ApplyFinalKldCleanupElimination(
        TensorGroup group,
        List<GroupCandidateEvaluation> candidates,
        IsolationOptimizationResult result)
    {
        var activeCandidates = GetActiveExplicitCandidates(group, candidates, phase: "FinalKldCleanup");
        if (activeCandidates.Count <= 1)
            return;

        foreach (var candidate in activeCandidates
                     .OrderByDescending(x => x.SizeBytes)
                     .ThenByDescending(x => x.Kld)
                     .ToList())
        {
            if (RuntimeSearchSpace.IsCombinationCandidateRuntimeBannedForGroup(group, candidate.CandidateBaseline))
                continue;

            var better = activeCandidates
                .Where(x => x.CandidateBaseline.UniqueId != candidate.CandidateBaseline.UniqueId)
                .Where(x => !RuntimeSearchSpace.IsCombinationCandidateRuntimeBannedForGroup(group, x.CandidateBaseline))
                .Where(x => x.SizeBytes <= candidate.SizeBytes)
                .Where(x => x.Kld + IsolationPruningConfig.FloatingPointEpsilon < candidate.Kld)
                .OrderBy(x => x.Kld)
                .ThenBy(x => x.SizeBytes)
                .ThenBy(x => Math.Abs(x.PplDeltaPercent))
                .ThenByDescending(x => EquivalentTruthSelectionHelper.GetBaselineSafetyRank(
                    x.CandidateBaseline,
                    isHybrid: false,
                    isExternalPureBaseline: x.CandidateBaseline.IsExternalRepositoryBaseline))
                .ThenBy(x => x.CandidateBaseline.Names[0], StringComparer.Ordinal)
                .FirstOrDefault();

            if (better == null)
                continue;

            RuntimeSearchSpace.BanCombinationCandidateForGroup(
                group,
                candidate.CandidateBaseline,
                phase: "FinalKldCleanup",
                reason: $"same-size-or-larger and higher KLD than {better.CandidateBaseline.Names[0]} after bad-trade anchoring");

            result.FinalKldCleanupEliminations++;
            result.Notes.Add(
                $"Final KLD cleanup elimination: '{candidate.CandidateBaseline.Names[0]}' removed for '{group.Name}' because '{better.CandidateBaseline.Names[0]}' was same-size-or-smaller and lower KLD after bad-trade anchoring completed " +
                $"(removed size={candidate.SizeBytes:N0}, kld={candidate.Kld:G6}; replacement size={better.SizeBytes:N0}, kld={better.Kld:G6}).");
        }
    }



    private static void ApplyEquivalentTruthElimination(
        TensorGroup group,
        List<GroupCandidateEvaluation> candidates,
        IsolationOptimizationResult result)
    {
        var explicitCandidates = GetActiveExplicitCandidates(group, candidates, phase: "EquivalentTruth");
        if (explicitCandidates.Count <= 1)
            return;

        var ordered = explicitCandidates
            .OrderBy(x => x.SizeBytes)
            .ThenBy(x => x.Kld)
            .ThenBy(x => Math.Abs(x.PplDeltaPercent))
            .ThenByDescending(x => EquivalentTruthSelectionHelper.GetBaselineSafetyRank(
                x.CandidateBaseline,
                isHybrid: false,
                isExternalPureBaseline: x.CandidateBaseline.IsExternalRepositoryBaseline))
            .ThenBy(x => x.CandidateBaseline.Names[0], StringComparer.Ordinal)
            .ToList();

        var used = new bool[ordered.Count];

        for (int i = 0; i < ordered.Count; i++)
        {
            if (used[i])
                continue;

            var seed = ordered[i];
            var tied = new List<GroupCandidateEvaluation> { seed };
            used[i] = true;

            for (int j = i + 1; j < ordered.Count; j++)
            {
                if (used[j])
                    continue;

                if (!EquivalentTruthSelectionHelper.AreEquivalentTruths(
                        seed.SizeBytes,
                        seed.Kld,
                        Math.Abs(seed.PplDeltaPercent),
                        ordered[j].SizeBytes,
                        ordered[j].Kld,
                        Math.Abs(ordered[j].PplDeltaPercent)))
                    continue;

                tied.Add(ordered[j]);
                used[j] = true;
            }

            if (tied.Count == 1)
                continue;

            var representative = tied
                .OrderByDescending(x => EquivalentTruthSelectionHelper.GetBaselineSafetyRank(
                    x.CandidateBaseline,
                    isHybrid: false,
                    isExternalPureBaseline: x.CandidateBaseline.IsExternalRepositoryBaseline))
                .ThenBy(x => x.CandidateBaseline.Names[0], StringComparer.Ordinal)
                .First();

            foreach (var loser in tied)
            {
                if (ReferenceEquals(loser, representative))
                    continue;

                if (RuntimeSearchSpace.IsCombinationCandidateRuntimeBannedForGroup(group, loser.CandidateBaseline))
                    continue;

                RuntimeSearchSpace.BanCombinationCandidateForGroup(group, loser.CandidateBaseline, phase: "EquivalentTruth", reason: $"equivalent to {representative.CandidateBaseline.Names[0]}");
                result.DominatedGroupCandidatesBanned++;

                result.Notes.Add(
                    $"Equivalent-truth elimination: '{loser.CandidateBaseline.Names[0]}' removed for '{group.Name}' because it had identical measured truth to safer representative '{representative.CandidateBaseline.Names[0]}'.");
            }
        }
    }

    private static List<GroupCandidateEvaluation> GetActiveExplicitCandidates(TensorGroup group, List<GroupCandidateEvaluation> candidates, string phase = "Unknown")
    {
        var active = new List<GroupCandidateEvaluation>();
        foreach (var candidate in candidates)
        {
            bool hp = IsHighPrecisionCandidate(candidate.CandidateBaseline);
            bool rb = RuntimeSearchSpace.IsCombinationCandidateRuntimeBannedForGroup(group, candidate.CandidateBaseline);
            bool include = !hp && !rb;
            if (include)
                active.Add(candidate);
            if (MagicQuantDiagnostics.ShouldLogGroup(group))
                MagicQuantDiagnostics.Log("active-filter", $"phase={phase} group={group.Name}(id={group.UniqueId}) candidate={candidate.CandidateBaseline.Names[0]}(id={candidate.CandidateBaseline.UniqueId}) included={include} highPrecision={hp} runtimeBanned={rb}");
        }
        return active;
    }

    private static List<List<GroupCandidateEvaluation>> BuildSizeBuckets(List<GroupCandidateEvaluation> candidates)
    {
        return candidates
            .GroupBy(x => x.SizeBytes)
            .OrderByDescending(x => x.Key)
            .Select(x => x
                .OrderBy(c => c.Kld)
                .ThenBy(c => Math.Abs(c.PplDeltaPercent))
                .ThenByDescending(c => EquivalentTruthSelectionHelper.GetBaselineSafetyRank(c.CandidateBaseline, isHybrid: false, isExternalPureBaseline: c.CandidateBaseline.IsExternalRepositoryBaseline))
                .ThenBy(c => c.CandidateBaseline.Names[0], StringComparer.Ordinal)
                .ToList())
            .ToList();
    }

    private static IsolationBadTradeRecord CreateBadTradeRecord(
        string scope,
        string? groupName,
        string removedName,
        string anchorName,
        string reason,
        ulong removedSizeBytes,
        double removedKld,
        double removedPplDeltaPercent,
        ulong anchorSizeBytes,
        double anchorKld,
        double anchorPplDeltaPercent,
        double sizeDeltaPercent)
    {
        return new IsolationBadTradeRecord
        {
            Scope = scope,
            GroupName = groupName,
            RemovedCandidate = removedName,
            AcceptedAnchor = anchorName,
            Reason = reason,
            RemovedSizeBytes = removedSizeBytes,
            RemovedSizeGB = ToGBNumber(removedSizeBytes),
            RemovedSizeGiB = ToGiBNumber(removedSizeBytes),
            RemovedKld = removedKld,
            RemovedPplDeltaPercent = removedPplDeltaPercent,
            AnchorSizeBytes = anchorSizeBytes,
            AnchorSizeGB = ToGBNumber(anchorSizeBytes),
            AnchorSizeGiB = ToGiBNumber(anchorSizeBytes),
            AnchorKld = anchorKld,
            AnchorPplDeltaPercent = anchorPplDeltaPercent,
            SizeDeltaPercent = sizeDeltaPercent,
            KldRatio = DiagnosticRatio(removedKld, anchorKld),
            PplAbsRatio = DiagnosticRatio(Math.Abs(removedPplDeltaPercent), Math.Abs(anchorPplDeltaPercent))
        };
    }

    internal static double? DiagnosticRatio(double candidate, double anchor)
    {
        if (!double.IsFinite(anchor) || anchor <= IsolationPruningConfig.FloatingPointEpsilon)
            return null;
        double ratio = candidate / anchor;
        return double.IsFinite(ratio) ? ratio : null;
    }

    private static bool ShouldEliminateAsBadTrade(GroupCandidateEvaluation anchor, GroupCandidateEvaluation candidate, out string reason)
    {
        return ShouldEliminateAsBadTrade(
            anchor.DecisionBytes, candidate.DecisionBytes, anchor.Kld, candidate.Kld,
            anchor.PplDeltaPercent, candidate.PplDeltaPercent,
            IsolationPruningConfig.BadTradeMaxSizeDeltaPercent, out reason);
    }

    internal static bool ShouldEliminateAsBadTrade(
        ulong anchorBytes, ulong candidateBytes, double anchorKld, double candidateKld,
        double anchorPplDeltaPercent, double candidatePplDeltaPercent, double maximumSizeGainPercent,
        out string reason)
    {
        reason = string.Empty;

        if (!HasSmallSizeGain(anchorBytes, candidateBytes, maximumSizeGainPercent, out double sizeDeltaPercent))
            return false;

        double anchorPplAbs = Math.Abs(anchorPplDeltaPercent);
        double candidatePplAbs = Math.Abs(candidatePplDeltaPercent);

        bool compareKld = anchorKld > IsolationPruningConfig.FloatingPointEpsilon;
        bool comparePpl = anchorPplAbs > IsolationPruningConfig.FloatingPointEpsilon;
        var kldRatio = compareKld ? (candidateKld / anchorKld).ToString("F2") : "n/a";
        var pplRatio = comparePpl ? (candidatePplAbs / anchorPplAbs).ToString("F2") : "n/a";

        bool kldBadTrade = compareKld && candidateKld > anchorKld * IsolationPruningConfig.BadTradeKldMultiplier;
        bool pplBadTrade = comparePpl && candidatePplAbs > anchorPplAbs * IsolationPruningConfig.BadTradePplMultiplier;

        bool candidateMeaningfullyBetterKld =
            candidateKld + IsolationPruningConfig.FloatingPointEpsilon < anchorKld * 0.90;

        bool candidateMeaningfullyBetterPpl =
            candidatePplAbs + IsolationPruningConfig.FloatingPointEpsilon < anchorPplAbs * 0.90;

        bool mixedTradeoff =
            (kldBadTrade && candidateMeaningfullyBetterPpl) ||
            (pplBadTrade && candidateMeaningfullyBetterKld);

        if (mixedTradeoff || (!kldBadTrade && !pplBadTrade))
            return false;

        reason =
            $"Reason: small size gain ({sizeDeltaPercent:F2}%) but disproportionate damage (KLD x{kldRatio}, |PPL| x{pplRatio}).";

        return true;
    }

    private static GroupCandidateEvaluation? SelectBestBucketSurvivor(List<GroupCandidateEvaluation> survivors)
    {
        return survivors
            .OrderBy(x => x.Kld)
            .ThenBy(x => Math.Abs(x.PplDeltaPercent))
            .ThenByDescending(x => EquivalentTruthSelectionHelper.GetBaselineSafetyRank(x.CandidateBaseline, isHybrid: false, isExternalPureBaseline: x.CandidateBaseline.IsExternalRepositoryBaseline))
            .ThenBy(x => x.CandidateBaseline.Names[0], StringComparer.Ordinal)
            .FirstOrDefault();
    }


    private async Task<BenchmarkSnapshot?> LoadSnapshotAsync(HybridQuant quant, CancellationToken ct)
    {
        await using var db = new MagicQuantContext();

        var exactAiModelHashId = await ArchitectureFamilyService.ResolveExactCurrentAiModelHashIdOrNullAsync(db, ct);
        if (exactAiModelHashId == null)
            return null;

        var imatrixDefinitionId = await ImatrixIdentityService.ResolveCurrentImatrixDefinitionIdAsync(db, exactAiModelHashId.Value, createIfMissing: false, ct);
        if (Cache.IsImatrixAvailable && imatrixDefinitionId == null)
            return null;
        int architectureFamilyId = TensorGroupProfileService.RequireCurrentArchitectureFamilyId();
        int tensorGroupProfileId = TensorGroupProfileService.RequireCurrentProfileId();
        var lookup = (TensorConfig)quant;

        var row = await db.AiBenchmarks
            .Include(x => x.CategorBenchmarks)
            .Join(db.TensorCombos,
                b => b.TensorComboId,
                c => c.Id,
                (b, c) => new { b, c })
            .FirstOrDefaultAsync(x =>
                    x.b.ArchitectureFamilyId == architectureFamilyId &&
                    x.b.TensorGroupProfileId == tensorGroupProfileId &&
                    x.b.AiModelHashId == exactAiModelHashId.Value &&
                    x.b.ImatrixDefinitionId == imatrixDefinitionId &&
                    x.c.BaseQuant == lookup.BaseQuant &&
                    x.c.Embeddings == lookup.Embeddings &&
                    x.c.LmHead == lookup.LmHead &&
                    x.c.AttnQ == lookup.AttnQ &&
                    x.c.AttnKV == lookup.AttnKV &&
                    x.c.AttnOutput == lookup.AttnOutput &&
                    x.c.FfnUpGate == lookup.FfnUpGate &&
                    x.c.FfnDown == lookup.FfnDown &&
                    x.c.MoeExperts == lookup.MoeExperts &&
                    x.c.MoeRouter == lookup.MoeRouter,
                ct);

        if (row == null || await BenchmarkEvidenceService.ReadCurrentAsync(quant, row.b.EvidenceIdentityHash, ct) is not { } current)
            return null;

        ulong decisionBytes = row.b.SizeBytes;
        if (_excludedComponentBytes != 0)
        {
            var footprint = await SourcePreservationResourceReceipt.TryReadAsync(current.BenchmarkDirectory, current.Result, ct);
            decisionBytes = ResolveVerifiedDecisionBytes(row.b.SizeBytes, _excludedComponentBytes, footprint);
        }

        ulong projected = row.b.SizeBytes;
        if (InactiveMtp.Current is { } mtp)
        {
            projected = mtp.Project(row.b.SizeBytes, current.Result.Evidence);
            decisionBytes = checked(projected - (row.b.SizeBytes - decisionBytes) - (ulong)mtp.Bytes);
        }
        return new BenchmarkSnapshot
        {
            SizeBytes = projected,
            GraphRecipe = current.Result.Evidence?.SelectedGraph?.RecipeSha256,
            DecisionBytes = decisionBytes,
            Benchmarks = row.b.CategorBenchmarks
                .Select(x => new CategorySnapshot
                {
                    Category = x.Category,
                    Kld = x.Kld,
                    Ppl = x.Ppl,
                    PplError = x.PplError
                })
                .ToList()
        };
    }

    internal static ulong ResolveVerifiedDecisionBytes(ulong serializedBytes, ulong excludedBytes,
        SourcePreservationResourceReceipt? footprint)
    {
        if (footprint == null || footprint.SerializedBytes <= 0 || (ulong)footprint.SerializedBytes != serializedBytes ||
            footprint.PreservedComponentBytes <= 0 || (ulong)footprint.PreservedComponentBytes != excludedBytes ||
            excludedBytes >= serializedBytes)
            throw new InvalidDataException("Component-excluded isolation requires matching footprint evidence for every current benchmark.");
        return serializedBytes - excludedBytes;
    }

    internal static bool HasSmallSizeGain(ulong anchorBytes, ulong candidateBytes, double maximumPercent, out double gainPercent)
    {
        gainPercent = SizeReductionRatio(anchorBytes, candidateBytes) * 100d;
        return anchorBytes > candidateBytes && !(gainPercent > maximumPercent);
    }

    internal static bool IsKldOnlyBadTrade(
        ulong anchorBytes, ulong candidateBytes, double anchorKld, double candidateKld,
        double maximumSizeGainPercent, double kldMultiplier, out double sizeGainPercent) =>
        HasSmallSizeGain(anchorBytes, candidateBytes, maximumSizeGainPercent, out sizeGainPercent) &&
        anchorKld > IsolationPruningConfig.FloatingPointEpsilon && candidateKld > anchorKld * kldMultiplier;

    internal static double SizeReductionRatio(ulong baselineBytes, ulong candidateBytes)
    {
        if (baselineBytes == 0)
            return 0d;

        double delta = (double)baselineBytes - (double)candidateBytes;
        return delta / (double)baselineBytes;
    }


    private static void ApplyBaseBaselineReductionPruning(
        List<BaseBaselineEvaluation> candidates,
        IsolationOptimizationOptions options,
        IsolationOptimizationResult result)
    {
        var activeCandidates = GetActiveBaseBaselineCandidates(candidates);
        if (activeCandidates.Count <= 1)
            return;

        var belowThreshold = activeCandidates
            .Where(x => x.SavingsRatio < options.MinMeaningfulBaseOnlyReductionRatio)
            .OrderBy(x => x.Baseline.BitRange)
            .ThenBy(x => x.SizeBytes)
            .ThenBy(x => x.Baseline.Names[0], StringComparer.Ordinal)
            .ToList();

        if (belowThreshold.Count == 0)
            return;

        if (belowThreshold.Count == activeCandidates.Count)
        {
            var keeper = activeCandidates
                .OrderBy(x => x.Kld)
                .ThenBy(x => Math.Abs(x.PplDeltaPercent))
                .ThenByDescending(x => x.Baseline.BitRange)
                .ThenBy(x => x.Baseline.Names[0], StringComparer.Ordinal)
                .First();

            result.Notes.Add(
                $"All active combination baselines had uncovered-tensor reduction below the meaningful threshold of {options.MinMeaningfulBaseOnlyReductionRatio:P2}. " +
                $"Base-carrier influence was therefore treated as negligible, and the search was collapsed to the deterministic safe carrier '{keeper.Baseline.Names[0]}'.");

            foreach (var candidate in activeCandidates)
            {
                if (candidate.Baseline.UniqueId == keeper.Baseline.UniqueId)
                    continue;

                if (!RuntimeSearchSpace.DisableCombinationBaseline(candidate.Baseline))
                    continue;

                result.DisabledBaselines++;
                result.Notes.Add(
                    $"Disabled combination baseline '{candidate.Baseline.Names[0]}' because all surviving carriers were below the meaningful uncovered-tensor threshold and '{keeper.Baseline.Names[0]}' was selected as the deterministic safe representative.");
            }

            return;
        }

        foreach (var candidate in belowThreshold)
        {
            if (!RuntimeSearchSpace.DisableCombinationBaseline(candidate.Baseline))
                continue;

            result.DisabledBaselines++;
            result.Notes.Add(
                $"Disabled combination baseline '{candidate.Baseline.Names[0]}' because uncovered-tensor reduction was only {candidate.SavingsRatio:P2}.");
        }
    }

    private static void ApplyBaseBaselineDominanceElimination(
        List<BaseBaselineEvaluation> candidates,
        IsolationOptimizationResult result)
    {
        var activeCandidates = GetActiveBaseBaselineCandidates(candidates);
        if (activeCandidates.Count <= 1)
            return;

        for (int i = 0; i < activeCandidates.Count; i++)
        {
            for (int j = 0; j < activeCandidates.Count; j++)
            {
                if (i == j)
                    continue;

                var a = activeCandidates[i];
                var b = activeCandidates[j];

                bool sameBitRange = a.Baseline.BitRange == b.Baseline.BitRange;
                bool sameSize = a.SizeBytes == b.SizeBytes;
                bool sameOrSmaller = a.SizeBytes <= b.SizeBytes;
                bool kldNoWorse = a.Kld <= b.Kld + IsolationPruningConfig.FloatingPointEpsilon;
                bool pplNoWorse = Math.Abs(a.PplDeltaPercent) <= Math.Abs(b.PplDeltaPercent) + IsolationPruningConfig.FloatingPointEpsilon;

                bool effectivelyTied =
                    sameSize &&
                    Math.Abs(a.Kld - b.Kld) <= IsolationPruningConfig.FloatingPointEpsilon &&
                    Math.Abs(Math.Abs(a.PplDeltaPercent) - Math.Abs(b.PplDeltaPercent)) <= IsolationPruningConfig.FloatingPointEpsilon;

                // Cross-BitRange ties must be preserved. Those ties are exactly what allows
                // downstream range-aware prediction/bucketing to explore multiple size neighborhoods.
                if (effectivelyTied && !sameBitRange)
                    continue;

                bool deterministicSameBucketTieWinner =
                    effectivelyTied &&
                    sameBitRange &&
                    string.Compare(a.Baseline.CanonicalKey, b.Baseline.CanonicalKey, StringComparison.Ordinal) < 0;

                bool strictlyBetter =
                    a.Kld + IsolationPruningConfig.FloatingPointEpsilon < b.Kld ||
                    Math.Abs(a.PplDeltaPercent) + IsolationPruningConfig.FloatingPointEpsilon < Math.Abs(b.PplDeltaPercent) ||
                    a.SizeBytes < b.SizeBytes ||
                    deterministicSameBucketTieWinner;

                if (!sameOrSmaller || !kldNoWorse || !pplNoWorse || !strictlyBetter)
                    continue;

                if (!RuntimeSearchSpace.DisableCombinationBaseline(b.Baseline))
                    continue;

                result.DisabledBaselines++;

                if (deterministicSameBucketTieWinner)
                {
                    result.Notes.Add(
                        $"Disabled same-BitRange tied combination baseline '{b.Baseline.Names[0]}' because '{a.Baseline.Names[0]}' was chosen as the deterministic representative for BitRange {a.Baseline.BitRange}.");
                }
                else
                {
                    result.Notes.Add(
                        $"Disabled combination baseline '{b.Baseline.Names[0]}' because '{a.Baseline.Names[0]}' was same-size-or-smaller and no worse on KLD/PPL.");
                }
            }
        }
    }

    private static void ApplyBaseBaselineBadTradeElimination(
        List<BaseBaselineEvaluation> candidates,
        IsolationOptimizationResult result)
    {
        var activeCandidates = GetActiveBaseBaselineCandidates(candidates);
        if (activeCandidates.Count <= 1)
            return;

        var sizeBuckets = BuildBaseBaselineSizeBuckets(activeCandidates);
        if (sizeBuckets.Count == 0)
            return;

        var acceptedAnchor = SelectBestBaseBaselineBucketSurvivor(sizeBuckets[0]);
        if (acceptedAnchor == null)
            return;

        for (int i = 1; i < sizeBuckets.Count; i++)
        {
            var bucketSurvivors = new List<BaseBaselineEvaluation>();

            foreach (var candidate in sizeBuckets[i])
            {
                if (RuntimeSearchSpace.IsCombinationBaselineDisabled(candidate.Baseline))
                    continue;

                if (ShouldEliminateBaseBaselineAsBadTrade(acceptedAnchor, candidate, out var reason))
                {
                    if (RuntimeSearchSpace.DisableCombinationBaseline(candidate.Baseline))
                    {
                        result.DisabledBaselines++;
                        result.BadTradeDetails.Add(CreateBadTradeRecord(
                            scope: "base-baseline",
                            groupName: null,
                            removedName: candidate.Baseline.Names[0],
                            anchorName: acceptedAnchor.Baseline.Names[0],
                            reason: reason,
                            removedSizeBytes: candidate.SizeBytes,
                            removedKld: candidate.Kld,
                            removedPplDeltaPercent: candidate.PplDeltaPercent,
                            anchorSizeBytes: acceptedAnchor.SizeBytes,
                            anchorKld: acceptedAnchor.Kld,
                            anchorPplDeltaPercent: acceptedAnchor.PplDeltaPercent,
                            sizeDeltaPercent: SizeReductionRatio(acceptedAnchor.DecisionBytes, candidate.DecisionBytes) * 100));
                        result.Notes.Add(
                            $"Disabled combination baseline '{candidate.Baseline.Names[0]}' vs accepted carrier anchor '{acceptedAnchor.Baseline.Names[0]}'. {reason}");
                    }

                    continue;
                }

                bucketSurvivors.Add(candidate);
            }

            var promotedAnchor = SelectBestBaseBaselineBucketSurvivor(bucketSurvivors);
            if (promotedAnchor != null)
                acceptedAnchor = promotedAnchor;
        }
    }

    private static List<BaseBaselineEvaluation> GetActiveBaseBaselineCandidates(List<BaseBaselineEvaluation> candidates)
    {
        return candidates
            .Where(x => !RuntimeSearchSpace.IsCombinationBaselineDisabled(x.Baseline))
            .OrderByDescending(x => x.Baseline.BitRange)
            .ThenBy(x => x.SizeBytes)
            .ThenBy(x => x.Kld)
            .ThenBy(x => Math.Abs(x.PplDeltaPercent))
            .ToList();
    }

    private static List<List<BaseBaselineEvaluation>> BuildBaseBaselineSizeBuckets(List<BaseBaselineEvaluation> candidates)
    {
        return candidates
            .GroupBy(x => x.SizeBytes)
            .OrderByDescending(x => x.Key)
            .Select(x => x
                .OrderBy(c => c.Kld)
                .ThenBy(c => Math.Abs(c.PplDeltaPercent))
                .ThenByDescending(c => c.Baseline.BitRange)
                .ThenBy(c => c.Baseline.Names[0], StringComparer.Ordinal)
                .ToList())
            .ToList();
    }

    private static BaseBaselineEvaluation? SelectBestBaseBaselineBucketSurvivor(List<BaseBaselineEvaluation> survivors)
    {
        return survivors
            .OrderBy(x => x.Kld)
            .ThenBy(x => Math.Abs(x.PplDeltaPercent))
            .ThenByDescending(x => x.Baseline.BitRange)
            .ThenBy(x => x.Baseline.Names[0], StringComparer.Ordinal)
            .FirstOrDefault();
    }

    private static bool ShouldEliminateBaseBaselineAsBadTrade(
        BaseBaselineEvaluation anchor,
        BaseBaselineEvaluation candidate,
        out string reason)
    {
        return ShouldEliminateAsBadTrade(
            anchor.DecisionBytes, candidate.DecisionBytes, anchor.Kld, candidate.Kld,
            anchor.PplDeltaPercent, candidate.PplDeltaPercent,
            IsolationPruningConfig.BadTradeMaxSizeDeltaPercent, out reason);
    }

    private static double ToGBNumber(ulong bytes) => bytes / 1000d / 1000d / 1000d;
    private static double ToGiBNumber(ulong bytes) => bytes / 1024d / 1024d / 1024d;

    private static double GetAggregateKld(BenchmarkSnapshot snapshot)
    {
        return snapshot.Benchmarks
            .Where(x => x.Kld.HasValue)
            .Select(x => x.Kld!.Value)
            .DefaultIfEmpty(double.PositiveInfinity)
            .Average();
    }

    private static double GetAggregatePplDeltaPercent(BenchmarkSnapshot snapshot, BenchmarkSnapshot nativeBaseline)
    {
        var nativeMap = nativeBaseline.Benchmarks.ToDictionary(x => x.Category);
        var deltas = new List<double>();

        foreach (var bench in snapshot.Benchmarks)
        {
            if (!nativeMap.TryGetValue(bench.Category, out var native))
                continue;

            if (native.Ppl <= IsolationPruningConfig.FloatingPointEpsilon)
                continue;

            double deltaPercent = ((bench.Ppl - native.Ppl) / native.Ppl) * 100.0;
            deltas.Add(deltaPercent);
        }

        return deltas.Count == 0 ? double.PositiveInfinity : deltas.Average();
    }

    private sealed class GroupIsolationWorkItem
    {
        public TensorGroup Group { get; set; } = default!;
        public List<GroupCandidateEvaluation> Candidates { get; set; } = new();
        public IsolationGroupDecision Decision { get; set; } = default!;
    }

    private sealed class SynergyBadTradeElimination
    {
        public TensorGroup Group { get; set; } = default!;
        public GroupCandidateEvaluation Removed { get; set; } = default!;
        public GroupCandidateEvaluation Anchor { get; set; } = default!;
        public string Reason { get; set; } = string.Empty;
    }

    private sealed class GroupCandidateEvaluation
    {
        public string? GraphRecipe { get; init; }
        public TensorGroup Group { get; set; } = default!;
        public BaselineQuants CandidateBaseline { get; set; } = default!;
        public ulong SizeBytes { get; set; }
        public ulong DecisionBytes { get; set; }
        public double SavingsRatio { get; set; }
        public double Kld { get; set; }
        public double PplDeltaPercent { get; set; }
    }

    private sealed class BaseBaselineEvaluation
    {
        public BaselineQuants Baseline { get; set; } = default!;
        public ulong SizeBytes { get; set; }
        public ulong DecisionBytes { get; set; }
        public double SavingsRatio { get; set; }
        public double Kld { get; set; }
        public double PplDeltaPercent { get; set; }
        public bool UsedBaseOnlySnapshot { get; set; }
        public bool UsedPureFallback { get; set; }
        public ulong? PureBaselineSizeBytes { get; set; }
        public double? PureBaselineKld { get; set; }
        public double? PureBaselinePplDeltaPercent { get; set; }
    }

    private sealed class BenchmarkSnapshot
    {
        public string? GraphRecipe { get; init; }
        public ulong SizeBytes { get; set; }
        public ulong DecisionBytes { get; set; }
        public List<CategorySnapshot> Benchmarks { get; set; } = new();
    }

    private sealed class CategorySnapshot
    {
        public byte Category { get; set; }
        public double? Kld { get; set; }
        public double Ppl { get; set; }
        public double PplError { get; set; }
    }
}
