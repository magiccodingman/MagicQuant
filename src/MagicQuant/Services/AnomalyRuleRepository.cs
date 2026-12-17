using System.Text.Json;
using MagicQuant.Models;
using Microsoft.EntityFrameworkCore;
using MQ.DB.Data;
using MQ.DB.Models;
using MQ.DB.Models.DbModels;

namespace MagicQuant.Services;

public sealed class AnomalyRuleRepository
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = false
    };

    private readonly QuantFidelityComparerService _movement;

    public AnomalyRuleRepository(QuantFidelityComparerService movement)
    {
        _movement = movement;
    }

    public async Task<AnomalyProbeSession> StartSessionAsync(string sourceRunLabel, CancellationToken ct)
    {
        await using var db = new MagicQuantContext();
        var scope = await ResolveScopeAsync(db, ct);
        var session = new AnomalyProbeSession
        {
            ArchitectureFamilyId = scope.ArchitectureFamilyId,
            TensorGroupProfileId = scope.TensorGroupProfileId,
            AiModelHashId = scope.AiModelHashId,
            ImatrixDefinitionId = scope.ImatrixDefinitionId,
            BenchmarkCategory = (byte)BenchmarkCategory.General,
            StartedUtc = DateTime.UtcNow,
            SourceRunLabel = sourceRunLabel,
            ConfigJson = JsonSerializer.Serialize(Config.AnomalyDetection, JsonOptions)
        };

        db.AnomalyProbeSessions.Add(session);
        await db.SaveChangesAsync(ct);
        return session;
    }

    public async Task CompleteSessionAsync(Guid sessionId, CancellationToken ct)
    {
        await using var db = new MagicQuantContext();
        var session = await db.AnomalyProbeSessions.FirstOrDefaultAsync(x => x.Id == sessionId, ct);
        if (session == null)
            return;

        session.CompletedUtc = DateTime.UtcNow;
        await db.SaveChangesAsync(ct);
    }

    internal static string? PairIdentity(AnomalyProbeResult result)
    {
        if (result.ReferenceSnapshot?.EvidenceIdentityHash is not { Length: 64 } reference ||
            result.ProbeSnapshot?.EvidenceIdentityHash is not { Length: 64 } probe)
            return null;
        return BenchmarkEvidenceService.HashJson(new
        {
            ReferenceEvidence = reference, ProbeEvidence = probe,
            Reference = TensorConfigIdentity.ToKey(result.Plan.ReferenceConfig),
            Probe = TensorConfigIdentity.ToKey(result.Plan.ProbeConfig)
        });
    }

    internal static HashSet<string> ReadEvidencePairs(string? metadata)
    {
        if (string.IsNullOrWhiteSpace(metadata)) return [];
        using var json = JsonDocument.Parse(metadata);
        return json.RootElement.TryGetProperty("evidencePairs", out var pairs)
            ? pairs.Deserialize<HashSet<string>>() ?? [] : [];
    }

    private static Dictionary<Guid, string> ReadLegacyLinks(string? metadata)
    {
        if (string.IsNullOrWhiteSpace(metadata)) return [];
        using var doc = JsonDocument.Parse(metadata);
        return doc.RootElement.TryGetProperty("legacyObservations", out var ids)
            ? ids.Deserialize<Dictionary<Guid, string>>() ?? [] : [];
    }

    // Older observations have random IDs and no measurement hash. Use only the
    // scoped, exact recorded comparison as a bridge to the first identified pair.
    internal static bool MatchesLegacy(AnomalyProbeObservation old, AnomalyProbeResult row, string groups) =>
        old.Id.Version == 4 && old.IsContextualAnomalyProbe &&
        old.ReferenceTensorConfigKey == TensorConfigIdentity.ToKey(row.Plan.ReferenceConfig) &&
        old.ProbeTensorConfigKey == TensorConfigIdentity.ToKey(row.Plan.ProbeConfig) &&
        old.ChangedGroupSetHash == groups && old.ProbeType == row.Plan.ProbeType &&
        old.HypothesisLabel == row.Plan.HypothesisLabel && old.Classification == row.Classification.ToString() &&
        old.RuleDirection == row.RuleDirection.ToString() && old.Accepted == row.Accepted &&
        old.ReferenceActualKld == row.ReferenceSnapshot?.Kld && old.ActualKld == row.ProbeSnapshot?.Kld &&
        old.SizeSavingsBytes == ComputeSizeSavings(row.ReferenceSnapshot, row.ProbeSnapshot);

    internal static List<AnomalyProbeResult> NewEvidence(AnomalyInteractionRule rule,
        IEnumerable<AnomalyProbeResult> incoming, HashSet<string> pairs, IReadOnlyList<AnomalyProbeObservation> legacy, Dictionary<Guid, string>? boundLegacy = null)
    {
        var fresh = new List<AnomalyProbeResult>();
        bool metadataBridge = rule.EvidenceCount > 0 && pairs.Count == 0 && legacy.Count == 0;
        var matched = boundLegacy ?? [];
        foreach (var row in incoming)
        {
            if (PairIdentity(row) is not string key)
            {
                // An unidentifiable legacy sample cannot be credited as new support.
                continue;
            }
            if (!pairs.Add(key)) continue;
            if (metadataBridge && MatchesLegacyMetadata(rule, row))
            {
                metadataBridge = false;
                continue;
            }
            if (rule.EvidenceCount >= pairs.Count && legacy.FirstOrDefault(x => !matched.ContainsKey(x.Id) &&
                x.CreatedUtc <= rule.UpdatedUtc && MatchesLegacy(x, row, rule.GroupSetHash)) is { } old)
            {
                matched.Add(old.Id, key);
                continue;
            }
            fresh.Add(row);
        }
        return fresh;
    }

    private static bool MatchesLegacyMetadata(AnomalyInteractionRule rule, AnomalyProbeResult row)
    {
        if (rule.FullTensorConfigKey != TensorConfigIdentity.ToKey(row.Plan.ProbeConfig) ||
            string.IsNullOrWhiteSpace(rule.MetadataJson)) return false;
        using var document = JsonDocument.Parse(rule.MetadataJson);
        var data = document.RootElement;
        return data.TryGetProperty("actualCandidateKld", out var probe) && probe.ValueKind == JsonValueKind.Number &&
            probe.GetDouble() == row.ProbeSnapshot?.Kld &&
            data.TryGetProperty("actualTwinKld", out var twin) && twin.ValueKind == JsonValueKind.Number &&
            twin.GetDouble() == row.ReferenceSnapshot?.Kld &&
            data.TryGetProperty("ProbeType", out var kind) && kind.GetString() == row.Plan.ProbeType &&
            data.TryGetProperty("HypothesisLabel", out var label) && label.GetString() == row.Plan.HypothesisLabel;
    }

    private static async Task<List<AnomalyProbeObservation>> LegacyObservationsAsync(
        MagicQuantContext db, AnomalyScope scope, CancellationToken ct) =>
        (await db.AnomalyProbeObservations.AsNoTracking().Where(x =>
            x.ArchitectureFamilyId == scope.ArchitectureFamilyId && x.TensorGroupProfileId == scope.TensorGroupProfileId &&
            x.AiModelHashId == scope.AiModelHashId && x.ImatrixDefinitionId == scope.ImatrixDefinitionId &&
            x.BenchmarkCategory == (byte)BenchmarkCategory.General && x.IsContextualAnomalyProbe)
            .ToListAsync(ct)).Where(x => x.Id.Version == 4).ToList();

    public async Task<IReadOnlyList<AnomalyProbeObservation>> PersistProbeResultsAsync(
        Guid sessionId,
        IReadOnlyCollection<AnomalyProbeResult> results,
        CancellationToken ct)
    {
        if (results.Count == 0)
            return Array.Empty<AnomalyProbeObservation>();

        await using var db = new MagicQuantContext();
        var scope = await ResolveScopeAsync(db, ct);
        var observations = new List<AnomalyProbeObservation>();
        var matchedLegacy = new Dictionary<Guid, string>();
        List<AnomalyProbeObservation>? legacy = null;

        foreach (var result in results)
        {
            if (!_movement.IsContextualQuantizedConfig(result.Plan.ReferenceConfig) ||
                !_movement.IsContextualQuantizedConfig(result.Plan.ProbeConfig))
            {
                // Invalid/sparse/BF16-exact anomaly attempts are logged by the workflow and
                // intentionally not persisted as contextual anomaly observations.
                continue;
            }

            _movement.EnsureAllActiveGroupsExplicit(result.Plan.ReferenceConfig, "persist-observation-reference");
            _movement.EnsureAllActiveGroupsExplicit(result.Plan.ProbeConfig, "persist-observation-probe");

            Guid observationId = Guid.NewGuid();
            if (PairIdentity(result) is { } pair)
            {
                string key = BenchmarkEvidenceService.HashJson(new
                {
                    scope, pair, result.Plan.ProbeType, result.Plan.HypothesisLabel,
                    result.Classification, result.RuleDirection, result.Accepted,
                    Groups = _movement.BuildChangedGroupHash(result.Plan.ProbeGroups)
                });
                var bytes = Convert.FromHexString(key[..32]);
                bytes[7] = (byte)((bytes[7] & 0x0f) | 0x80); // custom UUID, distinct from legacy random v4
                bytes[8] = (byte)((bytes[8] & 0x3f) | 0x80);
                observationId = new Guid(bytes);
                if (await db.AnomalyProbeObservations.FindAsync([observationId], ct) != null)
                    continue;
                if (legacy == null)
                {
                    legacy = await LegacyObservationsAsync(db, scope, ct);
                    if (legacy.Count > 0)
                    {
                        var metadata = await db.AnomalyInteractionRules.AsNoTracking().Where(x =>
                            x.ArchitectureFamilyId == scope.ArchitectureFamilyId && x.TensorGroupProfileId == scope.TensorGroupProfileId &&
                            x.AiModelHashId == scope.AiModelHashId && x.ImatrixDefinitionId == scope.ImatrixDefinitionId &&
                            x.BenchmarkCategory == (byte)BenchmarkCategory.General).Select(x => x.MetadataJson).ToListAsync(ct);
                        foreach (string? json in metadata)
                            foreach (var link in ReadLegacyLinks(json))
                            {
                                matchedLegacy[link.Key] = link.Value;
                            }
                    }
                }

                var hash = _movement.BuildChangedGroupHash(result.Plan.ProbeGroups);
                if (legacy.Any(x => matchedLegacy.GetValueOrDefault(x.Id) == pair && MatchesLegacy(x, result, hash)))
                    continue;
                if (legacy.FirstOrDefault(x => !matchedLegacy.ContainsKey(x.Id) && MatchesLegacy(x, result, hash)) is { } prior)
                {
                    matchedLegacy[prior.Id] = pair;
                    continue;
                }
            }

            var referenceCombo = await EnsureTensorComboAsync(db, result.Plan.ReferenceConfig, ct);
            var probeCombo = await EnsureTensorComboAsync(db, result.Plan.ProbeConfig, ct);
            var groups = result.Plan.ProbeGroups.OrderBy(x => x.Group.UniqueId).ToList();
            var movement = result.Plan.Seed.Movement;

            var observation = new AnomalyProbeObservation
            {
                Id = observationId, SessionId = sessionId,
                ArchitectureFamilyId = scope.ArchitectureFamilyId,
                TensorGroupProfileId = scope.TensorGroupProfileId,
                AiModelHashId = scope.AiModelHashId,
                ImatrixDefinitionId = scope.ImatrixDefinitionId,
                BenchmarkCategory = (byte)BenchmarkCategory.General,
                ReferenceTensorComboId = referenceCombo.Id,
                ProbeTensorComboId = probeCombo.Id,
                ProbeType = result.Plan.ProbeType,
                Classification = result.Classification.ToString(),
                HypothesisLabel = result.Plan.HypothesisLabel,
                MovementClassification = movement.Classification.ToString(),
                ChangedGroupSetHash = _movement.BuildChangedGroupHash(groups),
                ChangedGroupsJson = JsonSerializer.Serialize(groups.Select(ToGroupLog), JsonOptions),
                CandidateQuantsJson = JsonSerializer.Serialize(groups.ToDictionary(x => x.Group.Name, x => BaselineQuants.FromId(x.CandidateQuantId).Names[0]), JsonOptions),
                ReferenceEffectiveGroupsJson = JsonSerializer.Serialize(_movement.BuildEffectiveGroupVector(result.Plan.ReferenceConfig), JsonOptions),
                CandidateEffectiveGroupsJson = JsonSerializer.Serialize(_movement.BuildEffectiveGroupVector(result.Plan.ProbeConfig), JsonOptions),
                InactiveGroupsJson = JsonSerializer.Serialize(_movement.BuildInactiveGroupList(), JsonOptions),
                ReferenceTensorConfigKey = TensorConfigIdentity.ToKey(result.Plan.ReferenceConfig),
                ProbeTensorConfigKey = TensorConfigIdentity.ToKey(result.Plan.ProbeConfig),
                IsContextualAnomalyProbe = true,
                OldBf16Isolation = false,
                AllActiveGroupsExplicit = _movement.HasAllActiveGroupsExplicit(result.Plan.ReferenceConfig) && _movement.HasAllActiveGroupsExplicit(result.Plan.ProbeConfig),
                ReferenceQuantId = result.Plan.ReferenceConfig.BaseQuant,
                ActualKld = result.ProbeSnapshot?.Kld ?? 0d,
                PredictedKld = result.Plan.Seed.CandidatePredictedKld,
                ReferenceActualKld = result.ReferenceSnapshot?.Kld ?? 0d,
                ReferencePredictedKld = result.Plan.Seed.TwinPredictedKld,
                ActualGainVsTwin = result.ActualGainVsTwin,
                PredictionSpaceGapVsTwin = result.Plan.Seed.PredictionSpaceGapVsTwin,
                SizeSavingsBytes = ComputeSizeSavings(result.ReferenceSnapshot, result.ProbeSnapshot),
                UpgradeCount = movement.UpgradeCount,
                DowngradeCount = movement.DowngradeCount,
                SameCount = movement.SameCount,
                UnknownCount = movement.UnknownCount,
                NetBitDelta = movement.NetBitDelta,
                RuleDirection = result.RuleDirection.ToString(),
                Accepted = result.Accepted,
                FailureCode = result.FailureCode,
                Message = result.Message,
                CreatedUtc = DateTime.UtcNow
            };

            db.AnomalyProbeObservations.Add(observation);
            observations.Add(observation);
        }

        await db.SaveChangesAsync(ct);
        return observations;
    }

    public async Task<IReadOnlyList<AnomalyInteractionRule>> UpsertRulesFromResultsAsync(
        IReadOnlyCollection<AnomalyProbeResult> results,
        CancellationToken ct)
    {
        var eligible = results
            .Where(x => x.RuleDirection != AnomalyRuleDirection.SuppressionOnly || Config.AnomalyDetection.PersistSuppressionResults)
            .Where(x => x.ReferenceSnapshot != null && x.ProbeSnapshot != null)
            .Where(x => _movement.IsContextualQuantizedConfig(x.Plan.ReferenceConfig))
            .Where(x => _movement.IsContextualQuantizedConfig(x.Plan.ProbeConfig))
            .ToList();

        if (eligible.Count == 0)
            return Array.Empty<AnomalyInteractionRule>();

        await using var db = new MagicQuantContext();
        var scope = await ResolveScopeAsync(db, ct);
        var upserted = new List<AnomalyInteractionRule>();
        List<AnomalyProbeObservation>? legacy = null;

        foreach (var group in eligible.GroupBy(BuildRuleKey, StringComparer.Ordinal))
        {
            var first = group.First();
            _movement.EnsureAllActiveGroupsExplicit(first.Plan.ReferenceConfig, "upsert-rule-reference");
            _movement.EnsureAllActiveGroupsExplicit(first.Plan.ProbeConfig, "upsert-rule-probe");
            var probeGroups = first.Plan.ProbeGroups.OrderBy(x => x.Group.UniqueId).ToList();
            string groupSetHash = _movement.BuildChangedGroupHash(probeGroups);
            string direction = first.RuleDirection.ToString();
            byte referenceQuantId = first.Plan.ReferenceConfig.BaseQuant;
            string referenceContextKey = _movement.ReferenceContextKey(first.Plan.ReferenceConfig);

            var rule = await db.AnomalyInteractionRules
                .Include(x => x.GroupStates)
                .FirstOrDefaultAsync(x =>
                    x.ArchitectureFamilyId == scope.ArchitectureFamilyId &&
                    x.TensorGroupProfileId == scope.TensorGroupProfileId &&
                    x.AiModelHashId == scope.AiModelHashId &&
                    x.ImatrixDefinitionId == scope.ImatrixDefinitionId &&
                    x.BenchmarkCategory == (byte)BenchmarkCategory.General &&
                    x.ReferenceQuantId == referenceQuantId &&
                    x.ReferenceContextKey == referenceContextKey &&
                    x.GroupSetHash == groupSetHash &&
                    x.RuleDirection == direction,
                    ct);

            bool isNew = rule == null;
            if (rule == null)
            {
                rule = new AnomalyInteractionRule
                {
                    ArchitectureFamilyId = scope.ArchitectureFamilyId,
                    TensorGroupProfileId = scope.TensorGroupProfileId,
                    AiModelHashId = scope.AiModelHashId,
                    ImatrixDefinitionId = scope.ImatrixDefinitionId,
                    BenchmarkCategory = (byte)BenchmarkCategory.General,
                    ReferenceQuantId = referenceQuantId,
                    ReferenceContextKey = referenceContextKey,
                    ReferenceEffectiveGroupsJson = JsonSerializer.Serialize(_movement.BuildEffectiveGroupVector(first.Plan.ReferenceConfig), JsonOptions),
                    CandidateEffectiveGroupsJson = JsonSerializer.Serialize(_movement.BuildEffectiveGroupVector(first.Plan.ProbeConfig), JsonOptions),
                    InactiveGroupsJson = JsonSerializer.Serialize(_movement.BuildInactiveGroupList(), JsonOptions),
                    FullTensorConfigKey = TensorConfigIdentity.ToKey(first.Plan.ProbeConfig),
                    RuleDirection = direction,
                    GroupSetHash = groupSetHash,
                    CreatedUtc = DateTime.UtcNow
                };
                db.AnomalyInteractionRules.Add(rule);
            }

            var evidencePairs = ReadEvidencePairs(rule.MetadataJson);
            var boundLegacy = ReadLegacyLinks(rule.MetadataJson);
            bool migrate = rule.EvidenceCount > evidencePairs.Count;
            if (migrate) legacy ??= await LegacyObservationsAsync(db, scope, ct);
            var rows = NewEvidence(rule, group, evidencePairs, legacy?.Where(x =>
                x.ChangedGroupSetHash == groupSetHash && x.RuleDirection == direction &&
                x.ReferenceTensorConfigKey == TensorConfigIdentity.ToKey(first.Plan.ReferenceConfig) &&
                x.ProbeTensorConfigKey == TensorConfigIdentity.ToKey(first.Plan.ProbeConfig)).ToList() ?? [], boundLegacy);
            if (rows.Count == 0)
            {
                if (isNew) { db.Entry(rule).State = EntityState.Detached; continue; }
                if (migrate && evidencePairs.Count > 0)
                {
                    var metadata = string.IsNullOrWhiteSpace(rule.MetadataJson) ? new System.Text.Json.Nodes.JsonObject()
                        : System.Text.Json.Nodes.JsonNode.Parse(rule.MetadataJson)!.AsObject();
                    metadata["evidencePairs"] = JsonSerializer.SerializeToNode(evidencePairs.Order(StringComparer.Ordinal));
                    metadata["legacyObservations"] = JsonSerializer.SerializeToNode(boundLegacy);
                    rule.MetadataJson = metadata.ToJsonString();
                }
                upserted.Add(rule);
                continue;
            }
            first = rows[0];
            rule.RuleType = ResolveRuleType(rows);
            rule.RuleStatus = first.RuleDirection == AnomalyRuleDirection.Beneficial || first.RuleDirection == AnomalyRuleDirection.Harmful
                ? AnomalyRuleStatus.Confirmed.ToString()
                : AnomalyRuleStatus.Suppressed.ToString();
            rule.Status = rule.RuleStatus;
            rule.MovementClassification = first.Plan.Seed.Movement.Classification.ToString();
            rule.GroupCount = probeGroups.Count;
            int priorCount = Math.Max(rule.EvidenceCount, 0);
            rule.EvidenceCount = priorCount + rows.Count;
            rule.MeanActualGainVsTwin = (priorCount * rule.MeanActualGainVsTwin + rows.Sum(x => x.ActualGainVsTwin)) / rule.EvidenceCount;
            double bestGain = rows.Max(x => x.ActualGainVsTwin);
            rule.BestActualGainVsTwin = priorCount == 0 ? bestGain : Math.Max(rule.BestActualGainVsTwin, bestGain);
            rule.MeanPredictionSpaceGap = (priorCount * rule.MeanPredictionSpaceGap + rows.Sum(x => x.Plan.Seed.PredictionSpaceGapVsTwin)) / rule.EvidenceCount;
            double bestGap = rows.Min(x => x.Plan.Seed.PredictionSpaceGapVsTwin);
            rule.BestPredictionSpaceGap = priorCount == 0 ? bestGap : Math.Min(rule.BestPredictionSpaceGap, bestGap);
            rule.ShrinkFactor = Config.AnomalyDetection.AnomalyAdjustmentShrinkFactor;
            rule.Confidence = ComputeConfidence(rows);
            rule.AppliedPredictionSpaceAdjustmentKld = ComputePredictionAdjustment(first, rule.Confidence);
            rule.ReferenceContextKey = referenceContextKey;
            rule.ReferenceEffectiveGroupsJson = JsonSerializer.Serialize(_movement.BuildEffectiveGroupVector(first.Plan.ReferenceConfig), JsonOptions);
            rule.CandidateEffectiveGroupsJson = JsonSerializer.Serialize(_movement.BuildEffectiveGroupVector(first.Plan.ProbeConfig), JsonOptions);
            rule.InactiveGroupsJson = JsonSerializer.Serialize(_movement.BuildInactiveGroupList(), JsonOptions);
            rule.FullTensorConfigKey = TensorConfigIdentity.ToKey(first.Plan.ProbeConfig);
            rule.UpdatedUtc = DateTime.UtcNow;
            rule.MetadataJson = JsonSerializer.Serialize(new
            {
                source = "counterfactual-twin-probe",
                evidencePairs = evidencePairs.Order(StringComparer.Ordinal).ToArray(),
                legacyObservations = boundLegacy,
                isContextualAnomalyProbe = true,
                oldBf16Isolation = false,
                allActiveGroupsExplicit = true,
                referenceEffectiveGroups = _movement.BuildEffectiveGroupVector(first.Plan.ReferenceConfig),
                candidateEffectiveGroups = _movement.BuildEffectiveGroupVector(first.Plan.ProbeConfig),
                inactiveGroups = _movement.BuildInactiveGroupList(),
                first.Plan.ProbeType,
                first.Plan.HypothesisLabel,
                actualCandidateKld = first.ProbeSnapshot?.Kld,
                actualTwinKld = first.ReferenceSnapshot?.Kld,
                actualGainOrHarm = first.ActualGainVsTwin,
                adjustmentReason = first.ReferenceSnapshot != null && first.ProbeSnapshot != null
                    ? "measured-actual-counterfactual-effect"
                    : "prediction-space-gap-fallback",
                groups = probeGroups.Select(ToGroupLog).ToList()
            }, JsonOptions);

            if (!isNew)
                db.AnomalyInteractionRuleGroupStates.RemoveRange(rule.GroupStates);

            rule.GroupStates = probeGroups.Select((x, i) => new AnomalyInteractionRuleGroupState
            {
                RuleId = rule.Id,
                TensorGroupId = x.Group.UniqueId,
                CandidateQuantId = x.CandidateQuantId,
                ReferenceQuantId = x.ReferenceQuantId,
                Movement = x.Movement.ToString(),
                SortOrder = i
            }).ToList();

            upserted.Add(rule);
        }

        await db.SaveChangesAsync(ct);
        return upserted;
    }

    public async Task<IReadOnlyList<AnomalyInteractionRule>> LoadApplicableRulesAsync(CancellationToken ct)
    {
        await using var db = new MagicQuantContext();
        var scope = await ResolveScopeAsync(db, ct);
        var minConfidence = Config.AnomalyDetection.MinRuleConfidenceToApply;

        var rules = await db.AnomalyInteractionRules
            .AsNoTracking()
            .Include(x => x.GroupStates)
            .Where(x => x.ArchitectureFamilyId == scope.ArchitectureFamilyId)
            .Where(x => x.TensorGroupProfileId == scope.TensorGroupProfileId)
            .Where(x => x.AiModelHashId == scope.AiModelHashId)
            .Where(x => x.ImatrixDefinitionId == scope.ImatrixDefinitionId)
            .Where(x => x.BenchmarkCategory == (byte)BenchmarkCategory.General)
            .Where(x => x.RuleStatus == AnomalyRuleStatus.Confirmed.ToString())
            .Where(x => x.Confidence >= minConfidence)
            .Where(x => x.RuleDirection == AnomalyRuleDirection.Beneficial.ToString() || x.RuleDirection == AnomalyRuleDirection.Harmful.ToString())
            .ToListAsync(ct);

        return rules
            .Where(_movement.IsContextualQuantizedRule)
            .ToList();
    }

    public async Task<HashSet<string>> LoadExistingRuleSuppressionKeysAsync(CancellationToken ct)
    {
        await using var db = new MagicQuantContext();
        var scope = await ResolveScopeAsync(db, ct);

        var rows = await db.AnomalyInteractionRules
            .AsNoTracking()
            .Where(x => x.ArchitectureFamilyId == scope.ArchitectureFamilyId)
            .Where(x => x.TensorGroupProfileId == scope.TensorGroupProfileId)
            .Where(x => x.AiModelHashId == scope.AiModelHashId)
            .Where(x => x.ImatrixDefinitionId == scope.ImatrixDefinitionId)
            .Where(x => x.BenchmarkCategory == (byte)BenchmarkCategory.General)
            .Where(x => x.RuleStatus != AnomalyRuleStatus.Retired.ToString())
            .Select(x => new { x.ReferenceContextKey, x.GroupSetHash })
            .ToListAsync(ct);

        return rows
            .Select(x => BuildRuleSuppressionKey(x.ReferenceContextKey, x.GroupSetHash))
            .ToHashSet(StringComparer.Ordinal);
    }

    public string BuildRuleSuppressionKey(TensorConfig reference, IReadOnlyList<AnomalyChangedGroup> groups)
        => BuildRuleSuppressionKey(_movement.ReferenceContextKey(reference), _movement.BuildChangedGroupHash(groups));

    public async Task<bool> HasSuppressionOrRuleAsync(
        TensorConfig reference,
        IReadOnlyList<AnomalyChangedGroup> groups,
        CancellationToken ct)
    {
        var keys = await LoadExistingRuleSuppressionKeysAsync(ct);
        return keys.Contains(BuildRuleSuppressionKey(reference, groups));
    }

    private static string BuildRuleSuppressionKey(string referenceContextKey, string groupSetHash)
        => $"context={referenceContextKey}|groups={groupSetHash}";

    private async Task<AnomalyScope> ResolveScopeAsync(MagicQuantContext db, CancellationToken ct)
    {
        uint aiModelHashId = await ArchitectureFamilyService.ResolveScopedAiModelHashIdAsync(db, ct);
        int? imatrixId = await ImatrixIdentityService.ResolveCurrentImatrixDefinitionIdAsync(db, aiModelHashId, createIfMissing: false, ct);
        return new AnomalyScope(
            TensorGroupProfileService.RequireCurrentArchitectureFamilyId(),
            TensorGroupProfileService.RequireCurrentProfileId(),
            aiModelHashId,
            imatrixId);
    }

    private static async Task<TensorCombo> EnsureTensorComboAsync(MagicQuantContext db, TensorConfig config, CancellationToken ct)
    {
        var combo = await db.TensorCombos.FirstOrDefaultAsync(x =>
            x.BaseQuant == config.BaseQuant &&
            x.Embeddings == config.Embeddings &&
            x.LmHead == config.LmHead &&
            x.AttnQ == config.AttnQ &&
            x.AttnKV == config.AttnKV &&
            x.AttnOutput == config.AttnOutput &&
            x.FfnUpGate == config.FfnUpGate &&
            x.FfnDown == config.FfnDown &&
            x.MoeExperts == config.MoeExperts &&
            x.MoeRouter == config.MoeRouter,
            ct);

        if (combo != null)
            return combo;

        combo = new TensorCombo(config);
        db.TensorCombos.Add(combo);
        await db.SaveChangesAsync(ct);
        return combo;
    }

    private static object ToGroupLog(AnomalyChangedGroup x)
    {
        return new
        {
            groupId = x.Group.UniqueId,
            group = x.Group.Name,
            shortCode = x.Group.ShortCode,
            candidateQuantId = x.CandidateQuantId,
            candidateQuant = BaselineQuants.FromId(x.CandidateQuantId).Names[0],
            referenceQuantId = x.ReferenceQuantId,
            referenceQuant = BaselineQuants.FromId(x.ReferenceQuantId).Names[0],
            movement = x.Movement.ToString()
        };
    }

    private static ulong ComputeSizeSavings(BenchmarkSnapshotRecord? reference, BenchmarkSnapshotRecord? probe)
    {
        if (reference == null || probe == null || reference.SizeBytes <= probe.SizeBytes)
            return 0UL;

        return reference.SizeBytes - probe.SizeBytes;
    }

    private static string BuildRuleKey(AnomalyProbeResult result)
    {
        var groups = result.Plan.ProbeGroups
            .OrderBy(x => x.Group.UniqueId)
            .Select(x => $"{x.Group.UniqueId}:{x.ReferenceQuantId}->{x.CandidateQuantId}");

        return $"{result.RuleDirection}|ref={TensorConfigIdentity.ToKey(result.Plan.ReferenceConfig)}|probe={TensorConfigIdentity.ToKey(result.Plan.ProbeConfig)}|{string.Join("|", groups)}";
    }

    private static string ResolveRuleType(IReadOnlyList<AnomalyProbeResult> rows)
    {
        var first = rows[0];
        if (first.RuleDirection == AnomalyRuleDirection.SuppressionOnly)
            return "SuppressionOnly";

        return first.Plan.ProbeType switch
        {
            "single" => "SingleGroupInversion",
            "pair" => "PairSynergy",
            "composition" => rows.Any(x => x.RuleDirection == AnomalyRuleDirection.Harmful) ? "HarmfulInterferenceComposition" : "CounterfactualSynergyComposition",
            "context-transfer" => rows.Any(x => x.RuleDirection == AnomalyRuleDirection.Harmful) ? "HarmfulContextTransfer" : "ContextTransfer",
            "context-rank-pair" => rows.Any(x => x.RuleDirection == AnomalyRuleDirection.Harmful) ? "HarmfulContextRankReversal" : "ContextRankPair",
            "confirmed-neighborhood" => rows.Any(x => x.Classification == AnomalyProbeClassification.ContaminatingPassenger) ? "ContaminatingPassenger" : "ConfirmedAnomalyNeighborhood",
            "full" => rows.Any(x => x.Plan.ProbeGroups.Count >= 3) ? "HigherOrderSynergy" : "PairSynergy",
            "leave-one-out" => "HigherOrderSynergy",
            _ => rows.Any(x => x.Classification == AnomalyProbeClassification.ContaminatingPassenger) ? "ContaminatingPassenger" : "ContextOnly"
        };
    }

    private static double ComputeConfidence(IReadOnlyList<AnomalyProbeResult> rows)
    {
        if (rows.Count == 0)
            return 0d;

        double accepted = rows.Count(x => x.Accepted) / (double)rows.Count;
        double gain = Math.Clamp(rows.Max(x => Math.Abs(x.ActualGainVsTwin)) / Math.Max(Config.AnomalyDetection.MinActualGainVsTwinKld, 1e-9), 0d, 2d) / 2d;
        return Math.Clamp((accepted * 0.70d) + (gain * 0.30d), 0d, 1d);
    }

    private static double ComputePredictionAdjustment(AnomalyProbeResult result, double confidence)
    {
        var cfg = Config.AnomalyDetection;
        var synergy = Config.SynergyDetection;

        // Prediction KLD is rank-relative. Even when real probes confirm a beneficial
        // counterfactual effect, the adjustment is sized by how far the candidate must
        // move in prediction space to sit below its virtual/same-context twin. Actual
        // KLD affects confidence/classification, not raw numeric subtraction.
        double baseGap = result.Plan.Seed.PredictionSpaceGapVsTwin;
        double required = result.RuleDirection switch
        {
            AnomalyRuleDirection.Beneficial => -(Math.Max(0d, baseGap) + cfg.PredictionSpaceViolationMargin),
            AnomalyRuleDirection.Harmful => Math.Max(cfg.PredictionSpaceViolationMargin, Math.Abs(baseGap) + cfg.PredictionSpaceViolationMargin),
            _ => 0d
        };

        double multiplier = result.Plan.SeedClass switch
        {
            AnomalySeedClass.SynergyCompositionProbe => synergy.SameSelectedGroupsConfidenceMultiplier,
            AnomalySeedClass.SynergyTransferProbe => synergy.SameSelectedGroupsConfidenceMultiplier,
            AnomalySeedClass.ConfirmedAnomalyNeighborhoodProbe => synergy.SameSelectedGroupsConfidenceMultiplier,
            _ => synergy.ExactContextConfidenceMultiplier
        };

        if (result.Classification == AnomalyProbeClassification.ContaminatingPassenger)
            multiplier *= synergy.ContaminationPenaltyConfidenceMultiplier;

        double adjusted = required * confidence * cfg.AnomalyAdjustmentShrinkFactor * multiplier;
        if (adjusted < 0d)
            return Math.Max(adjusted, -Math.Min(cfg.MaxNegativeAdjustmentKld, synergy.MaxNegativeAdjustmentKld));

        return Math.Min(adjusted, cfg.MaxPositiveAdjustmentKld);
    }

    private readonly record struct AnomalyScope(int ArchitectureFamilyId, int TensorGroupProfileId, uint AiModelHashId, int? ImatrixDefinitionId);
}
