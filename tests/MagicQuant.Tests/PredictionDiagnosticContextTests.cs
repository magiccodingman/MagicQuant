using MagicQuant.Models;
using MagicQuant.Services;
using MQ.DB;
using MQ.DB.Models;
using MQ.DB.Models.DbModels;
using Xunit;

namespace MagicQuant.Tests;

public sealed class PredictionDiagnosticContextTests
{
    private static readonly string[] NativeNames = ["token_embd.weight", "output.weight", "blk.0.attn_q.weight"];

    [Fact]
    public void Existing_exact_profile_is_selected_without_changing_which_profile_is_active()
    {
        using var state = new RuntimeState();
        var family = Family();
        var matching = Profile(isActive: false);
        var unrelatedActive = new TensorGroupProfile
        {
            Id = 99, ArchitectureFamilyId = family.Id, FingerprintHash = "other-rules", IsActive = true
        };
        PredictionDiagnosticContextService.InitializeFromExistingRows(
            family, [unrelatedActive, matching], [], NativeNames);

        Assert.Equal(matching.Id, Cache.CurrentTensorGroupProfileId);
        Assert.Equal(matching.FingerprintHash, Cache.CurrentTensorGroupProfileFingerprintHash);
        Assert.False(matching.IsActive);
        Assert.True(unrelatedActive.IsActive);
        Assert.Equal(family.Id, Cache.CurrentArchitectureFamilyId);
    }

    [Fact]
    public void Persisted_custom_ids_are_hydrated_even_when_inactive_and_other_families_are_ignored()
    {
        using var state = new RuntimeState();
        var definition = Definition(100, Family().Id, "custom:diagnostic:repo:baseline.gguf");
        var foreign = Definition(101, Family().Id + 1, "custom:foreign:repo:baseline.gguf");
        PredictionDiagnosticContextService.InitializeFromExistingRows(
            Family(), [Profile()], [definition, foreign], NativeNames);

        var restored = BaselineQuants.FromId(100);
        Assert.Equal(definition.CanonicalKey, restored.CanonicalKey);
        Assert.True(restored.IsExternalRepositoryBaseline);
        Assert.False(restored.IsLearningBaseline);
        Assert.DoesNotContain(BaselineQuants.GetAllRecognizedBaselines(), x => x.CanonicalKey == foreign.CanonicalKey);
        var quant = (HybridQuant)new TensorConfig(BaselineQuants.Q8_0.UniqueId,
            BaselineQuants.EncodeTensorConfigGroupSlot(restored), 0, 0, 0, 0, 0, 0, 0, 0);
        Assert.Equal(definition.CanonicalKey, Assert.Single(quant.Tensors).CandidateBaseline!.CanonicalKey);
        Assert.False(definition.IsActiveInCurrentConfig);
    }

    [Fact]
    public void Native_tensor_names_restore_the_same_active_group_coordinate_shape()
    {
        using var state = new RuntimeState();
        PredictionDiagnosticContextService.InitializeFromExistingRows(Family(), [Profile()], [], NativeNames);

        var active = TReg.All.Where(x => !Cache.UnusedTensorGroups.Any(u => u.UniqueId == x.UniqueId)).ToList();
        Assert.Equal(new[] { TReg.Embeddings.UniqueId, TReg.LmHead.UniqueId, TReg.AttnQ.UniqueId },
            active.Select(x => x.UniqueId));
        var pure = (TensorConfig)HybridQuant.CreatePureBaseline(BaselineQuants.Q8_0);
        Assert.Equal(3, RankSafeKldPredictionService.EnumerateEffectiveBaselines(pure).Count);
        var baseOnly = (TensorConfig)HybridQuant.CreateExactBlanket(
            BaselineQuants.Q8_0, active, TensorWeightScheme.BF16);
        Assert.NotEqual(0, baseOnly.AttnQ);
        Assert.Equal(0, baseOnly.FfnDown);
        Assert.Equal(0, baseOnly.MoeExperts);
    }

    [Fact]
    public void Missing_matching_profile_or_wrong_native_signature_fails_instead_of_creating_scope()
    {
        using var state = new RuntimeState();
        var noProfile = Assert.Throws<InvalidOperationException>(() =>
            PredictionDiagnosticContextService.InitializeFromExistingRows(Family(), [], [], NativeNames));
        Assert.Contains("No existing tensor-group profile", noProfile.Message);
        Assert.Null(Cache.CurrentTensorGroupProfileId);

        var wrongNative = Assert.Throws<InvalidOperationException>(() =>
            PredictionDiagnosticContextService.InitializeFromExistingRows(Family(), [Profile()], [], ["other.weight"]));
        Assert.Contains("native GGUF tensor names", wrongNative.Message);
        Assert.Null(Cache.CurrentTensorGroupProfileId);

        Cache.CurrentArchitectureFamilyName = "different-family";
        Assert.Throws<InvalidOperationException>(() =>
            PredictionDiagnosticContextService.InitializeFromExistingRows(Family(), [Profile()], [], NativeNames));
        Assert.Null(Cache.CurrentTensorGroupProfileId);
    }

    [Fact]
    public void Identical_competitive_recipe_is_resolvable_but_not_eligible_for_prediction_roles()
    {
        using var state = new RuntimeState();
        BaselineQuants.ResetDynamicCustomBaselines();
        var preserved = BaselineQuants.Q4_K_M with
        {
            UniqueId = 100, CanonicalKey = "fixture|preserved", IsCustomBaseline = true,
            IsLearningBaseline = true, IsCombinationCarrierCandidate = true, IsExplicitGroupCombinationCandidate = true
        };
        var competitive = preserved with { UniqueId = 101, CanonicalKey = "fixture|competitive" };
        BaselineQuants.RegisterDynamicCustomBaseline(preserved);
        BaselineQuants.RegisterDynamicCustomBaseline(competitive);

        BaselineQuants.ExcludeDuplicateDynamicBaseline(competitive.UniqueId);

        Assert.Equal(competitive, BaselineQuants.FromId(competitive.UniqueId));
        foreach (var candidates in new[]
        {
            BaselineQuants.GetLearningBaselines(true),
            BaselineQuants.GetCombinationCarrierBaselines(true),
            BaselineQuants.GetGroupCombinationCandidates(true, false),
        })
        {
            Assert.Contains(preserved, candidates);
            Assert.DoesNotContain(competitive, candidates);
        }

        BaselineQuants.ResetDynamicCustomBaselines();
        BaselineQuants.RegisterDynamicCustomBaseline(competitive);
        Assert.Contains(competitive, BaselineQuants.GetLearningBaselines(true));
    }

    private static ArchitectureFamily Family() => new()
    {
        Id = 7, DisplayName = "diagnostic-family", NormalizedName = "diagnostic-family",
        TensorCount = NativeNames.Length,
        TensorSignatureHash = TensorConfigIdentity.StableHash(string.Join("\n", NativeNames.OrderBy(x => x, StringComparer.Ordinal)))
    };

    private static TensorGroupProfile Profile(bool isActive = true) => new()
    {
        Id = 17, ArchitectureFamilyId = Family().Id, IsActive = isActive,
        FingerprintHash = TensorGroupProfileService.ComputeSnapshotHash(TensorGroupProfileService.BuildSnapshotJson())
    };

    private static BaselineQuantDefinition Definition(byte id, int familyId, string canonicalKey) => new()
    {
        RuntimeBaselineId = id, ArchitectureFamilyId = familyId,
        CanonicalKey = canonicalKey, IsCustomBaseline = true, IsActiveInCurrentConfig = false,
        BaselineName = "Test Q4", DisplayName = "Test Q4", QuantizeBaseArgumentName = "Q4_K_M",
        SourceKind = "huggingface", SourceRepository = "example/test", SourceFileName = "baseline.gguf",
        DefaultTensorSchemeId = BaselineQuants.Q4_K_M.DefaultTensorScheme!.UniqueId, BitRange = 4
    };

    private sealed class RuntimeState : IDisposable
    {
        private readonly string _familyName = Cache.CurrentArchitectureFamilyName;
        private readonly int? _familyId = Cache.CurrentArchitectureFamilyId;
        private readonly int? _profileId = Cache.CurrentTensorGroupProfileId;
        private readonly string? _fingerprint = Cache.CurrentTensorGroupProfileFingerprintHash;
        private readonly List<TensorGroup> _unused = Cache.UnusedTensorGroups.ToList();
        private readonly List<BaselineQuants> _custom = BaselineQuants.GetAllRecognizedBaselines().Where(x => x.IsCustomBaseline).ToList();

        public RuntimeState()
        {
            Cache.CurrentArchitectureFamilyName = string.Empty;
            Cache.CurrentArchitectureFamilyId = null;
            Cache.CurrentTensorGroupProfileId = null;
            Cache.CurrentTensorGroupProfileFingerprintHash = null;
        }

        public void Dispose()
        {
            Cache.CurrentArchitectureFamilyName = _familyName;
            Cache.CurrentArchitectureFamilyId = _familyId;
            Cache.CurrentTensorGroupProfileId = _profileId;
            Cache.CurrentTensorGroupProfileFingerprintHash = _fingerprint;
            Cache.UnusedTensorGroups.Clear();
            Cache.UnusedTensorGroups.AddRange(_unused);
            BaselineQuants.ResetDynamicCustomBaselines();
            foreach (var baseline in _custom) BaselineQuants.RegisterDynamicCustomBaseline(baseline);
        }
    }
}
