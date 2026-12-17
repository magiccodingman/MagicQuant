using MagicQuant.Models;
using MagicQuant.Services;
using MQ.DB;
using MQ.DB.Models;
using MQ.DB.Models.DbModels;
using Xunit;

namespace MagicQuant.Tests;

public class PinnedRecoveryTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Recovery_never_writes_historical_diagnostics(bool existing)
    {
        var prior = Cache.ModelMagicQuantDirectory;
        var root = Directory.CreateTempSubdirectory();
        try
        {
            Cache.ModelMagicQuantDirectory = root.FullName;
            var directory = root.CreateSubdirectory("GGUF");
            string[] names = ["magicquant-selection-validation-misses.json", "magicquant-benchmark-overview.json",
                "magicquant-selection-validation-attempts.json", "magicquant-selection-phase-diagnostics.json"];
            if (existing)
                foreach (string name in names) File.WriteAllText(Path.Combine(directory.FullName, name), $"[ \"{name}\" ]");
            await new SelectionDiagnosticsLogService().WriteAsync([], [], recovery: true);
            Assert.Equal(existing ? names.Length : 0, directory.GetFiles().Length);
            foreach (var file in directory.GetFiles()) Assert.Equal($"[ \"{file.Name}\" ]", File.ReadAllText(file.FullName));
        }
        finally { Cache.ModelMagicQuantDirectory = prior; root.Delete(true); }
    }

    [Fact]
    public void Recovery_blocks_redirected_approval_before_export_only()
    {
        int exports = 0;
        void Run(bool recovery, bool redirected)
        {
            FinalSurvivorSelectionCliService.RequireTerminal(recovery, redirected);
            exports++;
        }
        Assert.Throws<InvalidOperationException>(() => Run(true, true));
        Assert.Equal(0, exports);
        Run(false, true);
        Run(true, false);
        Assert.Equal(2, exports);
    }

    [Fact]
    public async Task Failed_build_preserves_release_and_success_archives_metadata_only()
    {
        var root = Directory.CreateTempSubdirectory();
        try
        {
            string output = root.CreateSubdirectory("output").FullName;
            string manifest = Directory.CreateDirectory(Path.Combine(output, "magicquant-manifest")).FullName;
            string pin = Path.Combine(manifest, MeasuredSelectionCheckpoint.FileName);
            string model = Path.Combine(output, "test.gguf");
            string previous = Path.Combine(manifest, "old.json");
            foreach (var path in new[] { pin, model, previous }) File.WriteAllText(path, "original");
            var error = new InvalidDataException("missing pack");
            Assert.Same(error, await Assert.ThrowsAsync<InvalidDataException>(() =>
                HybridArtifactExportService.FinishBuildsAsync([Task.FromException(error)], output, default)));
            Assert.Equal("original", File.ReadAllText(previous));
            await HybridArtifactExportService.FinishBuildsAsync([Task.CompletedTask], output, default);
            Assert.Equal("original", File.ReadAllText(pin));
            Assert.Single(root.GetFiles("*.gguf", SearchOption.AllDirectories));
            Assert.False(File.Exists(previous));
            Assert.Equal("original", File.ReadAllText(Assert.Single(root.GetFiles("old.json", SearchOption.AllDirectories)).FullName));
        }
        finally { root.Delete(true); }
    }

    [Fact]
    public void Legacy_and_subset_replay_do_not_increase_support_or_replace_prior_statistics()
    {
        var plan = new AnomalyProbePlan
        {
            ReferenceConfig = (TensorConfig)HybridQuant.CreatePureBaseline(BaselineQuants.Q8_0),
            ProbeConfig = (TensorConfig)HybridQuant.CreatePureBaseline(BaselineQuants.Q4_K_M)
        };
        AnomalyProbeResult Pair(char digest) => new()
        {
            Plan = plan, Accepted = true,
            ReferenceSnapshot = new() { Kld = .001, EvidenceIdentityHash = new string('a', 64) },
            ProbeSnapshot = new() { Kld = .002, EvidenceIdentityHash = new string(digest, 64) }
        };
        var row = Pair('b');
        var old = new AnomalyProbeObservation
        {
            IsContextualAnomalyProbe = true, Accepted = true,
            ReferenceTensorConfigKey = TensorConfigIdentity.ToKey(plan.ReferenceConfig),
            ProbeTensorConfigKey = TensorConfigIdentity.ToKey(plan.ProbeConfig),
            Classification = row.Classification.ToString(), RuleDirection = row.RuleDirection.ToString(),
            ReferenceActualKld = .001, ActualKld = .002, ChangedGroupSetHash = "group"
        };
        var rule = new AnomalyInteractionRule { GroupSetHash = "group", EvidenceCount = 2, MeanActualGainVsTwin = .25 };
        var keys = AnomalyRuleRepository.ReadEvidencePairs("{}");
        Dictionary<Guid, string> bound = [];
        Assert.Empty(AnomalyRuleRepository.NewEvidence(rule, [row], keys, [old], bound));
        Assert.Equal(AnomalyRuleRepository.PairIdentity(row), bound[old.Id]);
        var other = Pair('c');
        Assert.Single(AnomalyRuleRepository.NewEvidence(rule, [row, other, other], keys, [old], bound));
        Assert.Empty(AnomalyRuleRepository.NewEvidence(rule, [row], keys, []));
        rule.MetadataJson = """{"actualCandidateKld":0.002,"actualTwinKld":0.001,"ProbeType":"","HypothesisLabel":""}""";
        rule.FullTensorConfigKey = TensorConfigIdentity.ToKey(plan.ProbeConfig);
        Assert.Empty(AnomalyRuleRepository.NewEvidence(rule, [row], [], []));
        Assert.Equal(2, rule.EvidenceCount);
        Assert.Equal(.25, rule.MeanActualGainVsTwin);
    }

    [Fact]
    public void Boot_memory_change_requires_same_route_and_exact_original_policy()
    {
        const string old = "threads:32|ram:124.95|gpu:device|llama:build";
        string current = old.Replace("124.95", "124.67");
        string Local(string key) => key.Replace(".", System.Globalization.CultureInfo.CurrentCulture.NumberFormat.NumberDecimalSeparator);
        Assert.Equal(124.95, BenchmarkService.CompatiblePlanRam(Local(old), Local(current)));
        Assert.Null(BenchmarkService.CompatiblePlanRam(Local(old), Local(current.Replace("device", "other"))));
        Assert.Null(BenchmarkService.CompatiblePlanRam(Local(old), Local(current.Replace("build", "changed"))));
        Assert.Null(BenchmarkService.CompatiblePlanRam(Local(old), Local(current.Replace("124.67", "64.00"))));
        var live = new SystemInfo { ThreadCount = 32, RamGb = 124.67 };
        string Policy(SystemInfo info) => BenchmarkEvidenceService.HashJson(info);
        string original = Policy(new SystemInfo { ThreadCount = 32, RamGb = 131020800 / 1048576d });
        Assert.Equal(original, BenchmarkEvidenceService.ResolvePinnedPolicy(live, 124.95, Policy(live), original, Policy));
        Assert.Equal(124.67, live.RamGb);
        live.ThreadCount++;
        Assert.Equal(Policy(live), BenchmarkEvidenceService.ResolvePinnedPolicy(live, 124.95, Policy(live), original, Policy));
    }
}
