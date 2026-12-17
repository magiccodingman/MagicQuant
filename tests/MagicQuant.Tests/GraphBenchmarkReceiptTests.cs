using MagicQuant.Services;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class GraphBenchmarkReceiptTests
{
    [Theory]
    [InlineData(0.0010005, 16.000005, true)]
    [InlineData(0.001002, 16.0, false)]
    [InlineData(0.001, 16.001, false)]
    [InlineData(double.NaN, 16.0, false)]
    [InlineData(-0.001, 16.0, false)]
    public void Discovery_control_detects_numerical_drift(double kld, double ppl, bool expected)
    {
        var selected = new PplMetrics { Kld = .001, Ppl = 16 };
        var ordinary = new PplMetrics { Kld = kld, Ppl = ppl };
        Assert.Equal(expected, BenchmarkService.PairedMetricsAgree(selected, ordinary));
    }

    [Fact]
    public void Composition_receipt_binds_calibration_source_and_its_own_construction_identity()
    {
        string digest = new('a', 64);
        string other = new('b', 64);
        var contract = new TensorGraphEvaluationContract(digest, TensorGraphEvaluationRoute.FreshSelected,
            digest, digest, digest, digest, digest, "GPU:fixture", 25, digest);
        var composition = new SelectedGraphClassCandidate(other, digest, digest,
            new NativeConstructionInvocation("Q8_0", ["--imatrix", digest], 8, digest));
        var receipt = new GraphBenchmarkReceipt(contract, Guid.NewGuid(), new TensorRecipeLayout(100, 64, digest),
            Composition: composition);
        var envelope = new BenchmarkEvidenceManifest
        {
            NativeSourceSha256 = digest, EvaluatorHash = digest, CompareLogits = true, ImatrixApplied = true,
            Domains = new() { ["general"] = new() { CorpusSha256 = digest, ReferenceLogitsSha256 = digest } },
        };

        var bound = receipt.Bind(envelope, "general");
        Assert.Equal(BenchmarkEvidenceService.HashJson(composition), bound.ConstructionSha256);
        Assert.NotEqual(bound, (receipt with { Composition = composition with { ClassSha256 = digest } }).Bind(envelope, "general"));
        Assert.Throws<InvalidDataException>(() => (receipt with { Composition = composition with { NativeSourceSha256 = other } })
            .Bind(envelope, "general"));
        Assert.Throws<InvalidDataException>(() => (receipt with { Construction = new(digest, digest, digest, digest) })
            .Bind(envelope, "general"));
        envelope.ImatrixApplied = false;
        Assert.Throws<InvalidDataException>(() => receipt.Bind(envelope, "general"));
    }

    [Fact]
    public async Task Equivalent_production_graph_keeps_observation_but_rejects_changed_execution()
    {
        string digest = new('a', 64), other = new('b', 64);
        var contract = new TensorGraphEvaluationContract(digest, TensorGraphEvaluationRoute.FreshSelected,
            digest, digest, digest, digest, digest, "GPU:fixture", 25, digest);
        var receipt = new GraphBenchmarkReceipt(contract, Guid.NewGuid(), new TensorRecipeLayout(100, 64, digest),
            Production: new(digest, digest, new NativeConstructionInvocation("Q8_0", [], 8, digest)));
        BenchmarkEvidenceManifest Envelope(string recipe) => new()
        {
            RecipeHash = recipe, NativeSourceSha256 = digest, EvaluatorHash = digest,
            ExecutionPolicyHash = digest, CompareLogits = true, ImatrixApplied = true,
            Domains = new() { ["general"] = new() { CorpusSha256 = digest, ReferenceLogitsSha256 = digest } }
        };
        var source = Envelope(digest);
        source.SelectedGraph = receipt.Bind(source, "general");
        source.IdentityHash = BenchmarkEvidenceService.ComputeIdentityHash(source);
        string root = Directory.CreateTempSubdirectory().FullName;
        string alias = Directory.CreateDirectory(Path.Combine(root, "alias")).FullName;
        try
        {
            await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(root, GraphBenchmarkReceipt.FileName), receipt, default);
            var target = Envelope(other);
            target.ExecutionPolicyHash = other;
            Assert.False(await BenchmarkEvidenceService.BindEquivalentMeasurementAsync(source, target, root, alias, default));
            Assert.Empty(Directory.GetFiles(alias));
            target.ExecutionPolicyHash = digest;
            Assert.True(await BenchmarkEvidenceService.BindEquivalentMeasurementAsync(source, target, root, alias, default));
            Assert.Equal(other, target.RecipeHash);
            Assert.Equal(source.IdentityHash, target.EquivalentSourceEvidenceHash);
            Assert.Equal(source.SelectedGraph, target.SelectedGraph);
            Assert.True(File.Exists(Path.Combine(alias, GraphBenchmarkReceipt.FileName)));
        }
        finally { Directory.Delete(root, true); }
    }
}
