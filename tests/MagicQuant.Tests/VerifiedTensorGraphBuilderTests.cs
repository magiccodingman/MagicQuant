using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class VerifiedTensorGraphBuilderTests
{
    [Fact]
    public async Task Graph_input_digest_notices_content_edits_with_restored_mtime()
    {
        string path = Path.GetTempFileName();
        try
        {
            await File.WriteAllTextAsync(path, "first");
            var modified = File.GetLastWriteTimeUtc(path);
            string first = await BenchmarkEvidenceService.HashGraphInputAsync(path);
            await File.WriteAllTextAsync(path, "other");
            File.SetLastWriteTimeUtc(path, modified);
            Assert.NotEqual(first, await BenchmarkEvidenceService.HashGraphInputAsync(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void Portable_route_settings_ignore_only_independently_identified_input_paths()
    {
        MagicQuant.Runtime.NativeCommand Command(string directory, string depth) =>
            new("llama-perplexity", ["-m", directory + "/model.gguf", "-f", directory + "/corpus",
                "--kl-divergence-base", directory + "/logits", "-ngl", depth, "--kl-divergence"]);
        var environment = new Dictionary<string, string> { ["ROCR_VISIBLE_DEVICES"] = "GPU-fixture" };
        var first = Command("first", "16");
        var moved = Command("moved", "16");
        string portable = SelectedTensorGraphBenchmark.IdentifyPortableSettings(first, environment);
        Assert.Equal(portable, SelectedTensorGraphBenchmark.IdentifyPortableSettings(moved, environment));
        Assert.NotEqual(SelectedTensorGraphBenchmark.IdentifySettings(first, environment),
            SelectedTensorGraphBenchmark.IdentifySettings(moved, environment));
        Assert.NotEqual(portable, SelectedTensorGraphBenchmark.IdentifyPortableSettings(Command("moved", "18"), environment));
        Assert.Throws<InvalidDataException>(() => SelectedTensorGraphBenchmark.IdentifyPortableSettings(
            first with { Arguments = [.. first.Arguments, "--file", "another-corpus"] }, environment));
    }

    [Fact]
    public async Task Qualification_file_accepts_multiple_distinct_receipts_and_rejects_ambiguity()
    {
        string path = Path.GetTempFileName();
        try
        {
            string sha = new('a', 64);
            var selected = new TensorGraphEvaluationContract(sha, TensorGraphEvaluationRoute.FreshSelected,
                sha, sha, sha, sha, sha, "GPU:fixture", 18);
            var first = new SelectedGraphQualification(1, selected,
                selected with { Route = TensorGraphEvaluationRoute.FreshOrdinary },
                new QualifiedGraphConstruction(sha, sha, sha, sha));
            await File.WriteAllTextAsync(path, System.Text.Json.JsonSerializer.Serialize(first));
            Assert.Equal(first, Assert.Single(await SelectedGraphQualification.ReadSetAsync(path, default)));

            string secondSha = new('b', 64);
            var second = first with
            {
                Selected = first.Selected with { RecipeSha256 = secondSha },
                Ordinary = first.Ordinary with { RecipeSha256 = secondSha },
                Construction = first.Construction! with { NativeInvocationSha256 = secondSha }
            };
            await File.WriteAllTextAsync(path, System.Text.Json.JsonSerializer.Serialize(new[] { first, second }));
            Assert.Equal(new[] { first, second }, await SelectedGraphQualification.ReadSetAsync(path, default));

            await File.WriteAllTextAsync(path, System.Text.Json.JsonSerializer.Serialize(new[]
                { first, second with { Construction = first.Construction } }));
            await Assert.ThrowsAsync<InvalidDataException>(() => SelectedGraphQualification.ReadSetAsync(path, default));
            var anotherDepth = first with
            {
                Selected = first.Selected with { ActualOffloadLayers = 20 },
                Ordinary = first.Ordinary with { ActualOffloadLayers = 20 }
            };
            await File.WriteAllTextAsync(path, System.Text.Json.JsonSerializer.Serialize(new[] { first, anotherDepth }));
            Assert.Equal(new[] { first, anotherDepth }, await SelectedGraphQualification.ReadSetAsync(path, default));

            var conflictingPlacement = first with
            {
                Selected = first.Selected with { ExecutionPlacement = "GPU:other" }
            };
            await File.WriteAllTextAsync(path, System.Text.Json.JsonSerializer.Serialize(new[] { first, conflictingPlacement }));
            await Assert.ThrowsAsync<InvalidDataException>(() => SelectedGraphQualification.ReadSetAsync(path, default));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void Qualified_singleton_normalization_requires_unchanged_f32_payload()
    {
        var tensor = new IndexedTensor("router", "F32", "2048,1", 64, 8192, "original");
        var effective = new TensorRecipeEntry("router", "donor", "F32", "2048", 8192, "original");
        Assert.True(VerifiedTensorGraphBuilder.MatchesQualifiedShape(tensor, effective));
        Assert.False(VerifiedTensorGraphBuilder.MatchesQualifiedShape(tensor, effective with { PayloadSha256 = "different" }));
        Assert.False(VerifiedTensorGraphBuilder.MatchesQualifiedShape(tensor, effective with { Shape = "1024,2" }));
        Assert.False(VerifiedTensorGraphBuilder.MatchesQualifiedShape(tensor, effective with { Type = "BF16" }));
    }

    [Fact]
    public async Task Construction_identity_pins_matrix_bytes_and_quantizer_options()
    {
        string root = Directory.CreateTempSubdirectory("mq-graph-invocation-").FullName;
        string? oldBin = MQ.DB.Cache.LlamaBin;
        try
        {
            MQ.DB.Cache.LlamaBin = root;
            await File.WriteAllTextAsync(Path.Combine(root, OperatingSystem.IsWindows() ? "llama-quantize.exe" : "llama-quantize"), "encoder");
            string matrix = Path.Combine(root, "matrix.dat");
            string renamed = Path.Combine(root, "copy.dat");
            await File.WriteAllTextAsync(matrix, "calibration");
            File.Copy(matrix, renamed);
            string source = new('a', 64);
            var first = await QualifiedGraphConstruction.IdentifyAsync(source, "Q8_0", ["--imatrix", matrix, "--pure"], 4, default);
            var same = await QualifiedGraphConstruction.IdentifyAsync(source, "Q8_0", ["--imatrix", renamed, "--pure"], 4, default);
            Assert.Equal(first, same);
            var description = await QualifiedGraphConstruction.DescribeAsync("Q8_0",
                ["--imatrix", matrix, "--pure"], 4, default);
            Assert.Equal(first, description.BindSource(source));
            Assert.Equal(new[] { "--imatrix", await BenchmarkEvidenceService.HashGraphInputAsync(matrix, default), "--pure" },
                description.Arguments);
            Assert.Equal(BenchmarkEvidenceService.HashJson(new
            {
                Version = 1, Policy = "Q8_0", Arguments = description.Arguments.ToArray(),
                Threads = 4, Toolchain = description.Toolchain,
            }), first.NativeInvocationSha256);
            var withoutPure = await QualifiedGraphConstruction.IdentifyAsync(source, "Q8_0", ["--imatrix", matrix], 4, default);
            Assert.NotEqual(first, withoutPure);
            var matrixTimestamp = File.GetLastWriteTimeUtc(renamed);
            await File.WriteAllTextAsync(renamed, "CALIBRATION");
            File.SetLastWriteTimeUtc(renamed, matrixTimestamp);
            var otherMatrix = await QualifiedGraphConstruction.IdentifyAsync(source, "Q8_0", ["--imatrix", renamed, "--pure"], 4, default);
            Assert.NotEqual(first, otherMatrix);

            string encoder = Path.Combine(root, OperatingSystem.IsWindows() ? "llama-quantize.exe" : "llama-quantize");
            var encoderTimestamp = File.GetLastWriteTimeUtc(encoder);
            await File.WriteAllTextAsync(encoder, "ENCODER");
            File.SetLastWriteTimeUtc(encoder, encoderTimestamp);
            var otherEncoder = await QualifiedGraphConstruction.IdentifyAsync(source, "Q8_0", ["--imatrix", matrix, "--pure"], 4, default);
            Assert.NotEqual(first, otherEncoder);
        }
        finally
        {
            MQ.DB.Cache.LlamaBin = oldBin;
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Attested_native_payloads_allow_only_the_known_float_singleton_expansion()
    {
        var recipe = new TensorRecipe("recipe", "source", "directory",
            [new("norm.weight", "source", "F32", "4", 16, "digest")]);
        var tensor = new IndexedTensor("norm.weight", "F32", "4,1", 32, 16, "digest");
        var artifact = new IndexedTensorSource("native.gguf", 48, DateTime.UnixEpoch, "artifact", "directory", [tensor]);

        VerifiedTensorGraphBuilder.VerifyNativeControlPayloads(recipe, artifact);
        Assert.Throws<InvalidDataException>(() => VerifiedTensorGraphBuilder.VerifyNativeControlPayloads(recipe,
            artifact with { Tensors = [tensor with { Shape = "2,2" }] }));
        Assert.Throws<InvalidDataException>(() => VerifiedTensorGraphBuilder.VerifyNativeControlPayloads(recipe,
            artifact with { Tensors = [tensor with { Sha256 = "changed" }] }));
    }

    [Fact]
    public void Graph_route_is_limited_to_the_known_exact_scope()
    {
        const string name = "blk.0.ffn_down.weight";
        IndexedTensor[] source = [new(name, "BF16", "7680,2048", 32, 40, "digest"),
            new("rest", "F32", "4", 128, 16, "digest")];
        var plan = new Dictionary<string, string> { [name] = "Q8_0", ["rest"] = "F32" };
        var empty = new HashSet<string>();

        Assert.Equal(name, Assert.Single(VerifiedTensorGraphBuilder.EligibleChanges("lfm3", source, plan, empty)!).Name);
        Assert.Null(VerifiedTensorGraphBuilder.EligibleChanges("qwen4exp", source, plan, empty));
        Assert.Null(VerifiedTensorGraphBuilder.EligibleChanges("lfm3", source, plan, new HashSet<string> { name }));
        plan["rest"] = "BF16";
        Assert.Null(VerifiedTensorGraphBuilder.EligibleChanges("lfm3", source, plan, empty));
    }
}
