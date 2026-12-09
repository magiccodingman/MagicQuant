using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class VerifiedTensorGraphBuilderTests
{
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
            var withoutPure = await QualifiedGraphConstruction.IdentifyAsync(source, "Q8_0", ["--imatrix", matrix], 4, default);
            Assert.NotEqual(first, withoutPure);
            await File.WriteAllTextAsync(renamed, "different calibration");
            var otherMatrix = await QualifiedGraphConstruction.IdentifyAsync(source, "Q8_0", ["--imatrix", renamed, "--pure"], 4, default);
            Assert.NotEqual(first, otherMatrix);
        }
        finally
        {
            MQ.DB.Cache.LlamaBin = oldBin;
            Directory.Delete(root, recursive: true);
        }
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
