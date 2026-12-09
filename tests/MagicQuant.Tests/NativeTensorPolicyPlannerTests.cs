using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class NativeTensorPolicyPlannerTests
{
    private const string Log = """
        llama_model_loader: loaded metadata
        [   1/ 2] output_norm.weight - [ 2048, 1, 1, 1], type = f32, size = 0.01 MiB
        [   2/ 2] token_embd.weight - [ 2048, 128000, 1, 1], type = bf16, size = 500.00 MiB -> 265.62 MiB (q8_0)
        """;

    private static Dictionary<string, string> Source => new()
    {
        ["output_norm.weight"] = "F32",
        ["token_embd.weight"] = "BF16",
    };

    [Fact]
    public void Preserves_unchanged_native_type_and_reads_actual_replacement_type()
    {
        var result = NativeTensorPolicyPlanner.Parse(Log, Source);
        Assert.Equal("F32", result["output_norm.weight"]);
        Assert.Equal("Q8_0", result["token_embd.weight"]);
    }

    [Fact]
    public void Materialized_comparison_detects_extra_missing_and_different_tensors()
    {
        var actual = new Dictionary<string, string>
        {
            ["output_norm.weight"] = "BF16",
            ["new.weight"] = "F32",
        };
        Assert.Equal(["new.weight", "output_norm.weight", "token_embd.weight"],
            NativeTensorPolicyPlanner.FindDifferences(Source, actual));
    }

    [Fact]
    public void Execution_class_encoder_requires_one_exact_matrix_and_toolchain()
    {
        string matrix = new('a', 64);
        string toolchain = new('b', 64);
        var qualification = new SelectedGraphClassManifest(1, "lfm3", matrix, toolchain, []);
        var invocation = new NativeConstructionInvocation("Q8_0", ["--imatrix", matrix], 8, toolchain);
        Assert.True(qualification.MatchesEncoder(invocation));
        Assert.False(qualification.MatchesEncoder(invocation with { Arguments = ["--imatrix", toolchain] }));
        Assert.False(qualification.MatchesEncoder(invocation with { Arguments = ["--imatrix", matrix, "--imatrix", matrix] }));
        Assert.False(qualification.MatchesEncoder(invocation with { Toolchain = matrix }));
    }

    [Fact]
    public void Incomplete_or_incompatible_log_is_not_a_usable_map()
    {
        Assert.Throws<InvalidDataException>(() => NativeTensorPolicyPlanner.Parse(Log.Split('\n')[1], Source));
        Assert.Throws<InvalidDataException>(() => NativeTensorPolicyPlanner.Parse(Log.Replace("bf16", "f16"), Source));
        Assert.Throws<InvalidDataException>(() => NativeTensorPolicyPlanner.Parse(Log.Replace("2/ 2]", "1/ 2]"), Source));
        Assert.Throws<InvalidDataException>(() => NativeTensorPolicyPlanner.Parse(Log.Replace("(q8_0)", ""), Source));
    }
}
