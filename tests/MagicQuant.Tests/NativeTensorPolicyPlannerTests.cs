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
    public void Missing_calibration_preserves_only_tensors_that_require_it_and_names_the_effective_recipe()
    {
        const string diagnostics = """
            llama_model_quantize_impl: 3 quantizable tensors have no imatrix data:
            llama_model_quantize_impl:     output_hc_down.weight
            llama_model_quantize_impl:     blk.1.attn_q.weight
            llama_model_quantize_impl:     blk.1.attn_k.weight
            """;
        var source = new Dictionary<string, string>
        {
            ["output_hc_down.weight"] = "BF16",
            ["blk.1.attn_q.weight"] = "BF16",
            ["blk.1.attn_k.weight"] = "BF16",
            ["blk.1.attn_v.weight"] = "F16",
        };
        var planned = new Dictionary<string, string>
        {
            ["output_hc_down.weight"] = "IQ2_S",
            ["blk.1.attn_q.weight"] = "Q5_K",
            ["blk.1.attn_k.weight"] = "BF16",
            ["blk.1.attn_v.weight"] = "IQ2_S",
        };
        var plan = new NativeTensorPolicyPlanner.Plan(planned, null,
            NativeTensorPolicyPlanner.ParseMissingCalibration(diagnostics));
        var preserve = NativeTensorPolicyPlanner.ResolveMissingCalibrationPreservation(plan, source, "IQ2_M");
        Assert.Equal(new KeyValuePair<string, string>("output_hc_down.weight", "BF16"), Assert.Single(preserve));
        var effective = new Dictionary<string, string>(planned) { ["output_hc_down.weight"] = "BF16" };
        var receipt = CalibrationNormalizedRecipe.Create("IQ2_M", preserve, effective);
        Assert.StartsWith("IQ2_M-calibration-normalized-", receipt.DisplayName);
        Assert.NotEqual(CalibrationNormalizedRecipe.Create("IQ2_M", preserve, planned).EffectiveTypeMapSha256,
            receipt.EffectiveTypeMapSha256);
        Assert.Throws<InvalidDataException>(() => NativeTensorPolicyPlanner.ParseMissingCalibration(
            diagnostics[..diagnostics.LastIndexOf('\n')]));
    }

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
    public void Standalone_control_requires_exact_composed_recipe_and_projected_metadata()
    {
        string source = new('a', 64);
        string recipeSha = new('b', 64);
        string metadata = new('c', 64);
        string matrix = new('d', 64);
        string toolchain = new('e', 64);
        var original = new NativeConstructionInvocation("Q8_0", ["--imatrix", matrix], 8, toolchain);
        var live = original with { Arguments = ["--imatrix", matrix, "--tensor-type", "group=bf16"] };
        var selected = new TensorGraphEvaluationContract(recipeSha, TensorGraphEvaluationRoute.FreshSelected,
            source, source, source, source, source, "GPU:fixture", 18);
        var proof = original.BindSource(source) with { StandaloneArtifactSha256 = source, CarrierMetadataSha256 = metadata };
        var witness = new SelectedGraphClassWitness(new(1, selected,
            selected with { Route = TensorGraphEvaluationRoute.FreshOrdinary }, proof), original);
        var manifest = new SelectedGraphClassManifest(2, "qwen4exp", matrix, toolchain, [witness]);
        var recipe = new TensorRecipe(recipeSha, source, source, []);
        var candidate = new SelectedGraphClassCandidate(manifest.Identify(), source, metadata, live);

        Assert.False(proof.MatchesInvocation(live.BindSource(source)));
        Assert.Same(witness, manifest.FindStandaloneControl(recipe, candidate));
        Assert.Null(manifest.FindStandaloneControl(recipe with { Sha256 = source }, candidate));
        Assert.Null(manifest.FindStandaloneControl(recipe, candidate with { NativeMetadataSha256 = source }));
        Assert.Null(manifest.FindStandaloneControl(recipe, candidate with { NativeSourceSha256 = recipeSha }));
        Assert.Null(manifest.FindStandaloneControl(recipe, candidate with { Invocation = live with { Toolchain = source } }));
        var ambiguous = manifest with { Witnesses = [witness, witness] };
        Assert.Null(ambiguous.FindStandaloneControl(recipe, candidate with { ClassSha256 = ambiguous.Identify() }));
    }

    [Fact]
    public void Incomplete_or_incompatible_log_is_not_a_usable_map()
    {
        Assert.Throws<InvalidDataException>(() => NativeTensorPolicyPlanner.Parse(Log.Split('\n')[1], Source));
        Assert.Throws<InvalidDataException>(() => NativeTensorPolicyPlanner.Parse(Log.Replace("bf16", "f16"), Source));
        Assert.Throws<InvalidDataException>(() => NativeTensorPolicyPlanner.Parse(Log.Replace("2/ 2]", "1/ 2]"), Source));
        Assert.Throws<InvalidDataException>(() => NativeTensorPolicyPlanner.Parse(Log.Replace("(q8_0)", ""), Source));
    }

    [Fact]
    public async Task Compatible_plan_reuses_header_and_replans_only_for_changed_inputs()
    {
        if (!OperatingSystem.IsLinux()) return;
        string root = Directory.CreateTempSubdirectory().FullName;
        var prior = MQ.DB.Cache.ModelMagicQuantDirectory;
        try
        {
            MQ.DB.Cache.ModelMagicQuantDirectory = root;
            string script = Path.Combine(root, "fake-planner");
            string source = Path.Combine(root, "source");
            string matrix = Path.Combine(root, "matrix");
            await File.WriteAllTextAsync(source, "input");
            await File.WriteAllTextAsync(matrix, "calibration");
            await File.WriteAllTextAsync(script, "#!/bin/sh\necho run >> \"$0.calls\"\necho header > \"$MQ_GRAPH_NATIVE_HEADER\"\ncat <<'EOF'\n" + Log + "\nEOF\n");
            File.SetUnixFileMode(script, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
            Task<NativeTensorPolicyPlanner.Plan> Plan(string policy = "Q8_0") =>
                NativeTensorPolicyPlanner.ResolvePlanAsync(script, source, policy, ["--imatrix", matrix], Source, root, default);
            var first = await Plan();
            Assert.NotNull(first.Metadata);
            Assert.Equal(first.Metadata.Sha256, (await Plan()).Metadata!.Sha256);
            Assert.Single(File.ReadAllLines(script + ".calls"));
            await File.WriteAllTextAsync(first.Metadata.Path, "broken");
            await Plan();
            await File.AppendAllTextAsync(matrix, " changed");
            await Plan();
            await File.AppendAllTextAsync(source, " changed");
            await Plan();
            await File.AppendAllTextAsync(script, "# encoder changed\n");
            await Plan();
            await Plan("Q6_K");
            Assert.Equal(6, File.ReadAllLines(script + ".calls").Length);
        }
        finally
        {
            MQ.DB.Cache.ModelMagicQuantDirectory = prior;
            Directory.Delete(root, true);
        }
    }
}
