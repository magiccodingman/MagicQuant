using MagicQuant.Configuration;
using MagicQuant.Models;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class PreflightTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), $"mq-preflight-{Guid.NewGuid():N}");
    private readonly MagicQuantYamlConfig _config = MagicQuantYamlConfig.CreateDefault();

    public PreflightTests()
    {
        Directory.CreateDirectory(_root);
        _config.Paths.ModelDir = Path.Combine(_root, "model");
        _config.Paths.MagicQuantRoot = Path.Combine(_root, "runtime");
        _config.Identity.ArchitectureFamilyName = "test-family";
        Directory.CreateDirectory(_config.Paths.ModelDir);
        File.WriteAllText(Path.Combine(_config.Paths.ModelDir, "test.safetensors"), "fixture");
        File.WriteAllText(Path.Combine(_config.Paths.ModelDir, "config.json"), "{}");
    }

    [Fact]
    public void Ordinary_pipeline_can_explicitly_disallow_native_quantizer_launches()
    {
        _config.Discovery.MaximumPhysicalQuantizations = 0;
        CommandPreflight.Validate("pipeline", _config, []);
        int consumed = 0;
        Assert.Throws<InvalidOperationException>(() =>
            MagicQuant.Services.QuantizationService.ReservePhysicalQuantization(ref consumed, 0));
        Assert.Equal(0, consumed);

        _config.Discovery.MaximumPhysicalQuantizations = -1;
        Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", _config, []));
    }

    [Fact]
    public void Explicit_imatrix_path_requires_a_digest_and_an_existing_absolute_file()
    {
        _config.Flags.UseImatrix = true;
        _config.Imatrix.RequiredExistingPath = Path.Combine(_root, "matrix.gguf");
        Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", _config, []));
        _config.Imatrix.RequiredExistingSha256 = new string('a', 64);
        Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", _config, []));
        File.WriteAllText(_config.Imatrix.RequiredExistingPath, "fixture");
        CommandPreflight.Validate("pipeline", _config, []);
    }

    [Fact]
    public void Clone_pinned_imatrix_requires_an_explicit_existing_path_and_disallows_rebuild()
    {
        var args = new CliArg[] { new() { Name = "clone-json", Value = Path.Combine(_config.Paths.ModelDir!, "config.json") } };
        _config.Flags.UseImatrix = true;
        _config.Imatrix.RequiredExistingSha256 = new string('a', 64);
        Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("clone-repository-quants", _config, args));

        _config.Imatrix.RequiredExistingPath = Path.Combine(_root, "matrix.gguf");
        File.WriteAllText(_config.Imatrix.RequiredExistingPath, "fixture");
        CommandPreflight.Validate("clone-repository-quants", _config, args);

        _config.Flags.ForceImatrixRebuild = true;
        Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("clone-repository-quants", _config, args));
        Assert.False(Directory.Exists(_config.Paths.MagicQuantRoot));
    }

    [Fact]
    public void Valid_preflight_does_not_create_runtime_or_model_work_directories()
    {
        CommandPreflight.Validate("pipeline", _config, []);
        Assert.False(Directory.Exists(_config.Paths.MagicQuantRoot));
        Assert.False(Directory.Exists(Path.Combine(_config.Paths.ModelDir!, "MagicQuant")));
    }

    [Fact]
    public void Optimization_component_can_be_a_subset_of_exact_frozen_tensors()
    {
        _config.Source.FreezeTensorNames = ["per_layer_token_embd.weight", "blk.1.ple_conv1d.weight"];
        _config.Discovery.ExcludeExactSourceComponent = true;
        _config.Discovery.ExactSourceComponentTensorNames = ["per_layer_token_embd.weight"];
        CommandPreflight.Validate("pipeline", _config, []);

        _config.Discovery.ExactSourceComponentTensorNames = ["not.frozen.weight"];
        var error = Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", _config, []));
        Assert.Contains("discovery.exact_source_component_tensor_names", error.Message);
    }

    [Theory]
    [InlineData(".")]
    [InlineData("..")]
    [InlineData("../..")]
    [InlineData("GGUF")]
    [InlineData("GGUF/nested")]
    [InlineData("Benchmarks")]
    public void Output_cannot_destroy_source_or_managed_artifacts(string output)
    {
        _config.Output.OutputDir = output;
        Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", _config, []));
    }

    [Fact]
    public void Symlinked_output_is_checked_against_the_physical_target()
    {
        if (OperatingSystem.IsWindows()) return; // Windows CI does not grant symlink privilege.
        string link = Path.Combine(_root, "export-link");
        Directory.CreateSymbolicLink(link, _config.Paths.ModelDir!);
        _config.Output.OutputDir = link;
        Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", _config, []));
    }

    [Theory]
    [InlineData("config.json")]
    [InlineData("test.safetensors")]
    public void Incomplete_models_fail_before_work_starts(string missing)
    {
        File.Delete(Path.Combine(_config.Paths.ModelDir!, missing));
        Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", _config, []));
        Assert.False(Directory.Exists(_config.Paths.MagicQuantRoot));
    }

    [Fact]
    public void Clone_source_is_required_and_legacy_alias_is_accepted()
    {
        Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("clone-repository-quants", _config, []));
        CommandPreflight.Validate("clone-repository-quants", _config,
            [new CliArg { Name = "clone-json", Value = Path.Combine(_config.Paths.ModelDir!, "config.json") }]);
    }

    [Fact]
    public void Misspelled_baseline_mode_does_not_silently_enable_all_baselines()
    {
        _config.Baselines.StandardBaselinesMode = "selcted";
        Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", _config, []));
    }

    [Theory]
    [InlineData("../downloads")]
    [InlineData("/tmp/downloads")]
    [InlineData("a\\b")]
    public void External_cache_name_cannot_escape_model_storage(string name)
    {
        _config.Paths.ExternalBaselineCacheDirName = name;
        Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", _config, []));
    }

    [Fact]
    public void Export_cannot_clean_the_runtime_toolchain_or_a_scratch_parent()
    {
        _config.Output.OutputDir = Path.Combine(_config.Paths.MagicQuantRoot!, "llama.cpp");
        Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", _config, []));
        string scratchRoot = Path.Combine(_root, "scratch");
        _config.Paths.ScratchRoots = [scratchRoot];
        _config.Output.OutputDir = scratchRoot;
        Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", _config, []));
    }

    [Fact]
    public void Durable_inventory_must_be_outside_disposable_scratch_and_export()
    {
        string scratch = Path.Combine(_root, "scratch", ".MagicQuant_tmp");
        _config.Paths.ScratchRoots = [scratch];
        _config.Source.TensorInventoryDirectory = Path.Combine(scratch, "inventory");
        var error = Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", _config, []));
        Assert.Contains("disposable scratch", error.Message);
        _config.Source.TensorInventoryDirectory = Path.Combine(_root, "inventory");
        _config.Output.OutputDir = _config.Source.TensorInventoryDirectory;
        Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", _config, []));
    }

    [Theory]
    [InlineData("CustomExternalCache", "external baseline cache")]
    [InlineData("Benchmarks", "benchmark directory")]
    [InlineData("CloneBenchmarks", "benchmark directory")]
    public void Durable_inventory_cannot_live_under_a_recursively_cleaned_model_directory(
        string directory, string expectedError)
    {
        _config.Paths.ExternalBaselineCacheDirName = "CustomExternalCache";
        _config.Source.TensorInventoryDirectory = Path.Combine(_config.Paths.ModelDir!, "MagicQuant",
            directory, "inventory");

        var error = Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", _config, []));
        Assert.Contains(expectedError, error.Message);
    }

    [Fact]
    public void Export_cannot_contain_an_authoritative_gguf_outside_the_model_folder()
    {
        string export = Path.Combine(_root, "export");
        Directory.CreateDirectory(export);
        _config.Source.GgufPath = Path.Combine(export, "authoritative.gguf");
        File.WriteAllText(_config.Source.GgufPath, "fixture");
        _config.Output.OutputDir = export;
        var error = Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", _config, []));
        Assert.Contains("authoritative GGUF", error.Message);
    }

    public void Dispose() => Directory.Delete(_root, recursive: true);
}
