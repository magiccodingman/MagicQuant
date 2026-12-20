using System.Collections;
using System.Reflection;
using YamlDotNet.Serialization;
using YamlDotNet.Serialization.NamingConventions;

namespace MagicQuant.Configuration;

/// <summary>Rejects malformed state before normalization or global caches are changed.</summary>
public static class ConfigurationShapeValidator
{
    public static void Validate(MagicQuantYamlConfig config)
    {
        ValidateObject(config, "");
        if (config.CandidateSelection.InteriorNearMissTolerance < 0d)
            throw new InvalidOperationException("Configuration 'candidate_selection.interior_near_miss_tolerance' must be nonnegative.");
        if (config.Hardware.BenchmarkLazyMode is not (null or "on" or "off" or "auto"))
            throw new InvalidOperationException("Configuration 'hardware.benchmark_lazy_mode' must be on, off, or auto.");
        if ((config.Hardware.BenchmarkPacedReadLibrary == null) != (config.Hardware.BenchmarkPacedReadMib == null) ||
            config.Hardware.BenchmarkPacedReadMib is <= 0 or > 512 ||
            config.Hardware.BenchmarkPacedReadLibrary is string interposer &&
            (!OperatingSystem.IsLinux() || !Path.IsPathFullyQualified(interposer) || !File.Exists(interposer)))
            throw new InvalidOperationException("Benchmark pacing requires Linux, an existing absolute interposer path and a read cap of 1 to 512 MiB/s.");
        if (config.Hardware.BenchmarkSelectedPacedReadLibrary is string selectedInterposer &&
            (config.Hardware.BenchmarkPacedReadLibrary == null || config.Hardware.BenchmarkRocmDeviceUuid == null ||
             config.Hardware.BenchmarkGpuIndex == null || !Path.IsPathFullyQualified(selectedInterposer) ||
             !File.Exists(selectedInterposer)))
            throw new InvalidOperationException("Selected pacing requires an absolute existing interposer, standalone pacing and a pinned GPU.");
        if (config.Hardware.BenchmarkSelectedPacedReadMib is int selectedCap &&
            (selectedCap is < 1 or > 512 || config.Hardware.BenchmarkSelectedPacedReadLibrary == null))
            throw new InvalidOperationException("A selected read cap requires the selected interposer and a rate of 1 to 512 MiB/s.");
        if (config.Hardware.BenchmarkMaxOffloadLayers is <= 0)
            throw new InvalidOperationException("Configuration 'hardware.benchmark_max_offload_layers' must be positive.");
        if (config.Hardware.BenchmarkGpuIndex < 0)
            throw new InvalidOperationException("Configuration 'hardware.benchmark_gpu_index' must be nonnegative.");
    }

    private static void ValidateObject(object value, string path)
    {
        if (value is double number && !double.IsFinite(number))
            throw new InvalidOperationException($"Configuration '{path}' must be finite.");
        if (value is string || value.GetType().IsValueType)
            return;
        if (value is IDictionary dictionary)
        {
            foreach (DictionaryEntry entry in dictionary)
                if (entry.Value != null) ValidateObject(entry.Value, $"{path}[{entry.Key}]");
            return;
        }
        if (value is IEnumerable sequence)
        {
            foreach (var item in sequence)
            {
                if (item == null) throw new InvalidOperationException($"Configuration '{path}' cannot contain null items.");
                ValidateObject(item, path);
            }
            return;
        }
        var nullability = new NullabilityInfoContext();
        foreach (var property in value.GetType().GetProperties().Where(p => p.GetCustomAttribute<YamlIgnoreAttribute>() == null))
        {
            string key = UnderscoredNamingConvention.Instance.Apply(property.Name);
            string fullKey = path.Length == 0 ? key : $"{path}.{key}";
            // Model-card metadata is intentionally free-form and supports null values.
            if (fullKey == "readme.frontmatter") continue;
            var member = property.GetValue(value);
            if (member == null && nullability.Create(property).ReadState == NullabilityState.NotNull)
                throw new InvalidOperationException($"Configuration '{fullKey}' cannot be null. Omit it to use its default.");
            if (member != null) ValidateObject(member, fullKey);
        }
    }
}
