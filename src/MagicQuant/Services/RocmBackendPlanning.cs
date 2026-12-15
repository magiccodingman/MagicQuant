using MQ.DB;
using System.Text.Json;
using MagicQuant.Configuration;
using MagicQuant.Runtime;

namespace MagicQuant.Services;

/// <summary>Admits only matched cached observations for the live scoring cohort.</summary>
internal static class RocmBackendPlanning
{
    internal sealed record Trial(string Case, string Role, string DefaultTrace, string AlternativeTrace,
        double DefaultSeconds, double AlternativeSeconds);

    internal sealed record Profile(int Version, string Cohort, string Backend, Trial[] Trials);

    internal static async Task PrepareAsync(RuntimeHardwareConfig hardware, string sourcePath, IndexedTensorSource? source,
        string outputDirectory, string? calibrationIdentity, string anchor, CancellationToken ct)
    {
        hardware.PlannedBenchmarkRocmBlasBackend = null;
        if (!OperatingSystem.IsLinux() || hardware.BenchmarkRocmBlasBackend != null ||
            Environment.GetEnvironmentVariable("ROCBLAS_USE_HIPBLASLT") != null ||
            Environment.GetEnvironmentVariable("ROCBLAS_USE_HIPBLASLT_BATCHED") != null ||
            SelectedTensorGraphBenchmark.ResolveRocmDeviceUuid(hardware) is not string device ||
            Cache.ForceRefreshHardwareProbe)
            return;

        using var trace = PipelineTrace.Begin("hardware.rocm-backend");
        string path = Path.Combine(outputDirectory, "rocm-backend-profile.json");
        if (!File.Exists(path))
        {
            trace?.SetOutcome(new { reason = "no-matched-profile" });
            return;
        }

        try
        {
            var info = new FileInfo(path);
            if (info.Length > 1024 * 1024)
                throw new InvalidDataException("The ROCm backend profile exceeds its metadata limit.");
            string corpusDirectory = Path.Combine(Cache.ModelMagicQuantDirectory!, "Benchmarks", "_ppl_corpora");
            var corpora = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (string domain in new[] { "general", "code", "math" })
            {
                string corpus = Path.Combine(corpusDirectory, $"ppl_corpus_{domain}.txt");
                corpora.Add(domain, await BenchmarkEvidenceService.HashGraphInputAsync(corpus, ct));
            }
            string cohort = BenchmarkEvidenceService.HashJson(new
            {
                version = 1,
                source = source?.Sha256 ?? await BenchmarkEvidenceService.HashConfiguredAuthoritativeSourceAsync(sourcePath, ct),
                calibrationIdentity,
                device,
                placement = SelectedTensorGraphBenchmark.ResolveRocmPlacement(device),
                kernel = Environment.OSVersion.VersionString,
                runtime = await BenchmarkEvidenceService.ToolchainHashAsync("llama-perplexity", ct, exactFileIdentity: true),
                hardware,
                anchor,
                corpora,
                discovery = Config.Current.Discovery,
                flags = Config.Current.Flags,
            });
            var profile = JsonSerializer.Deserialize<Profile>(await File.ReadAllTextAsync(path, ct));
            hardware.PlannedBenchmarkRocmBlasBackend = Select(cohort, profile);
            trace?.SetOutcome(new { cohort, selected = hardware.PlannedBenchmarkRocmBlasBackend ?? "runtime-default" });
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or InvalidDataException)
        {
            trace?.SetOutcome(new { reason = "unavailable-compatible-profile", category = ex.GetType().Name });
        }
    }

    internal static string? Select(string cohort, Profile? profile)
    {
        if (profile is not { Version: 1, Backend: "rocblas" or "hipblaslt", Trials: { Length: >= 4 } trials } ||
            !string.Equals(profile.Cohort, cohort, StringComparison.Ordinal) ||
            trials.Any(trial => trial == null || trial.Role is not ("reference" or "candidate") ||
                string.IsNullOrWhiteSpace(trial.Case) || !IsDigest(trial.DefaultTrace) ||
                !string.Equals(trial.DefaultTrace, trial.AlternativeTrace, StringComparison.OrdinalIgnoreCase) ||
                !double.IsFinite(trial.AlternativeSeconds) || !double.IsFinite(trial.DefaultSeconds) ||
                trial.AlternativeSeconds <= 0 || trial.AlternativeSeconds > trial.DefaultSeconds * 0.95) ||
            trials.GroupBy(trial => trial.Role).Count(group => group.Select(trial => trial.Case)
                .Distinct(StringComparer.Ordinal).Count() >= 2) != 2)
            return null;

        return profile.Backend;
    }

    private static bool IsDigest(string value) => value is { Length: 64 } && value.All(Uri.IsHexDigit);
}
