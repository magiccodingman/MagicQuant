using System.Globalization;
using System.Security.Cryptography;
using MagicQuant.Configuration;
using MagicQuant.Runtime;

namespace MagicQuant.Services;

/// <summary>Native benchmark arguments, separated from scheduling and measured-truth persistence.</summary>
internal static class BenchmarkCommands
{
    public static NativeCommand Bench(string executable, string model, bool gpu, int ngl, string tensorSplit, string? lazyMode = null)
    {
        List<string> args = ["-m", model, "-p", "8", "-t", "16"];
        if (gpu) args.AddRange(["-ngl", ngl.ToString(CultureInfo.InvariantCulture), .. SplitArgs(tensorSplit)]);
        else args.AddRange(["-ngl", "0"]);
        args.AddRange(["-o", "md"]);
        if (lazyMode != null) args.AddRange(["--lazy-mode", lazyMode]);
        return new NativeCommand(executable, args);
    }

    public static NativeCommand Perplexity(string executable, string model, string corpus, bool gpu,
        int ngl, string tensorSplit, string? logitsFile = null, bool compareLogits = false, string? lazyMode = null, int? maximumChunks = null, int contextLength = 2048, bool fixedRoute = false, bool reportPlacement = false)
    {
        List<string> args = ["-m", model, "-ngl", (gpu ? ngl : 0).ToString(CultureInfo.InvariantCulture)];
        if (gpu) args.AddRange(SplitArgs(tensorSplit));
        args.AddRange(["-t", "4", "-c", contextLength.ToString(CultureInfo.InvariantCulture), "--file", corpus]);
        if (fixedRoute)
            args.AddRange(["-b", Math.Min(128, contextLength).ToString(CultureInfo.InvariantCulture),
                "-ub", Math.Min(64, contextLength).ToString(CultureInfo.InvariantCulture), "--parallel", "1", "--no-warmup", "-fa", "off", "--verbose"]);
        else if (reportPlacement)
            args.Add("--verbose");
        if (maximumChunks is int chunks)
            args.AddRange(["--chunks", chunks.ToString(CultureInfo.InvariantCulture)]);
        if (logitsFile != null)
        {
            args.AddRange(["--kl-divergence-base", logitsFile]);
            if (compareLogits) args.Add("--kl-divergence");
        }
        if (lazyMode != null) args.AddRange(["--lazy-mode", lazyMode]);
        return new NativeCommand(executable, args);
    }

    internal static void PinRocmDevice(System.Diagnostics.ProcessStartInfo start, string? uuid)
    {
        ApplyRocmBlasBackend(start.Environment);
        if (uuid == null)
            return;
        start.Environment.Remove("HIP_VISIBLE_DEVICES");
        start.Environment.Remove("CUDA_VISIBLE_DEVICES");
        start.Environment.Remove("GPU_DEVICE_ORDINAL");
        start.Environment["ROCR_VISIBLE_DEVICES"] = uuid;
    }

    internal static string WithPlacementIdentity(string identity, string? lazyMode) =>
        lazyMode == null ? identity : $"{identity}|lazy-mode:{lazyMode}";

    internal static string WithRocmBlasIdentity(string identity, string? useHipBlasLt, string? useHipBlasLtBatched)
    {
        if (useHipBlasLt == null && useHipBlasLtBatched == null)
            return identity;
        return identity + "|rocm-blas:" + BenchmarkEvidenceService.HashJson(new { useHipBlasLt, useHipBlasLtBatched });
    }

    internal static string WithInheritedRocmBlasIdentity(string identity) => WithRocmBlasIdentity(identity,
        ConfiguredRocmBlasValue ?? Environment.GetEnvironmentVariable("ROCBLAS_USE_HIPBLASLT"),
        ConfiguredRocmBlasValue ?? Environment.GetEnvironmentVariable("ROCBLAS_USE_HIPBLASLT_BATCHED"));

    private static string? ConfiguredRocmBlasValue => (Config.Current.Hardware.BenchmarkRocmBlasBackend ??
        Config.Current.Hardware.PlannedBenchmarkRocmBlasBackend) switch
    {
        "rocblas" => "0",
        "hipblaslt" => "1",
        _ => null,
    };

    private static void ApplyRocmBlasBackend(IDictionary<string, string?> environment)
    {
        if (ConfiguredRocmBlasValue is not string value)
            return;
        environment["ROCBLAS_USE_HIPBLASLT"] = value;
        environment["ROCBLAS_USE_HIPBLASLT_BATCHED"] = value;
    }

    internal static string WithLoadIdentity(string identity, RuntimeHardwareConfig hardware)
    {
        if (hardware.BenchmarkPacedReadLibrary is not string interposer)
            return identity;
        using var library = File.OpenRead(interposer);
        return identity + "|paced-dio-pageable-v1:" + BenchmarkEvidenceService.HashJson(new
        {
            Interposer = Convert.ToHexString(SHA256.HashData(library)),
            hardware.BenchmarkPacedReadMib
        });
    }

    internal static System.Diagnostics.ProcessStartInfo CreateOrdinaryStartInfo(NativeCommand command,
        IReadOnlyDictionary<string, string>? environment)
    {
        var start = command.CreateStartInfo(environment);
        SelectedTensorGraphLoad.ClearSelectedEnvironment(start);
        if (environment?.TryGetValue("MQ_EVAL_POSITION_RECORD", out string? positionRecord) == true)
            start.Environment["MQ_EVAL_POSITION_RECORD"] = positionRecord;
        return start;
    }

    internal static bool ApplyPacedLoad(System.Diagnostics.ProcessStartInfo start, RuntimeHardwareConfig hardware)
    {
        if (hardware.BenchmarkPacedReadLibrary is not string interposer)
            return false;

        string tool = Path.GetFileNameWithoutExtension(start.FileName);
        if (tool is not ("llama-perplexity" or "llama-bench"))
            return false;
        int modelIndex = start.ArgumentList.IndexOf("-m");
        if (modelIndex < 0 || modelIndex + 1 >= start.ArgumentList.Count)
            throw new InvalidOperationException("Paced direct I/O requires a standalone benchmark model path.");

        start.ArgumentList.Add("--load-mode");
        start.ArgumentList.Add("dio");
        start.ArgumentList.Add("--no-host");
        if (tool == "llama-bench")
            start.ArgumentList.Add("1");
        start.Environment["GGML_CUDA_NO_PINNED"] = "1";
        start.Environment["LD_PRELOAD"] = interposer;
        start.Environment["MQ_PACED_READ_FILE"] = start.ArgumentList[modelIndex + 1];
        start.Environment["MQ_PACED_READ_MIB"] = hardware.BenchmarkPacedReadMib!.Value.ToString(CultureInfo.InvariantCulture);
        return true;
    }

    internal static string IdentifyOrdinaryRoute(NativeCommand command, Dictionary<string, string> environment,
        RuntimeHardwareConfig hardware)
    {
        var start = command.CreateStartInfo(environment);
        if (!ApplyPacedLoad(start, hardware))
            return SelectedTensorGraphBenchmark.IdentifyPortableSettings(command, environment);

        var identity = new Dictionary<string, string>(environment)
        {
            ["BenchmarkLoadIdentity"] = WithLoadIdentity(string.Empty, hardware)
        };
        return SelectedTensorGraphBenchmark.IdentifyPortableSettings(
            command with { Arguments = start.ArgumentList.ToArray() }, identity);
    }

    internal static async Task<NativeCommand> ApplySelectedPacedLoadAsync(NativeCommand command,
        Dictionary<string, string> environment, RuntimeHardwareConfig hardware, CancellationToken ct)
    {
        if (hardware.BenchmarkSelectedPacedReadLibrary is not string interposer)
            return command;
        environment["MQ_GRAFT_PREFETCH"] = "demand";
        environment["LD_PRELOAD"] = interposer;
        environment["GGML_CUDA_NO_PINNED"] = "1";
        int selectedRate = hardware.BenchmarkSelectedPacedReadMib ?? hardware.BenchmarkPacedReadMib!.Value;
        environment["MQ_PACED_READ_MIB"] = selectedRate.ToString(CultureInfo.InvariantCulture);
        environment["MQ_SELECTED_PACER_SHA256"] = await BenchmarkEvidenceService.HashGraphInputAsync(interposer, ct);
        return command with { Arguments = [.. command.Arguments, "--load-mode", "dio", "--no-host"] };
    }

    // This fragment is emitted only by LlamaGpuArgumentBuilder (flag + numeric vector).
    private static string[] SplitArgs(string tensorSplit) => tensorSplit.Split(' ', StringSplitOptions.RemoveEmptyEntries);
}
