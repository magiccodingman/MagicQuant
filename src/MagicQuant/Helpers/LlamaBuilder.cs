using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using MQ.DB;
using MQ.DB.Models;
using Spectre.Console;

namespace MagicQuant.Helpers;

public class LlamaBuilder
{
    private const string RepositoryUrl = "https://github.com/ggml-org/llama.cpp.git";
    internal const string RuntimeStorageName = "llama-runtimes";
    private static readonly string[] RequiredTools =
        ["llama-bench", "llama-perplexity", "llama-cli", "llama-quantize", "llama-imatrix"];

    private readonly string _runtimeHome;
    private readonly SystemInfo _sysInfo;
    private string? _llamaRoot;

    public LlamaBuilder(string magicRoot, SystemInfo sysInfo)
    {
        _runtimeHome = Path.Combine(magicRoot, RuntimeStorageName);
        _sysInfo = sysInfo;
    }

    public string GetLlamaBinPath() =>
        ResolveBinDirectory(_llamaRoot ?? throw new InvalidOperationException("Select a runtime first."));

    public async Task PrepareAndBuildAsync(bool forceRebuild, string? requestedMode = null)
    {
        string mode = LlamaRuntimeManifest.NormalizeMode(requestedMode);
        var manifest = LlamaRuntimeManifest.Read();
        string? patchHash = mode == LlamaRuntimeManifest.Managed ? manifest.PatchSha256 : null;
        string? revision = mode == LlamaRuntimeManifest.LatestVanilla ? null : manifest.Revision;
        string modeRoot = Path.Combine(_runtimeHome, mode);
        string selection = Path.Combine(modeRoot, revision is null
            ? "selected-latest"
            : $"selected-{revision}{(patchHash is null ? "" : $"-{patchHash}")}");

        if (!forceRebuild && File.Exists(selection))
        {
            await ActivateSelectionAsync(selection, mode, revision, patchHash);
            return;
        }

        Directory.CreateDirectory(modeRoot);
        using var installLock = new FileStream(selection + ".lock", FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
        // Another installer can publish between the first lookup and lock acquisition.
        if (!forceRebuild && File.Exists(selection))
        {
            await ActivateSelectionAsync(selection, mode, revision, patchHash);
            return;
        }
        await DependencyManager.EnsureDependenciesAsync(_sysInfo);
        string id = Guid.NewGuid().ToString("N");
        string checkout = Path.Combine(modeRoot, id);
        Directory.CreateDirectory(checkout);

        try
        {
            if (revision is null)
            {
                string upstream = await RunRequiredAsync("git", ["ls-remote", RepositoryUrl, "HEAD"], checkout);
                revision = upstream.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).FirstOrDefault();
                if (!LlamaRuntimeManifest.IsRevision(revision))
                    throw new InvalidDataException("Could not resolve upstream llama.cpp HEAD.");
            }

            await RunRequiredAsync("git", ["init", "--quiet"], checkout);
            await RunRequiredAsync("git", ["config", "--local", "core.autocrlf", "false"], checkout);
            await RunRequiredAsync("git", ["remote", "add", "origin", RepositoryUrl], checkout);
            await RunRequiredAsync("git", ["fetch", "--depth", "1", "origin", revision!], checkout);
            await RunRequiredAsync("git", ["checkout", "--detach", "FETCH_HEAD"], checkout);
            string actual = (await RunRequiredAsync("git", ["rev-parse", "HEAD"], checkout)).Trim();
            if (!string.Equals(actual, revision, StringComparison.Ordinal))
                throw new InvalidDataException($"Expected llama.cpp revision {revision}, resolved {actual}.");
            await RunRequiredAsync("git", ["submodule", "update", "--init", "--recursive"], checkout);

            if (patchHash is not null)
            {
                string patchPath = Path.Combine(checkout, ".magicquant-runtime.patch");
                await File.WriteAllBytesAsync(patchPath, LlamaRuntimeManifest.ReadManagedPatch());

                await ApplyPatchAsync(checkout, patchPath);
                File.Delete(patchPath);
            }

            string buildDir = Directory.CreateDirectory(Path.Combine(checkout, "build")).FullName;
            string cmake = DependencyManager.GetCmakePath() ?? "cmake";
            var configure = GetCmakeArguments();
            string[] build = ["--build", ".", "--config", "Release", "-j", Environment.ProcessorCount.ToString()];
            await RunRequiredAsync(cmake, configure, buildDir, stream: true);
            await RunRequiredAsync(cmake, build, buildDir, stream: true);

            var toolchain = new Dictionary<string, string>
            {
                ["cmake"] = (await RunRequiredAsync(cmake, ["--version"], buildDir)).Trim(),
                ["platform"] = RuntimeInformation.RuntimeIdentifier
            };
            foreach (string line in File.ReadLines(Path.Combine(buildDir, "CMakeCache.txt")))
            {
                string key = line.Split(':', 2)[0];
                if (key is "CMAKE_C_COMPILER" or "CMAKE_CXX_COMPILER" or "CMAKE_CUDA_COMPILER" or
                    "CMAKE_HIP_COMPILER" or "CMAKE_GENERATOR" or "AMDGPU_TARGETS" or "CMAKE_HIP_ARCHITECTURES")
                    toolchain[key] = line[(line.IndexOf('=') + 1)..];
            }

            foreach (string metadata in Directory.EnumerateFiles(Path.Combine(buildDir, "CMakeFiles"),
                         "CMake*Compiler.cmake", SearchOption.AllDirectories))
            {
                foreach (string line in File.ReadLines(metadata))
                {
                    if (!line.StartsWith("set(CMAKE_", StringComparison.Ordinal)) continue;
                    string[] parts = line[4..^1].Split(' ', 2);
                    if (parts.Length == 2 && (parts[0].EndsWith("_COMPILER_ID", StringComparison.Ordinal) ||
                                              parts[0].EndsWith("_COMPILER_VERSION", StringComparison.Ordinal)))
                        toolchain[parts[0]] = parts[1].Trim('"');
                }
            }

            var hashes = ResolveRequiredToolNames(ResolveBinDirectory(checkout)).ToDictionary(name => name,
                name => LlamaRuntimeManifest.HashFile(Path.Combine(ResolveBinDirectory(checkout), name)), StringComparer.Ordinal);
            var receipt = new LlamaRuntimeReceipt(mode, actual, patchHash, [.. configure, .. build], toolchain, hashes);
            await File.WriteAllTextAsync(Path.Combine(checkout, LlamaRuntimeManifest.ReceiptName),
                JsonSerializer.Serialize(receipt, LlamaRuntimeManifest.JsonOptions));

            // A fully validated generation is published only after the binaries
            // and converter are ready; existing processes keep their old paths.
            ValidateReceipt(checkout, mode, revision, patchHash);
            string pending = selection + "." + id + ".tmp";
            try
            {
                await File.WriteAllTextAsync(pending, id + Environment.NewLine);
                File.Move(pending, selection, overwrite: true);
            }
            finally
            {
                File.Delete(pending);
            }
            Activate(checkout, receipt);
        }
        catch
        {
            // Failed generations are never selected. Leave the build directory
            // for compiler diagnostics, without touching previous generations.
            AnsiConsole.WriteLine($"Failed llama.cpp runtime build: {checkout}");
            throw;
        }
    }

    private async Task ActivateSelectionAsync(string selection, string mode, string? revision, string? patchHash)
    {
        string generation = (await File.ReadAllTextAsync(selection)).Trim();
        if (!Guid.TryParseExact(generation, "N", out _))
            throw new InvalidDataException($"Invalid llama.cpp runtime selection in {selection}.");
        string root = Path.Combine(Path.GetDirectoryName(selection)!, generation);
        Activate(root, ValidateReceipt(root, mode, revision, patchHash));
    }

    internal static async Task ApplyPatchAsync(string checkout, string patchPath)
    {
        await RunRequiredAsync("git", ["-c", "core.autocrlf=false", "apply", "--check", patchPath], checkout);
        await RunRequiredAsync("git", ["-c", "core.autocrlf=false", "apply", patchPath], checkout);
    }

    internal static LlamaRuntimeReceipt ValidateReceipt(string root, string mode, string? revision, string? patchHash)
    {
        var receipt = JsonSerializer.Deserialize<LlamaRuntimeReceipt>(
            File.ReadAllText(Path.Combine(root, LlamaRuntimeManifest.ReceiptName)), LlamaRuntimeManifest.JsonOptions);
        if (receipt is null || receipt.Mode != mode || !LlamaRuntimeManifest.IsRevision(receipt.Revision) ||
            (revision is not null && receipt.Revision != revision) || receipt.PatchSha256 != patchHash ||
            receipt.BinarySha256 is null || !File.Exists(ResolveConvertScriptPath(root)))
            throw new InvalidDataException($"llama.cpp runtime receipt is incompatible at {root}. Run explicit initialization to rebuild.");
        foreach (string name in ResolveRequiredToolNames(ResolveBinDirectory(root)))
        {
            string path = Path.Combine(ResolveBinDirectory(root), name);
            if (!receipt.BinarySha256.TryGetValue(name, out string? expected) ||
                !File.Exists(path) || LlamaRuntimeManifest.HashFile(path) != expected)
                throw new InvalidDataException($"llama.cpp runtime binary does not match its receipt: {path}.");
        }
        return receipt;
    }

    private static IEnumerable<string> ResolveRequiredToolNames(string binDirectory)
    {
        foreach (string tool in RequiredTools)
        {
            string name = ExecutableName(tool);
            if (tool == "llama-cli" && !File.Exists(Path.Combine(binDirectory, name)) &&
                File.Exists(Path.Combine(binDirectory, ExecutableName("llama-completion"))))
                name = ExecutableName("llama-completion");
            yield return name;
        }
    }

    private void Activate(string root, LlamaRuntimeReceipt receipt)
    {
        _llamaRoot = root;
        Cache.LlamaRoot = root;
        Cache.LlamaBin = GetLlamaBinPath();
        Cache.ConvertScript = ResolveConvertScriptPath(root);
        AnsiConsole.WriteLine($"llama.cpp {receipt.Mode} at {receipt.Revision}");
    }

    private List<string> GetCmakeArguments()
    {
        var args = new List<string> { "..", "-DCMAKE_BUILD_TYPE=Release" };
        if (OperatingSystem.IsLinux())
            args.AddRange(["-G", "Ninja"]);
        switch (_sysInfo.GpuInfo.FirstOrDefault()?.GpuVendor)
        {
            case GpuVendor.Nvidia:
                args.AddRange(["-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=native"]);
                break;
            case GpuVendor.Amd:
                args.Add("-DGGML_HIP=ON");
                break;
            case GpuVendor.Intel:
                args.Add("-DGGML_SYCL=ON");
                break;
        }
        return args;
    }

    private static async Task<string> RunRequiredAsync(string exe, IReadOnlyList<string> args, string directory, bool stream = false)
    {
        var start = new ProcessStartInfo(exe) { WorkingDirectory = directory };
        foreach (string arg in args) start.ArgumentList.Add(arg);
        var result = await new MagicQuant.Runtime.ProcessRunner().RunAsync(start,
            onLine: stream ? (line, _) => AnsiConsole.WriteLine(line) : null,
            ct: MagicQuant.Runtime.RunCancellation.Token);
        if (!result.Success)
            throw new InvalidOperationException($"{exe} {string.Join(' ', args)} failed: {result.StdErr.Trim()}");
        return result.StdOut;
    }

    private static string ResolveConvertScriptPath(string root)
    {
        string primary = Path.Combine(root, "convert_hf_to_gguf.py");
        return File.Exists(primary) ? primary : Path.Combine(root, "convert.py");
    }

    private static string ResolveBinDirectory(string root)
    {
        string bin = Path.Combine(root, "build", "bin");
        string release = Path.Combine(bin, "Release");
        return File.Exists(Path.Combine(release, ExecutableName("llama-imatrix"))) ? release : bin;
    }

    private static string ExecutableName(string name) => OperatingSystem.IsWindows() ? name + ".exe" : name;
}
