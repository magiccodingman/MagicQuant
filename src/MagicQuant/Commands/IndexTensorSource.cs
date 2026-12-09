using System.Text.Json;
using MagicQuant.Helpers;
using MagicQuant.Models;
using MagicQuant.Runtime;
using MagicQuant.Services;

namespace MagicQuant.Commands;

public sealed class IndexTensorSource : ICommand
{
    private const string Usage =
        "Usage: magicquant index-tensor-source --source GGUF --revision ID --inventory FILE --runtime-dir DIR";

    public async Task Run(List<CliArg> args)
    {
        if (args.Any(a => string.Equals(a.Name, "help", StringComparison.OrdinalIgnoreCase)))
        {
            Console.WriteLine(Usage);
            return;
        }

        var options = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var arg in args)
        {
            if (arg.Name is null || string.IsNullOrWhiteSpace(arg.Value) || !options.TryAdd(arg.Name, arg.Value))
                throw new ArgumentException(Usage);
        }

        if (options.Count != 4 || !options.TryGetValue("source", out string? source) ||
            !options.TryGetValue("revision", out string? revision) ||
            !options.TryGetValue("inventory", out string? inventory) ||
            !options.TryGetValue("runtime-dir", out string? runtimeDir))
            throw new ArgumentException(Usage);
        if (!File.Exists(source))
            throw new FileNotFoundException("GGUF source was not found.", source);

        var python = new PythonManager(Path.GetFullPath(runtimeDir));
        if (!File.Exists(python.GetPythonExecutable()))
            throw new DirectoryNotFoundException("The specified runtime directory has no initialized MagicQuant Python environment.");

        var scratch = Directory.CreateTempSubdirectory("mq-tensor-index-");
        try
        {
            var service = new TensorInventoryIngestion(new GgufMetadataReader(python), new TensorInventoryStore(inventory));
            var result = await service.RegisterLocalAsync(source, revision, scratch.FullName, RunCancellation.Token);
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                result.Sha256,
                result.DirectorySha256,
                result.Length,
                TensorCount = result.Tensors.Count,
            }));
        }
        finally
        {
            scratch.Delete(recursive: true);
        }
    }
}
