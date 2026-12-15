using MagicQuant.Models;
using MagicQuant.Runtime;
using MagicQuant.Services;

namespace MagicQuant.Commands;

public sealed class BackupTensorInventory : ICommand
{
    private const string Usage = "Usage: magicquant backup-tensor-inventory --inventory FILE --backup FILE";

    public Task Run(List<CliArg> args)
    {
        if (args.Any(arg => string.Equals(arg.Name, "help", StringComparison.OrdinalIgnoreCase)))
        {
            Console.WriteLine(Usage);
            return Task.CompletedTask;
        }

        if (args.Count != 2 ||
            args.SingleOrDefault(arg => string.Equals(arg.Name, "inventory", StringComparison.OrdinalIgnoreCase))?.Value is not { Length: > 0 } inventory ||
            args.SingleOrDefault(arg => string.Equals(arg.Name, "backup", StringComparison.OrdinalIgnoreCase))?.Value is not { Length: > 0 } destination)
            throw new ArgumentException(Usage);

        TensorInventoryStore.Backup(inventory, destination, RunCancellation.Token);
        Console.WriteLine($"Verified inventory backup written to {Path.GetFullPath(destination)}");
        return Task.CompletedTask;
    }
}
