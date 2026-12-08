using System.Globalization;
using MagicQuant.Models;
using MagicQuant.Runtime;
using MagicQuant.Services;

namespace MagicQuant.Commands;

/// <summary>Replays retained evidence without initializing model or native runtime state.</summary>
public sealed class ReplayQualifiedRehearsal : ICommand
{
    private const string Usage =
        "Usage: magicquant replay-qualified-rehearsal --measurement-dir DIR --qualification FILE [--max-small-gain-percent PERCENT]";

    public async Task Run(List<CliArg> args)
    {
        if (args.Any(arg => string.Equals(arg.Name, "help", StringComparison.OrdinalIgnoreCase)))
        {
            Console.WriteLine(Usage);
            return;
        }

        string? measurementDir = null;
        string? qualificationPath = null;
        double? maximumSmallGainPercent = null;
        foreach (var arg in args)
        {
            if (string.IsNullOrWhiteSpace(arg.Value))
                throw new ArgumentException(Usage);
            switch (arg.Name?.ToLowerInvariant())
            {
                case "measurement-dir" when measurementDir == null:
                    measurementDir = arg.Value;
                    break;
                case "qualification" when qualificationPath == null:
                    qualificationPath = arg.Value;
                    break;
                case "max-small-gain-percent" when maximumSmallGainPercent == null:
                    if (!double.TryParse(arg.Value, NumberStyles.Float, CultureInfo.InvariantCulture, out double percent) ||
                        !double.IsFinite(percent) || percent is < 0 or > 100)
                        throw new ArgumentException("--max-small-gain-percent must be between 0 and 100.");
                    maximumSmallGainPercent = percent;
                    break;
                default:
                    throw new ArgumentException(Usage);
            }
        }

        if (measurementDir == null || qualificationPath == null)
            throw new ArgumentException(Usage);

        var ct = RunCancellation.Token;
        var qualification = ComponentQualificationManifest.Read(await File.ReadAllTextAsync(qualificationPath, ct));
        var objective = new DiscoveryResourceObjective(DiscoveryResourceAxis.SerializedBytesExcludingFixedComponent, qualification);
        await QualifiedRehearsalArchive.WriteFrontierAsync(measurementDir, qualification, objective, ct, maximumSmallGainPercent);
        Console.WriteLine(Path.Combine(Path.GetFullPath(measurementDir), "qualified-frontier.json"));
    }
}
