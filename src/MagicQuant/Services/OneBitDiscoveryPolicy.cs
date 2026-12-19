using Microsoft.EntityFrameworkCore;
using MQ.DB;
using MQ.DB.Data;
using MQ.DB.Models;
using Spectre.Console;

namespace MagicQuant.Services;

public partial class QuantizationService
{
    internal static bool ExcludeOneBit(BaselineQuants baseline, IEnumerable<string> types)
    {
        if (!OneBitSearch.Disabled || !types.Any(OneBitSearch.IsFormat)) return false;
        if (OneBitSearch.Exclude(baseline.UniqueId))
            AnsiConsole.WriteLine($"One-bit search disabled. Excluding {baseline.Names[0]} (tensor type).");
        return true;
    }

    internal static async Task ApplyOneBitPolicyAsync(CancellationToken ct)
    {
        if (!OneBitSearch.Disabled) return;
        // Resolve IDs after registration. Never delete or renumber a historical definition.
        int family = TensorGroupProfileService.RequireCurrentArchitectureFamilyId();
        int profile = TensorGroupProfileService.RequireCurrentProfileId();
        await using var db = new MagicQuantContext();
        string[] blockedTypes = ["IQ1_M", "IQ1_S", "Q1_0", "TQ1_0"];
        var learned = await db.LearnedBaselineTensorQuants.AsNoTracking()
            .Where(x => x.ArchitectureFamilyId == family && x.TensorGroupProfileId == profile &&
                blockedTypes.Contains(x.FinalQuantType.ToUpper()))
            .Select(x => x.BaselineQuantDefinitionId).Distinct().ToListAsync(ct);
        var blocked = await db.BaselineQuantDefinitions.AsNoTracking()
            .Where(x => learned.Contains(x.Id)).Select(x => x.RuntimeBaselineId).ToListAsync(ct);
        foreach (var baseline in BaselineQuants.GetAllRecognizedBaselines())
        {
            if ((blocked.Contains(baseline.UniqueId) || baseline.BitRange == 1 ||
                OneBitSearch.Named(baseline.SourceFileName) || OneBitSearch.Named(baseline.QuantizeBaseArgumentName) ||
                OneBitSearch.Named(baseline.Names[0])) && OneBitSearch.Exclude(baseline.UniqueId))
                AnsiConsole.WriteLine($"One-bit search disabled. Excluding {baseline.Names[0]} (family or learned tensor).");
        }
        if (OneBitSearch.Blocks(BaselineQuants.DiscoveryAnchor.UniqueId))
            throw new InvalidOperationException("The selected anchor has a one-bit tensor assignment.");
    }
}
