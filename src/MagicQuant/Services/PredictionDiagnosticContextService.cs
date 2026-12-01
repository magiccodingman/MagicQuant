using MagicQuant.Helpers;
using MagicQuant.Models;
using Microsoft.EntityFrameworkCore;
using MQ.DB;
using MQ.DB.Data;
using MQ.DB.Models;
using MQ.DB.Models.DbModels;
using Spectre.Console;

namespace MagicQuant.Services;

/// <summary>
/// Hydrates an existing campaign for diagnostics without creating/activating a
/// tensor-group profile, syncing external repositories, or running benchmarks.
/// </summary>
internal static class PredictionDiagnosticContextService
{
    public static async Task InitializeAsync(CancellationToken ct = default)
    {
        Cache.CurrentArchitectureFamilyId = null;
        Cache.CurrentTensorGroupProfileId = null;
        Cache.CurrentTensorGroupProfileFingerprintHash = null;

        await using var db = new MagicQuantContext();
        var mapping = await db.Set<ArchitectureFamilyModelHash>().AsNoTracking()
            .Include(x => x.ArchitectureFamily)
            .Where(x => x.AiModelHash.UniqueHash == Cache.CurrentModelId)
            .SingleOrDefaultAsync(ct)
            ?? throw new InvalidOperationException(
                "Prediction diagnostics require an existing architecture-family mapping for this exact model. Run the campaign initialization first.");
        var family = mapping.ArchitectureFamily;
        var profiles = await db.TensorGroupProfiles.AsNoTracking()
            .Where(x => x.ArchitectureFamilyId == family.Id).ToListAsync(ct);
        var definitions = await db.BaselineQuantDefinitions.AsNoTracking()
            .Where(x => x.ArchitectureFamilyId == family.Id && x.IsCustomBaseline).ToListAsync(ct);

        var paths = new ModelArtifactPathService();
        var metadata = await new GgufMetadataReader(new PythonManager(Cache.MagicQuantDirectory!))
            .ReadAsync(paths.GetNativeBaseGgufPath(),
                Path.Combine(paths.ModelMagicQuantDirectory, "PredictionDiagnostics", "metadata"), ct);
        InitializeFromExistingRows(family, profiles, definitions, metadata.TensorNames);

        AnsiConsole.MarkupLine($"[green]Prediction diagnostic context:[/] family={Markup.Escape(family.DisplayName)}, profile={Cache.CurrentTensorGroupProfileId}, active groups={TReg.All.Length - Cache.UnusedTensorGroups.Count}, historical custom baselines={definitions.Count}");
    }

    internal static void InitializeFromExistingRows(
        ArchitectureFamily family,
        IReadOnlyList<TensorGroupProfile> profiles,
        IReadOnlyList<BaselineQuantDefinition> definitions,
        IReadOnlyCollection<string> nativeTensorNames)
    {
        if (!string.IsNullOrWhiteSpace(Cache.CurrentArchitectureFamilyName) &&
            !string.Equals(Cache.CurrentArchitectureFamilyName.Trim(), family.DisplayName.Trim(), StringComparison.OrdinalIgnoreCase) &&
            !string.Equals(Cache.CurrentArchitectureFamilyNormalizedName, family.NormalizedName, StringComparison.Ordinal))
            throw new InvalidOperationException(
                $"The exact model is mapped to architecture family '{family.DisplayName}', which differs from the requested family. Diagnostics do not create or override model-family links.");

        string snapshot = TensorGroupProfileService.BuildSnapshotJson();
        string fingerprint = TensorGroupProfileService.ComputeSnapshotHash(snapshot);
        var profile = profiles.SingleOrDefault(x => x.ArchitectureFamilyId == family.Id && x.FingerprintHash == fingerprint)
            ?? throw new InvalidOperationException(
                "No existing tensor-group profile matches the current YAML rules. Use the campaign's original grouping configuration; diagnostics do not create or activate profiles.");

        string signature = TensorConfigIdentity.StableHash(string.Join("\n", nativeTensorNames.OrderBy(x => x, StringComparer.Ordinal)));
        if (nativeTensorNames.Count == 0 || family.TensorCount != nativeTensorNames.Count ||
            !string.Equals(family.TensorSignatureHash, signature, StringComparison.Ordinal))
            throw new InvalidOperationException("The existing native GGUF tensor names do not match the registered architecture family.");

        var custom = definitions.Where(x => x.IsCustomBaseline && x.ArchitectureFamilyId == family.Id)
            .Select(x => BaselineDefinitionResolver.ToRuntimeBaseline(x, forceInactiveRegistration: true)).ToList();
        var activeGroupIds = nativeTensorNames.SelectMany(name => TReg.FindMatchingGroups(name))
            .Select(x => x.UniqueId).ToHashSet();
        if (activeGroupIds.Count == 0)
            throw new InvalidOperationException("No current tensor groups match the existing native GGUF.");

        BaselineQuants.ResetDynamicCustomBaselines();
        foreach (var baseline in custom)
            BaselineQuants.RegisterDynamicCustomBaseline(baseline);
        Cache.CurrentArchitectureFamilyId = family.Id;
        Cache.CurrentArchitectureFamilyName = family.DisplayName;
        Cache.CurrentTensorGroupProfileId = profile.Id;
        Cache.CurrentTensorGroupProfileFingerprintHash = profile.FingerprintHash;
        Cache.UnusedTensorGroups.Clear();
        Cache.UnusedTensorGroups.AddRange(TReg.All.Where(x => !activeGroupIds.Contains(x.UniqueId)));
    }
}
