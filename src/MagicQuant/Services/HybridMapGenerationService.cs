using System.Text.Json;
using MagicQuant.Models;
using MQ.DB;
using MQ.DB.Models;
using Spectre.Console;

namespace MagicQuant.Services;

public sealed class HybridMapGenerationService
{
    public async Task<string> GenerateAsync(
        string outputDirectory,
        IReadOnlyCollection<ExportedArtifactRecord> exportedArtifacts,
        CancellationToken ct = default)
    {
        string manifestDirectory = MagicQuantManifestPathService.EnsureManifestDirectory(outputDirectory);
        string path = Path.Combine(manifestDirectory, MagicQuantManifestPathService.HybridMapFileName);

        var entries = exportedArtifacts
            .Where(x => !x.IsExternalReference)
            .Where(x => x.Snapshot.IsHybrid)
            .Select(x => new HybridMapEntry
            {
                ExportedFileName = x.FileName ?? string.Empty,
                DisplayName = x.DisplayName,
                ProviderSource = x.ProviderName,
                BaselineFamily = x.BaselineFamily,
                OriginalReferenceBaseline = x.Snapshot.Quant.BaseQuant.Names[0],
                ExactRecipeSha256 = x.Snapshot.LocalMap?.Recipe,
                TensorGroups = x.Snapshot.LocalMap != null ? new() : x.Snapshot.Quant.Tensors.ToDictionary(
                    t => t.TGroup.Name,
                    t => t.OverrideMode == HybridTensorOverrideMode.ExactTensorScheme
                        ? t.ExactTensorScheme!.Names[0]
                        : t.CandidateBaseline!.Names[0],
                    StringComparer.Ordinal),
                EffectiveQuantStateKey = x.EffectiveState?.EffectiveStateKey ?? string.Empty,
                HasUnknownMappings = x.EffectiveState?.HasUnknownMappings ?? false,
                Warnings = x.EffectiveState?.Warnings.ToList() ?? new List<string>(),
                UsedImatrix = Cache.UseImatrix && Cache.IsImatrixAvailable,
                ExpectedSizeBytes = x.ExpectedSizeBytes,
                ExpectedSizeGB = ToGBNumber(x.ExpectedSizeBytes),
                ExpectedSizeGiB = ToGiBNumber(x.ExpectedSizeBytes),
                ActualSizeBytes = x.ActualSizeBytes,
                ActualSizeGB = x.ActualSizeBytes.HasValue ? ToGBNumber(x.ActualSizeBytes.Value) : null,
                ActualSizeGiB = x.ActualSizeBytes.HasValue ? ToGiBNumber(x.ActualSizeBytes.Value) : null,
                OriginalExternalSource = HybridBenchmarkRepository.BuildExternalRepositoryUrl(x.Snapshot.Quant.BaseQuant)
            })
            .ToList();

        var json = JsonSerializer.Serialize(entries, new JsonSerializerOptions { WriteIndented = true });
        await File.WriteAllTextAsync(path, json, ct);
        AnsiConsole.MarkupLine($"[green]Hybrid map JSON generated:[/] {Markup.Escape(path)}");
        return path;
    }

    private static double ToGBNumber(ulong bytes) => bytes / 1000d / 1000d / 1000d;
    private static double ToGiBNumber(ulong bytes) => bytes / 1024d / 1024d / 1024d;
}