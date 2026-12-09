using System.Text.Json;
using System.Text.Json.Nodes;
using MagicQuant.Models;
using Spectre.Console;

namespace MagicQuant.Services;

public sealed class RepositoryCloneManifestService
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true
    };

    internal static void WriteMeasuredResourceFootprint(JsonObject artifact, CloneArtifactBuildRecord? record)
    {
        const string propertyName = "resourceFootprint";
        foreach (string previousKey in artifact.Select(property => property.Key).Where(key =>
                     string.Equals(key, propertyName, StringComparison.OrdinalIgnoreCase)).ToArray())
            artifact.Remove(previousKey);

        if (record?.ResourceFootprint is not { } footprint)
            return;

        artifact[propertyName] = JsonSerializer.SerializeToNode(new
        {
            SchemaVersion = 1,
            record.ResourceObjectiveIdentity,
            record.ArtifactSha256,
            record.EvidenceIdentityHash,
            footprint.SerializedBytes,
            footprint.ExcludedComponentBytes,
            footprint.OptimizationBytes,
            footprint.NonComponentTensorPayloadBytes,
            footprint.SerializedOverheadBytes
        });
    }

    internal static void VerifySourcePreservation(
        SourceTensorPreservation policy, string sourceSha256, IReadOnlyCollection<string> configuredNames)
    {
        if (policy.AuthoritativeSourceSha256 is not { Length: 64 } digest || !digest.All(Uri.IsHexDigit) ||
            policy.ExactNames is not { Count: > 0 } || policy.ExactNames.Any(string.IsNullOrWhiteSpace) ||
            policy.ExactNames.Distinct(StringComparer.Ordinal).Count() != policy.ExactNames.Count)
            throw new InvalidDataException("Clone manifest contains an invalid source preservation policy.");
        if (policy.ExactComponentNames is { } component &&
            (component.Count == 0 || component.Any(string.IsNullOrWhiteSpace) ||
             component.Distinct(StringComparer.Ordinal).Count() != component.Count ||
             !component.All(name => policy.ExactNames.Contains(name, StringComparer.Ordinal))))
            throw new InvalidDataException("Clone manifest component must be a nonempty subset of its protected tensor names.");
        if (!string.Equals(digest, sourceSha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("The clone source differs from the authoritative source preservation checkpoint.");
        if (!configuredNames.ToHashSet(StringComparer.Ordinal).SetEquals(policy.ExactNames))
            throw new InvalidDataException("Clone requires the manifest's exact source.freeze_tensor_names policy.");
    }

    private readonly HuggingFaceBaselineService _huggingFace;

    public RepositoryCloneManifestService(HuggingFaceBaselineService huggingFace)
    {
        _huggingFace = huggingFace;
    }

    public async Task<(MagicQuantCloneManifest Manifest, string LocalPath, string SourceDescription)> ResolveAsync(
        string? sourceRepo,
        string? sourceJson,
        string modelMagicQuantDirectory,
        CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        if (string.IsNullOrWhiteSpace(sourceRepo) && string.IsNullOrWhiteSpace(sourceJson))
            throw new InvalidOperationException("Clone mode requires --source-repo <hf/repo> or --source-json <path-or-url>.");

        string cloneDir = Path.Combine(modelMagicQuantDirectory, "CloneSource");
        Directory.CreateDirectory(cloneDir);

        string localPath;
        string sourceDescription;

        if (!string.IsNullOrWhiteSpace(sourceRepo))
        {
            string repo = sourceRepo.Trim();
            sourceDescription = repo;
            localPath = await DownloadRequiredCloneManifestFromRepoAsync(repo, cloneDir, ct);
        }
        else
        {
            string raw = sourceJson!.Trim();

            if (raw.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ||
                raw.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
            {
                localPath = Path.Combine(MagicQuantManifestPathService.EnsureManifestDirectory(cloneDir), MagicQuantManifestPathService.CloneConfigsFileName);
                sourceDescription = raw;

                using var http = new HttpClient();
                var json = await http.GetStringAsync(raw, ct);
                await File.WriteAllTextAsync(localPath, json, ct);
            }
            else
            {
                string resolved = Path.GetFullPath(raw);
                sourceDescription = resolved;

                if (!File.Exists(resolved))
                    throw new FileNotFoundException($"Clone JSON file does not exist: {resolved}");

                string copied = Path.Combine(MagicQuantManifestPathService.EnsureManifestDirectory(cloneDir), MagicQuantManifestPathService.CloneConfigsFileName);
                File.Copy(resolved, copied, overwrite: true);
                localPath = copied;
            }
        }

        var manifest = JsonSerializer.Deserialize<MagicQuantCloneManifest>(
            await File.ReadAllTextAsync(localPath, ct),
            JsonOptions);

        if (manifest == null)
            throw new InvalidOperationException($"Clone manifest could not be parsed: {localPath}");

        ValidateManifest(manifest, localPath);

        AnsiConsole.MarkupLine($"[green]Clone manifest loaded:[/] {Markup.Escape(localPath)} artifacts={manifest.Artifacts.Count:N0}");
        return (manifest, localPath, sourceDescription);
    }

    private async Task<string> DownloadRequiredCloneManifestFromRepoAsync(string repoId, string cloneDir, CancellationToken ct)
    {
        string manifestDir = MagicQuantManifestPathService.EnsureManifestDirectory(cloneDir);
        string localPath = Path.Combine(manifestDir, MagicQuantManifestPathService.CloneConfigsFileName);

        var candidates = new[]
        {
            MagicQuantManifestPathService.RelativeManifestPath(MagicQuantManifestPathService.CloneConfigsFileName),
            MagicQuantManifestPathService.CloneConfigsFileName
        };

        var errors = new List<string>();
        foreach (var candidate in candidates)
        {
            try
            {
                await _huggingFace.DownloadRepositoryFileAsync(
                    repoId: repoId,
                    fileName: candidate,
                    destinationPath: localPath,
                    forceRedownload: true,
                    ct: ct);

                AnsiConsole.MarkupLine($"[green]Downloaded clone manifest:[/] {Markup.Escape(repoId)}/{Markup.Escape(candidate)}");
                return localPath;
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                errors.Add($"{candidate}: {ex.Message}");
            }
        }

        throw new InvalidOperationException(
            $"Could not download clone manifest from Hugging Face repo '{repoId}'. Tried new manifest folder path and legacy root path." +
            Environment.NewLine + string.Join(Environment.NewLine, errors.Select(x => "- " + x)));
    }

    private static void ValidateManifest(MagicQuantCloneManifest manifest, string localPath)
    {
        if (manifest.SchemaVersion <= 0)
            throw new InvalidOperationException($"Clone manifest has invalid schemaVersion in {localPath}.");

        if (manifest.Artifacts.Count == 0)
            throw new InvalidOperationException($"Clone manifest contains zero artifacts: {localPath}");

        var duplicateFiles = manifest.Artifacts
            .Where(x => !string.IsNullOrWhiteSpace(x.FileName))
            .GroupBy(x => x.FileName, StringComparer.OrdinalIgnoreCase)
            .Where(g => g.Count() > 1)
            .Select(g => g.Key)
            .ToList();

        if (duplicateFiles.Count > 0)
            throw new InvalidOperationException($"Clone manifest contains duplicate file names: {string.Join(", ", duplicateFiles)}");

        foreach (var artifact in manifest.Artifacts)
        {
            if (string.IsNullOrWhiteSpace(artifact.FileName))
                throw new InvalidOperationException("Clone manifest artifact is missing fileName.");

            PathSafety.ValidateFolderName(artifact.FileName, "Clone artifact fileName");

            if (!artifact.FileName.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException($"Clone manifest artifact fileName must end with .gguf: {artifact.FileName}");

            _ = QualifiedCloneRequest.Read(artifact);

            if (artifact.TensorTypes.Count == 0)
                throw new InvalidOperationException($"Clone manifest artifact '{artifact.FileName}' has no tensorTypes map.");
        }
    }
}
