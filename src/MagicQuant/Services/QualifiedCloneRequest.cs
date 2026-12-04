using MagicQuant.Models;

namespace MagicQuant.Services;

internal static class QualifiedCloneRequest
{
    internal static ComponentQualificationManifest? Read(MagicQuantCloneArtifact artifact)
    {
        if (artifact.ComponentQualification is not { } raw)
            return null;

        var qualification = ComponentQualificationManifest.Read(raw.GetRawText());
        var payload = qualification.SelectedPayload
            ?? throw new InvalidDataException($"Clone artifact '{artifact.FileName}' lacks a confirmed component payload.");
        foreach (var (name, tensor) in payload.Tensors)
        {
            if (!artifact.TensorTypes.TryGetValue(name, out var scheme) ||
                !string.Equals(scheme, tensor.Scheme, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"Clone artifact '{artifact.FileName}' has a conflicting type for qualified tensor '{name}'.");
        }

        return qualification;
    }

    internal static string Identity(ComponentQualificationManifest qualification) =>
        ComponentQualificationManifest.PayloadIdentity(qualification.SelectedPayload!);

    internal static string Bind(string recipeHash, ComponentQualificationManifest? qualification) =>
        qualification == null ? recipeHash : BenchmarkEvidenceService.HashJson(new
        {
            Recipe = recipeHash,
            Component = Identity(qualification)
        });
}
