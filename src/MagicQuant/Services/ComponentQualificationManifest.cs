using System.Text.Json;
using System.Text.Json.Serialization;

namespace MagicQuant.Services;

internal sealed record ComponentConfirmationCell(string Context, string Domain);

internal sealed record ComponentQualificationManifest(
    int SchemaVersion,
    string ComponentName,
    string AuthoritativeSourceSha256,
    string QuantizerSha256,
    string EvaluationScopeSha256,
    ComponentFidelityLimits Limits,
    IReadOnlyList<ComponentConfirmationCell> RequiredCells,
    IReadOnlyList<ComponentFidelityAlternative> Alternatives,
    string? SelectedConstructionIdentity,
    QualifiedComponentPayload? SelectedPayload)
{
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web)
    {
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow
    };

    public static ComponentQualificationManifest Read(string json)
    {
        var manifest = JsonSerializer.Deserialize<ComponentQualificationManifest>(json, JsonOptions)
            ?? throw new InvalidDataException("Component qualification manifest is empty.");
        manifest.Validate();
        return manifest;
    }

    public string Write()
    {
        Validate();
        return JsonSerializer.Serialize(this, JsonOptions);
    }

    public static string PayloadIdentity(QualifiedComponentPayload payload) =>
        BenchmarkEvidenceService.HashJson(new
        {
            payload.AuthoritativeSourceSha256,
            Tensors = payload.Tensors.OrderBy(entry => entry.Key, StringComparer.Ordinal).ToArray(),
            payload.TensorOptions
        });

    private void Validate()
    {
        if (SchemaVersion != 1)
            throw new InvalidDataException($"Unsupported component qualification schema '{SchemaVersion}'.");
        if (string.IsNullOrWhiteSpace(ComponentName) || !IsDigest(AuthoritativeSourceSha256)
            || !IsDigest(QuantizerSha256) || !IsDigest(EvaluationScopeSha256) || RequiredCells == null
            || Alternatives == null || Limits == null)
            throw new InvalidDataException("Component qualification is missing provenance or policy.");

        var cells = RequiredCells.Select(cell => (cell.Context, cell.Domain)).ToArray();
        var recomputed = ComponentFidelityQualification.Select(cells, Limits, Alternatives);
        if (!string.Equals(recomputed.Selected, SelectedConstructionIdentity, StringComparison.Ordinal)
            || (SelectedPayload == null) != (SelectedConstructionIdentity == null))
            throw new InvalidDataException("Selected component does not match its confirmation evidence.");
        if (SelectedPayload == null)
            return;

        if (!string.Equals(SelectedPayload.AuthoritativeSourceSha256, AuthoritativeSourceSha256, StringComparison.OrdinalIgnoreCase)
            || SelectedPayload.Tensors == null || SelectedPayload.Tensors.Count == 0
            || SelectedPayload.TensorOptions.ValueKind != JsonValueKind.Object
            || SelectedPayload.Tensors.Any(entry => string.IsNullOrWhiteSpace(entry.Key)
                || entry.Value == null || entry.Value.ByteCount <= 0 || !IsDigest(entry.Value.Sha256)
                || string.IsNullOrWhiteSpace(entry.Value.Scheme) || string.IsNullOrWhiteSpace(entry.Value.Shape)))
            throw new InvalidDataException("Selected component payload is invalid or belongs to another source.");

        var winner = Alternatives.Single(x => x.ConstructionIdentity == SelectedConstructionIdentity);
        if (winner.Confirmation.Any(row => !IsDigest(row.EvidenceIdentity))
            || SelectedPayload.Tensors.Values.Sum(tensor => tensor.ByteCount) != winner.EncodedBytes
            || !string.Equals(PayloadIdentity(SelectedPayload), winner.PayloadIdentity, StringComparison.Ordinal))
            throw new InvalidDataException("Selected component payload disagrees with the measured alternative.");
    }

    private static bool IsDigest(string? value) => value is { Length: 64 } && value.All(Uri.IsHexDigit);
}
