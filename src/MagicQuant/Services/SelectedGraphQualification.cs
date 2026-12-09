using System.Text.Json;

namespace MagicQuant.Services;

/// <summary>An exact paired route allowed to score an effective recipe without a standalone candidate file.</summary>
internal sealed record SelectedGraphQualification(int SchemaVersion, TensorGraphEvaluationContract Selected,
    TensorGraphEvaluationContract Ordinary)
{
    public static async Task<SelectedGraphQualification> ReadAsync(string path, CancellationToken ct)
    {
        await using var file = File.OpenRead(path);
        var result = await JsonSerializer.DeserializeAsync<SelectedGraphQualification>(file, cancellationToken: ct);
        return result is { SchemaVersion: 1, Selected: not null, Ordinary: not null }
            ? result : throw new InvalidDataException("Unknown selected graph qualification format.");
    }

    public void Verify(TensorInventoryStore store, TensorGraphEvaluationContract actual)
    {
        if (Selected != actual ||
            Ordinary != Selected with
            {
                Route = TensorGraphEvaluationRoute.FreshOrdinary,
                SettingsSha256 = Ordinary.SettingsSha256,
            } ||
            Selected.Route != TensorGraphEvaluationRoute.FreshSelected)
            throw new InvalidDataException("The evaluation does not match its exact paired graph qualification.");

        var ordinary = store.FindEvaluations(Ordinary, intentionalRepeat: false);
        var selected = store.FindEvaluations(Selected, intentionalRepeat: false);
        if (ordinary.Count < 2 || selected.Count < 2 ||
            ordinary.Concat(selected).Select(observation => observation.Trace.TraceSha256).Distinct().Count() != 1)
            throw new InvalidDataException("Selected graph qualification needs repeatable, matching ordinary and selected traces.");
    }
}
