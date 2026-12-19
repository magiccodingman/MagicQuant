using MQ.DB.Models;

namespace MagicQuant.Services;

// Compact projections of proof-bound observations. Kept on the private
// selection, never duplicated into each public recipe.
internal sealed record ChartSample(string Map, string Observation, string Reference, string Corpus,
    string Evaluator, string Contract, long Bytes, double Kld, string Provider, string Family, bool Original)
{
    internal static ChartSample[] Capture(SavedRun run, bool disableOneBit)
    {
        var inputs = run.Rows.Where(r => !SelectionArchive.Native(r.Key) && r.Map != null &&
            r.Observation?.Length == 64 && r.Reference?.Length == 64 && r.Evaluator?.Length == 64 &&
            r.EvaluationContract?.Length == 64 && r.Corpus?.Length == 64 && r.ScoreIssue == null && r.Kld is >= 0 and < double.PositiveInfinity &&
            r.Component >= 0 && r.Bytes > r.Component && run.Recipes.ContainsKey(r.Map))
            .Select(r => new ReleaseInput(new(),run,r,r.Id(run.Id),"recipe",null)).ToList();
        var bands = PublicationBands.Classify(inputs, []);
        var samples = new List<ChartSample>();
        foreach (var x in inputs)
        {
            var r = x.Row;
            bool builtin = PublicationBands.Builtin(x);
            bool original = r.Pure || builtin;
            var band = bands[x.Id];
            var family = PublicationBands.Conventional(x) ?? band.Band;
            if (disableOneBit && (OneBitSearch.Named(family) || FrontierChart.Panel(family) == "1-bit" ||
                run.Recipes[r.Map!].Entries.Any(t => OneBitSearch.IsFormat(t.Type)))) continue;
            samples.Add(new(r.Map!, r.Observation!, r.Reference!, r.Corpus!, r.Evaluator!, r.EvaluationContract!,
                SizeChoice.Bytes(r, ArtifactSizeDisplay.IsEngramComponent(run.ComponentNames ?? []) ? "main" : "total")!.Value, r.Kld!.Value, builtin ? "llama.cpp" :
                r.Pure ? r.Provider : "MagicQuant", family, original));
        }
        Console.WriteLine($"Chart observations {samples.Count}/{run.Rows.Length}. Incomplete evidence {run.Rows.Length - inputs.Count}, one-bit exclusions {inputs.Count - samples.Count}.");
        return samples.ToArray();
    }
}
