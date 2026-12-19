using System.Text.Json;
using MagicQuant.Commands;
using MagicQuant.Configuration;
using MagicQuant.Models;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class PublicationTests : IDisposable
{
    private readonly string root = Directory.CreateTempSubdirectory("publication-").FullName;
    public void Dispose() => Directory.Delete(root, true);

    internal static SavedRun Example(string label)
    {
        string sha = SelectionArchive.Hash(label);
        var donor = new Donor("Q4_K_M", "example/provider", new string('a', 40), "model-Q4_K_M.gguf", []);
        TensorRecipeEntry[] tensors = [new("blk.0.weight",SelectionArchive.Hash("donor"),"Q4_K","256",144,SelectionArchive.Hash("bytes")),
            new("per_layer_token_embd.weight",sha,"BF16","128",256,SelectionArchive.Hash("table"))];
        string map = TensorInventoryStore.IdentifyRecipe(sha, tensors);
        var choice = new Choice("101:0:0:0:0:0:0:0:0:0", "Q4_K_M", "UD", "Q4_K_M", true, true,
            512, 0.012, 4.1, "observation", map, Reference: "logits-" + label, Donor: donor, Trunk: 144, Component: 256, Mtp: 0,
            Originals: ["per_layer_token_embd.weight"]);
        return new(label, sha, "matrix", "rev", "reference-" + label, 4, ["per_layer_token_embd.weight"], [], [donor],
            [choice,choice with {Key="0:1:0:0:0:0:0:0:0:0",Pure=false,Provider="MQ",Donor=null},
             choice with {Key="0:2:0:0:0:0:0:0:0:0",Pure=false,Provider="MQ",Curated=false,Donor=null}],
             new() { [map] = new(map, sha, sha, tensors) }, null, null, null, null, ComponentNames: ["per_layer_token_embd.weight"]);
    }

    [Fact]
    public async Task End_to_end_cli_preview_is_inert_and_fixtures_are_portable()
    {
        var command = new Publication();
        var files = new List<string>();
        foreach (string label in new[] { "NVFP4", "BF16", "third" })
        {
            var path = Path.Combine(root, label + ".selection.json");
            await SelectionArchive.Save(path, Example(label), default);
            files.Add(path);
        }
        string file = Path.Combine(root, "sample.toml"), output = Path.Combine(root, "preview");
        await command.Run([new() { Name = "runs", Value = string.Join(",", files) }, new() { Name = "plan", Value = file }, new() { Name = "output", Value = output }]);
        var plan = PublicationPlan.Read(file);
        plan.Prefix = "Example-3B";
        plan.Title = "Three synthetic sources";
        plan.Heading = "MagicQuant publication preview";
        plan.Runs[0].FilenameTag = "NVFP4";
        plan.Runs[0].BaseModel = "example/Example-3B-NVFP4";
        plan.Runs[1].BaseModel = plan.Runs[2].BaseModel = "example/Example-3B";
        plan.Runs[0].Anchors["Q4_K_M"] = 0.000000144;
        plan.Runs[1].Provider = "link";
        for (int i = 0; i < 3; i++) plan.Runs[i].Label = Path.GetFileName(files[i]).Split('.')[0];
        plan.Actions[plan.Resolve().Last().Id] = "exclude";
        plan.Save(file);
        string card = Path.Combine(root, "preview.md");
        await command.Run([new() { Name = "plan", Value = file }, new() { Name = "preview-card", Value = card }]);
        Assert.False(Directory.Exists(output));
        Assert.Contains("MagicQuant publication preview", File.ReadAllText(card));
        Assert.Contains("Upstream", File.ReadAllText(card));
        Assert.Equal(5, PublicationPlan.Read(file).Resolve().Count(e => e.Action == "build"));
        if (Environment.GetEnvironmentVariable("MQ_PUBLICATION_FIXTURE_DIR") is string example)
        {
            Directory.CreateDirectory(example);
            foreach (var f in files) File.Copy(f, Path.Combine(example, Path.GetFileName(f)), true);
            File.Copy(card, Path.Combine(example, "preview.md"), true);
            for (int i = 0; i < 3; i++) plan.Runs[i].Snapshot = Path.GetFileName(files[i]);
            plan.Output = "/example/publication";
            plan.Save(Path.Combine(example, "sample.toml"));
        }
    }

    [Fact]
    public async Task Pinned_three_source_plan_survives_replacement_and_reorders()
    {
        var files = new List<string>();
        foreach (string label in new[] { "NVFP4", "BF16", "third" })
        {
            string path = Path.Combine(root, label + ".selection.json");
            await SelectionArchive.Save(path, Example(label), default);
            files.Add(path);
        }
        string file = Path.Combine(root, "release.toml");
        var p = PublicationPlan.Create(files, Path.Combine(root, "output"), root);
        p.Runs[1].Provider = "link";
        var initial = ReleaseNames.Assign(p);
        Assert.Equal(9, initial.Select(e => e.Item.Name).Distinct().Count());
        Assert.Equal(5, initial.Count(e => e.Item.Action == "build"));
        Assert.Single(initial, e => e.Item.Action == "link");
        p.Actions[initial[0].Item.Id] = "exclude";
        p.Save(file);
        await SelectionArchive.Save(files[0], Example("different"), default);
        var loaded = PublicationPlan.Read(file);
        loaded.Runs.Reverse();
        var after = ReleaseNames.Assign(loaded);
        Assert.Equal(initial.Select(x => x.Item.Id).Order(), after.Select(x => x.Item.Id).Order());
        Assert.Equal("exclude", after.Single(e => e.Item.Id == initial[0].Item.Id).Item.Action);
        File.AppendAllText(loaded.Runs[0].Snapshot, " ");
        Assert.Throws<InvalidDataException>(() => loaded.Resolve());
    }

    [Fact]
    public async Task Recipe_roundtrip_links_and_partial_recovery()
    {
        var run = Example("BF16");
        var path = Path.Combine(root, "source.selection.json");
        await SelectionArchive.Save(path, run, default);
        var plan = PublicationPlan.Create([path], Path.Combine(root, "release"), root);
        plan.Runs[0].Provider = "link";
        plan.Runs[0].Default = "recipe";
        plan.Runs[0].FilenameTag = "QAT";
        plan.Actions[run.Rows[1].Id(run.Id)] = "exclude";
        var rows = ReleaseNames.Assign(plan);
        await ReleaseWriter.Write(plan, rows, default);
        string index = Path.Combine(plan.Output, ReleaseWriter.Index);
        var saved = JsonSerializer.Deserialize<ReleaseIndex>(File.ReadAllText(index))!;
        Assert.Equal(2, saved.Items.Length);
        Assert.Equal(run.Rows[0].Donor!.Links, saved.Items.Single(x => x.Action == "link").UpstreamUrls);
        string readme = File.ReadAllText(Path.Combine(plan.Output, "README.md"));
        Assert.Contains("Other finalists you can rebuild", readme);
        Assert.Contains(run.Rows[0].Donor!.Links[0], readme);
        Assert.DoesNotContain(root, readme);
        Assert.DoesNotContain(run.Rows[1].Id(run.Id), readme);
        var id = saved.Items.Single(x => x.Action == "recipe");
        Assert.Contains("-QAT-MQ-A-", id.Name);
        Assert.Contains(id.Name, readme);
        Assert.Equal(id.Name, SelectionArchive.Load(Path.Combine(plan.Output, id.Manifest)).PublicationName);
        await new Publication().Run([new() { Name = "index", Value = index }, new() { Name = "id", Value = id.Id }]);
        string recipe = Path.Combine(plan.Output, id.Manifest);
        File.AppendAllText(recipe, " ");
        await Assert.ThrowsAsync<InvalidDataException>(() => new Publication().Run([new() { Name = "index", Value = index }, new() { Name = "id", Value = id.Id }]));
        Assert.Empty(Directory.GetFiles(plan.Output, "*.gguf"));
    }

    [Fact]
    public async Task Historic_frontier_excludes_native_even_with_misleading_label_and_keeps_partial()
    {
        var file = Path.Combine(root, "frontier.json");
        object Observation(int id) => new
        {
            onUnspacedFrontier = true,
            inCuratedSelection = true,
            observation = new { key = $"{id}:0:0:0:0:0:0:0:0:0", displayName = "LM-BF16", ppl = 5.3 }
        };
        File.WriteAllText(file, JsonSerializer.Serialize(new
        {
            schemaVersion = 1,
            modelId = "model",
            imatrixIdentity = "cal",
            measurements = new[] { Observation(250), Observation(101) }
        }));
        var run = SelectionArchive.Recover(file, "campaign", MagicQuantYamlConfig.CreateDefault(), root);
        var row = Assert.Single(run.Rows);
        Assert.StartsWith("101:", row.Key);
        Assert.Null(row.Kld);
        Assert.Contains("effective recipe", row.Missing);
        string latest = Path.Combine(root, "latest.selection.json");
        await SelectionArchive.Save(latest, run, default);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => SelectionArchive.Save(latest, Example("replacement"), new CancellationToken(true)));
        Assert.Equal(run.Id, SelectionArchive.Load(latest).Id);
    }

    [Fact]
    public void Shared_files_and_approval()
    {
        using var output = new StringWriter();
        var build = new WriteItem("1", "a", "A", "build", 100);
        var totals = WritePreview.Print(root, [build,build,build with {File="b"},build with {Action="link"},
            build with {Action="present"},build with {Action="replace",File="c",Bytes=null}], output);
        Assert.Equal((3, 200L, 1), totals);
        Assert.False(WritePreview.Confirm(false, new StringReader("write"), output, true));
        Assert.False(WritePreview.Confirm(false, new StringReader("back"), output, false));
        Assert.Throws<OperationCanceledException>(() => WritePreview.Confirm(false, new StringReader(""), output, false));
        Assert.True(WritePreview.Confirm(true, TextReader.Null, output, true));
    }
    [Fact]
    public async Task Tags_decorate_only_after_ranking_and_actions_do_not_renumber()
    {
        var paths = new List<string>();
        foreach (var label in new[] { "first", "second" })
        {
            string path = Path.Combine(root, label + ".selection.json");
            var run = Example(label);
            run.Rows[0] = run.Rows[0] with { Provider = "TNG", Label = "TNG-Q4_K_L-preserved" };
            await SelectionArchive.Save(path, run, default);
            paths.Add(path);
        }
        var plan = PublicationPlan.Create(paths, root, root);
        plan.Prefix = "Example";
        plan.Runs[0].Anchors["Q4_K_L"] = 144e-9;
        plan.Runs[1].Provider = "link";
        var original = ReleaseNames.Assign(plan);
        Assert.Equal(new[] { "A", "B", "C", "D" }, original.Where(x => !x.Input.Row.Pure).Select(x => x.Item.Name.Split('-')[2]).Order());
        foreach (var tag in new[] { "NVFP4", "QAD", "MXFP4", "custom_1.0" })
        {
            plan.Runs[0].FilenameTag = tag;
            plan.Runs[1].FilenameTag = "QAT";
            plan.Actions[original[1].Item.Id] = "recipe";
            plan.Actions[original[2].Item.Id] = "build";
            string file = Path.Combine(root, "release.toml");
            plan.Save(file);
            Assert.Contains("filename_tag", File.ReadAllText(file));
            var loaded = PublicationPlan.Read(file);
            loaded.Runs.Reverse();
            var updated = ReleaseNames.Assign(loaded);
            Assert.Contains(updated, x => x.Item.Name == $"Example-{tag}-TNG-P-Q4_K_L.gguf");
            foreach (var old in original)
            {
                var item = updated.Single(x => x.Item.Id == old.Item.Id);
                Assert.Equal(old.Input.Row.Map, item.Input.Row.Map);
                Assert.Equal(old.Item.Band, item.Item.Band);
                Assert.Equal(old.Item.Name, item.Item.Name.Replace($"-{tag}-", "-").Replace("-QAT-", "-"));
                if (item.Item.Action == "link") Assert.Equal(old.Input.Row.Donor!.Links, item.Input.Row.Donor!.Links);
            }
        }
        plan.Runs[0].FilenameTag = "../escape";
        Assert.Throws<InvalidDataException>(() => ReleaseNames.Assign(plan));
        Assert.Equal("AA", ReleaseNames.Letters(27));
    }

    [Fact]
    public async Task Clone_checks_actual_calibration_before_fresh_encoding()
    {
        var file = Path.Combine(root, "fixture.dat");
        await File.WriteAllTextAsync(file, "fixture");
        string expected = SelectionArchive.Hash("fixture");
        Assert.Equal(expected, await ReleaseWriter.ResolveCalibrationAsync(expected, file, expected, default));
        await File.WriteAllTextAsync(file, "different");
        await Assert.ThrowsAsync<InvalidDataException>(() => ReleaseWriter.ResolveCalibrationAsync(expected, file, expected, default));
        Assert.Null(await ReleaseWriter.ResolveCalibrationAsync(null, null, null, default));
    }

    [Fact]
    public async Task Variant_letters_do_not_rank_across_references()
    {
        var files = new List<string>();
        foreach (var label in new[] { "one", "two" })
        {
            var path = Path.Combine(root, label + ".selection.json");
            await SelectionArchive.Save(path, Example(label), default);
            files.Add(path);
        }
        var before = ReleaseNames.Assign(PublicationPlan.Create(files, root, root));
        foreach (var file in files)
        {
            var run = SelectionArchive.Load(file);
            await SelectionArchive.Save(file, run with { Rows = run.Rows.Select(r => r with { Kld = before.Single(e => e.Item.Id == r.Id(run.Id)).Item.Name.Contains("-A-") ? 0.9 : 0.01 }).ToArray() }, default);
        }
        var after = ReleaseNames.Assign(PublicationPlan.Create(files, root, root));
        Assert.Equal(before.Select(e => e.Item.Name), after.Select(e => e.Item.Name));
    }
}
