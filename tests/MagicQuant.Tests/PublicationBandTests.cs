using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class PublicationBandTests
{
    private static ReleaseInput Sample(string id, string profile, string type, int size, string family,
        string provider = "TNG", string shape = "16,16", string action = "build")
    {
        var source = PublicationTests.Example(id);
        var row = source.Rows[0];
        var recipe = source.Recipes[row.Map!];
        TensorRecipeEntry[] entries = [
            recipe.Entries[0] with { Shape = shape, Length = size, Type = type },
            recipe.Entries[1] with { Length = 40000000000L },
            recipe.Entries[1] with { TensorName = "blk.40.mtp", Length = 1000000000 }
        ];
        string key = TensorInventoryStore.IdentifyRecipe(recipe.DirectorySha256, entries);
        row = row with
        {
            Provider = provider,
            Family = family,
            Label = provider + "-Model-" + family +
            (profile == "NVFP4" ? "-preserved" : ""),
            Trunk = size,
            Component = entries[1].Length,
            Mtp = entries[2].Length,
            Map = key,
            Bytes = 41000000256L + size
        };
        source = source with
        {
            SourceProfile = profile,
            MtpNames = ["blk.40.mtp"],
            Rows = [row],
            Recipes = new() { [key] = recipe with { Sha256 = key, Entries = entries } }
        };
        return new(new RunPolicy(), source, row, row.Id(source.Id), action, null);
    }

    [Theory]
    [InlineData("Any-35B-A3B","build")]
    [InlineData("A.2-MQ-Q8_0-32B","recipe")]
    [InlineData("Model-NVFP4","link")]
    public void Short_labels_are_independent_of_the_model_prefix(string prefix, string action)
    {
        var x = Sample("bf", "BF16", "Q4_K", 144, "Q4_K_M", "UD", action: action);
        x.Policy.FilenameTag = "QAT";
        var entry = Assert.Single(ReleaseNames.Assign(prefix, [x], []));
        Assert.Equal("QAT-UD-Q4_K_M",entry.ShortName);
        var card = ReleaseCard.Render(new PublicationPlan { Prefix = prefix }, [entry]);
        Assert.Contains(action == "recipe" ? "| QAT-UD-Q4_K_M " : "| [QAT-UD-Q4_K_M](",card);
        Assert.DoesNotContain("| " + prefix + "-",card);
    }

    [Fact]
    public void Preview_and_built_card_use_the_same_hosted_download_and_pinned_provider_shards()
    {
        var local = Sample("nv","NVFP4","NVFP4",145,"Q8_K_L");
        local.Policy.FilenameTag = "NVFP4";
        var external = Sample("bf","BF16","Q4_K",144,"Q4_K_M","UD",action:"link");
        var donor = external.Row.Donor! with { File="model-00001-of-00002.gguf",
            Shards=["model-00001-of-00002.gguf","model-00002-of-00002.gguf"] };
        external = external with { Row=external.Row with { Donor=donor } };
        var plan = new PublicationPlan { Prefix="Example",Repository="owner/models" };
        var rows = ReleaseNames.Assign(plan.Prefix,[local,external],[]);
        Assert.Equal(2,donor.Links.Length);
        foreach (long? size in new long?[] { null, 512 })
        {
            var card = ReleaseCard.Render(plan,[rows[0] with { Item=rows[0].Item with { BuiltBytes=size } },rows[1]]);
            Assert.Contains($"[{rows[0].ShortName}](https://huggingface.co/owner/models/resolve/main/{rows[0].Item.Name}?download=true)",card);
            Assert.Contains($"[UD-Q4_K_M 1/2]({donor.Links[0]}?download=true)",card);
            Assert.Contains($"[2/2]({donor.Links[1]}?download=true)",card);
            Assert.DoesNotContain(rows[1].Item.Name,card);
        }
    }

    [Fact]
    public void Compact_card_retains_source_metadata_and_full_download_targets()
    {
        var x = Sample("nv", "NVFP4", "NVFP4", 145, "Q8_K_L");
        x = x with { Run = x.Run with { CardTitle="Model OS", CardTags=["gguf","example"], CardLicense="apache-2.0" } };
        x.Policy.FilenameTag = "NVFP4";
        var plan = new PublicationPlan { Prefix="Model-35B-A3B", DisplayPrefix="A3B" };
        var e = ReleaseNames.Assign(plan.Prefix,[x],[]).Single();
        string card = ReleaseCard.Render(plan,[e with { Item=e.Item with { BuiltBytes=512 } }]);
        Assert.Contains("# MagicQuant Hybrids - Model OS",card);
        foreach (var section in new[] { "Support MagicQuant", "## Final survivors", "## Rebuild these quantization recipes",
            "Provider credits", "Warning - Is MagicQuant Better?", "Re-Uploading External Provider Baselines", "## Release metadata" })
            Assert.Contains(section,card);
        Assert.Contains("license: apache-2.0",card);
        Assert.Contains("  - example",card);
        Assert.Contains($"[A3B-NVFP4-TNG-P-{e.Item.Band}](./../../resolve/main/{e.Item.Name}?download=true)",card);
        Assert.DoesNotContain("Scored formats |",card);
        Assert.DoesNotContain("Source / KLD",card);
        Assert.DoesNotContain("Recipe and provider |",card);
    }

    [Fact]
    public void Matching_local_anchor_beats_configured_and_donor_without_relabelling_the_link()
    {
        var bf = Sample("bf", "BF16", "Q4_K", 144, "Q4_K_M", "UD", action: "link");
        var nv = Sample("nv", "NVFP4", "NVFP4", 145, "Q8_K_L");
        nv.Policy.FilenameTag = "NVFP4";
        var rows = ReleaseNames.Assign("Example", [nv, bf], [new("Q8_0", 145e-9)]);
        Assert.Equal("Example-NVFP4-TNG-P-Q4_K_M.gguf", rows[0].Item.Name);
        Assert.Equal("Q8_K_L", rows[0].Input.Row.Family);
        Assert.Equal(["NVFP4"], rows[0].Item.ScoredEncodings!);
        Assert.Contains("matching BF16", rows[0].Item.Explanation);
        Assert.Equal(bf.Row.Donor!.Links, rows[1].Item.UpstreamUrls);
        var card = ReleaseCard.Render(new(), rows);
        Assert.Contains("Q8_K_L", card);
        Assert.Contains("NVFP4", card);
        Assert.Contains(bf.Row.Donor.Links[0], card);
        Assert.Contains("unknown", card);
    }

    [Fact]
    public void Combined_reference_note_uses_campaign_metadata_and_only_claims_verified_common_tests()
    {
        var bf = Sample("bf", "BF16", "Q4_K", 144, "Q4_K_M", action: "recipe");
        var nv = Sample("nv", "NVFP4", "NVFP4", 145, "Q8_K_L");
        nv.Policy.Label = "NVIDIA";
        nv.Policy.FilenameTag = "NVFP4";
        nv.Policy.BaseModel = "nvidia/Model-NVFP4";
        bf.Policy.Label = "Original";
        bf.Policy.BaseModel = "Qwen/Model";
        ReleaseInput Measured(ReleaseInput x, string? corpus) => x with
        {
            Row = x.Row with { Kld = .01, Corpus = corpus, Evaluator = new string('a',64) }
        };
        string Card(params ReleaseInput[] inputs) => ReleaseCard.Render(new(), ReleaseNames.Assign("Example", inputs.ToList(), []));
        var corpus = new string('b',64);
        var card = Card(Measured(nv, corpus), Measured(bf, corpus));
        Assert.Contains("**NVIDIA** (filename tag `NVFP4`) → `nvidia/Model-NVFP4`", card);
        Assert.Contains("**Original** (no added filename tag) → `Qwen/Model`", card);
        Assert.Equal(2, card.Split("KLD<sup>*</sup>").Length-1);
        Assert.Contains("same evaluation corpus and evaluator", card);
        Assert.DoesNotContain("same evaluation corpus", Card(Measured(nv, corpus), Measured(bf,null)));
        Assert.DoesNotContain("same evaluation corpus", Card(Measured(nv, corpus), Measured(bf,new string('c',64))));
        Assert.DoesNotContain("<sup>*</sup>", Card(nv));
    }

    [Theory]
    [InlineData(112, "Q4")]
    [InlineData(144, "Q5")]
    [InlineData(176, "Q6")]
    [InlineData(272, "Mixed")]
    public void Bpw_uses_only_scored_shapes_and_never_guesses_an_iq_codec(int size, string band)
    {
        var item = Sample("x", "BF16", "Q4_K", size, "Q5_K_M");
        item = item with { Row = item.Row with { Pure = false, Provider = "MQ" } };
        var unrelated = Sample("bad", "BF16", "Q6_K", size, "Q6_K", shape: "256,2");
        var result = ReleaseNames.Assign("Test", [item, unrelated], [new("IQ3_S", size / 1e9)]);
        Assert.Equal(band, result[0].Item.Band);
        Assert.Contains("scored bits/weight", result[0].Item.Explanation);
    }

    [Fact]
    public void Native_profile_and_ordinary_approval_agree_without_reopening_snapshot()
    {
        var nv = Sample("nv", "NVFP4", "NVFP4", 150, "Q8_K_L");
        var item = ReleaseNames.Assign("Model", [nv], []).Single().Item;
        Assert.Equal("Q4", item.Band);
        var hybrid = Sample("bf", "BF16", "Q4_K", 150, "Q8_0");
        hybrid = hybrid with { Row = hybrid.Row with { Pure = false, Provider = "MQ" } };
        Assert.All(ReleaseNames.Assign("Model", [nv, hybrid], []), r => Assert.Equal("Q4", r.Item.Band));
        Assert.Equal(item.Name, ReleaseNames.ForApproval(nv.Run, "Model")[nv.Row.Key].FileName);
        var iq = Sample("iq", "BF16", "IQ3_S", 108, "IQ3_S");
        Assert.Equal("IQ3_S", ReleaseNames.Assign("Model", [iq], []).Single().Item.Band);
        var invalid = Sample("bad", "NVFP4", "NVFP4", 144, "Q8_K_L", shape: "invalid");
        Assert.Equal("Mixed", ReleaseNames.Assign("Model", [invalid], []).Single().Item.Band);
    }

    [Fact]
    public void Same_distance_prefers_smaller_anchor_and_shards_preserve_real_paths()
    {
        var x = Sample("one", "NVFP4", "NVFP4", 144, "Q8_K_L");
        var item = ReleaseNames.Assign("Test", [x], [new("Q5_K_M", 160e-9), new("Q4_K_M", 128e-9)]).Single().Item;
        Assert.Equal("Q4_K_M", item.Band);
        string first = "dir with spaces/Model-Q4_K_M-00001-of-00002.gguf";
        var donor = x.Row.Donor! with { File = first, Shards = SelectionArchive.SplitFiles(first) };
        Assert.Equal(2, donor.Links.Length);
        Assert.EndsWith("dir%20with%20spaces/Model-Q4_K_M-00002-of-00002.gguf", donor.Links[1]);
    }
    [Fact]
    public async Task Frontmatter_uses_only_contributing_runs_and_carries_over_campaign_yaml()
    {
        var root = Directory.CreateTempSubdirectory("publication-base-").FullName;
        try
        {
            var ids = new[] { "Qwen/Qwen4-35B-A3B", "nvidia/Qwen4-35B-A3B-NVFP4" };
            var paths = new List<string>();
            foreach (var label in new[] { "first", "second", "third" })
            {
                var file = Path.Combine(root, label + ".selection.json");
                await SelectionArchive.Save(file, PublicationTests.Example(label) with
                {
                    BaseModels = SelectionArchive.BaseModelIds(label == "second" ? ids[1] : ids[0])
                }, default);
                paths.Add(file);
            }
            var plan = PublicationPlan.Create(paths, Path.Combine(root, "out"), root);
            foreach (var r in plan.Runs) r.Provider = r.Default = "recipe";
            var toml = Path.Combine(root, "release.toml");
            plan.Save(toml);
            plan = PublicationPlan.Read(toml);
            var rows = ReleaseNames.Assign(plan);
            await ReleaseWriter.Write(plan, rows, default);
            var card = File.ReadAllText(Path.Combine(plan.Output, "README.md")).ReplaceLineEndings("\n");
            Assert.StartsWith("---\nbase_model:\n  - " + ids[0] + "\n  - " + ids[1] + "\n---\n", card);
            var parsed = new YamlDotNet.Serialization.DeserializerBuilder().Build()
                .Deserialize<Dictionary<string, string[]>>(card.Split("---\n")[1]);
            Assert.Equal(ids, parsed["base_model"]);
            Assert.Equal([ids[0]], SelectionArchive.Load(Path.Combine(plan.Output, System.Text.Json.JsonSerializer.Deserialize<ReleaseIndex>(File.ReadAllBytes(Path.Combine(plan.Output, ReleaseWriter.Index)))!.Items[0].Manifest)).BaseModels!);
            foreach (var row in rows.Where(r => r.Input.Policy == plan.Runs[1])) plan.Actions[row.Item.Id] = "exclude";
            Assert.DoesNotContain(ids[1], ReleaseCard.Render(plan, ReleaseNames.Assign(plan)));
            Assert.Equal(ids, SelectionArchive.BaseModelIds(new List<object> { ids[0], ids[1], ids[0] }));
            plan.Runs[0].BaseModel = "bad/name\nlicense: injected";
            Assert.Throws<InvalidDataException>(() => ReleaseNames.Assign(plan));
        }
        finally { Directory.Delete(root, true); }
    }
}
