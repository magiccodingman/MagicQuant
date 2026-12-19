using System.Text.Json;
using MagicQuant.Commands;
using MagicQuant.Models;
using MagicQuant.Services;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class PublicationIntegrityTests : IDisposable
{
    readonly string root = Directory.CreateTempSubdirectory("integrity-").FullName;
    public void Dispose() => Directory.Delete(root, true);

    async Task<PublicationPlan> Plan(params SavedRun[] runs)
    {
        var files = new List<string>();
        foreach (var run in runs)
        {
            var path = Path.Combine(root, run.Id + ".json");
            await SelectionArchive.Save(path, run, default);
            files.Add(path);
        }
        return PublicationPlan.Create(files, Path.Combine(root, "out"), root);
    }

    [Fact]
    public async Task Cancellation_and_contention_preserve_every_prior_digest_and_exclusion_is_explicit()
    {
        var run = PublicationTests.Example("first");
        var plan = await Plan(run);
        plan.Runs[0].Default = plan.Runs[0].Provider = "recipe";
        await ReleaseWriter.Write(plan, ReleaseNames.Assign(plan), default);
        string dir = plan.Output;
        string path = Path.Combine(dir, ReleaseWriter.Index);
        string prior = File.ReadAllText(path);
        var index = JsonSerializer.Deserialize<ReleaseIndex>(prior)!;
        string other = Path.Combine(dir,"private.txt");
        File.WriteAllText(other,"unrelated");
        plan.Prefix = "New";
        plan.Actions[index.Items[0].Id] = "exclude";
        using var cancel = new CancellationTokenSource();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            ReleaseWriter.Write(plan, ReleaseNames.Assign(plan), cancel.Token, cancel.Cancel));
        using (ReleaseWriter.WriterLock(dir))
            await Assert.ThrowsAsync<IOException>(() => ReleaseWriter.Write(plan, ReleaseNames.Assign(plan), default));
        Assert.Equal(prior,File.ReadAllText(path));
        Assert.Equal(index.CardSha256, SelectionArchive.Digest(Path.Combine(dir,"README.md")));
        foreach (var row in index.Items) Assert.Equal(row.Sha256,SelectionArchive.Digest(Path.Combine(dir,row.Manifest)));
        await ReleaseWriter.Write(plan, ReleaseNames.Assign(plan), default);
        var next = JsonSerializer.Deserialize<ReleaseIndex>(File.ReadAllText(path))!;
        Assert.Equal(2,next.Items.Length);
        Assert.DoesNotContain(next.Distribution!, x => x.Contains(index.Items[0].Id));
        Assert.All(next.Items,x => Assert.Contains(x.Manifest,next.Distribution!));
        Assert.Equal(next.CardSha256,SelectionArchive.Digest(Path.Combine(dir,next.Card!)));
        Assert.Equal("unrelated",File.ReadAllText(other));
        Assert.DoesNotContain("private.txt",next.Distribution!);
    }

    [Fact]
    public void Clone_refuses_collateral_files_without_cleaning()
    {
        string nested = Directory.CreateDirectory(Path.Combine(root,"docs")).FullName;
        string file = Path.Combine(nested,"owner.txt");
        File.WriteAllText(file,"keep");
        Assert.Throws<IOException>(() => CloneRepositoryQuants.CheckDestination(root,["x.gguf"],true));
        Assert.Equal("keep",File.ReadAllText(file));
        Assert.Throws<InvalidDataException>(() => CloneRepositoryQuants.CheckDestination(root,["../x.gguf"],true));
        CloneRepositoryQuants.CheckDestination(Path.Combine(root,"new"),["x.gguf"],false);
    }

    [Fact]
    public void Back_preserves_identity_and_totals_after_reordering()
    {
        var rows = Enumerable.Range(0,4).Select(n => new FinalSelectionRow
        {
            Enabled = n >= 2, Snapshot = new BenchmarkSnapshotRecord { NormalizedRecipeIdentity = $"map-{n}" }
        }).ToArray();
        var edits = WritePreview.Enabled(rows);
        var next = rows.Reverse().Select(r => new FinalSelectionRow
            { Snapshot = r.Snapshot, Enabled = edits.Contains(r.Snapshot.CandidateIdentity) }).ToArray();
        next[0].Enabled = false;
        Assert.Single(WritePreview.Enabled(next));
        Assert.Equal((1,123L,0),WritePreview.Print(root, next.Select(r =>
            new WriteItem("id",r.Snapshot.CandidateIdentity,"source",r.Enabled?"build":"excluded",123)), TextWriter.Null));
    }

    [Fact]
    public async Task Sharing_preserves_both_cohorts_and_respects_tags_headers_and_maps()
    {
        var a = PublicationTests.Example("a");
        a = a with { Rows = [a.Rows[1] with { HeaderState = "none" }] };
        var b = a with { Campaign = "b", Rows = [a.Rows[0] with { Reference = "other" }] };
        var plan = await Plan(a,b);
        Assert.Equal(2,ReleaseNames.Assign(plan).Select(x=>x.Item.Name).Distinct().Count());
        plan.ShareEquivalentBuilds = true;
        var shared = ReleaseNames.Assign(plan);
        Assert.Equal(2,shared.Select(x=>x.Input.Row.Reference).Distinct().Count());
        Assert.Single(shared.Select(x=>x.Item.Name).Distinct());
        plan.Runs[1].FilenameTag = "QAT";
        Assert.Empty(ReleaseNames.Equivalent(ReleaseNames.Assign(plan)));
        var alternate = shared[1].Input;
        foreach (var row in new[]{alternate.Row with { Header = "different" }, alternate.Row with { Map = "different" },
            alternate.Row with { HeaderState = "unknown" }})
            Assert.Empty(ReleaseNames.Equivalent([shared[0],shared[1] with { Input = alternate with { Row = row } }]));
    }

    [Theory]
    [InlineData("BF16")]
    [InlineData("MXFP4")]
    [InlineData("NVFP4")]
    public void Retention_uses_original_payload_not_nominal_type(string type)
    {
        var entry = new TensorRecipeEntry("a","source",type,"128",64,"payload");
        var omitted = entry with { TensorName = "mtp" };
        var source = new[]{entry,omitted}.ToDictionary(e=>e.TensorName);
        var frozen = new HashSet<string>{"mtp"};
        Assert.Equal(1,IncrementalSearch.RetainedOriginals([entry,omitted],source,frozen));
        Assert.Equal(0,IncrementalSearch.RetainedOriginals([entry with { PayloadSha256 = "other" },omitted],source,frozen));
    }

    [Fact]
    public void Inactivity_requires_reviewed_source_and_evaluator()
    {
        const string source = "6e5a3a7fe8900b49380ae36909ce78b926aa0a3b74d320f2504f591949b97d7e";
        const string evaluator = "52df391f36d90104097067bdbdb3a5531fc3059a254d1b6ff822fcd7697ee71b";
        string[] names = ["blk.39.a","blk.40.a"];
        Assert.Null(SelectionArchive.ComponentMask(source,"other",names));
        Assert.Null(SelectionArchive.ComponentMask("other",evaluator,names));
        Assert.Equal(["blk.40.a"],SelectionArchive.ComponentMask(source,evaluator,names)!);
    }
    [Fact]
    public void Provider_shard_and_definition_ambiguity_do_not_create_links()
    {
        var files = SelectionArchive.SplitFiles("model-00001-of-00003.gguf");
        var donor = new Donor("example","test/repo",new string('a',40),files[0],files);
        Assert.Equal(3,donor.Links.Length);
        Assert.Empty((donor with { Shards = files[..2] }).Links);
        Assert.Empty((donor with { Shards = files.Reverse().ToArray() }).Links);
        Assert.Empty((donor with { Revision = null }).Links);
    }

    [Fact]
    public void Archived_coordinate_requires_matching_model_and_matrix()
    {
        using var db = new Microsoft.Data.Sqlite.SqliteConnection("Pooling=False;Data Source=" +
            Path.Combine(root,"MagicQuant_SQLite.db"));
        db.Open();
        using var cmd = db.CreateCommand();
        cmd.CommandText = """
            CREATE TABLE AiBenchmarks(EvidenceIdentityHash, AiModelHashId, TensorComboId, ImatrixDefinitionId);
            CREATE TABLE AiModelHashes(Id,UniqueHash);
            CREATE TABLE ImatrixDefinitions(Id,IdentityHash);
            CREATE TABLE TensorCombos(Id,BaseQuant,Embeddings,LmHead,AttnQ,AttnKV,AttnOutput,FfnUpGate,FfnDown,MoeExperts,MoeRouter);
            INSERT INTO AiBenchmarks VALUES('observation',1,2,3);
            INSERT INTO AiModelHashes VALUES(1,'model');
            INSERT INTO TensorCombos VALUES(2,101,0,0,0,0,0,0,0,0,0);
            INSERT INTO ImatrixDefinitions VALUES(3,'matrix');
            """;
        cmd.ExecuteNonQuery();
        Assert.Single(PublicationEvidence.Coordinates(root,"model","matrix")["observation"]);
        Assert.Empty(PublicationEvidence.Coordinates(root,"other","matrix")["observation"]);
        Assert.Empty(PublicationEvidence.Coordinates(root,"model","other")["observation"]);
    }

    [Fact]
    public void Contrast_requires_same_reference_and_evaluator_and_compatible_projection()
    {
        var hash = SelectionArchive.Hash("reference");
        var e = new BenchmarkEvidenceManifest
        {
            EvaluatorHash = hash, NativeSourceSha256 = hash, RecipeHash = hash, ExecutionPolicyHash = hash,
            CompareLogits = true, SelectedGraph = new(hash,hash,Guid.NewGuid(),512),
            Domains = new() { ["general"] = new() { ReferenceDefinitionHash = hash, ReferenceLogitsSha256 = hash, CorpusSha256 = hash } }
        };
        e.IdentityHash = BenchmarkEvidenceService.ComputeIdentityHash(e);
        var result = new BenchmarkResult { Evidence = e, ModelSizeBytes = 512,
            Perplexity = new() { ["general"] = new() { Kld = .02, Ppl = 5 } } };
        var proof = new PublicationEvidence(result, root, null);
        var row = PublicationTests.Example("model").Rows[0] with { Observation = e.IdentityHash, Kld = .02, Ppl = 5 };
        Assert.Equal(.02, proof.Bind(row,hash,false,hash).Kld);
        Assert.Null(proof.Bind(row with { Ppl = 3 },hash,false,hash).Kld);
        Assert.Null(proof.Bind(row with { Bytes = 500 },hash,false,hash).Kld);
        Assert.Null(proof.Bind(row,hash,false,"other").Kld);
        e.Domains["general"].CorpusSha256 = SelectionArchive.Hash("changed");
        Assert.Null(proof.Bind(row,hash,false,hash).Kld);
        e.Domains["general"].CorpusSha256 = hash;
        e.Domains["general"].ReferenceLogitsSha256 = SelectionArchive.Hash("changed");
        Assert.Null(proof.Bind(row,hash,false,hash).Kld);
    }
}
