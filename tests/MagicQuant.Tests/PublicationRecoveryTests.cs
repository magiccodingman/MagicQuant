using MagicQuant.Configuration;
using MagicQuant.Services;
using MQ.DB.Models;
using Xunit;
using System.Text.Json;

namespace MagicQuant.Tests;

public sealed class PublicationRecoveryTests
{
    [Fact]
    public async Task Real_schema_metadata_only_recovers_measured_graph_and_stage()
    {
        string root = Directory.CreateTempSubdirectory("frontier-").FullName;
        try
        {
            string bench = Path.Combine(root, "Benchmarks", "model-EX-Q4_K_M");
            Directory.CreateDirectory(bench);
            string database = Path.Combine(root, "tensor-inventory.sqlite");
            var store = new TensorInventoryStore(database, pooling: false);
            string source = SelectionArchive.Hash("native"), donor = SelectionArchive.Hash("donor");
            string nativePayload = SelectionArchive.Hash("payload");
            IndexedTensorSource Index(string sha, string type, long bytes) => new(Path.Combine(root, sha + ".gguf"),
                2048, DateTime.UnixEpoch, sha, SelectionArchive.Hash("directory" + sha),
                [new("blk.0.weight", type, "256", 64, bytes, sha), new("table", "BF16", "128", 1024, 256, nativePayload)]);
            store.RegisterSource(Index(source, "BF16", 512), "fixture");
            store.RegisterSource(Index(donor, "Q4_K", 144), "fixture");
            var recipe = store.ComposeRecipe(source, new Dictionary<string, string> { { "blk.0.weight", donor } }, new HashSet<string> { "table" });
            string hash = SelectionArchive.Hash("fixture");
            var contract = new TensorGraphEvaluationContract(recipe.Sha256, TensorGraphEvaluationRoute.FreshSelected,
                hash, hash, hash, hash, hash, "synthetic", 1, hash);
            var receipt = new GraphBenchmarkReceipt(contract, Guid.NewGuid(), new TensorRecipeLayout(512, 400));
            var evidence = new BenchmarkEvidenceManifest
            {
                IdentityHash = hash,
                EvaluatorHash = hash,
                NativeSourceSha256 = source,
                CompareLogits = true,
                Domains = new() { { "general", new() { CorpusSha256 = hash, ReferenceLogitsSha256 = hash } } }
            };
            evidence.SelectedGraph = receipt.Bind(evidence, "general");
            await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(bench, GraphBenchmarkReceipt.FileName), receipt);
            await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(bench, "bench_metrics.json"), new BenchmarkResult { Evidence = evidence });
            const string key = "101:0:0:0:0:0:0:0:0:0";
            var obs = new
            {
                key,
                displayName = "model-EX-Q4_K_M",
                provider = "EX",
                baselineFamily = "Q4_K_M",
                sizeBytes = 512,
                kld = .01,
                ppl = 5.1,
                evidenceIdentityHash = hash,
                quantizeBase = "Q4_K_M"
            };
            string frontier = Path.Combine(root, "frontier.json");
            await BenchmarkEvidenceService.AtomicWriteAsync(frontier, new
            {
                schemaVersion = 1,
                modelId = "fixture",
                imatrixIdentity = hash,
                measurements = new[] { new { observation = obs, onUnspacedFrontier = true, inCuratedSelection = true } }
            });
            var cfg = MagicQuantYamlConfig.CreateDefault();
            cfg.Source.TensorInventoryDirectory = root;
            cfg.Discovery.ExactSourceComponentTensorNames = ["table"];
            cfg.Baselines.CustomRepositories = [new(){RepoId="EX/repo",Revision=new string('a',40),
                Includes=[new(){DisplayName="EX-Q4_K_M",FileName="model-Q4_K_M-00001-of-00002.gguf"}]}];
            var partial = SelectionArchive.Recover(frontier, "sample", cfg, root);
            Assert.False(partial.Rows.Single().CanLink);
            cfg.Paths.MagicQuantRoot = root;
            using (var registration = new Microsoft.Data.Sqlite.SqliteConnection("Pooling=false;Data Source=" + Path.Combine(root, "MagicQuant_SQLite.db")))
            {
                registration.Open();
                using var cmd = registration.CreateCommand();
                cmd.CommandText = """
                    CREATE TABLE BaselineQuantDefinitions(RuntimeBaselineId INTEGER,SourceRepository TEXT,SourceFileName TEXT);
                    INSERT INTO BaselineQuantDefinitions VALUES(101,'EX/repo','model-Q4_K_M-00001-of-00002.gguf');
                    """;
                cmd.ExecuteNonQuery();
            }
            string stage = Path.Combine(root, "stage.json");
            await BenchmarkEvidenceService.AtomicWriteAsync(stage, new
            {
                source,
                calibration = hash,
                Bytes = 0L,
                component = 256,
                frontier = new[]{new{CandidateIdentity=key,DisplayName=obs.displayName,Kld=.01,Ppl=5.1,
                    SizeBytes=512,EvidenceIdentityHash=hash,map=recipe.Sha256,curated=true}}
            });
            string before = SelectionArchive.Digest(database);
            foreach (var extra in new string?[] { null, stage })
            {
                var run = SelectionArchive.Recover(frontier, "sample", cfg, root, extra);
                var item = Assert.Single(run.Rows);
                Assert.Equal(144, item.Trunk);
                Assert.Equal(256, item.Component);
                Assert.Equal(2, item.Donor!.Links.Length);
                Assert.True(item.CanLink);
                Assert.False((item with { Label = "EX-Q4_K_M-competitive" }).CanLink);
                Assert.Equal(recipe.Sha256, ReleaseWriter.Check(run, item).Sha256);
                Assert.Equal(hash, item.Reference);
                Assert.Equal(before, SelectionArchive.Digest(database));
            }
            Assert.Empty(Directory.EnumerateFiles(root, "*.gguf"));
        }
        finally { Directory.Delete(root, true); }
    }
}
