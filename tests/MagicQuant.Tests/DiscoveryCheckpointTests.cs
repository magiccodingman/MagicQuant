using DuckDB.NET.Data;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class DiscoveryCheckpointTests
{
    [Fact]
    public async Task Reopen_validates_rows_and_restores_base_before_new_rules()
    {
        string directory = Directory.CreateTempSubdirectory().FullName;
        string connection = $"Data Source={Path.Combine(directory, "test.duckdb")}";
        const string columns = DiscoveryCheckpoint.PredictionColumns + ", PredictedKld, PredictionRank";
        try
        {
            using (var db = new DuckDBConnection(connection))
            {
                await db.OpenAsync();
                using var cmd = db.CreateCommand();
                cmd.CommandText = CombinationDuckDbSchema.CreateTableSql + $"""
                    INSERT INTO tensor_configs({CombinationDuckDbSchema.SlotColumnList}, BaseRankSafeKld, PredictedKld, PredictionRank)
                    VALUES (1,2,3,4,5,6,7,8,9,10,0.02,0.02,1);
                    """;
                await cmd.ExecuteNonQueryAsync();
                Assert.False(await DiscoveryCheckpoint.MatchesAsync(db, "prediction", "v1", columns, default));
                await DiscoveryCheckpoint.PublishAsync(db, "prediction", "v1", columns, default);
                cmd.CommandText = $"""
                    CREATE TABLE mq_base_ranks AS SELECT {CombinationDuckDbSchema.SlotColumnList}, PredictionRank FROM tensor_configs;
                    UPDATE tensor_configs SET PredictionRank = 2, PredictedKld = 0.03, AnomalyAdjustmentKld = 0.01;
                    """;
                await cmd.ExecuteNonQueryAsync();
            }
            using var reopened = new DuckDBConnection(connection);
            await reopened.OpenAsync();
            Task<bool> Match(string key) => DiscoveryCheckpoint.MatchesAsync(reopened, "prediction", key, columns, default);
            Assert.False(await Match("v1"));
            await DuckDbPredictionMaterializationService.RestoreBaseAsync(reopened, default);
            Assert.True(await Match("v1"));
            Assert.False(await Match("v2"));
            using var update = reopened.CreateCommand();
            update.CommandText = "UPDATE tensor_configs SET Embeddings = 3;";
            await update.ExecuteNonQueryAsync();
            Assert.False(await Match("v1"));
        }
        finally { Directory.Delete(directory, true); }
    }
}
