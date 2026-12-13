using System.Buffers.Binary;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class GraphPositionTraceTests
{
    [Fact]
    public async Task Pending_selected_trace_requires_exact_files_and_an_unfinished_control()
    {
        var directory = Directory.CreateTempSubdirectory("mq-pending-control-");
        try
        {
            var raw = new byte[40];
            BinaryPrimitives.WriteInt32LittleEndian(raw, 4);
            BinaryPrimitives.WriteInt32LittleEndian(raw.AsSpan(4), 1);
            BinaryPrimitives.WriteInt32LittleEndian(raw.AsSpan(8), 16);
            BinaryPrimitives.WriteInt32LittleEndian(raw.AsSpan(12), 1);
            BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(32), 0.25f);
            var trace = GraphPositionTrace.Read(raw);
            string sha = new('a', 64);
            var contract = new TensorGraphEvaluationContract(sha, TensorGraphEvaluationRoute.FreshSelected,
                sha, sha, trace.CoordinatesSha256, sha, sha, "GPU:fixture", 18, sha);
            var id = Guid.NewGuid();
            string prefix = Path.Combine(directory.FullName, id.ToString("N"));
            await File.WriteAllBytesAsync(prefix + ".positions.0", raw);
            await File.WriteAllTextAsync(prefix + ".log", "PPL = 5 +/- 0.1\nMean KLD: 0.25");
            var observation = new TensorGraphObservation(id, trace, 5, 18,
                await BenchmarkEvidenceService.HashGraphInputAsync(prefix + ".log"), DateTimeOffset.UtcNow, false);

            Assert.Null(await SelectedTensorGraphBenchmark.TryReadPendingControlAsync(directory.FullName, sha, contract, default));
            await SelectedTensorGraphBenchmark.SavePendingControlAsync(directory.FullName, sha, observation, default);
            Assert.Equal(observation, await SelectedTensorGraphBenchmark.TryReadPendingControlAsync(directory.FullName, sha, contract, default));
            Assert.Null(await SelectedTensorGraphBenchmark.TryReadPendingControlAsync(directory.FullName, "changed", contract, default));
            await File.WriteAllBytesAsync(prefix + ".positions.0", raw[..^1]);
            Assert.Null(await SelectedTensorGraphBenchmark.TryReadPendingControlAsync(directory.FullName, sha, contract, default));
            await File.WriteAllBytesAsync(prefix + ".positions.0", raw);
            await File.WriteAllTextAsync(prefix + ".log", "PPL = 6 +/- 0.1\nMean KLD: 0.25");
            Assert.Null(await SelectedTensorGraphBenchmark.TryReadPendingControlAsync(directory.FullName, sha, contract, default));
            await File.WriteAllTextAsync(prefix + ".log", "PPL = 5 +/- 0.1\nMean KLD: 0.25");
            await File.WriteAllTextAsync(prefix + ".paired-control.json", "{\"Passed\":false}");
            Assert.Null(await SelectedTensorGraphBenchmark.TryReadPendingControlAsync(directory.FullName, sha, contract, default));
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [Fact]
    public async Task Reference_coordinates_match_the_trace_for_the_requested_chunk_prefix()
    {
        string path = Path.Combine(Path.GetTempPath(), $"mq-coordinates-{Guid.NewGuid():N}");
        byte[] reference = new byte[52];
        "_logits_"u8.CopyTo(reference);
        BinaryPrimitives.WriteInt32LittleEndian(reference.AsSpan(8), 4);
        BinaryPrimitives.WriteInt32LittleEndian(reference.AsSpan(12), 16);
        BinaryPrimitives.WriteInt32LittleEndian(reference.AsSpan(16), 2);
        BinaryPrimitives.WriteInt32LittleEndian(reference.AsSpan(20), 7);

        var raw = new byte[40];
        BinaryPrimitives.WriteInt32LittleEndian(raw, 4);
        BinaryPrimitives.WriteInt32LittleEndian(raw.AsSpan(4), 1);
        BinaryPrimitives.WriteInt32LittleEndian(raw.AsSpan(8), 16);
        BinaryPrimitives.WriteInt32LittleEndian(raw.AsSpan(12), 1);
        reference.AsSpan(20, 16).CopyTo(raw.AsSpan(16));

        try
        {
            await File.WriteAllBytesAsync(path, reference);
            Assert.Equal(GraphPositionTrace.Read(raw).CoordinatesSha256,
                await GraphReferenceCoordinates.ReadAsync(path, 1, default));
            Assert.NotEqual(GraphPositionTrace.Read(raw).CoordinatesSha256,
                await GraphReferenceCoordinates.ReadAsync(path, null, default));
            await File.WriteAllBytesAsync(path, reference[..^1]);
            await Assert.ThrowsAsync<InvalidDataException>(() => GraphReferenceCoordinates.ReadAsync(path, 1, default));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void Position_trace_separates_coordinates_from_values_and_refuses_incomplete_runs()
    {
        var raw = new byte[40];
        BinaryPrimitives.WriteInt32LittleEndian(raw, 4);
        BinaryPrimitives.WriteInt32LittleEndian(raw.AsSpan(4), 1);
        BinaryPrimitives.WriteInt32LittleEndian(raw.AsSpan(8), 16);
        BinaryPrimitives.WriteInt32LittleEndian(raw.AsSpan(12), 1);
        BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(32), 0.25f);
        var trace = GraphPositionTrace.Read(raw);
        Assert.Equal(1, trace.PositionCount);
        Assert.Equal(0.25, trace.MeanKld);
        Assert.Throws<InvalidDataException>(() => GraphPositionTrace.Read(raw[..^1]));
        BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(32), 0.5f);
        var changed = GraphPositionTrace.Read(raw);
        Assert.Equal(trace.CoordinatesSha256, changed.CoordinatesSha256);
        Assert.NotEqual(trace.TraceSha256, changed.TraceSha256);
        BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(36), float.NaN);
        Assert.Throws<InvalidDataException>(() => GraphPositionTrace.Read(raw));
    }
}
