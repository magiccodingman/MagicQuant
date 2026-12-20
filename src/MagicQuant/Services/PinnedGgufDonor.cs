namespace MagicQuant.Services;

internal sealed record PinnedGgufDonor(IReadOnlyList<PinnedGgufDirectory> Shards, GgufTensorReadResult Metadata)
{
    public long BytesFetched => Shards.Sum(shard => shard.BytesFetched);

    public static PinnedGgufDonor Combine(IReadOnlyList<PinnedGgufDirectory> shards)
    {
        if (shards.Count == 0 || string.IsNullOrWhiteSpace(shards[0].Metadata.Architecture))
            throw new InvalidDataException("A donor requires an architectural primary GGUF directory.");
        var primary = shards[0];
        if (shards.Count == 1)
        {
            if (primary.Metadata.SplitCount is > 1 || primary.Metadata.SplitIndex is > 0)
                throw new InvalidDataException("The pinned donor directory describes an incomplete shard set.");
            return new(shards.ToArray(), primary.Metadata);
        }

        var combined = new GgufTensorReadResult
        {
            Architecture = primary.Metadata.Architecture,
            BlockCount = primary.Metadata.BlockCount,
            NextnPredictLayers = primary.Metadata.NextnPredictLayers,
        };
        var maps = new HashSet<Uri>();
        int? expectedTensors = primary.Metadata.SplitTensorCount;
        for (int i = 0; i < shards.Count; i++)
        {
            var shard = shards[i];
            var metadata = shard.Metadata;
            if (!maps.Add(shard.Source.Uri) || shard.Source.Revision != primary.Source.Revision ||
                metadata.SplitIndex != i || metadata.SplitCount != shards.Count ||
                metadata.SplitTensorCount != expectedTensors || expectedTensors is not > 0 ||
                (metadata.Architecture != null && metadata.Architecture != combined.Architecture) ||
                (metadata.BlockCount != null && metadata.BlockCount != combined.BlockCount) ||
                (metadata.NextnPredictLayers != null && metadata.NextnPredictLayers != combined.NextnPredictLayers))
                throw new InvalidDataException("Pinned donor shards have inconsistent split identity or architecture.");

            foreach (var name in metadata.TensorNames)
            {
                if (!combined.TensorTypes.TryAdd(name, metadata.TensorTypes[name]) ||
                    !combined.TensorShapes.TryAdd(name, metadata.TensorShapes[name]))
                    throw new InvalidDataException($"Pinned donor shards repeat a tensor: {name}");
                combined.TensorNames.Add(name);
            }
        }
        if (combined.TensorNames.Count != expectedTensors)
            throw new InvalidDataException("Pinned donor shard tensor count is incomplete.");
        // Offsets are relative to each individual shard and stay in Shards.
        return new(shards.ToArray(), combined);
    }
}
