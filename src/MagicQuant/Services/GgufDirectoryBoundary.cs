namespace MagicQuant.Services;

// Confirms that every header byte gguf-py will interpret was actually fetched.
// Metadata meaning, tensor shapes and encoded extents are decoded by gguf-py.
internal static class GgufDirectoryBoundary
{
    public static bool IsComplete(Stream source, long fetchedLength)
    {
        using var reader = new BinaryReader(source, System.Text.Encoding.UTF8, leaveOpen: true);
        try
        {
            if (ReadUInt32() != 0x46554747 || ReadUInt32() != 3)
                throw new InvalidDataException("Selective import requires a little-endian GGUF v3 directory.");
            ulong tensors = ReadUInt64();
            ulong fields = ReadUInt64();
            if (tensors == 0)
                throw new InvalidDataException("GGUF directory has no tensors.");
            for (ulong i = 0; i < fields; i++)
            {
                SkipString();
                uint type = ReadUInt32();
                if (type != 9)
                    SkipScalar(type);
                else
                {
                    uint elementType = ReadUInt32();
                    ulong count = ReadUInt64();
                    if (elementType == 8)
                    {
                        for (ulong k = 0; k < count; k++)
                            SkipString();
                    }
                    else
                    {
                        int width = ScalarWidth(elementType);
                        if (count > (ulong)Math.Max(0, (fetchedLength - source.Position) / width))
                            return false;
                        Skip(count * (uint)width);
                    }
                }
            }
            for (ulong i = 0; i < tensors; i++)
            {
                SkipString();
                uint dimensions = ReadUInt32();
                if (dimensions is 0 or > 4)
                    throw new InvalidDataException("Invalid GGUF tensor dimension count.");
                Skip(dimensions * 8UL + 4UL + 8UL);
            }
            return true;
        }
        catch (EndOfStreamException)
        {
            return false;
        }

        uint ReadUInt32()
        {
            Ensure(4);
            return reader.ReadUInt32();
        }

        ulong ReadUInt64()
        {
            Ensure(8);
            return reader.ReadUInt64();
        }

        void SkipString() => Skip(ReadUInt64());

        void SkipScalar(uint type)
        {
            if (type == 8)
                SkipString();
            else
                Skip((uint)ScalarWidth(type));
        }

        void Skip(ulong size)
        {
            Ensure(size);
            source.Seek((long)size, SeekOrigin.Current);
        }

        void Ensure(ulong size)
        {
            long remaining = fetchedLength - source.Position;
            if (remaining < 0 || size > (ulong)remaining)
                throw new EndOfStreamException();
        }
    }

    private static int ScalarWidth(uint type) => type switch
    {
        0 or 1 or 7 => 1,
        2 or 3 => 2,
        4 or 5 or 6 => 4,
        10 or 11 or 12 => 8,
        _ => throw new InvalidDataException("Unknown or nested GGUF metadata type."),
    };
}
