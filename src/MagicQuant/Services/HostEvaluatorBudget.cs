namespace MagicQuant.Services;

internal static class HostEvaluatorBudget
{
    internal static long LimitPrefetchBytes(long configuredBytes, ulong reservedBytes, ulong? availableBytes)
    {
        if (configuredBytes <= 0 || availableBytes is not ulong available || available <= reservedBytes)
            return 0;
        return (long)Math.Min((ulong)configuredBytes, available - reservedBytes);
    }

    internal static ulong? ReadLinuxAvailableBytes(int pressureTargetPercent)
    {
        try
        {
            return AvailableBytes(File.ReadLines("/proc/meminfo"), pressureTargetPercent);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    internal static ulong? AvailableBytes(IEnumerable<string> memoryInfo, int pressureTargetPercent)
    {
        if (pressureTargetPercent is < 1 or > 99)
            return null;

        ulong? total = null;
        ulong? available = null;
        foreach (string line in memoryInfo)
        {
            bool isTotal = line.StartsWith("MemTotal:", StringComparison.Ordinal);
            if (!isTotal && !line.StartsWith("MemAvailable:", StringComparison.Ordinal))
                continue;
            var fields = line.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
            if (fields.Length != 3 || fields[2] != "kB" || !ulong.TryParse(fields[1], out ulong value))
                return null;
            if (isTotal)
                total = value;
            else
                available = value;
        }
        if (total is not > 0 || available is null || available > total || total > ulong.MaxValue / 1024)
            return null;

        ulong headroom = (ulong)decimal.Ceiling(total.Value * ((100 - pressureTargetPercent) / 100m));
        return available.Value > headroom ? (available.Value - headroom) * 1024 : 0;
    }
}
