using System.Globalization;
namespace MagicQuant.Services;

internal static class SizeChoice
{
    internal static long? Bytes(Choice row, string axis) => axis switch
    {
        "trunk" => row.Trunk,
        "total" => row.Bytes,
        "main" => row.Bytes - row.Component,
        _ => null
    };

    internal static Choice? Best(IEnumerable<Choice> rows, string axis, string gb)
    {
        if (!decimal.TryParse(gb, NumberStyles.AllowDecimalPoint, CultureInfo.InvariantCulture, out var cap) ||
            cap <= 0 || cap > long.MaxValue / 1_000_000_000m) return null;
        long bytes = (long)decimal.Floor(cap * 1_000_000_000m);
        return rows.Where(r => !SelectionArchive.Native(r.Key) && r.Kld is >= 0 && Bytes(r, axis) is long size &&
            size > 0 && size <= bytes).OrderBy(r => r.Kld).ThenBy(r => Bytes(r, axis)).ThenBy(r => r.Key, StringComparer.Ordinal).FirstOrDefault();
    }
}
