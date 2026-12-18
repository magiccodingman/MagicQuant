using System.Collections.Concurrent;
using System.Text.RegularExpressions;

namespace MQ.DB.Models;

// Search eligibility only. Keep all definitions and runtime IDs for evidence and cloning.
public static class OneBitSearch
{
    private static readonly ConcurrentDictionary<byte, byte> Excluded = new();
    public static bool Disabled { get; private set; } = true;

    public static void Configure(bool disabled)
    {
        Disabled = disabled;
        Excluded.Clear();
    }

    public static bool IsFormat(string type) =>
        type.Trim().ToUpperInvariant() is "IQ1_M" or "IQ1_S" or "TQ1_0" or "Q1_0";

    public static bool Named(string? label) => label != null && Regex.IsMatch(label,
        @"(?:^|[^a-z0-9])(?:IQ1_[MS]|T?Q1_0)(?:$|[^a-z0-9])",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    public static bool Exclude(byte id) => Disabled && !BaselineQuants.IsNativeExactAlias(id) &&
        Excluded.TryAdd(id, 0);

    public static bool Blocks(byte id) => Disabled &&
        (id == BaselineQuants.IQ1_M.UniqueId || id == BaselineQuants.IQ1_S.UniqueId || Excluded.ContainsKey(id));

    public static bool Blocks(TensorConfig config)
    {
        if (!Disabled) return false;
        static bool Slot(byte slot) => !BaselineQuants.IsNullTensorConfigGroupSlot(slot) &&
            Blocks(BaselineQuants.DecodeTensorConfigGroupSlotToBaselineId(slot));
        return Blocks(config.BaseQuant) || Slot(config.Embeddings) || Slot(config.LmHead) ||
            Slot(config.AttnQ) || Slot(config.AttnKV) || Slot(config.AttnOutput) || Slot(config.FfnUpGate) ||
            Slot(config.FfnDown) || Slot(config.MoeExperts) || Slot(config.MoeRouter);
    }
}
