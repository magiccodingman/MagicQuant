using System.Text.Json;
using System.Text.RegularExpressions;

namespace MagicQuant.Services;

/// <summary>Opt-in physical qualification envelope for independent selected evaluators.</summary>
internal sealed record SelectedGpuConcurrencyReceipt(
    int Version, string ClassSha256, string RocmDeviceUuid, string PciAddress, int Ngl,
    int MaximumSlots, ulong MaximumSerializedBytes, ulong ReservationBytes, ulong SafetyMarginBytes, ulong HostReservationBytes = 0)
{
    public static SameDeviceGpuAdmission? TryCreateAdmission(string? path, string classSha256,
        string uuid, int ngl, ulong serializedBytes, int? hostPressureTargetPercent = null)
    {
        if (path == null || !OperatingSystem.IsLinux())
            return null;

        try
        {
            var receipt = JsonSerializer.Deserialize<SelectedGpuConcurrencyReceipt>(File.ReadAllText(path));
            if (receipt is not { Version: 1, MaximumSlots: > 1, ReservationBytes: > 0, SafetyMarginBytes: > 0 }
                || receipt.ClassSha256 != classSha256 || receipt.RocmDeviceUuid != uuid || receipt.Ngl != ngl
                || serializedBytes > receipt.MaximumSerializedBytes || receipt.PciAddress == null
                || !Regex.IsMatch(receipt.PciAddress, @"\A[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]\z"))
                return null;

            string devicePath = Path.Combine("/sys/bus/pci/devices", receipt.PciAddress);
            ulong? Available()
            {
                try
                {
                    string uniqueId = File.ReadAllText(Path.Combine(devicePath, "unique_id")).Trim();
                    if (!string.Equals($"GPU-{uniqueId}", uuid, StringComparison.OrdinalIgnoreCase)
                        || !ulong.TryParse(File.ReadAllText(Path.Combine(devicePath, "mem_info_vram_total")), out ulong total)
                        || !ulong.TryParse(File.ReadAllText(Path.Combine(devicePath, "mem_info_vram_used")), out ulong used)
                        || used > total)
                        return null;

                    ulong free = total - used;
                    return free > receipt.SafetyMarginBytes ? free - receipt.SafetyMarginBytes : 0;
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                {
                    return null;
                }
            }

            if (hostPressureTargetPercent.HasValue && receipt.HostReservationBytes == 0)
                return null;

            return new SameDeviceGpuAdmission(classSha256, receipt.MaximumSlots, receipt.ReservationBytes, Available,
                receipt.HostReservationBytes, receipt.HostReservationBytes > 0
                    ? () => HostEvaluatorBudget.ReadLinuxAvailableBytes(hostPressureTargetPercent ?? 90) : null);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
        {
            return null;
        }
    }
}
