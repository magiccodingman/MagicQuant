using System.Globalization;
using System.Runtime.InteropServices;

namespace MagicQuant.Services;

/// <summary>Returns the same device/inode/size/mtime/ctime identity as GNU stat.</summary>
internal static class LinuxEvidenceFileStamp
{
    private const uint Required = 0x40 | 0x80 | 0x100 | 0x200;

    internal static string? Read(string path)
    {
        if (!OperatingSystem.IsLinux())
            return null;

        try
        {
            // AT_FDCWD, follow links and use the filesystem's normal synchronization policy.
            if (Statx(-100, path, 0, Required, out var file) != 0 || (file.Mask & Required) != Required)
                return null;
            ulong major = file.DeviceMajor;
            ulong minor = file.DeviceMinor;
            ulong device = ((major & 0xfff) << 8) | ((major & ~0xfffUL) << 32) |
                           (minor & 0xff) | ((minor & ~0xffUL) << 12);
            return FormattableString.Invariant(
                $"{device}:{file.Inode}:{file.Size}:{Format(file.Modified)}:{Format(file.Changed)}");
        }
        catch (Exception ex) when (ex is EntryPointNotFoundException or DllNotFoundException or ArgumentOutOfRangeException)
        {
            return null;
        }
    }

    internal static long? AllocatedBytes(string path)
    {
        if (!OperatingSystem.IsLinux())
            return null;
        const uint statxBlocks = 0x400;
        try
        {
            if (Statx(-100, path, 0, statxBlocks, out var file) != 0 ||
                (file.Mask & statxBlocks) == 0 || file.Blocks > long.MaxValue / 512UL)
                return null;
            return (long)(file.Blocks * 512);
        }
        catch (Exception ex) when (ex is EntryPointNotFoundException or DllNotFoundException)
        {
            return null;
        }
    }

    private static string Format(Timestamp stamp)
    {
        var time = DateTimeOffset.FromUnixTimeSeconds(stamp.Seconds).ToLocalTime();
        return time.ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture) +
            FormattableString.Invariant($".{stamp.Nanoseconds:D9} ") +
            time.ToString("zzz", CultureInfo.InvariantCulture).Replace(":", "", StringComparison.Ordinal);
    }

    [DllImport("libc", EntryPoint = "statx")]
    private static extern int Statx(int directory, [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
        int flags, uint mask, out FileStat information);

    [StructLayout(LayoutKind.Sequential)]
    private struct Timestamp
    {
        public long Seconds;
        public uint Nanoseconds;
        private int _reserved;
    }

    // Linux statx is a fixed-width 256-byte UAPI struct on both 32- and 64-bit systems.
    [StructLayout(LayoutKind.Explicit, Size = 256)]
    private struct FileStat
    {
        [FieldOffset(0)] public uint Mask;
        [FieldOffset(32)] public ulong Inode;
        [FieldOffset(40)] public ulong Size;
        [FieldOffset(48)] public ulong Blocks;
        [FieldOffset(96)] public Timestamp Changed;
        [FieldOffset(112)] public Timestamp Modified;
        [FieldOffset(136)] public uint DeviceMajor;
        [FieldOffset(140)] public uint DeviceMinor;
    }
}
