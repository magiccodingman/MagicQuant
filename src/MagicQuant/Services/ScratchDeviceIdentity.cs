using System.Runtime.InteropServices;
using System.Text.RegularExpressions;

namespace MagicQuant.Services;

internal static partial class ScratchDeviceIdentity
{
    public static string Resolve(string directory)
    {
        if (!OperatingSystem.IsLinux())
        {
            string path = Path.GetFullPath(directory);
            return Path.GetPathRoot(path)?.ToUpperInvariant() ?? path;
        }

        string existing = Path.GetFullPath(directory);
        while (!Directory.Exists(existing))
            existing = Path.GetDirectoryName(existing) ?? "/";
        nint resolved = RealPath(existing, 0);
        try
        {
            if (resolved == 0 || Marshal.PtrToStringUTF8(resolved) is not { } canonical)
                return "linux:unresolved";
            string? id = ResolveMountDevice(canonical, File.ReadLines("/proc/self/mountinfo"));
            if (id == null)
                return "linux:unresolved";
            var device = new DirectoryInfo(Path.Combine("/sys/dev/block", id));
            var sysfs = device.ResolveLinkTarget(returnFinalTarget: true);
            if (sysfs is DirectoryInfo node)
                return ResolveBlockDevice(node);
            return $"linux:mount:{id}";
        }
        catch (IOException)
        {
            return "linux:unresolved";
        }
        catch (UnauthorizedAccessException)
        {
            return "linux:unresolved";
        }
        finally
        {
            if (resolved != 0)
                Free(resolved);
        }
    }

    internal static string ResolveVolume(string existingDirectory)
    {
        nint resolved = RealPath(existingDirectory, 0);
        try
        {
            return resolved != 0 && Marshal.PtrToStringUTF8(resolved) is { } path
                ? ResolveMountDevice(path, File.ReadLines("/proc/self/mountinfo")) ?? "linux:unresolved"
                : "linux:unresolved";
        }
        finally
        {
            if (resolved != 0)
                Free(resolved);
        }
    }

    private static string ResolveBlockDevice(DirectoryInfo node)
    {
        // For one-to-one device-mapper stacks, trace the underlying disk.
        // Multiple backing devices share a conservative stacked-device group.
        var slaves = new DirectoryInfo(Path.Combine(node.FullName, "slaves"));
        if (slaves.Exists)
        {
            var devices = slaves.EnumerateDirectories().Take(2).ToArray();
            if (devices.Length > 1)
                return "linux:stacked";
            if (devices.Length == 1 && devices[0].ResolveLinkTarget(true) is DirectoryInfo child)
                return ResolveBlockDevice(child);
        }
        if (File.Exists(Path.Combine(node.FullName, "partition")) && node.Parent is DirectoryInfo parent)
            node = parent;
        return $"linux:block:{node.FullName}";
    }

    internal static string? ResolveMountDevice(string canonical, IEnumerable<string> mountInfo)
    {
        string? device = null;
        int longest = -1;
        foreach (var row in mountInfo)
        {
            string[] fields = row.Split(' ');
            if (fields.Length < 6 || !fields[2].Contains(':'))
                continue;
            string mount = EscapedMountCharacter().Replace(fields[4],
                match => ((char)Convert.ToInt32(match.Value[1..], 8)).ToString());
            bool contains = mount == "/" || canonical == mount ||
                (canonical.StartsWith(mount, StringComparison.Ordinal) &&
                 canonical.Length > mount.Length && canonical[mount.Length] == '/');
            if (contains && mount.Length >= longest)
            {
                device = fields[2];
                longest = mount.Length;
            }
        }
        return device;
    }

    [GeneratedRegex(@"\\[0-7]{3}", RegexOptions.CultureInvariant)]
    private static partial Regex EscapedMountCharacter();

    [DllImport("libc", EntryPoint = "realpath", SetLastError = true)]
    private static extern nint RealPath([MarshalAs(UnmanagedType.LPUTF8Str)] string path, nint resolved);

    [DllImport("libc", EntryPoint = "free")]
    private static extern void Free(nint pointer);
}
