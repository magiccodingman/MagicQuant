using System.Runtime.InteropServices;

namespace MagicQuant.Services;

internal static class DurablePublication
{
    internal static void SyncDirectory(string directory)
    {
        if (!OperatingSystem.IsLinux())
            return;
        int fd = OpenDirectoryForSync(directory, 0);
        if (fd < 0)
            throw new IOException($"Could not open the publication directory for sync (errno {Marshal.GetLastPInvokeError()}).");
        try
        {
            if (SyncDirectoryHandle(fd) != 0)
                throw new IOException($"Could not sync the publication directory (errno {Marshal.GetLastPInvokeError()}).");
        }
        finally { CloseDirectoryHandle(fd); }
    }

    [DllImport("libc", EntryPoint = "open", SetLastError = true)]
    private static extern int OpenDirectoryForSync([MarshalAs(UnmanagedType.LPUTF8Str)] string path, int flags);

    [DllImport("libc", EntryPoint = "fsync", SetLastError = true)]
    private static extern int SyncDirectoryHandle(int fd);

    [DllImport("libc", EntryPoint = "close")]
    private static extern int CloseDirectoryHandle(int fd);

}
