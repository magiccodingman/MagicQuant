using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;

namespace MagicQuant.Services;

/// <summary>A host-local Linux writer claim that the kernel releases when its process exits.</summary>
internal static class ScratchDeviceWriterLease
{
    public static Task<Socket?> AcquireAsync(string directory, CancellationToken ct) =>
        AcquireScopedKeyAsync(ScratchDeviceIdentity.Resolve(directory), ct);

    internal static async Task<Socket?> AcquireScopedKeyAsync(string key, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        Socket? claim;
        while (!TryAcquire(key, out claim))
            await Task.Delay(20, ct);

        return claim;
    }

    public static bool TryAcquire(string deviceKey, out Socket? claim)
    {
        claim = null;
        if (!OperatingSystem.IsLinux())
            return true;

        string digest = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(deviceKey)));
        var endpoint = new UnixDomainSocketEndPoint($"\0magicquant-writer-{GetEffectiveUserId()}-{digest}");
        var socket = new Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified);
        try
        {
            socket.Bind(endpoint);
            claim = socket;
            return true;
        }
        catch (SocketException error) when (error.SocketErrorCode == SocketError.AddressAlreadyInUse)
        {
            return false;
        }
        finally
        {
            if (claim == null)
                socket.Dispose();
        }
    }

    [DllImport("libc", EntryPoint = "geteuid")]
    private static extern uint GetEffectiveUserId();
}
