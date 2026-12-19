using System.Diagnostics;
using System.Text.Json;

namespace MagicQuant.Services;

internal interface IHubClient
{
    Task<string> Call(object request, CancellationToken ct);
}

internal sealed class HubClient(string output) : IHubClient
{
    public async Task<string> Call(object request, CancellationToken ct)
    {
        using var script = new StreamReader(typeof(HubClient).Assembly.GetManifestResourceStream("MagicQuant.hub.py")!);
        var start = new ProcessStartInfo(Environment.GetEnvironmentVariable("MQ_HF_PYTHON") ??
            (OperatingSystem.IsWindows() ? "python" : "python3"))
        {
            UseShellExecute = false, RedirectStandardInput = true, RedirectStandardOutput = true,
            ArgumentList = { "-X", "utf8", "-c", await script.ReadToEndAsync(ct) }
        };
        // Keep authentication in the ordinary Hub home, but avoid filling the
        // system disk with Xet cache data from a large streaming publication.
        start.Environment["HF_XET_CACHE"] = Environment.GetEnvironmentVariable("HF_XET_CACHE")
            ?? Path.Combine(output, ".magicquant-xet");
        using var child = Process.Start(start) ?? throw new IOException("Cannot start the Hugging Face client.");
        using var cancel = ct.Register(() =>
        {
            try { child.Kill(entireProcessTree: true); }
            catch (InvalidOperationException) { }
        });
        await child.StandardInput.WriteAsync(JsonSerializer.Serialize(request));
        child.StandardInput.Close();
        string response = await child.StandardOutput.ReadToEndAsync();
        await child.WaitForExitAsync();
        ct.ThrowIfCancellationRequested();
        if (child.ExitCode != 0)
            throw new IOException("Hub operation failed. Check hf auth login, huggingface_hub >= 2.8 and hf_xet. Resume with the same plan.");
        return JsonSerializer.Deserialize<string>(response) ?? throw new InvalidDataException("Missing Hub response.");
    }
}
