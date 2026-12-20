using System.Diagnostics;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class LinuxEvidenceFileStampTests
{
    [Fact]
    public async Task StampMatchesGnuStatAndChangesAfterSameSizeEditWithRestoredMtime()
    {
        if (!OperatingSystem.IsLinux())
            return;
        string path = Path.GetTempFileName();
        string symlink = path + ".link";
        try
        {
            await File.WriteAllTextAsync(path, "before");
            File.CreateSymbolicLink(symlink, path);
            var start = new ProcessStartInfo("stat")
            {
                RedirectStandardOutput = true,
                UseShellExecute = false,
            };
            foreach (var word in new[] { "--dereference", "--format=%d:%i:%s:%y:%z", "--", symlink })
                start.ArgumentList.Add(word);
            using var process = Process.Start(start)!;
            string expected = await process.StandardOutput.ReadToEndAsync();
            await process.WaitForExitAsync();
            Assert.Equal(0, process.ExitCode);

            var before = LinuxEvidenceFileStamp.Read(symlink);
            Assert.Equal(expected.Trim(), before);
            DateTime original = File.GetLastWriteTimeUtc(path);
            await File.WriteAllTextAsync(path, "change");
            File.SetLastWriteTimeUtc(path, original);
            Assert.NotEqual(before, LinuxEvidenceFileStamp.Read(symlink));
        }
        finally
        {
            File.Delete(symlink);
            File.Delete(path);
        }
    }
}
