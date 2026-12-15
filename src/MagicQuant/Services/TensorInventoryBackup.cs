using Microsoft.Data.Sqlite;

namespace MagicQuant.Services;

internal sealed partial class TensorInventoryStore
{
    /// <summary>Copies committed inventory state without upgrading or otherwise writing the input database.</summary>
    internal static void Backup(string inventoryPath, string destinationPath, CancellationToken ct)
    {
        inventoryPath = Path.GetFullPath(inventoryPath);
        destinationPath = Path.GetFullPath(destinationPath);
        if (File.Exists(destinationPath))
            throw new IOException("Tensor inventory backup destination already exists.");

        string directory = Path.GetDirectoryName(destinationPath)!;
        Directory.CreateDirectory(directory);
        string staging = Path.Combine(directory, $".mq-inventory-backup-{Guid.NewGuid():N}.partial");
        try
        {
            using (var source = Connect(inventoryPath, SqliteOpenMode.ReadOnly))
            using (var backup = Connect(staging, SqliteOpenMode.ReadWriteCreate))
            {
                ct.ThrowIfCancellationRequested();
                if (!Equals(Scalar(source, null, "PRAGMA application_id;"), (long)ApplicationId))
                    throw new InvalidDataException("The input file is not a MagicQuant tensor inventory.");
                source.BackupDatabase(backup);
                if (!Equals(Scalar(backup, null, "PRAGMA quick_check;"), "ok") ||
                    Scalar(backup, null, "PRAGMA foreign_key_check;") != null)
                    throw new InvalidDataException("The inventory backup failed database validation.");
            }

            ct.ThrowIfCancellationRequested();
            File.Move(staging, destinationPath, overwrite: false);
        }
        finally
        {
            File.Delete(staging);
        }

        static SqliteConnection Connect(string path, SqliteOpenMode mode)
        {
            var connection = new SqliteConnection(new SqliteConnectionStringBuilder
            {
                DataSource = path,
                Mode = mode,
                Pooling = false,
            }.ToString());
            try
            {
                connection.Open();
                return connection;
            }
            catch
            {
                connection.Dispose();
                throw;
            }
        }
    }
}
