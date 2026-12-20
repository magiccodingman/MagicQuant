using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace MQ.DB.Migrations;

public partial class BenchmarkEvidenceIdentity : Migration
{
    protected override void Up(MigrationBuilder migrationBuilder)
        => migrationBuilder.AddColumn<string>(
            name: "EvidenceIdentityHash", table: "AiBenchmarks", type: "TEXT", maxLength: 64, nullable: true);

    protected override void Down(MigrationBuilder migrationBuilder)
        => migrationBuilder.DropColumn(name: "EvidenceIdentityHash", table: "AiBenchmarks");
}
