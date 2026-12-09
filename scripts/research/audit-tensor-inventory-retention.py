#!/usr/bin/env python3
"""Read-only reference and disk footprint audit for MagicQuant tensor inventory."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3


def audit(database, pack_roots):
    sources = {}
    with sqlite3.connect(database.resolve(strict=True).as_uri() + "?mode=ro", uri=True) as db:
        db.execute("PRAGMA query_only = ON")
        db.execute("BEGIN")
        integrity, = db.execute("PRAGMA quick_check").fetchone()
        if integrity != "ok":
            raise ValueError(f"Inventory quick_check failed: {integrity}")
        for digest, bytes_ in db.execute("SELECT sha, byte_count FROM source"):
            sources[digest] = {"bytes": bytes_, "locations": [], "references": {}}
        reference_queries = {
            "encoding_outputs": "SELECT output_source, count(*) FROM encoding GROUP BY output_source",
            "primary_recipes": "SELECT primary_source, count(*) FROM recipe GROUP BY primary_source",
            "recipe_payload_rows": "SELECT backing_source_sha, count(*) FROM recipe_tensor GROUP BY backing_source_sha",
        }
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        if "encoding" not in tables:
            reference_queries.pop("encoding_outputs")
        if "recipe" not in tables:
            reference_queries.pop("primary_recipes")
            reference_queries.pop("recipe_payload_rows")
        for kind, query in reference_queries.items():
            for digest, count in db.execute(query):
                sources[digest]["references"][kind] = count
        paths = defaultdict(set)
        for digest, item in db.execute("SELECT DISTINCT source_sha, path FROM location"):
            paths[str(Path(item).resolve())].add(digest)

    physical = {}
    for path, digests in paths.items():
        try:
            stat = Path(path).stat()
        except OSError:
            stat = None
        for digest in sorted(digests):
            source = sources[digest]
            source["locations"].append({"path": path, "exists": stat is not None,
                                       "length_agrees": stat is not None and stat.st_size == source["bytes"]})
        if stat is not None:
            physical[(stat.st_dev, stat.st_ino)] = stat.st_blocks * 512

    unindexed = {}
    for root in pack_roots:
        directory = root.resolve()
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*.gguf")):
            resolved = str(path.resolve())
            if resolved not in paths:
                stat = path.lstat()
                unindexed[str(path)] = {"logical_bytes": stat.st_size,
                    "allocated_bytes": stat.st_blocks * 512,
                    "disposition": "ownership-unestablished" if path.name.endswith(".partial.gguf")
                        else "unindexed-or-referenced-by-another-inventory"}
    missing = [digest for digest, source in sources.items()
               if source["references"] and not any(row["length_agrees"] for row in source["locations"])]
    return {"unique_source_records": len(sources), "candidate_missing_referenced_sources": missing,
            "indexed_existing_allocated_bytes": sum(physical.values()), "sources": sources,
            "unindexed_managed_files": unindexed,
            "scope": "A local SQLite snapshot and current file size checks. No digest or alternate payload resolution. Unindexed files are not deletion candidates without independent ownership and reference checks."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--pack-root", action="append", type=Path, default=[])
    args = parser.parse_args()
    print(json.dumps(audit(args.inventory, args.pack_root), indent=2))


if __name__ == "__main__":
    main()
