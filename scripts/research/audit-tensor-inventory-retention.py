#!/usr/bin/env python3
"""Read an inventory snapshot and show which files back recipes or encodings."""

import argparse
import json
import sqlite3
from pathlib import Path


def audit(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        if db.execute("PRAGMA application_id").fetchone()[0] != 0x4D515449:
            raise ValueError("Expected a MagicQuant tensor inventory.")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version != 5:
            raise ValueError("Retention reporting requires inventory schema 5.")
        db.execute("BEGIN")
        rows = db.execute("""
            SELECT s.sha, s.byte_count,
                (SELECT count(*) FROM recipe WHERE primary_source = s.sha),
                (SELECT count(DISTINCT recipe_sha) FROM recipe_tensor WHERE backing_source_sha = s.sha),
                (SELECT count(*) FROM encoding WHERE output_source = s.sha)
            FROM source s
            ORDER BY s.sha
        """).fetchall()
        result = []
        for digest, size, primary, backing, encodings in rows:
            locations = []
            for filename, revision in db.execute("""
                SELECT path, revision FROM location WHERE source_sha = ?
                ORDER BY path, revision
            """, (digest,)):
                location = Path(filename)
                locations.append({"path": filename, "revision": revision, "exists": location.is_file()})
            result.append({
                "sha256": digest, "encoded_file_bytes": size,
                "primary_recipes": primary, "backed_recipes": backing, "encoding_contracts": encodings,
                "locations": locations,
                "retention": "referenced" if primary or backing or encodings else "retained-source-or-payload",
            })
        return {"schema_version": version, "inventory": str(path), "sources": result}


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("inventory", type=Path)
    print(json.dumps(audit(args.parse_args().inventory), indent=2))


if __name__ == "__main__":
    main()
