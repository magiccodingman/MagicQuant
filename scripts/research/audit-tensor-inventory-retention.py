#!/usr/bin/env python3
"""Read an inventory snapshot and show which files back recipes or encodings."""

import argparse
import hashlib
import json
import os
import sqlite3
import stat
from collections import Counter
from pathlib import Path


def verify_location(path, size, digest):
    """Verify a regular file and reject changes or replacement during its read."""
    def identity(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    try:
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or before.st_size != size:
            return None
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            if identity(before) != identity(opened):
                return None
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
            finished = os.fstat(stream.fileno())
        # Reading can change atime. It says nothing about payload identity.
        if actual != digest or identity(before) != identity(finished) or identity(before) != identity(path.lstat()):
            return None
        return finished
    except (FileNotFoundError, PermissionError, IsADirectoryError):
        return None


def find_verified_duplicates(sources, duplicate_root):
    """Suggest only exact copies with a verified keeper outside the cleanup root."""
    proposals = []
    for source in sources:
        paths = {
            Path(loc["path"])
            for loc in source["locations"] if loc["size_matches"]
        }
        candidates = sorted(p for p in paths if p.resolve().is_relative_to(duplicate_root))
        if not candidates:
            continue
        outside = sorted(paths.difference(candidates))
        size, digest = source["encoded_file_bytes"], source["sha256"]
        keeper = next((path for path in outside if verify_location(path, size, digest) is not None), None)
        if keeper is None:
            continue
        for candidate in candidates:
            info = verify_location(candidate, size, digest)
            if info is not None:
                proposals.append({
                    "candidate": str(candidate), "keeper": str(keeper), "sha256": digest,
                    "file_bytes": size, "allocated_bytes_if_unlinked": info.st_blocks * 512 if info.st_nlink == 1 else 0,
                })
    return proposals


def audit(path, duplicate_root=None):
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
        inputs = Counter(
            json.loads(contract)["SourceSha256"]
            for (contract,) in db.execute("SELECT contract FROM encoding")
        )
        result = []
        for digest, size, primary, backing, encodings in rows:
            locations = []
            for filename, revision in db.execute("""
                SELECT path, revision FROM location WHERE source_sha = ?
                ORDER BY path, revision
            """, (digest,)):
                location = Path(filename)
                try:
                    present = location.is_file()
                    size_matches = present and location.stat().st_size == size
                except FileNotFoundError:
                    present = size_matches = False
                locations.append({
                    "path": filename, "revision": revision,
                    "exists": present, "size_matches": size_matches,
                })
            input_count = inputs[digest]
            referenced = primary or backing or encodings or input_count
            surviving_locations = len({loc["path"] for loc in locations if loc["size_matches"]})
            result.append({
                "sha256": digest, "encoded_file_bytes": size,
                "primary_recipes": primary, "backed_recipes": backing, "encoding_contracts": encodings,
                "locations": locations,
                "encoding_inputs": input_count,
                "size_matching_locations": surviving_locations,
                "retention": "referenced" if referenced else "retained-source-or-payload",
                "attention": "check-recovery" if referenced and not surviving_locations else None,
            })
    report = {"schema_version": version, "inventory": str(path), "sources": result}
    if duplicate_root is not None:
        root = duplicate_root.resolve(strict=True)
        if not root.is_dir():
            raise ValueError("Duplicate audit root must be a directory.")
        report["duplicate_root"] = str(root)
        report["verified_duplicate_proposals"] = find_verified_duplicates(result, root)
    return report


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("inventory", type=Path)
    args.add_argument("--duplicate-root", type=Path,
                      help="Read and verify copies in this root against a retained copy outside it.")
    options = args.parse_args()
    print(json.dumps(audit(options.inventory, options.duplicate_root), indent=2))


if __name__ == "__main__":
    main()
