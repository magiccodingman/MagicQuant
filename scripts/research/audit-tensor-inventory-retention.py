#!/usr/bin/env python3
"""Read an inventory snapshot and show which files back recipes or encodings."""

import argparse
import hashlib
import json
import os
import sqlite3
import stat
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path


def identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def linux_catalog_stamp(path):
    """Return the same live file identity format as the inventory verifier."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        info = subprocess.run(
            ["stat", "--dereference", "--format=%d:%i:%s:%y:%z", "--", str(path)],
            capture_output=True, text=True, check=True)
        return info.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def verify_location(path, size, digest):
    """Verify a regular file and reject changes or replacement during its read."""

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


def reclaim_generated_duplicates(sources, duplicate_root):
    """Coalesce verified immutable generated packs without retiring a path."""
    reclaimed = []
    for source in sources:
        paths = {
            Path(location["path"]) for location in source["locations"]
            if location["size_matches"] and location["revision"].startswith("generated:")
        }
        paths = {path for path in paths if path.is_absolute() and path.parent.name == "encoded-packs"
                 and path == path.resolve()}
        candidates = sorted(p for p in paths if p.is_relative_to(duplicate_root))
        outside = sorted(paths.difference(candidates))
        size, digest = source["encoded_file_bytes"], source["sha256"]
        for candidate in candidates:
            prior = verify_location(candidate, size, digest)
            if prior is None or prior.st_uid != os.geteuid() or prior.st_nlink != 1:
                continue
            for keeper in outside:
                verified = verify_location(keeper, size, digest)
                if (verified is None or verified.st_dev != prior.st_dev or verified.st_uid != prior.st_uid
                        or verified.st_gid != prior.st_gid or verified.st_mode != prior.st_mode
                        or verified.st_mtime_ns != prior.st_mtime_ns):
                    continue
                with tempfile.TemporaryDirectory(prefix=".mq-coalesce-", dir=candidate.parent) as work:
                    link = Path(work) / "verified-pack"
                    os.link(keeper, link, follow_symlinks=False)
                    # Adding a link changes ctime on the keeper. The staged link must
                    # identify the same inode and unchanged content stamp.
                    linked = link.lstat()
                    if (identity(linked)[:-1] != identity(verified)[:-1]
                            or identity(keeper.lstat()) != identity(linked)
                            or identity(candidate.lstat()) != identity(prior)):
                        raise RuntimeError("A generated pack changed before duplicate replacement.")
                    os.replace(link, candidate)
                reclaimed.append({
                    "candidate": str(candidate), "keeper": str(keeper), "sha256": digest,
                    "allocated_bytes_if_released": prior.st_blocks * 512,
                })
                break
    return reclaimed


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
            for filename, revision, recorded_stamp in db.execute("""
                SELECT l.path, l.revision, f.stamp FROM location l
                LEFT JOIN verified_file f ON f.path = l.path AND f.source_sha = l.source_sha
                WHERE l.source_sha = ?
                ORDER BY l.path, l.revision
            """, (digest,)):
                location = Path(filename)
                try:
                    present = location.is_file()
                    size_matches = present and location.stat().st_size == size
                except FileNotFoundError:
                    present = size_matches = False
                live_stamp = linux_catalog_stamp(location) if size_matches and recorded_stamp else None
                locations.append({
                    "catalog_stamp_matches": live_stamp == recorded_stamp if live_stamp else None,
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
                "catalog_stamp_matching_locations": len({
                    loc["path"] for loc in locations if loc["catalog_stamp_matches"] is True
                }),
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


def add_pack_footprint(report, roots):
    indexed = {str(Path(location["path"]).resolve(strict=False))
               for source in report["sources"] for location in source["locations"]}
    unique = {}
    unindexed = {}
    for root in roots:
        for path in sorted(root.resolve(strict=True).glob("*.gguf")):
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            unique[(info.st_dev, info.st_ino)] = info.st_blocks * 512
            if str(path.resolve(strict=False)) not in indexed:
                unindexed[str(path)] = {
                    "logical_bytes": info.st_size,
                    "allocated_bytes": info.st_blocks * 512,
                    "disposition": "ownership-unestablished" if path.name.endswith(".partial.gguf")
                        else "unindexed-or-referenced-by-another-inventory",
                }
    report["managed_pack_allocated_bytes"] = sum(unique.values())
    report["unindexed_managed_files"] = unindexed


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("inventory", type=Path)
    args.add_argument("--duplicate-root", type=Path,
                      help="Read and verify copies in this root against a retained copy outside it.")
    args.add_argument("--coalesce-generated-packs", action="store_true",
                      help="Coalesce exact generated packs within the specified duplicate root during maintenance.")
    args.add_argument("--pack-root", action="append", type=Path, default=[],
                      help="Measure private pack directories and report unindexed files without deleting them.")
    options = args.parse_args()
    if options.coalesce_generated_packs and (options.duplicate_root is None or os.name != "posix"):
        args.error("--coalesce-generated-packs requires POSIX and --duplicate-root.")
    report = audit(options.inventory, None if options.coalesce_generated_packs else options.duplicate_root)
    if options.coalesce_generated_packs:
        root = options.duplicate_root.resolve(strict=True)
        if not root.is_dir():
            args.error("--duplicate-root must identify a directory.")
        report["duplicate_root"] = str(root)
        report["coalesced_generated_packs"] = reclaim_generated_duplicates(report["sources"], root)
    if options.pack_root:
        add_pack_footprint(report, options.pack_root)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
