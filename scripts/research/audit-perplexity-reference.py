"""Inspect pinned llama-perplexity stored reference coordinates and decoded mass.

Reads one vocabulary row at a time. Reports neither raw token IDs nor logits.
The stored representation cannot recover pre-clipping probabilities or paired KLD.
"""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np


def audit(path: Path) -> dict:
    digest = hashlib.sha256()

    with path.open("rb") as reference:
        def read_bytes(size: int) -> bytes:
            data = reference.read(size)
            if len(data) != size:
                raise ValueError("Truncated reference")
            digest.update(data)
            return data

        magic, context, vocabulary, chunks = struct.unpack("<8sIII", read_bytes(20))
        if magic != b"_logits_" or not 4 <= context <= 65536 or not 1 <= vocabulary <= 1_000_000:
            raise ValueError("Unrecognized reference header")
        if not 1 <= chunks <= 64 or context * chunks > 1_000_000:
            raise ValueError("Reference exceeds the bounded audit size")

        positions_per_chunk = context - 1 - context // 2
        row_bytes = 8 + 2 * (vocabulary + vocabulary % 2)
        expected_bytes = 20 + context * chunks * 4 + positions_per_chunk * chunks * row_bytes
        if path.stat().st_size != expected_bytes or expected_bytes > 512 * 1024**2:
            raise ValueError("Unexpected or oversized reference payload")

        tokens = read_bytes(context * chunks * 4)
        token_ids = np.frombuffer(tokens, dtype="<i4").reshape(chunks, context)
        if np.any(token_ids < 0) or np.any(token_ids >= vocabulary):
            raise ValueError("Token index outside stored vocabulary")

        included_mass, zero_coordinates, target_nll = [], [], []
        zero_coded_targets = 0
        for chunk in token_ids:
            for token in chunk[context // 2 + 1:]:
                row = read_bytes(row_bytes)
                scale, minimum = struct.unpack_from("<ff", row)
                if not (math.isfinite(scale) and math.isfinite(minimum) and scale >= 0 and minimum <= 0):
                    raise ValueError("Invalid reference log-probability encoding")
                coded = np.frombuffer(row, dtype="<u2", count=vocabulary, offset=8)
                decoded = coded.astype(np.float64) * scale + minimum
                included_mass.append(float(np.exp(decoded[decoded > -16]).sum()))
                zero_coordinates.append(int(np.count_nonzero(coded == 0)))
                target_nll.append(-decoded[token])
                zero_coded_targets += int(coded[token] == 0)

    return {
        "reference_sha256": digest.hexdigest(),
        "ordered_token_bytes_sha256": hashlib.sha256(tokens).hexdigest(),
        "context": context, "vocabulary": vocabulary, "chunks": chunks,
        "evaluated_positions_per_chunk": positions_per_chunk,
        "included_decoded_probability_mass": {
            "min": min(included_mass), "mean": float(np.mean(included_mass)), "max": max(included_mass)
        },
        "mean_zero_coded_coordinates_per_position": float(np.mean(zero_coordinates)),
        "zero_coded_target_positions": zero_coded_targets,
        "decoded_target_perplexity": float(np.exp(np.mean(target_nll))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", nargs="+", type=Path)
    args = parser.parse_args()
    if len({path.name for path in args.references}) != len(args.references):
        parser.error("reference basenames must be unique")
    print(json.dumps({path.name: audit(path) for path in args.references}, indent=2))
