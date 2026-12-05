"""Compare paired GGUF imatrix activation moments and routed-expert visits."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import gguf
import numpy as np

EXPERT = re.compile(r"blk\.\d+\.ffn_(?:gate_up|gate|up|down)_exps\.weight$")
MATRIX_LAYOUT = ("imatrix.datasets", "imatrix.chunk_count", "imatrix.chunk_size", "imatrix.stats_schema")


def read_counts(tensor):
    counts = np.asarray(tensor.data).ravel().astype(np.float64)
    if not counts.size or not np.isfinite(counts).all() or np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError(f"Invalid counts for {tensor.name}")
    return counts


def compare_tensor(anchor, candidate, name):
    a_tensor, b_tensor = (tensors[name + ".in_sum2"] for tensors in (anchor, candidate))
    a_counts, b_counts = (read_counts(tensors[name + ".counts"]) for tensors in (anchor, candidate))
    if (a_counts.shape != b_counts.shape or not np.array_equal(a_tensor.shape, b_tensor.shape)
            or a_tensor.n_elements % a_counts.size != 0):
        raise ValueError(f"Incompatible activation or count layout for {name}")

    a_seen, b_seen = a_counts > 0, b_counts > 0
    shared = a_seen & b_seen
    sums_a = np.asarray(a_tensor.data).reshape(a_counts.size, -1)
    sums_b = np.asarray(b_tensor.data).reshape(b_counts.size, -1)
    if any(not np.isfinite(values).all() or np.any(values < 0) for values in (sums_a, sums_b)):
        raise ValueError(f"Invalid accumulated squared activations for {name}")
    means_a = sums_a[shared] / a_counts[shared, None]
    means_b = sums_b[shared] / b_counts[shared, None]
    scale = np.linalg.norm(means_a)
    delta = np.linalg.norm(means_b - means_a)

    return dict(
        name=name, routed_expert_weights=bool(EXPERT.fullmatch(name)),
        slots=int(a_counts.size), shared_observed_slots=int(np.count_nonzero(shared)),
        observed_only_in_bf16=int(np.count_nonzero(a_seen & ~b_seen)),
        observed_only_in_candidate=int(np.count_nonzero(b_seen & ~a_seen)),
        visit_count_changed_slots=int(np.count_nonzero(a_counts != b_counts)),
        absolute_visit_count_delta=int(np.abs(a_counts - b_counts).sum()),
        shared_mean_square_relative_l2=float(delta / scale) if scale > 0 else None,
    )


def compare_pair(anchor_path, candidate_path):
    readers = [gguf.GGUFReader(path) for path in (anchor_path, candidate_path)]
    for reader in readers:
        if reader.fields["general.type"].contents() != "imatrix":
            raise ValueError("Expected GGUF imatrix file")
    for name in MATRIX_LAYOUT:
        if readers[0].fields[name].contents() != readers[1].fields[name].contents():
            raise ValueError(f"Calibration metadata mismatch: {name}")

    a, b = [{tensor.name: tensor for tensor in reader.tensors} for reader in readers]
    names_a = {name.removesuffix(".in_sum2") for name in a if name.endswith(".in_sum2")}
    names_b = {name.removesuffix(".in_sum2") for name in b if name.endswith(".in_sum2")}
    rows = [compare_tensor(a, b, name) for name in sorted(names_a & names_b)]
    if not rows:
        raise ValueError("No common activation tensors")
    hashes = []
    for path in (anchor_path, candidate_path):
        with path.open("rb") as handle:
            hashes.append(hashlib.file_digest(handle, "sha256").hexdigest())

    return dict(
        scope="Diagnostic comparison. Verify route, actual corpus bytes and component identity independently.",
        bf16_sha256=hashes[0], candidate_sha256=hashes[1],
        chunks=int(readers[0].fields["imatrix.chunk_count"].contents()),
        chunk_size=int(readers[0].fields["imatrix.chunk_size"].contents()),
        tensor_names_only_in_bf16=sorted(names_a - names_b),
        tensor_names_only_in_candidate=sorted(names_b - names_a),
        tensors=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_pair(args.bf16, args.candidate), indent=2, allow_nan=False))
