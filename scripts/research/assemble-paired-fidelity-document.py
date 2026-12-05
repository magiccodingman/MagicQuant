"""Assemble three completed, independently route-verified comparison logs into one document."""
import argparse
import json
import math
from pathlib import Path


def read_positions(path):
    positions = {}
    completions = []
    with path.open() as log:
        for line in log:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "MQ_PAIRED_POSITION":
                _, chunk, position, kld, candidate_nll, reference_nll = fields
                coordinate = (int(chunk), int(position))
                metrics = tuple(map(float, (kld, candidate_nll, reference_nll)))
                if coordinate in positions or completions or not all(map(math.isfinite, metrics)):
                    raise ValueError(f"Duplicate, out-of-sequence or invalid metric in {path}")
                positions[coordinate] = metrics
            elif fields[0] == "MQ_PAIRED_COMPLETE":
                _, count = fields
                completions.append(int(count))
    if not positions or completions != [len(positions)]:
        raise ValueError(f"Incomplete per-position evidence in {path}")
    return positions


def assemble(document_sha256, local, control, candidate):
    if not local.keys() == control.keys() == candidate.keys():
        raise ValueError("The comparisons did not report the same positions.")
    coordinates = sorted(local)
    if any(local[p][1] != candidate[p][1] or control[p][2] != candidate[p][2] for p in coordinates):
        raise ValueError("The candidate NLL or shared absolute reference NLL changed.")
    return {
        "document_sha256": document_sha256,
        "local_kld": [local[p][0] for p in coordinates],
        "control_absolute_kld": [control[p][0] for p in coordinates],
        "candidate_absolute_kld": [candidate[p][0] for p in coordinates],
        "control_nll": [control[p][1] for p in coordinates],
        "candidate_nll": [candidate[p][1] for p in coordinates],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document_sha256")
    parser.add_argument("candidate_against_matched_control", type=Path)
    parser.add_argument("control_against_native", type=Path)
    parser.add_argument("candidate_against_native", type=Path)
    args = parser.parse_args()
    record = assemble(args.document_sha256, *(read_positions(path) for path in (
        args.candidate_against_matched_control, args.control_against_native, args.candidate_against_native)))
    print(json.dumps(record, indent=2, allow_nan=False))
