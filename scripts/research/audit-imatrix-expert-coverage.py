"""Audit routed expert coverage in existing GGUF calibration checkpoints.

This describes recorded sample counts. It does not compare activation distributions
or establish calibration compatibility across different corpora or model payloads.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import gguf
import numpy as np

EXPERT_COUNTS = re.compile(r"blk\.([0-9]+)\.(ffn_(?:gate_up|gate|up|down)_exps)\.weight\.counts")


def audit(path: Path) -> dict:
    reader = gguf.GGUFReader(path)
    roles = {}
    for tensor in reader.tensors:
        match = EXPERT_COUNTS.fullmatch(tensor.name)
        if not match:
            continue
        layer, role = match.groups()
        counts = np.asarray(tensor.data).ravel()
        if not np.isfinite(counts).all() or np.any(counts < 0) or np.any(counts != np.floor(counts)):
            raise ValueError(f"Invalid expert sample count for {tensor.name}")
        if int(layer) in roles.setdefault(role, {}):
            raise ValueError(f"Duplicate calibration entry for {tensor.name}")
        roles[role][int(layer)] = {
            "experts": int(counts.size),
            "unobserved_experts": int(np.count_nonzero(counts == 0)),
            "experts_seen_at_most_16_times": int(np.count_nonzero(counts <= 16)),
            "minimum_count": int(counts.min()),
            "maximum_count": int(counts.max()),
        }

    if not roles:
        raise ValueError("No routed expert count tensors were found")
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()

    return {
        "sha256": digest,
        "recorded_chunks": int(reader.fields["imatrix.chunk_count"].contents()),
        "context_chunk_size": int(reader.fields["imatrix.chunk_size"].contents()),
        "roles": {
            role: {
                "layer_count": len(layers),
                "expert_slots": sum(row["experts"] for row in layers.values()),
                "unobserved_expert_slots": sum(row["unobserved_experts"] for row in layers.values()),
                "expert_slots_seen_at_most_16_times": sum(row["experts_seen_at_most_16_times"] for row in layers.values()),
                "layers": dict(sorted(layers.items())),
            }
            for role, layers in sorted(roles.items())
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    if len({path.name for path in args.checkpoints}) != len(args.checkpoints):
        parser.error("checkpoint basenames must be unique")
    print(json.dumps({path.name: audit(path) for path in args.checkpoints}, indent=2))
