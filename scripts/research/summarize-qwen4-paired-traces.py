#!/usr/bin/env python3
"""Compare the retained ordinary and selected positional traces."""

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path
from statistics import mean


def capture(path, route, log):
    raw = path.read_bytes()
    context, chunks, vocab, positions = struct.unpack_from("<4i", raw)
    coordinate_end = 16 + 4 * context * chunks
    if positions != chunks * (context // 2 - 1) or len(raw) != coordinate_end + 8 * positions:
        raise ValueError(f"Invalid positional trace {path.name}.")
    kld = mean(struct.unpack_from(f"<{positions}f", raw, coordinate_end))
    text = log.read_text()
    printed = re.search(r"^Mean\s+KLD:\s+([-+\d.eE]+)", text, re.MULTILINE)
    layers = re.search(r"offloaded (\d+)/\d+ layers to GPU", text)
    device = re.search(r"using device [^\r\n]+\(([0-9a-f:]+\.[0-7])\)", text)
    if printed is None or abs(float(printed.group(1)) - kld) > 1e-6 or layers is None or device is None:
        raise ValueError(f"Missing or incompatible evaluator evidence in {log.name}.")
    return {
        "route": route, "trace": path.name, "context": context, "chunks": chunks, "vocabulary": vocab,
        "positions": positions, "coordinate_sha256": hashlib.sha256(raw[:coordinate_end]).hexdigest(),
        "trace_sha256": hashlib.sha256(raw).hexdigest(), "mean_kld": kld,
        "gpu": device.group(1), "offloaded_layers": int(layers.group(1)),
        "engram_lazy_reported": "per_layer_token_embd.weight (size = 39063 MiB) lazy read enabled" in text,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_directory", type=Path)
    directory = parser.parse_args().paired_directory
    ordinary = [capture(p, "ordinary", p.with_suffix(".log")) for p in sorted(directory.glob("ordinary-*.0"))]
    selected = [
        capture(p, "selected", p.with_name(p.name.removesuffix(".positions.0") + ".log"))
        for p in sorted(directory.glob("*.positions.0"))
    ]
    samples = ordinary + selected
    matching = (
        bool(ordinary) and bool(selected)
        and len({(row["trace_sha256"], row["gpu"], row["offloaded_layers"]) for row in samples}) == 1
        and all(row["engram_lazy_reported"] for row in samples)
    )
    report = {
        "samples": samples,
        "matching_physical_routes_and_traces": matching,
        "two_complete_pairs": len(ordinary) == len(selected) == 2 and matching,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
