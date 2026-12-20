"""Recover complete prefix blocks from a stopped llama-perplexity reference.

Use only after the writer exits and the evaluator log confirms the completed
blocks and numerical route. The output is a new reference with a new identity.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def recover(input_path: Path, output_path: Path, completed_blocks: int, reservation: dict) -> dict:
    with input_path.open("rb") as source:
        magic, context, vocabulary, requested_blocks = struct.unpack("<8sIII", source.read(20))
        if (magic != b"_logits_" or not 1 <= completed_blocks <= requested_blocks <= 64 or
                not 4 <= context <= 65536 or not 1 <= vocabulary <= 1_000_000):
            raise ValueError("Invalid reference header or completed block count")
        if reservation["context"] != context or reservation["reserved_blocks"] != requested_blocks:
            raise ValueError("Reference coordinates differ from the reservation")
        tokens = source.read(context * requested_blocks * 4)
        if len(tokens) != context * requested_blocks * 4:
            raise ValueError("Truncated token coordinates")
        block_width = context * 4
        digests = [hashlib.sha256(tokens[i:i + block_width]).hexdigest()
                   for i in range(0, len(tokens), block_width)]
        if digests != reservation["reserved_block_digests"]:
            raise ValueError("Reference token block digests differ from the reservation")
        row_bytes = 8 + 2 * (vocabulary + vocabulary % 2)
        positions = context - 1 - context // 2
        block_bytes = positions * row_bytes
        remaining = completed_blocks * block_bytes
        if remaining > 512 * 1024**2 or input_path.stat().st_size < source.tell() + remaining:
            raise ValueError("Requested blocks are incomplete or exceed the recovery budget")
        digest = hashlib.sha256()
        with output_path.open("xb") as output:
            try:
                def write(data):
                    output.write(data)
                    digest.update(data)

                write(struct.pack("<8sIII", magic, context, vocabulary, completed_blocks))
                write(tokens[:completed_blocks * block_width])
                while remaining:
                    data = source.read(min(remaining, 1024 * 1024))
                    if not data:
                        raise ValueError("Reference changed during recovery")
                    write(data)
                    remaining -= len(data)
            except BaseException:
                output.close()
                output_path.unlink()
                raise
    return {
        "reference_sha256": digest.hexdigest(),
        "requested_blocks": requested_blocks,
        "recovered_complete_prefix_blocks": completed_blocks,
        "positions_per_block": positions,
        "recovered_block_digests": digests[:completed_blocks],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("reservation", type=Path)
    parser.add_argument("--completed-blocks", required=True, type=int)
    args = parser.parse_args()
    print(json.dumps(recover(args.input, args.output, args.completed_blocks,
                             json.loads(args.reservation.read_text())), indent=2))
