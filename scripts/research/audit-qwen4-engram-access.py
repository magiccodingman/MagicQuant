"""Derive Engram rows for a small text-only stored-reference trace.

Uses the pinned qwen4exp hash and GGML reference row codecs. Reports coverage
and reconstruction error without saving raw token IDs, row indices, or weights.
This is a lookup derivation, not a live trace of page residency or inference.
"""
import argparse
from collections import Counter
import ctypes
import hashlib
import json
import os
from pathlib import Path
import struct

import gguf
import numpy as np

MASK64 = (1 << 64) - 1
TABLE = "per_layer_token_embd.weight"
ROW_CODECS = ("Q8_0", "Q5_0", "Q4_0", "IQ4_NL")


def lookup_rows(tokens, ngram, heads_per_gram, eos, multipliers, sizes, offsets):
    for index, token in enumerate(tokens):
        context = [token]
        cut = False
        for step in range(1, ngram):
            predecessor = tokens[index - step] if index >= step and not cut else eos
            cut = cut or predecessor == eos
            context.append(eos if cut else predecessor)
        mixed = (context[0] * multipliers[0]) & MASK64
        for step in range(1, ngram):
            mixed ^= (context[step] * multipliers[step]) & MASK64
            for head in range((step - 1) * heads_per_gram, step * heads_per_gram):
                yield mixed % sizes[head] + offsets[head]


def project_pages(rows, row_bytes, alignment, page_size=4096):
    if alignment < 1 or page_size % alignment or not 0 < row_bytes <= page_size:
        raise ValueError("Unrecognized alignment or row width for bounded page projection")
    offsets = np.asarray(sorted(rows), dtype=np.int64) * row_bytes
    counts = []
    for table_start in range(0, page_size, alignment):
        first = (offsets + table_start) // page_size
        last = (offsets + table_start + row_bytes - 1) // page_size
        counts.append(int(np.unique(np.concatenate((first, last))).size))
    return {
        "bytes_per_row": row_bytes,
        "projected_distinct_pages_min": min(counts),
        "projected_distinct_pages_max": max(counts),
        "projected_distinct_pages_if_page_aligned": counts[0],
    }


def derive_accesses(native, reference):
    model = gguf.GGUFReader(native)
    field = lambda key: model.fields[key].contents()
    ple = lambda key: field("qwen4exp.ple." + key)
    ngram, heads = int(ple("ngram_size")), int(ple("heads_per_ngram"))
    eos = int(ple("eos_token_id"))
    multipliers = list(map(int, ple("layer_multipliers")))
    sizes, offsets = (list(map(int, ple(key))) for key in ("head_vocab_sizes", "head_offsets"))
    table = next(tensor for tensor in model.tensors if tensor.name == TABLE)
    width, row_count = map(int, table.shape)
    if (model.endianess != gguf.GGUFEndian.LITTLE or table.tensor_type != gguf.GGMLQuantizationType.BF16 or
            width % 32 or len(multipliers) != ngram or len(sizes) != len(offsets) or
            len(sizes) != (ngram - 1) * heads or any(size <= 0 or offset + size > row_count for size, offset in zip(sizes, offsets))):
        raise ValueError("Unrecognized Engram layout")

    with reference.open("rb") as source:
        magic, context, vocabulary, chunks = struct.unpack("<8sIII", source.read(20))
        if (magic != b"_logits_" or context < 4 or chunks < 1 or context * chunks > 4096 or
                vocabulary != len(field("tokenizer.ggml.tokens"))):
            raise ValueError("Reference coordinates are invalid or exceed the audit limit")
        token_bytes = source.read(context * chunks * 4)
    tokens = np.frombuffer(token_bytes, dtype="<i4").reshape(chunks, context)
    if np.any(tokens < 0) or np.any(tokens >= vocabulary):
        raise ValueError("Invalid token coordinates")

    accesses = Counter()
    for chunk in tokens:
        sequence = chunk.tolist()
        if field("tokenizer.ggml.add_bos_token"):
            sequence[0] = int(field("tokenizer.ggml.bos_token_id"))
        accesses.update(lookup_rows(sequence, ngram, heads, eos, multipliers, sizes, offsets))

    return model, table, token_bytes, context, chunks, accesses


def audit(native, reference, library, formats=("Q8_0",), pages_only=False):
    model, table, token_bytes, context, chunks, accesses = derive_accesses(native, reference)
    width, row_count = map(int, table.shape)
    if pages_only:
        widths = {"BF16": 2 * width}
        for name in formats:
            values_per_block, bytes_per_block = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[name]]
            if width % values_per_block:
                raise ValueError(f"{name} cannot encode rows of width {width}")
            widths[name] = width // values_per_block * bytes_per_block
        alignment_field = model.fields.get("general.alignment")
        alignment = int(alignment_field.contents()) if alignment_field is not None else 32
        return {
            "scope": "Derived distinct file pages assuming contiguous packed table rows; no storage or inference measurement",
            "coordinates_digest": hashlib.sha256(token_bytes).hexdigest(),
            "contexts": chunks,
            "tokens_per_context": context,
            "lookups": sum(accesses.values()),
            "unique_rows": len(accesses),
            "table_alignment_bytes": alignment,
            "page_size_bytes": 4096,
            "formats": {name: project_pages(accesses, row_bytes, alignment) for name, row_bytes in widths.items()},
        }

    ggml = ctypes.CDLL(str(library))
    codecs = {}
    for name in formats:
        qtype = gguf.GGMLQuantizationType[name]
        values_per_block, bytes_per_block = gguf.GGML_QUANT_SIZES[qtype]
        if width % values_per_block:
            raise ValueError(f"{name} cannot encode rows of width {width}")
        encode = getattr(ggml, f"quantize_row_{name.lower()}_ref")
        encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        encode.restype = None
        codecs[name] = (qtype, encode, np.empty(width // values_per_block * bytes_per_block, dtype=np.uint8))

    row_bytes = 2 * width
    pages = set()
    squared_source = 0.0
    squared_errors = dict.fromkeys(codecs, 0.0)
    maximum_errors = dict.fromkeys(codecs, 0.0)
    with native.open("rb", buffering=0) as source:
        for row, visits in sorted(accesses.items()):
            offset = int(table.data_offset) + row * row_bytes
            payload = os.pread(source.fileno(), row_bytes, offset)
            if len(payload) != row_bytes:
                raise ValueError("Truncated table row")
            pages.update(range(offset // 4096, (offset + row_bytes - 1) // 4096 + 1))
            bf16 = (np.frombuffer(payload, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
            bf64 = bf16.astype(np.float64)
            squared_source += visits * float(np.dot(bf64, bf64))
            for name, (qtype, encode, encoded) in codecs.items():
                encode(bf16.ctypes.data, encoded.ctypes.data, width)
                decoded = gguf.dequantize(encoded, qtype)
                delta = decoded.astype(np.float64) - bf64
                if not np.isfinite(delta).all():
                    raise ValueError(f"Nonfinite {name} row error")
                squared_errors[name] += visits * float(np.dot(delta, delta))
                maximum_errors[name] = max(maximum_errors[name], float(np.max(np.abs(delta))))

    result = {
        "ordered_token_bytes_sha256": hashlib.sha256(token_bytes).hexdigest(),
        "scope": "derived requests over full context including prefill; no live placement measurement",
        "contexts": chunks, "tokens_per_context": context, "lookups": sum(accesses.values()),
        "unique_rows": len(accesses), "table_rows": row_count,
        "native_file_4k_pages_intersected": len(pages),
        "bf16_bytes_read": len(accesses) * row_bytes,
    }
    if tuple(formats) == ("Q8_0",):
        result["visit_weighted_q8_relative_l2"] = (squared_errors["Q8_0"] / squared_source) ** 0.5 if squared_source else None
        result["max_q8_absolute_error"] = maximum_errors["Q8_0"]
    else:
        result["coordinates_digest"] = result.pop("ordered_token_bytes_sha256")
        result["reference_row_encodings"] = {
            name: {
                "bytes_per_row": encoded.size,
                "projected_table_payload_bytes": encoded.size * row_count,
                "visit_weighted_relative_l2": (squared_errors[name] / squared_source) ** 0.5 if squared_source else None,
                "maximum_absolute_error": maximum_errors[name],
            }
            for name, (_, _, encoded) in codecs.items()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("--formats", nargs="+", choices=ROW_CODECS, default=["Q8_0"])
    parser.add_argument("--project-pages", action="store_true", help="Derive file page counts without reading table payloads")
    args = parser.parse_args()
    print(json.dumps(audit(args.native, args.reference, args.library, args.formats, args.project_pages), indent=2))
