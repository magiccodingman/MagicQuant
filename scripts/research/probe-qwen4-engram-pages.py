"""Touch a small matched set of mapped Engram pages without evicting cache."""
import argparse
from contextlib import ExitStack
import ctypes
import hashlib
import json
import mmap
from pathlib import Path
import resource
import runpy
import time

import gguf

ROWS = 64
TABLE = "per_layer_token_embd.weight"


def cache_probe(path, table, rows):
    page_size = mmap.PAGESIZE
    row_size = table.n_bytes // int(table.shape[1])
    offsets = {int(table.data_offset) + row * row_size + edge for row in rows for edge in (0, row_size - 1)}
    pages = sorted({offset - offset % page_size for offset in offsets})
    mincore = ctypes.CDLL(None, use_errno=True).mincore
    mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte))
    mincore.restype = ctypes.c_int

    def resident(mapping):
        flag = ctypes.c_ubyte()
        address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        if mincore(address, page_size, ctypes.byref(flag)) != 0:
            raise OSError(ctypes.get_errno(), "mincore failed")
        return bool(flag.value & 1)

    def counters():
        usage = resource.getrusage(resource.RUSAGE_SELF)
        io = dict(line.split(":") for line in Path("/proc/self/io").read_text().splitlines())
        return usage.ru_minflt, usage.ru_majflt, int(io["read_bytes"])

    def touch(mappings):
        before = counters()
        started = time.perf_counter_ns()
        for mapping in mappings:
            _ = mapping[0]
        duration_ns = time.perf_counter_ns() - started
        after = counters()
        return dict(elapsed_ns=duration_ns, **{
            name: newer - older for name, newer, older in zip(
                ("minor_faults", "major_faults", "storage_read_bytes"), after, before
            )
        })

    with path.open("rb") as source, ExitStack() as stack:
        file_bytes = path.stat().st_size
        mappings = [
            stack.enter_context(mmap.mmap(source.fileno(), min(page_size, file_bytes - offset),
                                          access=mmap.ACCESS_COPY, offset=offset))
            for offset in pages
        ]
        for mapping in mappings:
            mapping.madvise(mmap.MADV_RANDOM)
        initially_resident = sum(resident(mapping) for mapping in mappings)
        first = touch(mappings)
        after_first_resident = sum(resident(mapping) for mapping in mappings)
        warm = touch(mappings)
    return dict(
        page_size_bytes=page_size, selected_rows=len(rows), pages=len(pages),
        initially_resident_pages=initially_resident, first_access=first,
        resident_pages_after_first_access=after_first_resident, immediate_repeat=warm,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("sidecar", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    access_module = runpy.run_path(str(Path(__file__).with_name("audit-qwen4-engram-access.py")))
    _, native_table, tokens, _, _, accesses = access_module["derive_accesses"](args.native, args.reference)
    model = gguf.GGUFReader(args.sidecar)
    if len(model.tensors) != 1:
        raise ValueError("Expected a single-tensor Engram sidecar")
    sidecar_table = model.tensors[0]
    if (sidecar_table.name != TABLE or tuple(sidecar_table.shape) != tuple(native_table.shape)
            or sidecar_table.tensor_type != gguf.GGMLQuantizationType.Q8_0):
        raise ValueError("Engram sidecar metadata does not match the expected layout")
    if len(accesses) < ROWS:
        raise ValueError("Expected enough unique accessed rows for the probe")
    ordered = sorted(accesses)
    rows = [ordered[(i * len(ordered)) // ROWS] for i in range(ROWS)]
    print(json.dumps(dict(
        scope="One CPU-only mapped page probe per format; no cache flush, inference or runtime throughput claim",
        coordinates_digest=hashlib.sha256(tokens).hexdigest(),
        BF16=cache_probe(args.native, native_table, rows),
        Q8_0=cache_probe(args.sidecar, sidecar_table, rows),
    ), indent=2))


if __name__ == "__main__":
    main()
