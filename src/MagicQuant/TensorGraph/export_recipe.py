"""Write an exact standalone GGUF from a MagicQuant inventory recipe."""
import errno
import hashlib
import json
import os
import re
import shutil
import sys
import time

import gguf


def metadata(reader):
    return {
        key: (field.types, tuple(field.parts[i].tobytes() for i in field.data))
        for key, field in reader.fields.items()
        if not key.startswith("GGUF.")
    }


def metadata_fingerprint(reader):
    digest = hashlib.sha256(b"magicquant-gguf-metadata-v1")
    for key, field in sorted(reader.fields.items()):
        if key.startswith("GGUF."):
            continue
        digest.update(len(field.parts).to_bytes(8, "little"))
        for part in field.parts:
            data = part.tobytes()
            digest.update(len(data).to_bytes(8, "little"))
            digest.update(data)
    return digest.hexdigest()


def verify_directory(path, reader, expected):
    remaining = min(t.data_offset for t in reader.tensors)
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        while remaining:
            chunk = source.read(min(remaining, 1024 * 1024))
            if not chunk:
                raise ValueError("Truncated primary GGUF directory")
            digest.update(chunk)
            remaining -= len(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("Primary GGUF directory changed after inventory registration")


NATIVE_QUANTIZATION_FIELDS = {
    "general.file_type", "general.quantization_version", "quantize.imatrix.file",
    "quantize.imatrix.dataset", "quantize.imatrix.entries_count", "quantize.imatrix.chunks_count",
}


def projected_metadata(primary, projection):
    with open(projection["Path"], "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != projection["Sha256"]:
            raise ValueError("Native metadata sidecar changed after planning")
    native = gguf.GGUFReader(projection["Path"])
    if native.tensors or native.byte_order != "I":
        raise ValueError("Expected a little-endian native metadata sidecar without tensors")
    before, after = metadata(primary), metadata(native)
    for key in before.keys() | after.keys():
        if key not in NATIVE_QUANTIZATION_FIELDS and before.get(key) != after.get(key):
            raise ValueError(f"Native plan would change unsupported GGUF metadata: {key}")
    if not {"general.file_type", "general.quantization_version"} <= after.keys():
        raise ValueError("Native metadata sidecar is missing quantization fields")
    return native


class PacedTensorData:
    """Write contiguous tensor bytes without accumulating unused rate allowance."""

    def __init__(self, array, bytes_per_second):
        self.data = memoryview(array).cast("B")
        self.nbytes = self.data.nbytes
        self.bytes_per_second = bytes_per_second

    def tofile(self, stream):
        block_bytes = min(4 * 1024 * 1024, max(1, self.bytes_per_second // 4))
        for offset in range(0, self.nbytes, block_bytes):
            start = time.monotonic()
            block = self.data[offset:offset + block_bytes]
            if stream.write(block) != len(block):
                raise OSError("Short write while assembling GGUF data")
            remaining = len(block) / self.bytes_per_second - (time.monotonic() - start)
            if remaining > 0:
                time.sleep(remaining)


def export(request):
    primary = gguf.GGUFReader(request["Primary"])
    verify_directory(request["Primary"], primary, request["DirectorySha256"])
    if primary.byte_order != "I" or any(key.startswith("split.") for key in primary.fields):
        raise ValueError("Standalone export requires an unsplit little-endian primary GGUF")
    projection = request.get("NativeMetadata")
    header = projected_metadata(primary, projection) if projection else primary
    fields = header.fields
    readers = {request["Primary"]: primary}
    maps = {request["Primary"]: {tensor.name: tensor for tensor in primary.tensors}}
    selected = request["Sources"]
    indexed_lengths = request.get("IndexedLengths")
    indexed_shapes = request.get("IndexedShapes")
    if indexed_shapes is not None and (
        indexed_lengths is None or indexed_shapes.keys() != selected.keys()
    ):
        raise ValueError("Indexed shapes require the complete layout measurement")
    architecture = fields["general.architecture"].contents()
    if indexed_lengths is not None and (
        not request.get("Measurement")
        or indexed_lengths.keys() != selected.keys()
        or any(not isinstance(size, int) or size <= 0 for size in indexed_lengths.values())
    ):
        raise ValueError("Invalid indexed layout measurement")
    names = maps[request["Primary"]].keys()
    if not selected or not selected.keys() <= names or (not request["Pack"] and selected.keys() != names):
        raise ValueError("Recipe and primary tensor inventories differ")

    writer = gguf.GGUFWriter(request["Output"], fields["general.architecture"].contents())
    tensors = []
    try:
        for name, field in fields.items():
            if name == "general.alignment":
                writer.add_custom_alignment(field.contents())
            elif not name.startswith("GGUF.") and name != "general.architecture":
                writer.add_key_value(name, field.contents(), field.types[0],
                                     field.types[-1] if len(field.types) > 1 else None)
        for tensor in primary.tensors:
            if tensor.name not in selected:
                continue
            filename = selected[tensor.name]
            if filename not in maps:
                readers[filename] = gguf.GGUFReader(filename)
                if readers[filename].byte_order != "I":
                    raise ValueError(f"Big-endian tensor donor: {filename}")
                maps[filename] = {item.name: item for item in readers[filename].tensors}
            chosen = maps[filename][tensor.name]
            canonical_gate = (
                architecture == "qwen4exp"
                and re.fullmatch(r"blk\.[0-9]+\.ffn_gate_inp_shexp\.weight", tensor.name)
                and tensor.tensor_type == chosen.tensor_type == gguf.GGMLQuantizationType.F32
                and tensor.shape.tolist() == [2048, 1]
            )
            if chosen.shape.tolist() != tensor.shape.tolist() and not (
                canonical_gate and chosen.shape.tolist() == [2048]
                and memoryview(tensor.data).cast("B") == memoryview(chosen.data).cast("B")
            ):
                raise ValueError(f"Donor shape differs for {tensor.name}")
            data_shape = chosen.data.shape
            if indexed_shapes is not None:
                indexed_shape = indexed_shapes[chosen.name]
                if indexed_shape != ",".join(map(str, chosen.shape)):
                    if not canonical_gate or indexed_shape != "2048" or indexed_lengths[chosen.name] != 8192:
                        raise ValueError(f"Unsupported projected shape for {chosen.name}")
                    data_shape = (2048,)
            writer.add_tensor_info(chosen.name, data_shape, chosen.data.dtype,
                                   chosen.n_bytes, chosen.tensor_type)
            tensors.append(chosen)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        header_extent = os.path.getsize(request["Output"])
        alignment = writer.data_alignment

        def padded(size):
            return (size + alignment - 1) // alignment * alignment

        # Directory fields for offsets and types have fixed width. The primary
        # gives names, shapes, metadata and alignment, and inventory gives
        # encoded lengths without opening the physical donor files.
        lengths = ([indexed_lengths[chosen.name] for chosen in tensors]
                   if indexed_lengths is not None else [int(chosen.n_bytes) for chosen in tensors])
        serialized_bytes = padded(header_extent) + sum(map(padded, lengths))
        measurement = request.get("Measurement")
        if not measurement:
            required = serialized_bytes - header_extent
            parent = os.path.dirname(os.path.abspath(request["Output"]))
            free = shutil.disk_usage(parent).free
            if free < required:
                raise OSError(errno.ENOSPC, f"GGUF requires {required} additional bytes; filesystem has {free}",
                              request["Output"])
            limit = os.environ.get("MAGICQUANT_RECIPE_WRITE_MIB_PER_SECOND")
            bytes_per_second = None if limit is None else int(limit) * 1024 * 1024
            if bytes_per_second is not None and bytes_per_second <= 0:
                raise ValueError("Recipe write rate must be a positive integer in MiB/s")
            for chosen in tensors:
                data = chosen.data if bytes_per_second is None else PacedTensorData(chosen.data, bytes_per_second)
                writer.write_tensor_data(data)
    finally:
        writer.close()

    verify_directory(request["Primary"], primary, request["DirectorySha256"])
    if measurement:
        result = {"SerializedBytes": serialized_bytes, "TensorPayloadBytes": sum(lengths),
                  "AlignedHeaderBytes": padded(header_extent), "Alignment": alignment}
        if projection:
            result["ProjectedMetadataSha256"] = metadata_fingerprint(header)
        with open(measurement, "w", encoding="utf-8") as report:
            json.dump(result, report)
    elif metadata(gguf.GGUFReader(request["Output"])) != metadata(header):
        raise ValueError("Serialized metadata differs from the verified header")


with open(sys.argv[1], encoding="utf-8") as stream:
    export(json.load(stream))
