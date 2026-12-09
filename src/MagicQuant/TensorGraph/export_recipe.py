"""Write an exact standalone GGUF from a MagicQuant inventory recipe."""
import errno
import hashlib
import json
import os
import shutil
import sys

import gguf


def metadata(reader):
    return {
        key: (field.types, tuple(field.parts[i].tobytes() for i in field.data))
        for key, field in reader.fields.items()
        if not key.startswith("GGUF.")
    }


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


def export(request):
    primary = gguf.GGUFReader(request["Primary"])
    verify_directory(request["Primary"], primary, request["DirectorySha256"])
    fields = primary.fields
    if primary.byte_order != "I" or any(key.startswith("split.") for key in fields):
        raise ValueError("Standalone export requires an unsplit little-endian primary GGUF")
    readers = {request["Primary"]: primary}
    maps = {request["Primary"]: {tensor.name: tensor for tensor in primary.tensors}}
    selected = request["Sources"]
    indexed_lengths = request.get("IndexedLengths")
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
            if chosen.shape.tolist() != tensor.shape.tolist():
                raise ValueError(f"Donor shape differs for {tensor.name}")
            writer.add_tensor_info(chosen.name, chosen.data.shape, chosen.data.dtype,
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
            for chosen in tensors:
                writer.write_tensor_data(chosen.data)
    finally:
        writer.close()

    verify_directory(request["Primary"], primary, request["DirectorySha256"])
    if measurement:
        with open(measurement, "w", encoding="utf-8") as report:
            json.dump({"SerializedBytes": serialized_bytes, "TensorPayloadBytes": sum(lengths)}, report)
    elif metadata(gguf.GGUFReader(request["Output"])) != metadata(primary):
        raise ValueError("Serialized metadata differs from the primary model")


with open(sys.argv[1], encoding="utf-8") as stream:
    export(json.load(stream))
