#!/usr/bin/env python3
"""Qualify a patched Linux collector with the upstream stories260K-f32 CPU fixture."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import time


def inspect(path):
    from gguf import GGUFReader

    reader = GGUFReader(path)
    fields = reader.fields
    assert fields["general.type"].contents() == "imatrix"
    assert fields["imatrix.chunk_size"].contents() == 64
    return reader, fields["imatrix.chunk_count"].contents(), fields["imatrix.datasets"].contents()


def compare(left, right, coverage):
    import numpy as np

    first, first_count, first_datasets = inspect(left)
    second, second_count, second_datasets = inspect(right)
    assert first_count == second_count == coverage
    assert first_datasets == second_datasets and len(first_datasets) == 1
    a = {tensor.name: tensor for tensor in first.tensors}
    b = {tensor.name: tensor for tensor in second.tensors}
    assert a.keys() == b.keys() and a
    for name in a:
        assert a[name].tensor_type == b[name].tensor_type, name
        assert np.array_equal(a[name].data, b[name].data, equal_nan=True), name


def interrupt_on_fsync(directory, command, env, destination):
    shim = directory / "stop-at-fsync.c"
    shim.write_text(
        "#include <fcntl.h>\n#include <stdlib.h>\n#include <unistd.h>\n"
        "int fsync(int fd) {\n"
        "    (void) fd;\n"
        '    int marker = open(getenv("MQ_TEST_FSYNC_MARKER"), O_CREAT | O_WRONLY, 0600);\n'
        "    if (marker < 0) _exit(90);\n"
        "    close(marker);\n"
        "    for (;;) pause();\n"
        "}\n"
    )
    library = directory / "stop-at-fsync.so"
    subprocess.run(["cc", "-shared", "-fPIC", str(shim), "-o", str(library)], check=True)
    marker = directory / "fsync-reached"
    previous = destination.read_bytes()
    with (directory / "interrupted.log").open("w") as log:
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                              env={**env, "LD_PRELOAD": str(library), "MQ_TEST_FSYNC_MARKER": str(marker)}) as process:
            try:
                deadline = time.monotonic() + 10
                while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(.02)
                assert marker.exists(), "collector did not reach checkpoint fsync"
                assert destination.read_bytes() == previous
                assert any(directory.glob(destination.name + ".partial.*"))
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=5)
    assert destination.read_bytes() == previous


def qualify(binary, model, root):
    corpus = root / "corpus.txt"
    corpus.write_text(("Once upon a time, Lily and her brother walked through a forest. "
                       "They looked under the trees and found a little red bird.\n") * 256)
    control = root / "continuous.gguf"
    resumed = root / "resumed.gguf"
    stock = root / "ordinary.gguf"
    ordinary = {**os.environ, "ROCR_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""}
    ordinary.pop("MQ_IMATRIX_CHECKPOINT_INTERVAL", None)
    ordinary.pop("MQ_IMATRIX_CHECKPOINT_IDENTITY", None)
    ordinary.pop("MQ_IMATRIX_CHECKPOINT_KEEP", None)
    identity = "a" * 64
    durable = {**ordinary, "MQ_IMATRIX_CHECKPOINT_INTERVAL": "2", "MQ_IMATRIX_CHECKPOINT_IDENTITY": identity}

    def command(output, *extra):
        return [str(binary), "--device", "none", "-ngl", "0", "-m", str(model), "-f", str(corpus),
                "-o", str(output), "--output-format", "gguf", "-c", "64", "-b", "64",
                "-ub", "32", "-t", "1", "-fa", "off", "--fit", "off", *extra]

    def run(output, env, *extra):
        with output.with_suffix(".log").open("w") as log:
            subprocess.run(command(output, *extra), env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=30)

    run(control, durable, "--chunks", "6")
    snapshots = [Path(f"{control}.at_{index}") for index in (2, 4, 6)]
    for index, snapshot in zip((2, 4, 6), snapshots):
        loaded, count, _ = inspect(snapshot)
        assert count == index
        assert loaded.fields["magicquant.imatrix.identity"].contents() == identity
    run(resumed, durable, "--in-file", str(snapshots[1]), "--chunk", "4", "--chunks", "2")
    compare(control, resumed, 6)
    invalid = root / "incompatible.gguf"
    failed = subprocess.run(command(invalid, "--in-file", str(snapshots[1]), "--chunk", "4", "--chunks", "2"),
                            env={**durable, "MQ_IMATRIX_CHECKPOINT_IDENTITY": "b" * 64},
                            capture_output=True, text=True, timeout=10)
    assert failed.returncode and "incompatible run identity" in failed.stderr
    assert not invalid.exists()
    run(stock, ordinary, "--chunks", "6")
    compare(control, stock, 6)
    assert not Path(f"{stock}.at_2").exists()
    targeted = root / "targeted.gguf"
    run(targeted, ordinary, "--chunks", "6", "--collect-tensors", "output.weight")
    import numpy as np

    stock_metadata, stock_count, _ = inspect(stock)
    targeted_metadata, targeted_count, _ = inspect(targeted)
    assert targeted_count == stock_count
    original = {tensor.name: tensor for tensor in stock_metadata.tensors}
    with_extra = {tensor.name: tensor for tensor in targeted_metadata.tensors}
    assert with_extra.keys() - original.keys() == {"output.weight." + suffix for suffix in ("in_sum", "in_sum2", "counts", "stats")}
    assert np.sum(with_extra["output.weight.counts"].data) > 0
    for name, tensor in original.items():
        assert np.array_equal(tensor.data, with_extra[name].data, equal_nan=True), name

    interrupt_on_fsync(root, command(control, "--chunks", "2"), durable, snapshots[0])
    compare(control, snapshots[2], 6)
    full = root / "full.gguf"
    run(full, durable)
    _, count, _ = inspect(full)
    assert count > 6
    one_short = root / "one-short.gguf"
    run(one_short, durable, "--chunks", str(count - 1))
    run(resumed, durable, "--in-file", str(one_short), "--chunk", str(count - 1))
    compare(full, resumed, count)
    run(resumed, durable, "--in-file", str(full), "--chunk", str(count))
    compare(full, resumed, count)

    parallel = root / "parallel.gguf"
    run(parallel, {**durable, "MQ_IMATRIX_CHECKPOINT_INTERVAL": "3"}, "--batch-size", "128", "--chunks", "6")
    assert inspect(Path(f"{parallel}.at_4"))[1] == 4
    assert inspect(Path(f"{parallel}.at_6"))[1] == 6
    run(resumed, durable, "--batch-size", "128", "--in-file", f"{parallel}.at_4", "--chunk", "4", "--chunks", "2")
    compare(parallel, resumed, 6)
    rolling = root / "rolling.gguf"
    run(rolling, {**durable, "MQ_IMATRIX_CHECKPOINT_KEEP": "2"}, "--chunks", "6")
    assert sorted(path.name for path in root.glob("rolling.gguf.at_*")) == [
        "rolling.gguf.at_4", "rolling.gguf.at_6"]
    compare(control, rolling, 6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="native-imatrix-test.") as directory:
        qualify(args.binary.resolve(), args.model.resolve(), Path(directory))
    print("Complete-chunk coverage, interrupted writes, restart equivalence, deduplicated metadata and ordinary collection passed.")
