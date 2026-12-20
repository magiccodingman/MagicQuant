"""Measure a frozen packed GGUF's two-tensor frontier using explicit assignments."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import subprocess
import time

import gguf

NAMES = ("token_embd.weight", "output.weight")
TYPES = ("BF16", "Q8_0", "Q6_K", "Q5_K", "Q5_0", "Q4_K", "Q4_0", "IQ4_NL", "IQ4_XS")


def inventory(path):
    return {t.name: t for t in gguf.GGUFReader(path).tensors}


def identity(tensor):
    return (tensor.tensor_type.name, tuple(map(int, tensor.shape)),
            int(tensor.n_bytes), sha256(memoryview(tensor.data).cast("B")).hexdigest())


def run(command, log):
    start = time.monotonic()
    with log.open("w") as output:
        result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT)
    return result.returncode, round(time.monotonic() - start, 3)


def metric(log, label):
    match = re.search(re.escape(label) + r"\s*:\s*([0-9.eE+-]+)\s*±\s*([0-9.eE+-]+)", log)
    if not match:
        raise ValueError(f"Missing {label}")
    return tuple(map(float, match.groups()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "bin", "corpus", "run"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--chunks", type=int, default=4)
    parser.add_argument("--split", default="development")
    parser.add_argument("--pairs", type=Path, help="JSON list of two-element assignment arrays")
    args = parser.parse_args()
    root = args.run
    root.mkdir(parents=True, exist_ok=False)
    original = inventory(args.source)
    if any(original[name].tensor_type.name != "BF16" for name in NAMES):
        raise ValueError("This protocol requires two BF16 eligible tensors")
    frozen = {name: identity(t) for name, t in original.items() if name not in NAMES}
    (root / "immutable.json").write_text(json.dumps(frozen, indent=2))
    reference = root / "reference.logits"
    common = [str(args.bin / "llama-perplexity"), "-f", str(args.corpus), "-c", "512",
              "--chunks", str(args.chunks), "-ngl", "99", "-t", "8"]
    rc, elapsed = run(common + ["-m", str(args.source), "--kl-divergence-base", str(reference)],
                      root / "reference.log")
    if rc:
        raise RuntimeError("Reference evaluation failed")
    pairs = json.loads(args.pairs.read_text()) if args.pairs else list(product(TYPES, repeat=2))
    (root / "protocol.json").write_text(json.dumps(dict(split=args.split, context=512,
        chunks=args.chunks, pairs=pairs, source=str(args.source), corpus=str(args.corpus),
        reference_seconds=elapsed, frozen=len(frozen)), indent=2))
    evaluated = {}
    with (root / "requests.jsonl").open("w") as ledger:
        for pair in pairs:
            label = "__".join(pair)
            artifact = root / (label + ".gguf")
            row = {"requested": pair, "label": label}
            try:
                if tuple(pair) == ("BF16", "BF16"):
                    artifact = args.source
                    row["build_seconds"] = 0
                else:
                    command = [str(args.bin / "llama-quantize")]
                    for name, kind in [(n, f[0]) for n, f in frozen.items()] + list(zip(NAMES, pair)):
                        command.extend(("--tensor-type", f"^{re.escape(name)}$={kind}"))
                    rc, row["build_seconds"] = run(command + [str(args.source), str(artifact), "Q4_0", "12"],
                                                   root / (label + ".build.log"))
                    if rc:
                        raise RuntimeError(f"quantizer exit {rc}")
                actual = inventory(artifact)
                if set(actual) != set(original) or any(identity(actual[n]) != f for n, f in frozen.items()):
                    raise RuntimeError("immutable tensor mismatch")
                row["verified_immutable"] = len(frozen)
                row["bytes"] = artifact.stat().st_size
                row["effective"] = [identity(actual[n]) for n in NAMES]
                row["types"] = dict(Counter(t.tensor_type.name for t in actual.values()))
                key = tuple((x[0], x[3]) for x in row["effective"])
                if key in evaluated:
                    row.update(reused=evaluated[key])
                else:
                    log = root / (label + ".eval.log")
                    rc, row["evaluate_seconds"] = run(common + ["-m", str(artifact), "--kl-divergence",
                                "--kl-divergence-base", str(reference)], log)
                    if rc:
                        raise RuntimeError(f"evaluator exit {rc}")
                    raw = log.read_text()
                    row["kld"] = metric(raw, "Mean    KLD")
                    row["ppl"] = metric(raw, "Mean PPL(Q)")
                    evaluated[key] = label
            except (RuntimeError, ValueError) as exc:
                row["error"] = str(exc)
            finally:
                if artifact != args.source and args.split == "development":
                    artifact.unlink(missing_ok=True)
            ledger.write(json.dumps(row) + "\n")
            ledger.flush()


if __name__ == "__main__":
    main()
