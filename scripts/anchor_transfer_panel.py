"""Construct matched exact-map cells and evaluate separate reference distributions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import re

from packed_pair_oracle import inventory, metric, run

CARRIERS = ("Q8_0", "Q4_K_M", "Q4_0")
GROUPS = {
    "attention-output": re.compile(r"blk\.\d+\.attn_output\.weight"),
    "ffn-down": re.compile(r"blk\.\d+\.ffn_down\.weight"),
    "ffn-up-gate": re.compile(r"blk\.\d+\.ffn_(?:gate|up)\.weight"),
}


def types(path):
    return {name: tensor.tensor_type.name for name, tensor in inventory(path).items()}


def build(args):
    args.run.mkdir(parents=True)
    donor = args.run / "donor.gguf"
    rc, _ = run([str(args.bin / "llama-quantize"), str(args.source), str(donor), "Q6_K", "12"],
                args.run / "donor.log")
    if rc:
        raise RuntimeError("Donor quantization failed")
    donor_types = types(donor)
    paths = {key: args.stocks / f"{args.stock_prefix}{key}.gguf" for key in args.carrier or CARRIERS}
    carriers = {key: types(path) for key, path in paths.items()}
    groups = args.group or list(GROUPS)
    edits = [{n: k for n, k in donor_types.items() if GROUPS[group].fullmatch(n)} for group in groups]
    (args.run / "patches.json").write_text(json.dumps(dict(zip(groups, edits)), indent=2))
    if not all(edits):
        raise RuntimeError("A semantic group was empty")

    def cell(job):
        carrier, mask = job
        label = f"{carrier}__{''.join(map(str, mask))}"
        layout = dict(carriers[carrier])
        for enabled, patch in zip(mask, edits):
            if enabled:
                layout.update(patch)
        if not any(mask):
            return {"label": label, "carrier": carrier, "mask": mask,
                    "path": str(paths[carrier]), "types": layout, "build_seconds": 0}
        target = args.run / (label + ".gguf")
        cmd = [str(args.bin / "llama-quantize")]
        for name, kind in sorted(layout.items()):
            cmd.extend(("--tensor-type", f"^{re.escape(name)}$={kind}"))
        returncode, elapsed = run(cmd + [str(args.source), str(target), carrier, "8"],
                                  args.run / (label + ".build.log"))
        actual = types(target) if returncode == 0 else {}
        differences = sorted(n for n in set(actual) | set(layout) if actual.get(n) != layout.get(n))
        return {"label": label, "carrier": carrier, "mask": mask, "path": str(target),
                "types": actual, "requested_types": layout, "build_seconds": elapsed,
                "returncode": returncode, "differences": differences}

    with ThreadPoolExecutor(max_workers=2) as workers:
        cells = list(workers.map(cell, product(carriers, product((0, 1), repeat=len(groups)))))
    (args.run / "maps.json").write_text(json.dumps(cells, indent=2))


def evaluate(args):
    cells = json.loads((args.run / "maps.json").read_text())
    prefix = [str(args.bin / "llama-perplexity"), "-f", str(args.corpus), "-c", "512",
              "--chunks", str(args.chunks), "-ngl", "99", "-t", "8"]
    side = args.run / args.split
    side.mkdir()
    comparisons = args.run / "comparisons.json"
    verification_cases = list(cells)
    if not args.native_only:
        verification_cases.extend([
            {"label": "Native BF16", "carrier": "reference", "mask": [], "path": str(args.source)},
            {"label": "Official Q4_0", "carrier": "reference", "mask": [], "path": str(args.official)},
        ])
        if args.split == "confirmation" and comparisons.exists():
            verification_cases.extend({"label": label, "path": path, "carrier": "reference", "mask": []}
                                      for label, path in json.loads(comparisons.read_text()).items())
    references = [("native", args.source, verification_cases)]
    if not args.native_only:
        references.append(("official", args.official, verification_cases))
        if args.split == "confirmation":
            direct_cases = [case for case in cells if case["carrier"] == "Q4_0"]
            if direct_cases:
                anchor = next(case["path"] for case in direct_cases if not any(case["mask"]))
                references.append(("local-q4-direct", Path(anchor), direct_cases))
    for key, artifact, cases in references:
        ref = side / f"{key}.logits"
        rc, _ = run(prefix + ["-m", str(artifact), "--kl-divergence-base", str(ref)], side / f"{key}.log")
        if rc:
            raise RuntimeError(f"Reference evaluation failed for {key}")
        with (side / f"{key}.jsonl").open("w") as output:
            for cell in cases:
                if cell.get("differences"):
                    continue
                path = Path(cell["path"])
                log = side / f"{key}-{cell['label']}.log"
                rc, seconds = run(prefix + ["-m", str(path), "--kl-divergence", "--kl-divergence-base", str(ref)], log)
                row = {k: cell[k] for k in ("label", "carrier", "mask")}
                row.update(bytes=path.stat().st_size, seconds=seconds, returncode=rc)
                if rc == 0:
                    row.update(kld=metric(log.read_text(), "Mean    KLD"), ppl=metric(log.read_text(), "Mean PPL(Q)"))
                output.write(json.dumps(row) + "\n")
                output.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "evaluate"))
    for name in ("bin", "run", "source", "stocks", "official", "corpus"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--chunks", default=4, type=int)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--carrier", action="append", choices=CARRIERS)
    parser.add_argument("--group", action="append", choices=tuple(GROUPS))
    parser.add_argument("--stock-prefix", default="gemma-qat-")
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    (build if args.stage == "build" else evaluate)(args)


if __name__ == "__main__":
    main()
