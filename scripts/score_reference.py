"""Score prepared GGUFs against an independent reference with conservative tokenizer checks."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import struct


def model_contract(path):
    from gguf import GGUFReader

    reader = GGUFReader(path)
    architecture = reader.fields["general.architecture"].contents()
    tokenizer = {}
    for name, field in reader.fields.items():
        if not name.startswith("tokenizer.") or name.startswith("tokenizer.chat_template"):
            continue
        digest = sha256()
        for index in field.data:
            value = field.parts[int(index)].tobytes()
            digest.update(struct.pack("<Q", len(value)))
            digest.update(value)
        tokenizer[name] = (tuple(kind.name for kind in field.types), digest.hexdigest())
    tensors = {item.name: item for item in reader.tensors}
    output = tensors.get("output.weight", tensors.get("token_embd.weight"))
    if output is None or len(output.shape) != 2:
        raise ValueError(f"Cannot establish output dimensions for {path.name}")
    vocabulary = int(output.shape[1])
    tokens = reader.fields.get("tokenizer.ggml.tokens")
    if tokens is None or len(tokens.data) != vocabulary:
        raise ValueError(f"Token count and output vocabulary differ for {path.name}")
    context = reader.fields[f"{architecture}.context_length"].contents()
    return {"architecture": architecture, "vocabulary": vocabulary,
            "context": int(context), "tokenizer": tokenizer}


def compatibility(left, right, context):
    problems = [key for key in ("architecture", "vocabulary") if left[key] != right[key]]
    if context <= 0 or context > min(left["context"], right["context"]):
        problems.append("context")
    for key in sorted(left["tokenizer"].keys() | right["tokenizer"].keys()):
        if left["tokenizer"].get(key) != right["tokenizer"].get(key):
            problems.append(key)
    if not left["tokenizer"] or "tokenizer.ggml.tokens" not in left["tokenizer"]:
        problems.append("missing token table")
    return problems


def token_header(path):
    with path.open("rb") as stream:
        header = stream.read(20)
        if len(header) != 20 or header[:8] != b"_logits_":
            raise ValueError("Invalid reference logits header")
        context, vocab, chunks = struct.unpack("<iii", header[8:])
        if min(context, vocab, chunks) <= 0:
            raise ValueError("Invalid reference logits dimensions")
        remaining = 4 * context * chunks
        digest = sha256()
        while remaining:
            block = stream.read(min(remaining, 1024 * 1024))
            if not block:
                raise ValueError("Incomplete reference token sequence")
            digest.update(block)
            remaining -= len(block)
    return (context, vocab, chunks, digest.hexdigest())


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def main():
    from packed_pair_oracle import metric, run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("candidate", type=Path, nargs="+")
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--chunks", type=int, default=4)
    args = parser.parse_args()
    reference_contract = model_contract(args.reference)
    for artifact in args.candidate:
        problems = compatibility(reference_contract, model_contract(artifact), args.context)
        if problems:
            parser.error(f"{artifact.name} is incompatible with {args.reference.name}: {', '.join(problems)}")
    if args.chunks <= 0:
        parser.error("--chunks must be positive")
    args.run.mkdir(parents=True, exist_ok=False)
    evaluator = args.bin / "llama-perplexity"
    common = [str(evaluator), "-f", str(args.corpus), "-c", str(args.context),
              "--chunks", str(args.chunks), "-ngl", "99", "-t", "8"]
    logits = args.run / "reference.logits"
    reference_command = common + ["-m", str(args.reference), "--kl-divergence-base", str(logits)]
    code, seconds = run(reference_command, args.run / "reference.log")
    if code:
        raise RuntimeError("Reference evaluation failed")
    context, vocab, chunks, token_digest = token_header(logits)
    if (context, vocab, chunks) != (args.context, reference_contract["vocabulary"], args.chunks):
        raise ValueError("Reference logits differ from the requested dimensions")
    protocol = {"reference_sha256": digest(args.reference), "corpus_sha256": digest(args.corpus),
                "evaluator_sha256": digest(evaluator), "logits_sha256": digest(logits),
                "token_sequence_sha256": token_digest, "reference_seconds": seconds,
                "reference_command": reference_command}
    (args.run / "protocol.json").write_text(json.dumps(protocol, indent=2))
    with (args.run / "results.jsonl").open("w") as output:
        for index, artifact in enumerate(args.candidate):
            log = args.run / f"candidate-{index}.log"
            command = common + ["-m", str(artifact), "--kl-divergence", "--kl-divergence-base", str(logits)]
            code, seconds = run(command, log)
            result = {"artifact": str(artifact), "sha256": digest(artifact), "command": command,
                      "returncode": code, "seconds": seconds}
            try:
                if code:
                    raise ValueError(f"evaluator exit {code}")
                text = log.read_text()
                result.update(kld=metric(text, "Mean    KLD"), ppl=metric(text, "Mean PPL(Q)"))
            except ValueError as error:
                result["error"] = str(error)
            output.write(json.dumps(result) + "\n")
            output.flush()
            if "error" in result:
                raise RuntimeError(f"Candidate evaluation failed for {artifact.name}: {result['error']}")


if __name__ == "__main__":
    main()
