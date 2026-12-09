#!/usr/bin/env python3
"""Extract numeric phase markers from retained llama-perplexity logs."""
import argparse
import json
from pathlib import Path
import re


TIMESTAMP = r"(?<![\d.])(\d+)\.(\d{2})\.(\d{3})\.(\d{3}) [IWE] "
STAMP = re.compile(TIMESTAMP)
SCORE = re.compile(r"(kl_divergence|perplexity):\s+([0-9.]+) seconds per pass")
CHUNKS = re.compile(r"computing over (\d+) chunks, n_ctx=(\d+), batch_size=(\d+), n_seq=(\d+)")


def extract(path):
    metrics = {}
    for line in path.read_text(errors="replace").splitlines():
        matches = list(STAMP.finditer(line))
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(line)
            message = line[match.end():end]
            minute, second, millis, micros = map(int, match.groups())
            stamp = minute * 60 + second + millis / 1000 + micros / 1e6
            if "llama threadpool init" in message:
                metrics["threadpool_init_clock_seconds"] = stamp
            if panel := CHUNKS.search(message):
                metrics.update(zip(("chunks", "context_tokens", "batch_tokens", "sequences"), map(int, panel.groups())))
                metrics["start_scoring_clock_seconds"] = stamp
            if score := SCORE.search(message):
                metrics.update(mode=score[1], reported_seconds_per_pass=float(score[2]),
                               pass_estimate_clock_seconds=stamp)
            if "Final estimate: PPL" in message:
                metrics["final_ppl_clock_seconds"] = stamp
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    logs = sorted(set(args.root.rglob("perplexity_*.log")) | set(args.root.rglob("probe_ppl_capacity_*.log")))
    evidence = {str(path.relative_to(args.root)): data for path in logs if (data := extract(path))}
    print(json.dumps({
        "logs_examined": len(logs),
        "logs_with_markers": len(evidence),
        "logs": evidence,
        "limitations": "Times are relative to the native logger. Phase markers depend on runtime logging. Pass estimates are not complete inference wall time. No corpus, logits, or raw lines are emitted.",
    }, indent=2))


if __name__ == "__main__":
    main()
