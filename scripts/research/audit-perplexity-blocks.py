"""Recover context-block estimates from the pinned llama-perplexity comparison log.

The evaluator prints cumulative means rounded to five decimals. Differencing them
recovers block means with a rounding interval, not per-token distributions.
"""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

NUMBER = r"[+-]?\d+\.\d+"
RUN = re.compile(r"kl_divergence: computing over (\d+) chunks, n_ctx=(\d+), batch_size=(\d+), n_seq=(\d+)")
ROW = re.compile(
    rf"^\s*(\d+)\s+{NUMBER} ±\s*{NUMBER}\s+({NUMBER}) ±\s*(?:{NUMBER}|-?nan)"
    rf"\s+({NUMBER}) ±\s*{NUMBER}\s+{NUMBER} ±\s*{NUMBER}\s*%\s+{NUMBER} ±\s*{NUMBER}\s*%\s*$"
)
MEAN = re.compile(rf"^Mean\s+KLD:\s*({NUMBER})", re.MULTILINE)
LOG_RATIO = re.compile(rf"^Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*({NUMBER})", re.MULTILINE)


def block_interval(current: Decimal, previous: Decimal, index: int) -> dict:
    mean = index * current - (index - 1) * previous
    rounding = Decimal("0.000005") * (2 * index - 1)
    return {"estimate": float(mean), "rounding_lower": float(mean - rounding), "rounding_upper": float(mean + rounding)}


def audit(path: Path) -> dict:
    if path.stat().st_size > 32 * 1024**2:
        raise ValueError("Log exceeds the bounded audit size")
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    runs = RUN.findall(text)
    if len(runs) != 1:
        raise ValueError("Expected exactly one evaluator comparison")
    chunks, context, batch, sequences = map(int, runs[0])
    rows = [match.groups() for line in text.splitlines() if (match := ROW.fullmatch(line))]
    if chunks <= 0 or context < 4 or len(rows) != chunks:
        raise ValueError("Missing or inconsistent evaluator chunk rows")
    for summary, cumulative in ((MEAN, rows[-1][2]), (LOG_RATIO, rows[-1][1])):
        values = summary.findall(text)
        if len(values) != 1 or abs(Decimal(values[0]) - Decimal(cumulative)) > Decimal("0.0000055"):
            raise ValueError("Missing or inconsistent final evaluator statistics")

    blocks = []
    previous_ratio = previous_kld = Decimal(0)
    for index, (chunk, ratio, kld) in enumerate(rows, 1):
        if int(chunk) != index or any(len(value.split(".")[1]) != 5 for value in (ratio, kld)):
            raise ValueError("Unexpected chunk order or rounding precision")
        ratio, kld = Decimal(ratio), Decimal(kld)
        blocks.append({
            "chunk": index,
            "mean_reference_kld": block_interval(kld, previous_kld, index),
            "mean_log_perplexity_ratio": block_interval(ratio, previous_ratio, index),
        })
        previous_ratio, previous_kld = ratio, kld

    return {
        "log_sha256": hashlib.sha256(raw).hexdigest(),
        "context": context, "batch": batch, "parallel_sequences": sequences,
        "scored_positions_per_block": context - 1 - context // 2,
        "blocks": blocks,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    if len({path.name for path in args.logs}) != len(args.logs):
        parser.error("log basenames must be unique")
    print(json.dumps({path.name: audit(path) for path in args.logs}, indent=2))
