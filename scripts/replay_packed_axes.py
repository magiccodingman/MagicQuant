"""Freeze two-axis proposals from singleton evidence, then score against a withheld oracle."""
import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean

CAPS = (1_000_000_000, 1_050_000_000, 1_110_000_000, 1_165_000_000,
        1_230_000_000, 1_300_000_000, 1_500_000_000, 1_800_000_000)
SOURCE = ("BF16", "BF16")


def read_rows(paths):
    for path in paths:
        for line in path.read_text().splitlines():
            yield json.loads(line)


def observations(rows):
    return {tuple(row["requested"]): (row["bytes"], row["kld"][0])
            for row in rows if "kld" in row}


def propose(rows):
    if any("BF16" not in row["requested"] for row in rows):
        raise ValueError("proposal evidence must contain only source and singleton requests")
    seeds = observations(rows)
    anchor_bytes, anchor_kld = seeds[SOURCE]
    predictions = []
    for left, right in product(sorted({pair[0] for pair in seeds}),
                               sorted({pair[1] for pair in seeds})):
        left_bytes, left_kld = seeds[left, "BF16"]
        right_bytes, right_kld = seeds["BF16", right]
        predictions.append({"pair": [left, right], "bytes": left_bytes + right_bytes - anchor_bytes,
                            "kld": left_kld + right_kld - anchor_kld})
    choices = []
    for cap in CAPS:
        best = min((row for row in predictions if row["bytes"] <= cap),
                   key=lambda row: (row["kld"], row["bytes"], row["pair"]), default=None)
        choices.append({"ceiling": cap, "proposal": best})
    return {"seed_requests": len(rows), "seed_measurements": len(seeds),
            "additional_distinct_proposals": len({tuple(row["proposal"]["pair"]) for row in choices
                                                  if row["proposal"] and tuple(row["proposal"]["pair"]) not in seeds}),
            "choices": choices, "predictions": predictions}


def score(policy, actual):
    outcomes = []
    for choice in policy["choices"]:
        cap, prediction = choice["ceiling"], choice["proposal"]
        winner = min((pair for pair, values in actual.items() if values[0] <= cap),
                     key=lambda pair: (actual[pair][1], actual[pair][0], pair), default=None)
        proposed = tuple(prediction["pair"]) if prediction else None
        measured = actual.get(proposed)
        outcomes.append(dict(choice, oracle_winner=winner, measured=measured,
                             fits=measured[0] <= cap if measured is not None else None,
                             recovered=proposed == winner if measured is not None else None))
    errors = [(abs(row["bytes"] - actual[tuple(row["pair"])][0]),
               abs(row["kld"] - actual[tuple(row["pair"])][1]))
              for row in policy["predictions"]
              if tuple(row["pair"]) in actual and "BF16" not in row["pair"]]
    return {"oracle_measurements": len(actual), "paired_predictions": len(errors),
            "size_mae_bytes": mean(error[0] for error in errors) if errors else None,
            "max_size_error_bytes": max((error[0] for error in errors), default=None),
            "kld_mae": mean(error[1] for error in errors) if errors else None, "caps": outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("propose", "score"))
    parser.add_argument("policy", type=Path)
    parser.add_argument("observations", type=Path, nargs="+")
    args = parser.parse_args()
    rows = list(read_rows(args.observations))
    if args.stage == "propose":
        with args.policy.open("x") as output:
            json.dump(propose(rows), output, indent=2)
    else:
        print(json.dumps(score(json.loads(args.policy.read_text()), observations(rows)), indent=2))


if __name__ == "__main__":
    main()
