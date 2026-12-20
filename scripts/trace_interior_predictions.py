"""Audit persisted interior-window eligibility without consuming benchmark outcomes."""
import argparse
import json
from pathlib import Path


def trace(rows, smaller, larger, windows, epsilon, zone_fraction, required_gain_fraction):
    low_size, low_kld = smaller
    high_size, high_kld = larger
    span = high_size - low_size
    if span <= 0:
        raise ValueError("interior endpoints must be ordered by size")
    required_gain = max(epsilon, abs(low_kld - high_kld) * required_gain_fraction)
    results = []
    for row in rows:
        size = row["PredictedSizeBytes"]
        kld = row["FinalPredictedKld"]
        if kld is None:
            kld = row["PredictedKld"]
        fraction = (size - low_size) / span
        line = low_kld + fraction * (high_kld - low_kld)
        gain = line - kld
        in_window = any(low <= size <= high for low, high in windows)
        if row["IsProtectedAnchor"]:
            decision = "protected anchor"
        elif not in_window:
            decision = "outside covered windows"
        elif gain <= epsilon:
            decision = "below required improvement over predicted line"
        elif max(0, fraction) <= zone_fraction and gain < required_gain:
            decision = "insufficient near-anchor gain"
        else:
            decision = "eligible for prioritization"
        results.append({"rank": row["PredictionRank"], "map_id": row["map_id"], "bytes": size,
                        "predicted_kld": kld, "line": line, "gain": gain, "decision": decision})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("policy", type=Path)
    args = parser.parse_args()
    print(json.dumps(trace(json.loads(args.rows.read_text()), **json.loads(args.policy.read_text())), indent=2))


if __name__ == "__main__":
    main()
