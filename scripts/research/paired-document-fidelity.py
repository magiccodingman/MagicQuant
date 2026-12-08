"""Compute one-sided fidelity bounds for a preverified, paired confirmation cell.

Input JSON has a documents array. Each entry has document_sha256 and aligned
per-position arrays local_kld, control_absolute_kld, candidate_absolute_kld,
control_nll and candidate_nll. Adjacent blocks from a document belong in one
entry. Verify token coordinates, reference identities and execution route before
creating this input.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

FIELDS = (
    "local_kld", "control_absolute_kld", "candidate_absolute_kld",
    "control_nll", "candidate_nll",
)
METRICS = (
    "local_mean_kld_nats", "local_p95_kld_nats",
    "signed_absolute_mean_kld_increase_nats", "relative_perplexity_increase",
)


def summarize(documents):
    local, control_abs, candidate_abs, control_nll, candidate_nll = np.concatenate(documents, axis=1)
    return (
        float(local.mean()),
        float(np.quantile(local, 0.95, method="higher")),
        float((candidate_abs - control_abs).mean()),
        float(np.expm1((candidate_nll - control_nll).mean())),
    )


def paired_bounds(payload, *, min_documents, family_tests, draws, seed, confidence=0.95):
    if min_documents < 2 or family_tests < len(METRICS) or seed < 0 or not 0 < confidence < 1:
        raise ValueError("Supply the frozen document minimum, family size, seed and confidence.")
    tail_probability = (1 - confidence) / family_tests
    if draws * tail_probability < 20:
        raise ValueError("Increase bootstrap draws to resolve the adjusted tail.")
    documents = []
    identities = set()
    for row in payload["documents"]:
        identity = row["document_sha256"].lower()
        if not re.fullmatch(r"[a-f0-9]{64}", identity) or identity in identities:
            raise ValueError("Each paired document must have a distinct SHA-256.")
        identities.add(identity)
        values = np.asarray([row[key] for key in FIELDS], dtype=np.float64)
        if values.ndim != 2 or values.shape[1] == 0 or not np.isfinite(values).all() or np.any(values[3:] < 0):
            raise ValueError("Every document needs nonempty, finite and aligned per-position metrics.")
        documents.append(values)

    output = {
        "documents": len(documents), "minimum_documents": min_documents,
        "paired_positions": sum(row.shape[1] for row in documents),
        "family_tests": family_tests, "one_sided_family_confidence": confidence,
        "draws": draws, "seed": seed,
        "status": "inconclusive" if len(documents) < min_documents else "bounds-computed",
    }
    if len(documents) < min_documents:
        return output

    random = np.random.default_rng(seed)
    resampled = np.empty((draws, len(METRICS)), dtype=np.float64)
    for i in range(draws):
        indexes = random.integers(len(documents), size=len(documents))
        resampled[i] = summarize([documents[index] for index in indexes])
    bounds = np.quantile(resampled, 1 - tail_probability, axis=0, method="higher")
    output["point_estimates"] = dict(zip(METRICS, summarize(documents)))
    output["one_sided_upper_bounds"] = dict(zip(METRICS, map(float, bounds)))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_positions", type=Path)
    parser.add_argument("--min-documents", type=int, required=True)
    parser.add_argument("--family-tests", type=int, required=True)
    parser.add_argument("--draws", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    raw = args.paired_positions.read_bytes()
    result = paired_bounds(json.loads(raw), min_documents=args.min_documents,
                           family_tests=args.family_tests, draws=args.draws, seed=args.seed)
    result["paired_input_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(result, indent=2, allow_nan=False))
