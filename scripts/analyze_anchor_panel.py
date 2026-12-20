"""Replay small packed and anchor-transfer campaigns without fitting on confirmation data."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
import sys


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def frontier(rows, objectives):
    return [r for r in rows if not any(
        all(s[k] <= r[k] for k in objectives) and any(s[k] < r[k] for k in objectives)
        for s in rows)]


def concordance(points):
    agreements = [(a - b) * (x - y) > 0 for (a, x), (b, y) in combinations(points, 2)
                  if a != b and x != y]
    return mean(agreements) if agreements else None


def transfer(validation, confirmation):
    def by_carrier(rows):
        table = {}
        for row in rows:
            if "kld" in row and row["carrier"] != "reference":
                table.setdefault(row["carrier"], {})[tuple(row["mask"])] = row["kld"][0]
        return table

    train, test = map(by_carrier, (validation, confirmation))
    output = {}
    for target, actual in test.items():
        zero = (0,) * len(next(iter(actual)))
        singleton = [m for m in actual if sum(m) == 1]
        candidates = [m for m in actual if sum(m) >= 2]
        if zero not in train[target] or not candidates:
            continue
        methods = {}
        for name, sources in (("local", [target]), ("Q8-transfer", ["Q8_0"]), ("pooled", list(train))):
            changes = {m: mean(train[s][m] - train[s][zero] for s in sources)
                       for m in singleton if all(m in train[s] and zero in train[s] for s in sources)}
            estimates = {m: actual[zero] + sum(changes[s] for s in singleton
                if all(x >= y for x, y in zip(m, s))) for m in candidates if len(changes) == len(singleton)}
            if not estimates:
                continue
            best = min(estimates, key=estimates.get)
            methods[name] = dict(mae=mean(abs(p - actual[m]) for m, p in estimates.items()),
                concordance=concordance([(p, actual[m]) for m, p in estimates.items()]),
                predicted_best=best, observed_best=min(estimates, key=actual.get), rows=[
                    dict(mask=m, predicted=p, actual=actual[m], residual=actual[m] - p)
                    for m, p in estimates.items()])
        output[target] = {"anchor": actual[zero], "methods": methods,
            "signed_single_changes": {''.join(map(str, m)): actual[m]-actual[zero] for m in singleton}}
    return output


def packed(root):
    development = read_rows(root / "output/qwen-development/requests.jsonl")
    low = root / "output/qwen-low-bit/requests.jsonl"
    if low.exists():
        development.extend(read_rows(low))
    measured = []
    for r in development:
        if "kld" in r:
            measured.append(dict(r, kld=r["kld"][0]))
    rows = {tuple(r["requested"]): r for r in measured}
    origin = rows["BF16", "BF16"]["kld"]
    pairs = []
    for (embedding, head), r in rows.items():
        if (embedding, "BF16") in rows and ("BF16", head) in rows and embedding != "BF16" and head != "BF16":
            pred = rows[embedding, "BF16"]["kld"] + rows["BF16", head]["kld"] - origin
            pairs.append(dict(pair=r["requested"], bytes=r["bytes"], predicted=pred,
                              observed=r["kld"], residual=r["kld"]-pred))
    seeds = [dict(pair=r["requested"], bytes=r["bytes"], predicted=r["kld"],
                  observed=r["kld"], residual=0) for r in measured if "BF16" in r["requested"]]
    caps = []
    for cap in (1_000_000_000, 1_050_000_000, 1_110_000_000, 1_165_000_000, 1_230_000_000,
                1_300_000_000, 1_500_000_000, 1_800_000_000):
        feasible = [r for r in measured if r["bytes"] <= cap]
        modeled = [p for p in pairs + seeds if p["bytes"] <= cap]
        if feasible:
            caps.append(dict(cap=cap, oracle=min(feasible, key=lambda r: (r["kld"], r["bytes"]))["label"],
                             axis_choice=min(modeled, key=lambda p: p["predicted"]) if modeled else None))
    return {"requests": len(development), "measurements": len(measured),
            "reused": sum("reused" in r for r in development),
            "failures": [r for r in development if "error" in r],
            "measured_frontier": sorted(frontier(measured, ("bytes", "kld")), key=lambda r:r["bytes"]),
            "axes": pairs, "axis_seed_count": len(seeds), "caps": caps,
            "axis_mae": mean(abs(p["residual"]) for p in pairs) if pairs else None,
            "axis_concordance": concordance([(p["predicted"],p["observed"]) for p in pairs]),
            "confirmation": read_rows(root / "output/qwen-confirmation/requests.jsonl")}


def main():
    root = Path(sys.argv[1])
    gemma = root / "output/gemma-transfer"
    sources = {name: read_rows(gemma / "confirmation" / f"{name}.jsonl") for name in ("native", "official")}
    objectives = {r["label"]: dict(label=r["label"], bytes=r["bytes"], native=r["kld"][0])
                  for r in sources["native"] if "kld" in r}
    for row in sources["official"]:
        if "kld" in row and row["label"] in objectives:
            objectives[row["label"]]["official"] = row["kld"][0]
    complete = [r for r in objectives.values() if "official" in r]
    practical_rows = read_rows(root / "evidence/gemma-task-outcomes.jsonl")
    additional_tasks = root / "evidence/gemma-phase2-task-outcomes.jsonl"
    if additional_tasks.exists():
        practical_rows.extend(read_rows(additional_tasks))
    practical = Counter(r["model"] for r in practical_rows)
    correct = Counter(r["model"] for r in practical_rows if r.get("correct"))
    print(json.dumps({
        "qwen": packed(root),
        "gemma": {
            "confirmation": sources,
            "prediction": {name: transfer(read_rows(gemma / "validation" / f"{name}.jsonl"), rows)
                           for name, rows in sources.items()},
            "dual_frontier": sorted(frontier(complete, ("bytes","native","official")), key=lambda r:r["bytes"]),
            "all_objectives": sorted(complete, key=lambda r:r["bytes"]),
            "direct_q4": read_rows(gemma / "confirmation/local-q4-direct.jsonl"),
            "practical": {name: {"correct":correct[name],"tasks":n} for name,n in practical.items()},
        },
        "lfm": read_rows(root / "output/lfm-transfer/confirmation/native.jsonl"),
    }, indent=2))


if __name__ == "__main__":
    main()
