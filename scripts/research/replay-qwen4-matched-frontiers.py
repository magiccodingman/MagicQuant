"""Replay the matched Qwen4 development frontiers without opening a model."""
import argparse
import json
from pathlib import Path

RECEIPTS = (
    "ple-loader-metadata",
    "component-development",
    "native-self-six-layers",
    "high-fidelity-local-six-layers",
    "balanced-absolute-six-layers",
    "aggressive-matched-six-layers",
    "aggressive-separated-carrier",
)
AXES = (
    "total_tensor_payload_bytes",
    "non_engram_payload_bytes",
    "offloaded_weight_mib",
    "engram_payload_bytes",
)


def frontier(rows, axes):
    def dominates(peer, row):
        return all(peer[key] <= row[key] for key in axes) and any(peer[key] < row[key] for key in axes)

    return [row["candidate"] for row in rows if not any(dominates(peer, row) for peer in rows)]


def frontiers(rows):
    result = {axis: frontier(rows, (axis, "mean_absolute_kld")) for axis in AXES}
    result["non_engram_with_mean_and_tail"] = frontier(
        rows, ("non_engram_payload_bytes", "mean_absolute_kld", "p95_absolute_kld")
    )
    return result


def replay(directory):
    filenames = [f"qwen4-{name}.json" for name in RECEIPTS]
    native, development, repeat, high, balanced, aggressive, separated = [
        json.loads((directory / filename).read_text()) for filename in filenames
    ]
    panels = (
        (repeat, "scored_positions", "gpu_index", repeat["reference_sha256"]),
        (high, "positions", "gpu_index", high["reference_sha256"]),
        (balanced, "scored_positions", "physical_gpu_index", balanced["native_reference"]["reference_sha256"]),
        (aggressive, "scored_positions", "gpu_index", aggressive["native_reference_sha256"]),
    )
    for panel, positions_key, gpu_key, reference in panels:
        if (panel[positions_key], panel[gpu_key], panel["offload_layers"], reference) != (
            381, 0, 6, repeat["reference_sha256"]
        ):
            raise ValueError("The saved comparisons do not share the expected numerical route and reference.")
    layout = development["placement"]
    rows = []

    def add(trunk, component, weight_mib, payload_bytes, mean_kld, tail_kld):
        component_bytes = layout[component]["component_payload_bytes"]
        if not 0 < component_bytes < payload_bytes:
            raise ValueError(f"Invalid component footprint for {trunk}/{component}.")
        rows.append(dict(
            candidate=f"{trunk}/{component}", trunk=trunk, engram=component,
            total_tensor_payload_bytes=payload_bytes, engram_payload_bytes=component_bytes,
            non_engram_payload_bytes=payload_bytes - component_bytes, offloaded_weight_mib=weight_mib,
            mean_absolute_kld=max(0, mean_kld), p95_absolute_kld=tail_kld,
        ))

    add("BF16", "BF16", repeat["gpu_weight_mib"], native["baseline"]["bytes"],
        repeat["mean_kld_reported"], repeat["p95_kld"])
    add("BF16", "Q8_0", high["gpu_weight_mib"], native["replacement"]["bytes"],
        high["mean_kld"], high["p95_kld"])

    cohorts = {}
    relative_savings = {}
    for component, key in (("BF16", "bf16"), ("Q8_0", "q8")):
        q4 = balanced["absolute_kld_scores"][key]
        q3 = aggressive["runs"][f"absolute-{key}"]
        add("Q4_K_M", component, q4["gpu_weight_mib"], layout[component]["total_payload_bytes"],
            q4["mean_kld"], q4["p95_kld"])
        add("Q3_K_M", component, q3["gpu_weight_mib"], separated[f"{key}_assembled_payload_bytes"],
            q3["mean_kld"], q3["p95_kld"])

        cohort = [row for row in rows if row["engram"] == component]
        cohorts[component] = frontiers(cohort)
        anchor, smaller = cohort[-2:]
        relative_savings[component] = {
            key: (anchor[key] - smaller[key]) / anchor[key] for key in AXES[:3]
        }

    return dict(
        scope="Development replay, same 381 General positions and six GPU 0 layers; "
              "total refers to tensor payload, not actual serialized download",
        source_receipts=filenames,
        rows=rows,
        fixed_component_frontiers=cohorts,
        exploratory_uncontrolled_union=frontiers(rows),
        q4_to_q3_relative_savings=relative_savings,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    print(json.dumps(replay(parser.parse_args().receipts), indent=2))
