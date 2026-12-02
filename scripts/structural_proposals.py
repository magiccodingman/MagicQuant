"""Rank a bounded neighborhood of exact donor assignments by payload size."""

from dataclasses import dataclass
import re
from typing import Mapping


@dataclass(frozen=True)
class StructuralProposal:
    group: str
    payload_delta: int
    assignments: dict[str, str]


def propose(
    incumbent: Mapping[str, str],
    donor: Mapping[str, str],
    payload_bytes: Mapping[tuple[str, str], int],
    *,
    block_count: int,
    target_delta: int,
    min_delta: int,
    max_delta: int,
    limit: int,
    seen: set[tuple[tuple[str, str], ...]],
) -> list[StructuralProposal]:
    """Use complete maps from one source. Payload is an estimate, not file length."""
    if incumbent.keys() != donor.keys():
        raise ValueError("Incumbent and donor tensor universes differ")
    if block_count < 1 or limit < 0 or min_delta > max_delta:
        raise ValueError("Invalid structural proposal bounds")
    if limit == 0:
        return []

    groups: dict[str, list[str]] = {}
    protected = {"F16", "BF16", "F32", "F64"}
    for name in sorted(incumbent):
        match = re.fullmatch(r"blk\.(\d+)\.(.+\.weight)", name)
        if not match or incumbent[name] == donor[name]:
            continue
        block = int(match[1])
        if block >= block_count or incumbent[name] in protected or donor[name] in protected:
            continue
        family = match[2]
        band = ("early", "middle", "late")[3 * block // block_count]
        groups.setdefault(family, []).append(name)
        groups.setdefault(f"{family}@{band}", []).append(name)

    eligible = []
    for family, names in groups.items():
        delta = sum(payload_bytes[name, donor[name]] - payload_bytes[name, incumbent[name]] for name in names)
        if min_delta <= delta <= max_delta and delta:
            eligible.append((abs(delta - target_delta), family, delta, names))

    result = []
    for _, family, delta, names in sorted(eligible):
        exact = {**incumbent, **{name: donor[name] for name in names}}
        identity = tuple(sorted(exact.items()))
        if identity in seen:
            continue
        seen.add(identity)
        result.append(StructuralProposal(family, delta, exact))
        if len(result) == limit:
            break
    return result
