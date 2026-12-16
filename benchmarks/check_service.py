"""Check worker logs for actual MLA use and summarize admission statistics."""

import argparse
import json
import math
from pathlib import Path
import re


def layer_number(name):
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    if not match:
        raise ValueError(f"unrecognized MLA layer {name!r}")
    return int(match.group(1))


def audit(lines, layers, require_staging=False):
    expected = set(range(layers))
    totals = {i: dict(steps=0, cold=0, staged=0, max_abs=0.0) for i in expected}
    batches = {}
    for line in lines:
        if "TSA_AUDIT " not in line:
            continue
        row = json.JSONDecoder().raw_decode(line.split("TSA_AUDIT ", 1)[1])[0]
        i = layer_number(row["layer"])
        if i not in expected:
            raise ValueError("unexpected layer")
        t = totals[i]
        step = row["step"]
        if step != t["steps"] + 1:
            raise ValueError(f"missing or repeated record in layer {i}")
        batch = (row["batch"], row["capacity"])
        if min(batch) < 1 or batches.setdefault(step, batch) != batch:
            raise ValueError(f"inconsistent batch at step {step}")
        unique, cold, staged, bad = row["stats"]
        if (
            bad
            or not 0 <= unique <= cold
            or not 0 <= staged <= cold
            or bool(unique) != bool(cold)
        ):
            raise ValueError(f"invalid routing stats at step {step}")
        if not math.isfinite(row["max_abs"]) or not math.isfinite(row["mean_abs"]):
            raise ValueError("non-finite comparison")
        t["steps"] = step
        t["cold"] += cold
        t["staged"] += staged
        t["max_abs"] = max(t["max_abs"], row["max_abs"])
    if (
        not totals
        or not batches
        or any(t["steps"] != len(batches) or not t["cold"] for t in totals.values())
    ):
        raise ValueError("missing layer, partial step or no cold reads")
    if require_staging and any(not t["staged"] for t in totals.values()):
        raise ValueError("staged reuse absent in one or more layers")
    cold = sum(t["cold"] for t in totals.values())
    staged = sum(t["staged"] for t in totals.values())
    return dict(
        layers=layers,
        decode_steps=len(batches),
        records=len(batches) * layers,
        largest_batch=max(b for b, _ in batches.values()),
        cold_occurrences=cold,
        staged_occurrences=staged,
        direct_occurrences=cold - staged,
        max_abs=max(t["max_abs"] for t in totals.values()),
        per_layer=totals,
    )


def active(lines, layers):
    observed = [
        layer_number(line.split("TSA_ACTIVE ", 1)[1])
        for line in lines
        if "TSA_ACTIVE " in line
    ]
    if layers <= 0 or sorted(observed) != list(range(layers)):
        raise ValueError("missing or repeated tiered layer")
    return {"active_layers": len(observed)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=27)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--tiered", type=Path)
    parser.add_argument("--require-staging", action="store_true")
    args = parser.parse_args()
    with args.audit.open() as stream:
        summary = audit(stream, args.layers, args.require_staging)
    if args.tiered:
        with args.tiered.open() as stream:
            summary.update(active(stream, args.layers))
    print(json.dumps(summary, indent=2))
