#!/usr/bin/env python3
"""Recompute strict and standard success from the released pose-error records."""
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
METHODS = {"HOTFLoc++": "baseline", "A1": "memory-42", "A2": "absolute-42"}


def read(path):
    return json.loads(path.read_text())


def scores(items):
    return {
        method: (
            sum(t < 2 and r < 5 for t, r in pairs),
            sum(t < 1 and r < 2 for t, r in pairs)
        )
        for method, pairs in items.items()
    }


def check():
    archive = ROOT / "docs/results/comem-fine-paper-followup-v1"
    cs = read(archive / "cs-benchmark-protocol.json")["scenes"]
    city = read(archive / "matched-results.json")
    wild = read(archive / "wild-progress.json")
    wild_scores = wild["macros"]
    for scene, index in read(ROOT / "records/index.json").items():
        groups = defaultdict(lambda: defaultdict(list))
        separated = defaultdict(lambda: defaultdict(list))
        all_rows, identities = 0, set()
        with gzip.open(ROOT / "records" / (scene + ".jsonl.gz"), "rt") as f:
            for line in f:
                row = json.loads(line)
                all_rows += 1
                identity = row["sequence"], row["id"]
                assert identity not in identities, identity
                identities.add(identity)
                assert row["reference"] == row["top20"][row["msgv_order"][0]], identity
                if row["eligible"]:
                    for method in METHODS:
                        errors = row["predictions"][method]["errors"]
                        if not all(math.isfinite(v) for v in errors):
                            raise ValueError(f"Non-finite error for {identity} {method}")
                        groups[row["sequence"]][method].append(errors)
                        if not row.get("training_observation_overlap", False):
                            separated[row["sequence"]][method].append(errors)
        n = sum(len(items["HOTFLoc++"]) for items in groups.values())
        assert (all_rows, n, len(groups)) == (index["all"], index["eligible"], index["sequences"]), scene
        pooled = scores({m: [pair for items in groups.values() for pair in items[m]] for m in METHODS})
        if scene in cs or scene in city:
            expected = cs[scene]["methods"] if scene in cs else city[scene]["populations"]["eligible"]["scores"]
            for method, key in METHODS.items():
                assert pooled[method] == (expected[key]["main"], expected[key]["strict"]), (scene, method)
        else:
            expected_forest = wild_scores[scene.removeprefix("wild-")]
            for population, records in (("official_radius", groups), ("official_disjoint", separated)):
                aggregate = [(scores(items), len(items["HOTFLoc++"])) for items in records.values()]
                assert sum(n for _, n in aggregate) == sum(
                    entry[population]["baseline"]["n"] for entry in wild["pairs"] if entry["scene"].startswith(scene)
                )
                for method, key in METHODS.items():
                    for i, metric in enumerate(("main_pct", "strict_pct")):
                        value = mean(100 * counts[method][i] / n for counts, n in aggregate)
                        assert math.isclose(value, expected_forest[population][key][metric], abs_tol=1e-8), (
                            scene, method, population, metric
                        )
        print(scene, n, pooled)


if __name__ == "__main__":
    check()
