#!/usr/bin/env python3
"""Export compact derived records from the original frozen research runs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

KINDS = {"baseline": "HOTFLoc++", "memory-42": "A1", "absolute-42": "A2"}


def read(path):
    return json.loads(path.read_text())


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def archive_row(row, group, expected_errors=None):
    predictions = {
        label: {
            "pose": row["predictions"][name]["estimated"],
            "errors": expected_errors[name] if expected_errors is not None else [
                row["predictions"][name]["upstream_gt"][key] for key in ("rte", "rre")
            ],
        }
        for name, label in KINDS.items()
    }
    return {
        "sequence": group,
        "id": row["id"], "reference": row["reference"], "history": row["history"],
        "top20": row["top20"], "msgv_order": row["original_msgv_order"],
        "eligible": bool(row["original_radius_query_eligible"]),
        "predictions": predictions,
    }


def export(output, destination):
    target = destination / "records"
    target.mkdir(exist_ok=True, parents=True)
    archive = output / "geotransformer-full-benchmark-v1"
    qcat_a2 = {
        row["id"]: row for row in read(output / "absolute-expanded-v7/joint-within/step-256.json")["rows"]
        if row["id"].startswith("QCAT/")
    }
    qcat_errors = {
        row["id"]: row["errors"] for row in read(output / "paper-presentation-v1/registration-gains.json")["records"]["qcat"]
    }
    forest = output / "comem-fine-cs-forest-full-v1/records"
    groups = [
        ("cs-karawatha", sorted(forest.glob("K-0[1-4]"))),
        ("cs-venman", sorted(forest.glob("V-0[1-4]"))),
        ("qcat", [archive / "qcat"]),
        ("samford", [output / "comem-fine-paper-samford-v1/samford"]),
        ("riverside", [output / "final-registration-v10/riverside"]),
        ("dcc", [output / "final-registration-v10/dcc"]),
        ("wild-karawatha", sorted((output / "comem-fine-paper-wild-v1").glob("wild-karawatha-*"))),
        ("wild-venman", sorted((output / "comem-fine-paper-wild-v1").glob("wild-venman-*"))),
    ]
    audit = read(output / "final-registration-v10/physical-overlap-audit.json")["rows"]
    wild_overlaps = {group: {row["id"] for row in rows if row["physical_observation_overlap"]}
                     for group, rows in audit.items() if group.startswith("wild-")}
    index = {}
    smoke = None
    for scene, dirs in groups:
        counts = {"all": 0, "eligible": 0}
        digest = hashlib.sha256()
        path = target / (scene + ".jsonl.gz")
        with path.open("wb") as stream, gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0) as gz:
            for folder in dirs:
                for artifact in sorted((folder / "registration").glob("*.json")):
                    raw = artifact.read_bytes()
                    digest.update(hashlib.sha256(raw).digest())
                    row = json.loads(raw)
                    if scene == "qcat":
                        a2 = qcat_a2[row["id"]]
                        assert a2["reference"] == row["reference"]
                        row["predictions"]["absolute-42"] = a2["prediction"]
                    result = archive_row(row, folder.name, qcat_errors.get(row["id"]))
                    result["nearest_reference_xy_m"] = row.get("nearest_reference_xy_m")
                    if scene.startswith("wild-"):
                        result["eligible"] = row["nearest_reference_xy_m"] <= 3
                        result["training_observation_overlap"] = result["id"] in wild_overlaps[folder.name]
                    rank = result["msgv_order"]
                    assert result["reference"] == result["top20"][rank[0]], result["id"]
                    gz.write((json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n").encode())
                    counts["all"] += 1
                    counts["eligible"] += int(result["eligible"])
                    if scene == "riverside" and smoke is None and result["eligible"] and len(row["history"]) == 3:
                        smoke = result
        assert counts["all"]
        index[scene] = dict(**counts, sequences=len(dirs), archived_inputs_digest=digest.hexdigest())
        print(scene, counts, flush=True)
    assert smoke is not None
    write_json(target / "index.json", index)
    write_json(target / "riverside-smoke.json", smoke)

    splits = {}
    for stage, data in (
        ("A1", read(output / "geotransformer-memory-v1/samford/data.json")["rows"]),
        ("A2", read(output / "absolute-expanded-v7/data.json")["rows"]),
    ):
        parts = {}
        for part, rows in data.items():
            parts[part] = [{key: (raw.get("row") or raw)[key] for key in ("id", "reference", "history")} for raw in rows]
        order_root = "geotransformer-memory-v1" if stage == "A1" else "absolute-expanded-v7"
        splits[stage] = {**parts, "training_draws": read(output / order_root / "training-order.json")["draws"]}
    assert len(splits["A1"]["training_draws"]) == 400 and len(splits["A2"]["training_draws"]) == 512
    write_json(target / "splits.json", splits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original outputs/hotfloc directory")
    parser.add_argument("--destination", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    export(args.archive, args.destination)
