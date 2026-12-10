#!/usr/bin/env python3
"""Re-run the frozen registration backend on the archived Riverside example."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from comem.experiments import final_registration_v10 as fine
from comem.models.current_competition_precenter_v3 import graph
from comem.training.coarse import sha256_file


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def replay(dataset_root, case, cache):
    model_root = ROOT / "third_party/HOTFLoc/weights"
    expected_weights = {
        filename: digest for digest, filename in (
            line.split() for line in (ROOT / "weights/upstream.sha256").read_text().splitlines()
        )
    }
    weight = "hotfloc++_mulran_stage2_e60.ckpt"
    if sha256_file(model_root / weight) != expected_weights[weight]:
        raise ValueError(f"Unexpected official checkpoint: {weight}")
    path = ROOT / "scripts/run-hotfloc-backend-full-v1.py"
    spec = spec_from_file_location("original_runner", path)
    driver = module_from_spec(spec)
    spec.loader.exec_module(driver)
    config = read(ROOT / "config/hotfloc/geotransformer-full-benchmark-v1.json")
    release = read(ROOT / "config/hotfloc/final-registration-v10.json")
    hc = read(ROOT / release["head_config"])
    relation = read(ROOT / "config/hotfloc/temporal-correspondence-geometry-v1.json")
    for name in (case["id"], case["reference"], *case["history"]):
        if not (dataset_root / name).is_file():
            raise FileNotFoundError(dataset_root / name)
    runner = driver.Runner("riverside", {"dataset_root": str(dataset_root)}, cache)
    a1 = driver.load_adapter(runner, config, ROOT / "weights/a1.pt")
    original = driver.load_adapter(runner, config)
    a2 = graph(hc).eval()
    a2.load_state_dict(torch.load(ROOT / "weights/a2.pt", map_location="cpu", weights_only=True)["model"])
    query, history, reference = (case[k] for k in ("id", "history", "reference"))
    current, output = fine.capture_current(runner, query, reference)
    relative = {h: runner.predict(h, query)["estimated_transform"].cpu().numpy() for h in history}
    budget = config["budget"]
    observed = fine.observed_views(runner, query, reference, history, relative, current["original"], output, budget)
    solver = dict(acceptance_radius=float(runner.base.fine_matching.acceptance_radius),
                  history_mass=1.0, refinements=5)
    observation, proposals, a1_result = fine.pack_observations(
        runner.base, a1, original, observed, current, relation, hc, budget["coarse_pairs"], solver
    )
    a2_result = fine.infer(runner.base, a2, observation, proposals, hc, solver)
    return dict(zip(("HOTFLoc++", "A1", "A2"),
                    (np.asarray(current["original"]["estimated"]), a1_result["estimated"], a2_result["estimated"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mulran-root", required=True, type=Path, help="Parent of the Riverside folder")
    parser.add_argument("--atol", type=float, default=5e-4, help="Absolute tolerance for pose matrix entries")
    args = parser.parse_args()
    case = read(ROOT / "records/riverside-smoke.json")
    with TemporaryDirectory(prefix="comem-fine-") as cache:
        outputs = replay(args.mulran_root, case, Path(cache))
    errors = {name: float(np.max(np.abs(pose - case["predictions"][name]["pose"]))) for name, pose in outputs.items()}
    print(json.dumps({"id": case["id"], "reference": case["reference"], "max_abs_pose_delta": errors}, indent=2))
    if any(not np.isfinite(v) or v > args.atol for v in errors.values()):
        raise SystemExit("Replayed pose differs from the archived pose")


if __name__ == "__main__":
    main()
