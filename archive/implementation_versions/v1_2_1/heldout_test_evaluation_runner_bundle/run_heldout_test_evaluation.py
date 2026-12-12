from __future__ import annotations
import argparse
import hashlib
import importlib
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

EXPECTED_SEEDS = set(range(42, 52))
EXPECTED_FEATURES = {"baseline": 15, "expanded": 51}
EXPECTED_ALGORITHMS = {"fedavg", "fedprox"}
EXPECTED_REGIONS = {1, 2, 3, 4, 5, 6}
EXPECTED_REGION_COUNTS = {1: 766, 2: 897, 3: 1271, 4: 466, 5: 411, 6: 481}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("package_zip", help="heldout_test_evaluation_package.zip")
    parser.add_argument("output_dir", help="New output directory; must not already exist")
    args = parser.parse_args()

    package_zip = Path(args.package_zip).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not package_zip.is_file():
        raise FileNotFoundError(package_zip)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")

    with tempfile.TemporaryDirectory(prefix="ndhs_test_eval_") as tmp:
        work = Path(tmp)
        with zipfile.ZipFile(package_zip) as zf:
            bad = zf.testzip()
            if bad:
                raise RuntimeError(f"ZIP integrity failure at {bad}")
            zf.extractall(work)

        # Check package inventory and install the exact uploaded implementation as a temporary package.
        model_src = work / "model.py"
        eval_src = work / "evaluation.py"
        if not model_src.is_file() or not eval_src.is_file():
            raise FileNotFoundError("Package must contain model.py and evaluation.py")
        pkg = work / "ndhs_flower"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        shutil.copy2(model_src, pkg / "model.py")
        shutil.copy2(eval_src, pkg / "evaluation.py")

        # The separately supplied reproducibility.py is copied byte-for-byte from this script's folder.
        reproducibility_src = Path(__file__).with_name("reproducibility.py")
        if not reproducibility_src.is_file():
            raise FileNotFoundError(
                "Place the uploaded reproducibility.py beside this script before running it."
            )
        shutil.copy2(reproducibility_src, pkg / "reproducibility.py")
        sys.path.insert(0, str(work))
        evaluator = importlib.import_module("ndhs_flower.evaluation")
        NDHSMLP = importlib.import_module("ndhs_flower.model").NDHSMLP

        # Load and validate both test matrices.
        test_data = {}
        for feature, dim in EXPECTED_FEATURES.items():
            npz_path = work / f"{feature}_test.npz"
            if not npz_path.is_file():
                raise FileNotFoundError(npz_path)
            with np.load(npz_path, allow_pickle=True) as z:
                required = {"X", "y", "source_row_id", "v024"}
                if not required.issubset(z.files):
                    raise ValueError(f"{npz_path.name} missing keys: {required-set(z.files)}")
                X = np.asarray(z["X"], dtype=np.float32)
                y = np.asarray(z["y"], dtype=np.int64)
                ids = np.asarray(z["source_row_id"])
                regions = np.asarray(z["v024"], dtype=np.int64)
            if X.shape != (4292, dim) or y.shape != (4292,) or ids.shape != (4292,) or regions.shape != (4292,):
                raise ValueError(f"Unexpected dimensions in {npz_path.name}")
            if not np.isfinite(X).all() or not set(np.unique(y)).issubset({0, 1}):
                raise ValueError(f"Invalid X or y values in {npz_path.name}")
            if set(np.unique(regions)) != EXPECTED_REGIONS or len(set(ids.tolist())) != 4292:
                raise ValueError(f"Invalid region coverage or duplicate IDs in {npz_path.name}")
            counts = {int(k): int(v) for k, v in zip(*np.unique(regions, return_counts=True))}
            if counts != EXPECTED_REGION_COUNTS:
                raise ValueError(f"Unexpected regional counts in {npz_path.name}: {counts}")
            test_data[feature] = (X, y, ids, regions, sha256(npz_path))

        b = test_data["baseline"]
        e = test_data["expanded"]
        if not (np.array_equal(b[1], e[1]) and np.array_equal(b[2], e[2]) and np.array_equal(b[3], e[3])):
            raise ValueError("Baseline and expanded test matrices do not share identical y/IDs/regions")

        # Find the 40 model/manifest pairs and validate each against its declared run identity.
        models = sorted(work.glob("*__final_model_state_dict.pt"))
        manifests = sorted(work.glob("*__run_manifest.json"))
        if len(models) != 40 or len(manifests) != 40:
            raise ValueError(f"Expected 40 models and 40 manifests; found {len(models)} and {len(manifests)}")
        manifest_by_stem = {p.name.replace("__run_manifest.json", ""): p for p in manifests}
        if len(manifest_by_stem) != 40:
            raise ValueError("Duplicate manifest run names")

        seen = set()
        rows = []
        audit_runs = []
        for model_path in models:
            run_name = model_path.name.replace("__final_model_state_dict.pt", "")
            manifest_path = manifest_by_stem.get(run_name)
            if manifest_path is None:
                raise ValueError(f"No manifest matching model {run_name}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            cfg = manifest["configuration"]
            feature = cfg["feature_config"]
            algorithm = cfg["algorithm"]
            seed = int(cfg["seed"])
            identity = (feature, algorithm, seed)
            if feature not in EXPECTED_FEATURES or algorithm not in EXPECTED_ALGORITHMS or seed not in EXPECTED_SEEDS:
                raise ValueError(f"Unexpected run identity in {run_name}: {identity}")
            if identity in seen:
                raise ValueError(f"Duplicate run identity: {identity}")
            seen.add(identity)
            if manifest.get("status") != "completed" or manifest.get("failure_reason") is not None:
                raise ValueError(f"Manifest not completed cleanly: {run_name}")
            if cfg.get("num_server_rounds") != 10 or cfg.get("local_epochs") != 5 or cfg.get("batch_size") != 32:
                raise ValueError(f"Unexpected frozen training configuration: {run_name}")
            if cfg.get("input_dim") != EXPECTED_FEATURES[feature]:
                raise ValueError(f"Input dimension mismatch in manifest: {run_name}")
            if len(manifest.get("round_audit", [])) != 10:
                raise ValueError(f"Expected 10 round audit entries: {run_name}")
            for rnd in manifest["round_audit"]:
                if rnd.get("clients_replied") != 6 or rnd.get("clients_expected") != 6:
                    raise ValueError(f"Client participation mismatch in {run_name}, round {rnd.get('server_round')}")
                if set(rnd.get("regions", [])) != EXPECTED_REGIONS:
                    raise ValueError(f"Regional participation mismatch in {run_name}")
            X, y, ids, regions, test_hash = test_data[feature]

            # Load saved state_dict on CPU and check it against the exact frozen model architecture.
            state = torch.load(model_path, map_location="cpu", weights_only=True)
            model = NDHSMLP(EXPECTED_FEATURES[feature])
            model.load_state_dict(state, strict=True)
            if not all(torch.isfinite(v).all().item() for v in model.state_dict().values()):
                raise ValueError(f"Non-finite model parameter in {run_name}")
            # evaluation.py expects Flower parameter arrays in state_dict order.
            parameters = [v.detach().cpu().numpy().copy() for v in model.state_dict().values()]
            metric_rows = evaluator.evaluate_pooled_and_regions(
                parameters, str(work / f"{feature}_test.npz"), EXPECTED_FEATURES[feature]
            )
            for row in metric_rows:
                row.update({
                    "run_name": run_name, "feature_config": feature,
                    "algorithm": algorithm, "seed": seed,
                    "server_round": 10, "evaluation_partition": "heldout_test",
                    "test_matrix_sha256": test_hash,
                    "model_file_sha256": sha256(model_path)
                })
                rows.append(row)
            audit_runs.append({
                "run_name": run_name, "feature_config": feature, "algorithm": algorithm,
                "seed": seed, "model_sha256": sha256(model_path),
                "manifest_sha256": sha256(manifest_path), "test_matrix_sha256": test_hash,
                "rows_returned": len(metric_rows), "pooled_n": metric_rows[0]["n"],
                "regional_n_total": sum(r["n"] for r in metric_rows[1:])
            })

        expected = {
            (f, a, s) for f in EXPECTED_FEATURES for a in EXPECTED_ALGORITHMS for s in EXPECTED_SEEDS
        }
        if seen != expected:
            raise ValueError(f"Run matrix incomplete. Missing: {sorted(expected-seen)}; extra: {sorted(seen-expected)}")

        output_dir.mkdir(parents=True)
        metrics_df = pd.DataFrame(rows).sort_values(
            ["feature_config", "seed", "algorithm", "scope", "region_code"]
        )
        metrics_path = output_dir / "heldout_test_metrics_pooled_and_regional.csv"
        metrics_df.to_csv(metrics_path, index=False)

        audit = {
            "status": "completed",
            "runs_evaluated": len(audit_runs),
            "metric_rows": len(rows),
            "expected_metric_rows": 280,
            "models_retrained": False,
            "test_used_for_model_selection": False,
            "test_partition": "heldout test",
            "test_observations_per_feature_config": 4292,
            "regions": ["NC", "NE", "NW", "SE", "SS", "SW"],
            "primary_checkpoint": 10,
            "metric_threshold": 0.5,
            "evaluation_source": "uploaded Flower v1.2.1 evaluation.py",
            "reproducibility_source": "separately uploaded reproducibility.py",
            "runs": audit_runs
        }
        audit_path = output_dir / "heldout_test_evaluation_audit.json"
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

        inventory = []
        for p in [metrics_path, audit_path]:
            inventory.append({"file": p.name, "size_bytes": p.stat().st_size, "sha256": sha256(p)})
        pd.DataFrame(inventory).to_csv(output_dir / "heldout_test_outputs_sha256.csv", index=False)

        if len(metrics_df) != 280 or metrics_df.groupby("run_name").size().ne(7).any():
            raise RuntimeError("Unexpected test metrics output structure")
        print("HELD-OUT TEST EVALUATION COMPLETED")
        print("Runs evaluated:", len(audit_runs))
        print("Metric rows:", len(metrics_df), "(40 runs x pooled + 6 regions)")
        print("Output directory:", output_dir)
        print("No models were retrained; no model selection was performed on test data.")

if __name__ == "__main__":
    main()
