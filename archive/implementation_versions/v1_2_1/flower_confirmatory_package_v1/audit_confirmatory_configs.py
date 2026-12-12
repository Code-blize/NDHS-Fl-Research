from pathlib import Path
import csv
import tomllib

root = Path(__file__).resolve().parent
config_dir = root / "configs"
matrix_path = root / "confirmatory_run_matrix.csv"

configs = sorted(config_dir.glob("*.toml"))
assert len(configs) == 40, f"Expected 40 TOML files, found {len(configs)}"

with matrix_path.open(newline="", encoding="utf-8") as f:
    matrix = list(csv.DictReader(f))
assert len(matrix) == 40, f"Expected 40 matrix rows, found {len(matrix)}"

expected_seeds = set(range(1001, 1011))
expected_pairs = {
    (feature, algorithm, seed)
    for feature in ("baseline", "expanded")
    for algorithm in ("fedavg", "fedprox")
    for seed in expected_seeds
}
observed_pairs = set()
output_dirs = set()
errors = []

for path in configs:
    try:
        with path.open("rb") as f:
            cfg = tomllib.load(f)
    except Exception as exc:
        errors.append(f"{path.name}: TOML parse error: {exc}")
        continue

    required = {
        "num-server-rounds", "local-epochs", "batch-size", "learning-rate",
        "proximal-mu", "algorithm", "feature-config", "seed",
        "train-data", "validation-data", "output-dir"
    }
    missing = required - set(cfg)
    if missing:
        errors.append(f"{path.name}: missing keys {sorted(missing)}")
        continue

    feature = cfg["feature-config"]
    algorithm = cfg["algorithm"]
    seed = cfg["seed"]
    observed_pairs.add((feature, algorithm, seed))

    expected_mu = 0.0 if algorithm == "fedavg" else 0.01
    checks = {
        "rounds": cfg["num-server-rounds"] == 10,
        "epochs": cfg["local-epochs"] == 5,
        "batch": cfg["batch-size"] == 32,
        "learning_rate": cfg["learning-rate"] == 0.001,
        "mu": cfg["proximal-mu"] == expected_mu,
        "seed_range": seed in expected_seeds,
        "feature": feature in {"baseline", "expanded"},
        "algorithm": algorithm in {"fedavg", "fedprox"},
        "train_exists": Path(cfg["train-data"]).is_file(),
        "validation_exists": Path(cfg["validation-data"]).is_file(),
        "no_test_path": "test" not in cfg["train-data"].lower()
                        and "test" not in cfg["validation-data"].lower(),
        "unique_output": cfg["output-dir"] not in output_dirs,
    }
    output_dirs.add(cfg["output-dir"])
    for name, passed in checks.items():
        if not passed:
            errors.append(f"{path.name}: failed {name}")

if observed_pairs != expected_pairs:
    errors.append("The feature/algorithm/seed combinations do not match the 40-run design.")

if errors:
    print("AUDIT FAILED")
    for error in errors:
        print("-", error)
    raise SystemExit(1)

print("AUDIT PASSED")
print("TOML files:", len(configs))
print("Matrix rows:", len(matrix))
print("Unique feature/algorithm/seed combinations:", len(observed_pairs))
print("Unique output directories:", len(output_dirs))
print("Seeds: 1001–1010")
print("Training and validation paths: all exist")
print("Test partition paths: none")
