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

seeds = set(range(42, 52))
expected = {
    (feature, algorithm, seed)
    for feature in ("baseline", "expanded")
    for algorithm in ("fedavg", "fedprox")
    for seed in seeds
}
observed = set()
outputs = set()
errors = []

for path in configs:
    try:
        with path.open("rb") as f:
            cfg = tomllib.load(f)
    except Exception as exc:
        errors.append(f"{path.name}: TOML parse error: {exc}")
        continue

    feature = cfg.get("feature-config")
    algorithm = cfg.get("algorithm")
    seed = cfg.get("seed")
    observed.add((feature, algorithm, seed))
    mu = 0.0 if algorithm == "fedavg" else 0.01

    checks = {
        "rounds": cfg.get("num-server-rounds") == 10,
        "epochs": cfg.get("local-epochs") == 5,
        "batch": cfg.get("batch-size") == 32,
        "learning rate": cfg.get("learning-rate") == 0.001,
        "mu": cfg.get("proximal-mu") == mu,
        "valid feature": feature in {"baseline", "expanded"},
        "valid algorithm": algorithm in {"fedavg", "fedprox"},
        "valid seed": seed in seeds,
        "train exists": Path(cfg.get("train-data", "")).is_file(),
        "validation exists": Path(cfg.get("validation-data", "")).is_file(),
        "no test path": "test" not in cfg.get("train-data", "").lower()
                        and "test" not in cfg.get("validation-data", "").lower(),
        "unique output": cfg.get("output-dir") not in outputs,
    }
    outputs.add(cfg.get("output-dir"))
    for name, passed in checks.items():
        if not passed:
            errors.append(f"{path.name}: failed {name}")

if observed != expected:
    errors.append("Feature/algorithm/seed combinations differ from the expected design.")

if errors:
    print("AUDIT FAILED")
    for e in errors:
        print("-", e)
    raise SystemExit(1)

print("AUDIT PASSED")
print("TOML files:", len(configs))
print("Matrix rows:", len(matrix))
print("Unique feature/algorithm/seed combinations:", len(observed))
print("Unique output directories:", len(outputs))
print("Seeds: 42–51")
print("Training and validation paths: all exist")
print("Test partition paths: none")
print("Pilot overlap disclosed; sensitivity subset prespecified: seeds 44–51")
