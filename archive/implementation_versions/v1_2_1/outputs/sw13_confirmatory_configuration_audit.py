from pathlib import Path
import json
import hashlib
import csv
from collections import Counter

ROOT = Path(
    r"C:\Users\usher\Documents\NDHS-Fl-Research\NDHS_FL_Research"
)

PACKAGE = ROOT / "09_flower_implementation_v1_2_1"
OUT = PACKAGE / "outputs" / "confirmatory_v2_seeds_42_51"

EXPECTED_COUNTS = {
    1: 2304,
    2: 2698,
    3: 3767,
    4: 1402,
    5: 1231,
    6: 1449,
}

EXPECTED_REGIONS = [1, 2, 3, 4, 5, 6]
EXPECTED_SEEDS = set(range(42, 52))

errors = []
warnings = []
config_counts = Counter()
seed_counts = Counter()
checkpoint_hashes = []

def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

run_dirs = sorted(p for p in OUT.iterdir() if p.is_dir())

for folder in run_dirs:
    manifest_path = folder / "run_manifest.json"
    checkpoint_path = folder / "final_model_state_dict.pt"

    if not manifest_path.exists() or not checkpoint_path.exists():
        errors.append(f"{folder.name}: missing manifest or checkpoint")
        continue

    with manifest_path.open("r", encoding="utf-8") as f:
        m = json.load(f)

    c = m.get("configuration", {})
    name = folder.name

    # Derive expected configuration from folder name.
    parts = name.split("_")
    expected_feature = parts[0]
    expected_algorithm = parts[1]
    expected_seed = int(parts[-1][1:])

    config_counts[(c.get("feature_config"), c.get("algorithm"))] += 1
    seed_counts[c.get("seed")] += 1

    expected_dim = 15 if expected_feature == "baseline" else 51
    expected_mu = 0.01 if expected_algorithm == "fedprox" else 0.0

    checks = {
        "implementation_version": m.get("implementation_version") == "1.2.1",
        "status_completed": m.get("status") == "completed",
        "failure_reason_null": m.get("failure_reason") is None,
        "folder_feature_matches": c.get("feature_config") == expected_feature,
        "folder_algorithm_matches": c.get("algorithm") == expected_algorithm,
        "folder_seed_matches": c.get("seed") == expected_seed,
        "seed_in_expected_range": c.get("seed") in EXPECTED_SEEDS,
        "input_dimension": c.get("input_dim") == expected_dim,
        "local_epochs": c.get("local_epochs") == 5,
        "server_rounds": c.get("num_server_rounds") == 10,
        "batch_size": c.get("batch_size") == 32,
        "learning_rate": c.get("learning_rate") == 0.001,
        "fraction_train": c.get("fraction_train") == 1.0,
        "weighted_by_num_examples": c.get("weighted_by") == "num-examples",
        "proximal_mu": c.get("proximal_mu") == expected_mu,
        "expected_regions": c.get("expected_regions") == EXPECTED_REGIONS,
        "validation_rows": m.get("validation_rows") == 77,
        "initial_hash_present": bool(m.get("initial_parameters_sha256")),
        "final_hash_present": bool(m.get("final_parameters_sha256")),
    }

    failed = [key for key, passed in checks.items() if not passed]
    if failed:
        errors.append(f"{name}: failed checks: {failed}")

    # Verify the ten round records and six client replies per round.
    rounds = m.get("round_audit", [])

    if len(rounds) != 10:
        errors.append(f"{name}: expected 10 round records, found {len(rounds)}")
    else:
        for expected_round, record in enumerate(rounds, start=1):
            if record.get("server_round") != expected_round:
                errors.append(
                    f"{name}: unexpected round number at position {expected_round}"
                )

            if record.get("clients_expected") != 6:
                errors.append(f"{name}: round {expected_round}: clients_expected != 6")

            if record.get("clients_replied") != 6:
                errors.append(f"{name}: round {expected_round}: clients_replied != 6")

            if record.get("regions") != EXPECTED_REGIONS:
                errors.append(f"{name}: round {expected_round}: region list mismatch")

            participation = record.get("client_participation", [])

            if len(participation) != 6:
                errors.append(
                    f"{name}: round {expected_round}: expected 6 client records"
                )
                continue

            observed = {}
            for client in participation:
                region = client.get("region_code")
                observed[region] = client.get("num_examples")

                if client.get("unique_source_ids") != client.get("num_examples"):
                    errors.append(
                        f"{name}: round {expected_round}: "
                        f"region {region} unique IDs mismatch"
                    )

            if observed != EXPECTED_COUNTS:
                errors.append(
                    f"{name}: round {expected_round}: client sample counts mismatch"
                )

    # Record actual checkpoint file hashes and sizes.
    checkpoint_hashes.append({
        "run": name,
        "size_bytes": checkpoint_path.stat().st_size,
        "sha256": sha256_file(checkpoint_path),
    })

print("=== OVERALL COUNTS ===")
print("Run directories:", len(run_dirs))
print("Manifests checked:", len(list(OUT.rglob("run_manifest.json"))))
print("Checkpoints hashed:", len(checkpoint_hashes))

print("\n=== CONFIGURATION COUNTS ===")
for key, count in sorted(config_counts.items()):
    print(key, ":", count)

print("\n=== SEED COUNTS ===")
for seed, count in sorted(seed_counts.items(), key=lambda x: str(x[0])):
    print(seed, ":", count)

print("\n=== AUDIT ERRORS ===")
print("Total errors:", len(errors))
for error in errors:
    print("-", error)

print("\n=== CHECKPOINT HASH SUMMARY ===")
print("Distinct checkpoint SHA-256 values:",
      len(set(x["sha256"] for x in checkpoint_hashes)))
print("Checkpoint sizes (bytes):",
      sorted(set(x["size_bytes"] for x in checkpoint_hashes)))

print("\n=== FIRST FIVE CHECKPOINT HASHES ===")
for item in checkpoint_hashes[:5]:
    print(item)

# Inspect the inventory file without assuming its column structure.
inventory = PACKAGE / "confirmatory_outputs_sha256_inventory.csv"

print("\n=== SHA-256 INVENTORY FILE ===")
print("Exists:", inventory.exists())

if inventory.exists():
    with inventory.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        print("Columns:", reader.fieldnames)
        print("Rows:", len(rows))
        print("First three rows:")
        for row in rows[:3]:
            print(row)

print("\nAudit complete. No files modified.")
