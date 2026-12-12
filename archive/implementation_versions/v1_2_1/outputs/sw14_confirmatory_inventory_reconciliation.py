
from pathlib import Path
import hashlib
import csv
from collections import Counter

ROOT = Path(
    r"C:\Users\usher\Documents\NDHS-Fl-Research\NDHS_FL_Research"
)

PACKAGE = ROOT / "09_flower_implementation_v1_2_1"
OUT = PACKAGE / "outputs" / "confirmatory_v2_seeds_42_51"

INVENTORY = PACKAGE / "confirmatory_outputs_sha256_inventory.csv"

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()

print("=== INPUT CHECK ===")
print("Confirmatory directory exists:", OUT.is_dir())
print("Inventory exists:", INVENTORY.is_file())

if not OUT.is_dir() or not INVENTORY.is_file():
    raise SystemExit("STOP: Required directory or inventory is missing.")

# Read the inventory.
with INVENTORY.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    inventory_rows = list(reader)

required_columns = {
    "RelativePath", "FileName", "SizeBytes", "SHA256"
}

if not required_columns.issubset(set(reader.fieldnames or [])):
    raise SystemExit("STOP: Unexpected inventory column structure.")

print("\n=== INVENTORY SUMMARY ===")
print("Inventory rows:", len(inventory_rows))

# Restrict reconciliation to the 40 confirmatory run folders.
run_dirs = sorted(p for p in OUT.iterdir() if p.is_dir())
run_names = {p.name for p in run_dirs}

expected_files = {}

for row in inventory_rows:
    relative_path = row["RelativePath"].replace("/", "\\")
    run_name = relative_path.split("\\")[0]

    if run_name in run_names:
        expected_files[relative_path] = row

print("Confirmatory run folders:", len(run_dirs))
print("Inventory entries for these runs:", len(expected_files))

# Reconcile each inventory entry with its local file.
results = []
missing = []
size_mismatches = []
hash_mismatches = []
read_errors = []

for relative_path, row in sorted(expected_files.items()):
    local_path = OUT / Path(relative_path)

    if not local_path.is_file():
        missing.append(relative_path)
        continue

    try:
        actual_size = local_path.stat().st_size
        actual_hash = sha256_file(local_path)

        expected_size = int(row["SizeBytes"])
        expected_hash = row["SHA256"].strip().upper()

        size_ok = actual_size == expected_size
        hash_ok = actual_hash == expected_hash

        results.append({
            "path": relative_path,
            "size_ok": size_ok,
            "hash_ok": hash_ok,
            "actual_size": actual_size,
            "expected_size": expected_size,
        })

        if not size_ok:
            size_mismatches.append(
                (relative_path, expected_size, actual_size)
            )

        if not hash_ok:
            hash_mismatches.append(
                (relative_path, expected_hash, actual_hash)
            )

    except Exception as exc:
        read_errors.append((relative_path, repr(exc)))

# Check whether all expected artifact types are represented.
type_counts = Counter(
    Path(path).name for path in expected_files
)

print("\n=== INVENTORY ARTIFACT COUNTS ===")
for filename, count in sorted(type_counts.items()):
    print(filename, ":", count)

print("\n=== RECONCILIATION RESULTS ===")
print("Files compared:", len(results))
print("Missing files:", len(missing))
print("File-size mismatches:", len(size_mismatches))
print("SHA-256 mismatches:", len(hash_mismatches))
print("Read errors:", len(read_errors))

if missing:
    print("\nMissing files:")
    for item in missing:
        print("-", item)

if size_mismatches:
    print("\nSize mismatches:")
    for item in size_mismatches:
        print("-", item)

if hash_mismatches:
    print("\nSHA-256 mismatches:")
    for item in hash_mismatches:
        print("-", item)

if read_errors:
    print("\nRead errors:")
    for item in read_errors:
        print("-", item)

# Check the expected 120 artifacts: 40 runs x 3 files.
print("\n=== COMPLETENESS CHECK ===")
print("Expected artifact count:", len(run_dirs) * 3)
print("Inventory entries for confirmatory runs:", len(expected_files))
print("Actual files successfully compared:", len(results))

if (
    len(run_dirs) == 40
    and len(expected_files) == 120
    and len(results) == 120
    and not missing
    and not size_mismatches
    and not hash_mismatches
    and not read_errors
):
    print("\nRESULT: PASS — all 120 confirmatory artifacts match the inventory.")
else:
    print("\nRESULT: REVIEW REQUIRED — one or more checks did not pass.")

print("\nAudit complete. No files modified.")
