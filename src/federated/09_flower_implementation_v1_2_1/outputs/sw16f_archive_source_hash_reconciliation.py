from pathlib import Path
import zipfile
import hashlib

ROOT = Path(
    r"C:\Users\usher\Documents\NDHS-Fl-Research"
    r"\NDHS_FL_Research\09_flower_implementation_v1_2_1"
)

ARCHIVE = ROOT / "heldout_test_evaluation_package.zip"
RUNS_DIR = ROOT / "outputs" / "confirmatory_v2_seeds_42_51"

LOCAL_FILES = {
    "model.py": ROOT / "heldout_test_evaluation_package" / "model.py",
    "evaluation.py": ROOT / "heldout_test_evaluation_package" / "evaluation.py",
    "baseline_test.npz": ROOT.parent / "05_preprocessed" / "baseline_test.npz",
    "expanded_test.npz": ROOT.parent / "05_preprocessed" / "expanded_test.npz",
}

def sha256(data):
    return hashlib.sha256(data).hexdigest()

results = []

def record(category, name, archive_hash, local_hash):
    passed = archive_hash == local_hash
    results.append((category, name, passed))
    print(
        f"{'PASS' if passed else 'FAIL'} | {category} | {name}\n"
        f"  archive: {archive_hash}\n"
        f"  local:   {local_hash}"
    )

print("=== SW-16F: ARCHIVE-TO-SOURCE HASH RECONCILIATION ===")
print("Archive:", ARCHIVE)
print("Runs directory:", RUNS_DIR)

if not ARCHIVE.is_file():
    raise FileNotFoundError(ARCHIVE)

if not RUNS_DIR.is_dir():
    raise FileNotFoundError(RUNS_DIR)

for name, path in LOCAL_FILES.items():
    if not path.is_file():
        raise FileNotFoundError(f"Required local source missing: {path}")

with zipfile.ZipFile(ARCHIVE, "r") as zf:
    bad_member = zf.testzip()
    if bad_member is not None:
        raise RuntimeError(f"ZIP CRC failure: {bad_member}")

    names = set(zf.namelist())

    print("\n--- Core source and test data ---")
    for name, local_path in LOCAL_FILES.items():
        if name not in names:
            raise RuntimeError(f"Missing root-level archive file: {name}")

        archive_hash = sha256(zf.read(name))
        local_hash = sha256(local_path.read_bytes())
        record("core", name, archive_hash, local_hash)

    print("\n--- Checkpoints and manifests ---")
    checkpoint_names = sorted(
        n for n in names
        if n.endswith("__final_model_state_dict.pt")
    )
    manifest_names = sorted(
        n for n in names
        if n.endswith("__run_manifest.json")
    )

    print("Archive checkpoints:", len(checkpoint_names))
    print("Archive manifests:", len(manifest_names))

    if len(checkpoint_names) != 40 or len(manifest_names) != 40:
        raise RuntimeError("Expected exactly 40 checkpoints and 40 manifests.")

    for archive_name in checkpoint_names + manifest_names:
        if "/" in archive_name or "\\" in archive_name:
            raise RuntimeError(
                f"Unexpected nested archive path: {archive_name}"
            )

        run_name, filename = archive_name.split("__", 1)
        local_path = RUNS_DIR / run_name / filename

        if not local_path.is_file():
            results.append(("run artifact", archive_name, False))
            print("FAIL | missing local counterpart |", local_path)
            continue

        archive_hash = sha256(zf.read(archive_name))
        local_hash = sha256(local_path.read_bytes())

        record("run artifact", archive_name, archive_hash, local_hash)

print("\n=== SUMMARY ===")
total = len(results)
passed = sum(1 for _, _, ok in results if ok)
failed = total - passed

print("Comparisons:", total)
print("Passed:", passed)
print("Failed:", failed)

if failed == 0:
    print("\nOVERALL RESULT: PASS")
    print("All compared archive files match their local source files.")
else:
    print("\nOVERALL RESULT: FAIL")
    print("Do not run the held-out evaluation until discrepancies are resolved.")