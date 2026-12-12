from pathlib import Path
import hashlib
import sys
import importlib.metadata as metadata

ROOT = Path(
    r"C:\Users\usher\Documents\NDHS-Fl-Research"
    r"\NDHS_FL_Research\09_flower_implementation_v1_2_1"
)

RUNNER_DIR = ROOT / "heldout_test_evaluation_runner_bundle"
PACKAGE_DIR = ROOT / "heldout_test_evaluation_package"
OUTPUTS_DIR = ROOT / "outputs"

EXPECTED_HASHES = {
    "run_heldout_test_evaluation.py":
        "33987cfccae0bb493aafb4864cae27aa729194ce082aa2ba2441587a64a03cfc",
    "reproducibility.py":
        "8e453d254bcb38b5c655c4b87ae5f76100d2435ca7e4ba534accfb4131607698",
    "evaluation.py":
        "8f9e0e053a12c9a7a7ae7c2e2d7cf1751c7c63ea52d58e03b93af145fe71089b",
    "model.py":
        "265b903c21de5f19fd22f51365950f6c03e8c58666026b6bd85875c015c9b608",
}

FILES = {
    "run_heldout_test_evaluation.py":
        RUNNER_DIR / "run_heldout_test_evaluation.py",
    "reproducibility.py":
        RUNNER_DIR / "reproducibility.py",
    "evaluation.py":
        PACKAGE_DIR / "evaluation.py",
    "model.py":
        PACKAGE_DIR / "model.py",
}

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

print("=== SW-16G: RUNTIME AND DEPENDENCY PREFLIGHT ===")

print("\n--- Python runtime ---")
print("Executable:", sys.executable)
print("Version:", sys.version)

print("\n--- Source integrity ---")
all_hashes_pass = True

for name, path in FILES.items():
    if not path.is_file():
        print("FAIL | MISSING |", name, path)
        all_hashes_pass = False
        continue

    actual = sha256(path)
    expected = EXPECTED_HASHES[name]
    passed = actual == expected
    all_hashes_pass &= passed

    print(
        f"{'PASS' if passed else 'FAIL'} | {name}\n"
        f"  expected: {expected}\n"
        f"  actual:   {actual}"
    )

print("\n--- Installed package versions ---")
for package in [
    "torch",
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
]:
    try:
        print(f"{package}: {metadata.version(package)}")
    except metadata.PackageNotFoundError:
        print(f"{package}: NOT INSTALLED")

print("\n--- Evaluation input archive ---")
archive = ROOT / "heldout_test_evaluation_package.zip"
print("Exists:", archive.is_file())
if archive.is_file():
    print("Size:", archive.stat().st_size)

print("\n--- Proposed output directory ---")
output_dir = OUTPUTS_DIR / "heldout_test_evaluation_v1_0_20261120"
print("Path:", output_dir)
print("Already exists:", output_dir.exists())
print("Safe to use as a new output path:", not output_dir.exists())

print("\n--- Summary ---")
print("All four source hashes match:", all_hashes_pass)
print("Runner dependency present:", FILES["reproducibility.py"].is_file())
print("Archive present:", archive.is_file())
print("Output path absent:", not output_dir.exists())