
from pathlib import Path

ROOT = Path(
    r"C:\Users\usher\Documents\NDHS-Fl-Research\NDHS_FL_Research"
)

PACKAGE = ROOT / "09_flower_implementation_v1_2_1"

print("=== PYTHON FILES IN V1.2.1 PACKAGE ===")

for path in sorted(PACKAGE.rglob("*.py")):
    if any(part in {
        "__pycache__", ".venv", "venv", "site-packages"
    } for part in path.parts):
        continue
    print(path.relative_to(PACKAGE))

print("\n=== COMPLETE HELD-OUT EVALUATION.PY ===")

evaluation_file = (
    PACKAGE / "heldout_test_evaluation_package" / "evaluation.py"
)

if evaluation_file.is_file():
    print(evaluation_file.read_text(encoding="utf-8"))
else:
    print("Evaluation file not found.")

print("\n=== TEST AND CHECKPOINT WORKFLOW REFERENCES ===")

terms = [
    "heldout_test_evaluation_package",
    "baseline_test.npz",
    "expanded_test.npz",
    "final_model_state_dict.pt",
    "torch.load",
    "load_state_dict",
    "test_data",
    "test_npz",
    "test_archive",
    "evaluate_pooled_and_regions",
    "evaluate_test",
    "predict",
]

for path in sorted(PACKAGE.rglob("*.py")):
    if any(part in {
        "__pycache__", ".venv", "venv", "site-packages"
    } for part in path.parts):
        continue

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception:
        continue

    matches = []

    for number, line in enumerate(lines, start=1):
        if any(term.lower() in line.lower() for term in terms):
            matches.append((number, line))

    if matches:
        print(f"\n--- {path.relative_to(PACKAGE)} ---")
        for number, line in matches:
            print(f"{number:4}: {line}")

print("\n=== EVALUATION PACKAGE MANIFEST SAMPLE ===")

manifest = (
    PACKAGE
    / "heldout_test_evaluation_package"
    / "baseline_fedavg_e5_r10_s42__run_manifest.json"
)

if manifest.is_file():
    print(manifest.read_text(encoding="utf-8"))
else:
    print("Sample evaluation manifest not found.")

print("\nReview complete. No files modified.")
