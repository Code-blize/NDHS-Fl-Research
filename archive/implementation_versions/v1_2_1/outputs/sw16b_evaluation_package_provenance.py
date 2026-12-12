
from pathlib import Path
import hashlib
import ast

ROOT = Path(
    r"C:\Users\usher\Documents\NDHS-Fl-Research\NDHS_FL_Research"
)

PACKAGE = ROOT / "09_flower_implementation_v1_2_1"

TRAIN_MODEL = PACKAGE / "ndhs_flower" / "model.py"
TEST_PACKAGE = PACKAGE / "heldout_test_evaluation_package"

def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

print("=== MODEL SOURCE COMPARISON ===")

print("Training model exists:", TRAIN_MODEL.is_file())

test_model = TEST_PACKAGE / "model.py"
print("Evaluation model exists:", test_model.is_file())

if TRAIN_MODEL.is_file() and test_model.is_file():
    print("Training model SHA256:", sha256_file(TRAIN_MODEL))
    print("Evaluation model SHA256:", sha256_file(test_model))
    print(
        "Files byte-identical:",
        TRAIN_MODEL.read_bytes() == test_model.read_bytes()
    )

print("\n=== HELD-OUT PACKAGE FILES ===")

if not TEST_PACKAGE.is_dir():
    raise SystemExit("Held-out evaluation package not found.")

for path in sorted(TEST_PACKAGE.rglob("*")):
    if path.is_file() and path.suffix in {
        ".py", ".json", ".txt", ".md"
    }:
        print(path.relative_to(TEST_PACKAGE))

print("\n=== EVALUATION SOURCE REVIEW ===")

for path in sorted(TEST_PACKAGE.rglob("*.py")):
    if path.name == "model.py":
        continue

    print(f"\n--- {path.relative_to(TEST_PACKAGE)} ---")

    try:
        lines = path.read_text(encoding="utf-8").splitlines()

        for number, line in enumerate(lines, start=1):
            lower = line.lower()

            if any(term in lower for term in [
                "torch.load",
                "load_state_dict",
                "ndhsm lp",
                "ndhsmlp",
                "checkpoint",
                "test_data",
                "test.npz",
                "sigmoid",
                "threshold",
                "predict",
                "evaluate",
                "state_dict",
                "weights_only",
            ]):
                print(f"{number:4}: {line}")

    except Exception as exc:
        print("Could not read:", repr(exc))

print("\nReview complete. No files modified.")
