
from pathlib import Path
import ast
import hashlib

ROOT = Path(
    r"C:\Users\usher\Documents\NDHS-Fl-Research\NDHS_FL_Research"
)

PACKAGE = ROOT / "09_flower_implementation_v1_2_1"

FILES = [
    PACKAGE / "heldout_test_evaluation_runner_bundle"
    / "run_heldout_test_evaluation.py",

    PACKAGE / "heldout_test_evaluation_runner_bundle"
    / "reproducibility.py",

    PACKAGE / "heldout_test_evaluation_package"
    / "evaluation.py",

    PACKAGE / "heldout_test_evaluation_package"
    / "model.py",
]

def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

for path in FILES:
    print("\n" + "=" * 75)
    print("FILE:", path.relative_to(PACKAGE))
    print("EXISTS:", path.is_file())

    if not path.is_file():
        continue

    source = path.read_text(encoding="utf-8")

    print("SHA256:", sha256_file(path))
    print("LINES:", len(source.splitlines()))

    # Syntax validation only. No imports or execution.
    try:
        ast.parse(source, filename=str(path))
        print("PYTHON SYNTAX: PASS")
    except SyntaxError as exc:
        print("PYTHON SYNTAX: FAIL")
        print("Error:", exc)
        print("Line:", exc.lineno)
        print("Text:", exc.text)

    # Show the complete runner and reproducibility files.
    # For evaluation.py, show numbered lines around its validation logic.
    if path.name in {
        "run_heldout_test_evaluation.py",
        "reproducibility.py",
        "model.py",
    }:
        print("\n--- COMPLETE SOURCE ---")
        for number, line in enumerate(source.splitlines(), start=1):
            print(f"{number:4}: {line}")

    elif path.name == "evaluation.py":
        print("\n--- EVALUATION SOURCE WITH NUMBERED LINES ---")
        for number, line in enumerate(source.splitlines(), start=1):
            print(f"{number:4}: {line}")

print("\nInspection complete. No files modified or executed.")
