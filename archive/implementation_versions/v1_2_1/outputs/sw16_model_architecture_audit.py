
from pathlib import Path
import ast

ROOT = Path(
    r"C:\Users\usher\Documents\NDHS-Fl-Research\NDHS_FL_Research"
)

PACKAGE = ROOT / "09_flower_implementation_v1_2_1"

print("=== MODEL SOURCE SEARCH ===")

matches = []

for path in PACKAGE.rglob("*.py"):
    # Skip generated or environment directories.
    if any(part in {
        "__pycache__", ".venv", "venv", "site-packages"
    } for part in path.parts):
        continue

    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases = [
                    ast.unparse(base) for base in node.bases
                ]

                if any("Module" in base for base in bases):
                    matches.append((path, node.name, node.lineno))

    except Exception:
        continue

print("PyTorch module classes found:", len(matches))

for path, name, line in matches:
    print(f"\nFile: {path}")
    print(f"Class: {name}")
    print(f"Line: {line}")

print("\n=== SOURCE CONTEXT ===")

for path, name, line in matches:
    lines = path.read_text(encoding="utf-8").splitlines()

    print(f"\n--- {name} in {path.name} ---")

    start = max(0, line - 5)
    end = min(len(lines), line + 65)

    for i in range(start, end):
        print(f"{i + 1:4}: {lines[i]}")

print("\nSearch complete. No files modified.")
