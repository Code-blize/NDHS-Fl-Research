from pathlib import Path
import zipfile
import hashlib
import json

ROOT = Path(
    r"C:\Users\usher\Documents\NDHS-Fl-Research"
    r"\NDHS_FL_Research\09_flower_implementation_v1_2_1"
)

ARCHIVES = [
    ROOT / "heldout_test_evaluation_outputs.zip",
    ROOT / "heldout_test_evaluation_package.zip",
]

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()

for archive in ARCHIVES:
    print("\n" + "=" * 80)
    print("ARCHIVE:", archive.name)
    print("=" * 80)

    if not archive.exists():
        print("MISSING")
        continue

    print("Size:", archive.stat().st_size, "bytes")

    try:
        with zipfile.ZipFile(archive, "r") as zf:
            entries = zf.infolist()
            names = [x.filename for x in entries]

            print("File entries:", len(entries))
            print("ZIP CRC test:", "PASS" if zf.testzip() is None else "FAIL")

            unsafe = []
            for name in names:
                p = Path(name)
                if p.is_absolute() or ".." in p.parts:
                    unsafe.append(name)

            print("Unsafe paths:", unsafe if unsafe else "None")

            print("\nRoot-level files:")
            for name in names:
                if "/" not in name and "\\" not in name:
                    print(" ", name)

            print("\nRelevant file counts:")
            patterns = {
                "model.py": lambda n: n.endswith("model.py"),
                "evaluation.py": lambda n: n.endswith("evaluation.py"),
                "baseline_test.npz": lambda n: n.endswith("baseline_test.npz"),
                "expanded_test.npz": lambda n: n.endswith("expanded_test.npz"),
                "checkpoints": lambda n: n.endswith("__final_model_state_dict.pt"),
                "manifests": lambda n: n.endswith("__run_manifest.json"),
                "validation_metrics": lambda n: n.endswith(
                    "validation_metrics_pooled_and_regional.csv"
                ),
            }

            for label, predicate in patterns.items():
                matches = [n for n in names if predicate(n)]
                print(f"{label}: {len(matches)}")
                if label in ("model.py", "evaluation.py"):
                    for n in matches:
                        print(" ", n)

            print("\nArchive file listing:")
            for info in entries:
                if not info.is_dir():
                    print(f"{info.file_size:>12} bytes  {info.filename}")

            print("\nKey file hashes:")
            for target in (
                "model.py",
                "evaluation.py",
                "baseline_test.npz",
                "expanded_test.npz",
            ):
                matches = [n for n in names if n == target]
                if len(matches) == 1:
                    data = zf.read(matches[0])
                    print(target, sha256_bytes(data))
                else:
                    print(target, "root-level occurrence count:", len(matches))

    except Exception as exc:
        print("ARCHIVE READ ERROR:", repr(exc))