
from pathlib import Path, PurePosixPath
import zipfile
import hashlib

ROOT = Path(
    r"C:\Users\usher\Documents\NDHS-Fl-Research\NDHS_FL_Research"
)

PACKAGE = ROOT / "09_flower_implementation_v1_2_1"
OUT = PACKAGE / "outputs" / "confirmatory_v2_seeds_42_51"

TRAIN_MODEL = PACKAGE / "ndhs_flower" / "model.py"
EVAL_SOURCE = PACKAGE / "heldout_test_evaluation_package" / "evaluation.py"

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest().upper()

def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()

print("=== SEARCH FOR EVALUATION ZIP FILES ===")

archives = [
    p for p in PACKAGE.rglob("*.zip")
    if "heldout" in p.name.lower()
    or "test" in p.name.lower()
    or "evaluation" in p.name.lower()
]

for p in archives:
    print(p)

print("\nCandidate archive count:", len(archives))

if len(archives) != 1:
    raise SystemExit(
        "STOP: Expected exactly one clearly named held-out evaluation ZIP. "
        "Do not choose an archive by guesswork."
    )

archive = archives[0]
print("\nSelected archive:", archive)
print("Archive size:", archive.stat().st_size)

with zipfile.ZipFile(archive, "r") as zf:
    bad_member = zf.testzip()
    print("\n=== ZIP INTEGRITY ===")
    print("First corrupt member:", bad_member)
    if bad_member is not None:
        raise SystemExit("STOP: ZIP integrity check failed.")

    infos = zf.infolist()
    names = [info.filename for info in infos]

    print("Total archive entries:", len(infos))
    print("File entries:", sum(not i.is_dir() for i in infos))
    print("Directory entries:", sum(i.is_dir() for i in infos))

    # The runner extracts the archive and expects files at its root.
    unsafe = []
    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts:
            unsafe.append(name)

    print("Unsafe archive paths:", unsafe)

    if unsafe:
        raise SystemExit("STOP: Archive contains unsafe paths.")

    files = [n for n in names if not n.endswith("/")]

    print("\n=== ROOT-LEVEL REQUIRED FILES ===")
    required = [
        "model.py",
        "evaluation.py",
        "baseline_test.npz",
        "expanded_test.npz",
    ]

    for name in required:
        print(name, ":", name in files)

    model_files = [
        n for n in files
        if n.endswith("__final_model_state_dict.pt")
    ]
    manifest_files = [
        n for n in files
        if n.endswith("__run_manifest.json")
    ]

    print("\n=== RUN ARTIFACT COUNTS ===")
    print("Checkpoint files:", len(model_files))
    print("Manifest files:", len(manifest_files))

    # Print archive file names only, not respondent data.
    print("\n=== ARCHIVE FILE LIST ===")
    for name in sorted(files):
        print(name)

    print("\n=== SOURCE FILE HASH COMPARISON ===")

    for archive_name, local_path in [
        ("model.py", TRAIN_MODEL),
        ("evaluation.py", EVAL_SOURCE),
    ]:
        if archive_name not in files or not local_path.is_file():
            print(archive_name, ": MISSING")
            continue

        archive_hash = sha256_bytes(zf.read(archive_name))
        local_hash = sha256_file(local_path)

        print(archive_name)
        print("  Archive SHA256:", archive_hash)
        print("  Local SHA256:  ", local_hash)
        print("  Match:", archive_hash == local_hash)

    print("\n=== CHECKPOINT AND MANIFEST HASH COMPARISON ===")

    matched = 0
    missing_local = []
    mismatches = []

    for archive_name in model_files + manifest_files:
        run_name, filename = archive_name.split("__", 1)

        local_path = OUT / run_name / filename

        if not local_path.is_file():
            missing_local.append(archive_name)
            continue

        archive_hash = sha256_bytes(zf.read(archive_name))
        local_hash = sha256_file(local_path)

        if archive_hash == local_hash:
            matched += 1
        else:
            mismatches.append(archive_name)

    print("Matching files:", matched)
    print("Missing local counterparts:", missing_local)
    print("Hash mismatches:", mismatches)

    print("\n=== TEST MATRIX FILE SIZES AND HASHES ===")

    for name in ["baseline_test.npz", "expanded_test.npz"]:
        if name in files:
            data = zf.read(name)
            print(name)
            print("  Size:", len(data))
            print("  SHA256:", sha256_bytes(data))
        else:
            print(name, ": MISSING")

print("\nArchive inspection complete. No files extracted or modified.")
