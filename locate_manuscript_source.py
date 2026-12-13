from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\usher\Documents\NDHS-Fl-Research")
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", "revision_audit_outputs"}

print("=== 1. ALL .NPZ FILES IN REPO ===")
for p in sorted(ROOT.rglob("*.npz")):
    if any(part in SKIP_DIRS for part in p.parts):
        continue
    with np.load(p, allow_pickle=True) as d:
        keys = list(d.keys())
    print(f"  {p.relative_to(ROOT)}  --> keys={keys}")

print("\n=== 2. ALL CHECKPOINT DIRECTORIES (.PT) IN REPO ===")
ckpt_parents = sorted({
    p.parent.parent.relative_to(ROOT)
    for p in ROOT.rglob("*.pt")
    if not any(part in SKIP_DIRS for part in p.parts)
})
for d in ckpt_parents:
    pt_files = sorted({f.name for f in (ROOT / d).rglob("*.pt")})
    count = len(list((ROOT / d).rglob("*.pt")))
    print(f"  {d}  --> {count} .pt files (names: {pt_files})")

print("\n=== 3. FILES MATCHING MANUSCRIPT NUMBERS (0.70311, 0.7511, 0.8018, 0.0447, 0.0635, 0.7838) ===")
TARGETS = ["0.70311", "70.311", "0.7511", "75.11", "0.8018", "80.18", "0.0447", "0.0635", "0.7838", "78.38"]
TEXT_EXTS = {".csv", ".json", ".md", ".tex", ".txt", ".py", ".log"}

for p in sorted(ROOT.rglob("*")):
    if not p.is_file() or p.suffix.lower() not in TEXT_EXTS:
        continue
    if any(part in SKIP_DIRS for part in p.parts):
        continue
    try:
        text = p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        continue
    hits = [t for t in TARGETS if t in text]
    if hits:
        print(f"  {p.relative_to(ROOT)}  --> matched {hits}")