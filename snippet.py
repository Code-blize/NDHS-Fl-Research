import os
import glob
import zipfile
import pandas as pd

ZONES = ["North Central", "North East", "North West", "South East", "South South", "South West"]
METRICS = ["balanced_accuracy", "sensitivity", "specificity", "auroc"]

SEARCH_DIRS = [
    r"C:\Users\usher\Documents\NDHS-Fl-Research",
    r"C:\Users\usher\Downloads",
]

def find_file(filename):
    for root_dir in SEARCH_DIRS:
        matches = glob.glob(os.path.join(root_dir, "**", filename), recursive=True)
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not locate {filename} in {SEARCH_DIRS}")

def summarize_zip(zip_filename, round_filter=None):
    zip_path = find_file(zip_filename)
    print(f"Loaded: {zip_path}")
    frames = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if name.endswith(".csv") and "sha256" not in name:
                df = pd.read_csv(zf.open(name))
                if round_filter is not None and "round" in df.columns:
                    df = df[df["round"] == round_filter]
                frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    regional = full[full["region"].isin(ZONES)].copy()
    return (
        regional.groupby(["configuration", "algorithm", "region"])[METRICS]
        .agg(["mean", "std"])
        .round(4)
    )

print("=== VALIDATION (ROUND 10) ===")
print(summarize_zip("confirmatory_validation_metrics_40.zip", round_filter=10).to_string())
print("\n=== HELD-OUT TEST ===")
print(summarize_zip("heldout_test_evaluation_outputs.zip").to_string())