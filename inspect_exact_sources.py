from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\usher\Documents\NDHS-Fl-Research")

# 1. Check whether the two test NPZ copies are byte-for-byte identical
for cfg in ["baseline", "expanded"]:
    p1 = ROOT / "data" / "processed" / "model_inputs" / "05_preprocessed" / f"{cfg}_test.npz"
    p2 = ROOT / "src" / "federated" / "09_flower_implementation_v1_2_1" / "heldout_test_evaluation_package" / f"{cfg}_test.npz"
    d1, d2 = np.load(p1), np.load(p2)
    same_X = np.array_equal(d1["X"], d2["X"])
    same_y = np.array_equal(d1["y"], d2["y"])
    print(f"NPZ check ({cfg}_test): X_identical={same_X}, y_identical={same_y}, shape={d1['X'].shape}")

# 2. Inspect one confirmatory run CSV to see columns & threshold conventions
sample_csv = (
    ROOT / "src" / "federated" / "09_flower_implementation_v1_2_1" / "outputs"
    / "confirmatory_v2_seeds_42_51" / "expanded_fedprox_e5_r10_s42"
    / "validation_metrics_pooled_and_regional.csv"
)
print("\n=== SAMPLE CONFIRMATORY CSV (expanded_fedprox_e5_r10_s42) ===")
df_sample = pd.read_csv(sample_csv)
print("Columns:", list(df_sample.columns))
print(df_sample.to_string(index=False))

# 3. Inspect 7_2_validation_metrics_combined.csv structure & summary
comb_csv = (
    ROOT / "src" / "federated" / "09_flower_implementation_v1_2_1" / "outputs"
    / "confirmatory_v2_seeds_42_51" / "7_2_validation_metrics_combined.csv"
)
print("\n=== 7_2_validation_metrics_combined.csv ===")
df_comb = pd.read_csv(comb_csv)
print("Shape:", df_comb.shape)
print("Columns:", list(df_comb.columns))
print(df_comb.head(15).to_string(index=False))

# 4. List all CSV/JSON files inside experiments/benchmarks and experiments/sensitivity
print("\n=== BENCHMARK & SENSITIVITY FILES ===")
for sub in ["experiments/benchmarks", "experiments/sensitivity"]:
    for p in sorted((ROOT / sub).rglob("*")):
        if p.is_file():
            print(" ", p.relative_to(ROOT))

# 5. Print key sections of NDHS_Phase7_Calculated_Results_Report.md
report_md = ROOT / "results" / "reports" / "NDHS_Phase7_Calculated_Results_Report.md"
if report_md.exists():
    print("\n=== NDHS_Phase7_Calculated_Results_Report.md ===")
    print(report_md.read_text(encoding="utf-8", errors="ignore"))