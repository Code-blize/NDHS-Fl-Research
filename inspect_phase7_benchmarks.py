from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Users\usher\Documents\NDHS-Fl-Research")
BENCH_DIR = ROOT / "experiments" / "benchmarks" / "phase7_2_seeds_42_51"
SCRIPT_P = ROOT / "scripts" / "experiments" / "benchmarks" / "phase7_2_baseline_benchmarks_seeds43_51.py"

dfs = [pd.read_csv(BENCH_DIR / f"validation_metrics_seed{s}.csv") for s in range(42, 52)]
df_b = pd.concat(dfs, ignore_index=True)

print("Columns:", list(df_b.columns))
for col in ["split", "partition", "model", "paradigm", "method", "algorithm", "feature_config", "config", "scope"]:
    if col in df_b.columns:
        print(f"Unique {col}: {df_b[col].unique().tolist()}")

print("\nFirst 10 rows:")
print(df_b.head(10).to_string(index=False))

print("\n=== BENCHMARK SCRIPT HEAD (first 120 lines) ===")
lines = SCRIPT_P.read_text(encoding="utf-8", errors="ignore").splitlines()
print("\n".join(lines[:120]))