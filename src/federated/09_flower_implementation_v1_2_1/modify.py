import zipfile
import numpy as np
import pandas as pd

ZIP_PATH = r"C:\Users\usher\Documents\NDHS-Fl-Research\archive\implementation_versions\v1_2_1\confirmatory_validation_metrics_40.zip"
ZONES = ["NC", "NE", "NW", "SE", "SS", "SW"]

import io
with zipfile.ZipFile(ZIP_PATH) as zf:
    for info in zf.infolist():
        if info.filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(zf.read(info)))
            df = df[(df["server_round"] == 10) & (df["region"].isin(ZONES))].copy()
            frames.append(df)

full = pd.concat(frames, ignore_index=True)

rows = []
for (cfg, alg, seed), grp in full.groupby(["feature_config", "algorithm", "seed"]):
    ba = grp["balanced_accuracy"].to_numpy()
    mf1 = grp["macro_f1"].to_numpy()
    rows.append({
        "feature_config": cfg,
        "algorithm": alg,
        "seed": seed,
        "reg_ba_sd": np.std(ba, ddof=0),
        "worst_ba": np.min(ba),
        "ba_range": np.max(ba) - np.min(ba),
        "mean_reg_f1": np.mean(mf1),
    })

per_seed = pd.DataFrame(rows)
summary = per_seed.groupby(["feature_config", "algorithm"])[
    ["reg_ba_sd", "worst_ba", "ba_range", "mean_reg_f1"]
].agg(["mean", "std"]).round(5)

print("=== TABLE 4 EXACT 10-SEED LEVELS & SDs ===")
print(summary.to_string())

# Cross-check paired differences against Table 3
for cfg in per_seed["feature_config"].unique():
    sub = per_seed[per_seed["feature_config"] == cfg].pivot(index="seed", columns="algorithm")
    print(f"\n=== PAIRED DIFF (FedProx - FedAvg) [{cfg}] ===")
    for col in ["reg_ba_sd", "worst_ba", "ba_range", "mean_reg_f1"]:
        diff = (sub[(col, "fedprox")] - sub[(col, "fedavg")]).mean()
        print(f"  {col}: {diff:+.5f}")