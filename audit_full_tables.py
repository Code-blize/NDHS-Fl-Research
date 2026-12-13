from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

ROOT = Path(r"C:\Users\usher\Documents\NDHS-Fl-Research")
CONF_DIR = ROOT / "src" / "federated" / "09_flower_implementation_v1_2_1" / "outputs" / "confirmatory_v2_seeds_42_51"
NPZ_DIR = ROOT / "data" / "processed" / "model_inputs" / "05_preprocessed"
OUT_DIR = ROOT / "revision_audit_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIGS = {"baseline": 15, "expanded": 51}
ALGOS = ["fedavg", "fedprox"]
SEEDS = list(range(42, 52))
REGIONS = {
    1: "North Central",
    2: "North East",
    3: "North West",
    4: "South East",
    5: "South South",
    6: "South West",
}

# -------------------------------------------------------------------------
# 1. Locate Centralized / Local-Only Outputs & Manuscript Drafts
# -------------------------------------------------------------------------
SKIP = {".git", "__pycache__", ".venv", "venv", "archive", "revision_audit_outputs"}
print("=== 1. LOCATING CENTRALIZED, LOCAL-ONLY & MANUSCRIPT FILES ===")
for p in sorted(ROOT.rglob("*")):
    if not p.is_file() or any(part in SKIP for part in p.parts):
        continue
    name_l = p.name.lower()
    if any(k in name_l for k in ["central", "local", "baseline_bench", "manuscript", "paper", "draft", "table"]):
        if p.suffix.lower() in {".csv", ".json", ".md", ".tex", ".docx", ".py"}:
            print(f"  {p.relative_to(ROOT)}")

# Also check inside .docx files if any exist in the repo
for docx_p in sorted(ROOT.rglob("*.docx")):
    if any(part in SKIP for part in docx_p.parts):
        continue
    try:
        with zipfile.ZipFile(docx_p) as zf:
            xml_bytes = zf.read("word/document.xml")
        root_xml = ET.fromstring(xml_bytes)
        full_txt = "".join(root_xml.itertext())
        if "0.70311" in full_txt or "FedProx" in full_txt:
            print(f"  [DOCX MATCH] {docx_p.relative_to(ROOT)} (len={len(full_txt)} chars)")
    except Exception as e:
        print(f"  [DOCX ERR] {docx_p.relative_to(ROOT)}: {e}")


# -------------------------------------------------------------------------
# 2. Evaluate the Exact 40 Confirmatory Checkpoints (No Pilot Overwrite)
# -------------------------------------------------------------------------
class NDHSMLP(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def load_ckpt(ckpt_path: Path, in_dim: int) -> NDHSMLP:
    model = NDHSMLP(in_dim)
    raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    mapped_sd = dict(zip(model.state_dict().keys(), raw_sd.values()))
    model.load_state_dict(mapped_sd)
    model.eval()
    return model


def metrics_dict(y_true: np.ndarray, probs: np.ndarray) -> dict:
    y_pred = (probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn)
    spec = tn / (tn + fp)
    return {
        "sensitivity": float(sens),
        "specificity": float(spec),
        "balanced_accuracy": float(0.5 * (sens + spec)),
        "auroc": float(roc_auc_score(y_true, probs)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


rows = []
for cfg, in_dim in CONFIGS.items():
    for split in ["validation", "test"]:
        d = np.load(NPZ_DIR / f"{cfg}_{split}.npz", allow_pickle=True)
        X_t = torch.from_numpy(np.asarray(d["X"], dtype=np.float32))
        y_np = np.asarray(d["y"], dtype=np.float32).reshape(-1).astype(np.int64)
        reg_np = np.asarray(d["v024"], dtype=np.int64).reshape(-1)

        for algo in ALGOS:
            for seed in SEEDS:
                ckpt = CONF_DIR / f"{cfg}_{algo}_e5_r10_s{seed}" / "final_model_state_dict.pt"
                if not ckpt.is_file():
                    raise FileNotFoundError(f"Missing confirmatory checkpoint: {ckpt}")
                model = load_ckpt(ckpt, in_dim)
                with torch.no_grad():
                    probs = torch.sigmoid(model(X_t)).numpy()

                rows.append({
                    "config": cfg, "split": split, "algorithm": algo, "seed": seed,
                    "region_id": 0, "region": "Pooled", **metrics_dict(y_np, probs)
                })
                for rid, rname in REGIONS.items():
                    m = reg_np == rid
                    rows.append({
                        "config": cfg, "split": split, "algorithm": algo, "seed": seed,
                        "region_id": rid, "region": rname, **metrics_dict(y_np[m], probs[m])
                    })

df = pd.DataFrame(rows)
df.to_csv(OUT_DIR / "confirmatory_40_val_test_exact.csv", index=False)

# Cross-check against 7_2_validation_metrics_combined.csv at round 10
comb = pd.read_csv(CONF_DIR / "7_2_validation_metrics_combined.csv")
r10_val = comb[(comb["server_round"] == 10) & (comb["scope"] == "pooled")].sort_values(
    ["feature_config", "algorithm", "seed"]
)
ckpt_val = df[(df["split"] == "validation") & (df["region_id"] == 0)].sort_values(
    ["config", "algorithm", "seed"]
)
max_diff = np.max(np.abs(r10_val["macro_f1"].to_numpy() - ckpt_val["macro_f1"].to_numpy()))
print(f"\n=== 2. CHECKPOINT VS 7_2_validation_metrics_combined.csv MAX DIFF: {max_diff:.2e} ===")

# -------------------------------------------------------------------------
# 3. TABLE 5 (Held-Out Test Split, Per-Zone Mean ± SD Across 10 Seeds)
# -------------------------------------------------------------------------
t5 = (
    df[(df["split"] == "test") & (df["region_id"] > 0)]
    .groupby(["config", "algorithm", "region_id", "region"], as_index=False)
    .agg(
        bal_acc_m=("balanced_accuracy", "mean"), bal_acc_s=("balanced_accuracy", lambda s: s.std(ddof=1)),
        sens_m=("sensitivity", "mean"), sens_s=("sensitivity", lambda s: s.std(ddof=1)),
        spec_m=("specificity", "mean"), spec_s=("specificity", lambda s: s.std(ddof=1)),
        auroc_m=("auroc", "mean"), auroc_s=("auroc", lambda s: s.std(ddof=1)),
        f1_m=("macro_f1", "mean"), f1_s=("macro_f1", lambda s: s.std(ddof=1)),
    )
)
t5.to_csv(OUT_DIR / "table5_exact_confirmatory.csv", index=False)
print("\n=== 3. TABLE 5: CONFIRMATORY FEDERATED PER-ZONE TEST METRICS ===")
for _, r in t5.iterrows():
    print(
        f"{r['config']:8s} | {r['algorithm']:7s} | {r['region']:13s} | "
        f"BalAcc={r['bal_acc_m']:.4f}±{r['bal_acc_s']:.4f} | "
        f"Sens={r['sens_m']:.4f}±{r['sens_s']:.4f} | "
        f"Spec={r['spec_m']:.4f}±{r['spec_s']:.4f} | "
        f"AUROC={r['auroc_m']:.4f}±{r['auroc_s']:.4f} | "
        f"MacroF1={r['f1_m']:.4f}±{r['f1_s']:.4f}"
    )

# -------------------------------------------------------------------------
# 4. TABLE 4 (Both Validation & Test, ddof=0 and ddof=1)
# -------------------------------------------------------------------------
print("\n=== 4. TABLE 4: CONFIRMATORY FEDERATED METRICS (VALIDATION & TEST) ===")
for split in ["validation", "test"]:
    reg_sub = df[(df["split"] == split) & (df["region_id"] > 0)]
    pool_sub = df[(df["split"] == split) & (df["region_id"] == 0)][
        ["config", "algorithm", "seed", "macro_f1", "balanced_accuracy"]
    ].rename(columns={"macro_f1": "pooled_f1", "balanced_accuracy": "pooled_ba"})

    per_seed = (
        reg_sub.groupby(["config", "algorithm", "seed"], as_index=False)
        .agg(
            reg_f1_mean=("macro_f1", "mean"),
            reg_f1_sd_ddof0=("macro_f1", lambda s: s.std(ddof=0)),
            reg_f1_sd_ddof1=("macro_f1", lambda s: s.std(ddof=1)),
            worst_f1=("macro_f1", "min"),
            gap_f1=("macro_f1", lambda s: s.max() - s.min()),
            reg_ba_sd_ddof0=("balanced_accuracy", lambda s: s.std(ddof=0)),
            worst_ba=("balanced_accuracy", "min"),
        )
        .merge(pool_sub, on=["config", "algorithm", "seed"])
    )
    per_seed.to_csv(OUT_DIR / f"table4_per_seed_{split}.csv", index=False)

    print(f"\n--- SPLIT: {split.upper()} ---")
    for (cfg, algo), g in per_seed.groupby(["config", "algorithm"]):
        print(
            f"{cfg:8s} | {algo:7s} | "
            f"PooledF1={g['pooled_f1'].mean():.4f}±{g['pooled_f1'].std(ddof=1):.4f} | "
            f"RegMeanF1={g['reg_f1_mean'].mean():.5f}±{g['reg_f1_mean'].std(ddof=1):.4f} | "
            f"SD(ddof0)={g['reg_f1_sd_ddof0'].mean():.4f}±{g['reg_f1_sd_ddof0'].std(ddof=1):.4f} | "
            f"SD(ddof1)={g['reg_f1_sd_ddof1'].mean():.4f}±{g['reg_f1_sd_ddof1'].std(ddof=1):.4f} | "
            f"WorstF1={g['worst_f1'].mean():.4f}±{g['worst_f1'].std(ddof=1):.4f} | "
            f"GapF1={g['gap_f1'].mean():.4f}±{g['gap_f1'].std(ddof=1):.4f}"
        )

    # Paired tests Baseline -> Expanded for dispersion
    print(f"Paired Dispersion Tests ({split.upper()}: Baseline -> Expanded):")
    for algo in ALGOS:
        sub = per_seed[per_seed["algorithm"] == algo]
        for col in ["reg_f1_sd_ddof0", "reg_f1_sd_ddof1"]:
            piv = sub.pivot(index="seed", columns="config", values=col).loc[SEEDS]
            t_s, p_t = stats.ttest_rel(piv["expanded"], piv["baseline"])
            _, p_w = stats.wilcoxon(piv["expanded"], piv["baseline"])
            print(
                f"  {algo:7s} [{col}]: {piv['baseline'].mean():.4f} -> {piv['expanded'].mean():.4f} "
                f"(delta={piv['expanded'].mean() - piv['baseline'].mean():+.4f}, "
                f"paired t={t_s:.3f}, p={p_t:.4f}, Wilcoxon p={p_w:.4f})"
            )