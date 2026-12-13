from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

# -------------------------------------------------------------------------
# 1. Auto-Discover Project Root, NPZ Splits & 40 Confirmatory Checkpoints
# -------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "revision_audit_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIGS = {"baseline": 15, "expanded": 51}
ALGOS = ["fedavg", "fedprox"]
SEEDS = list(range(42, 52))  # 42..51 (10 seeds)
THRESHOLD = 0.5

REGIONS = {
    1: "North Central",
    2: "North East",
    3: "North West",
    4: "South East",
    5: "South South",
    6: "South West",
}


def find_npz_files(base_dir: Path) -> dict[str, Path]:
    found = {}
    for p in base_dir.rglob("*.npz"):
        found[p.name.lower()] = p
    required = [
        "baseline_validation.npz",
        "baseline_test.npz",
        "expanded_validation.npz",
        "expanded_test.npz",
    ]
    missing = [name for name in required if name not in found]
    if missing:
        available = sorted(found.keys())
        raise FileNotFoundError(
            f"Missing required NPZ files: {missing}\n"
            f"NPZ files found under {base_dir}: {available}"
        )
    print(f"Located NPZ partitions in: {found['baseline_test.npz'].parent}")
    return found


def find_confirmatory_checkpoints(base_dir: Path) -> dict[tuple[str, str, int], Path]:
    """
    Finds the 40 confirmatory checkpoints (baseline/expanded x fedavg/fedprox x seeds 42..51,
    e=5, r=10), verifying via run_manifest.json when present or folder name fallback.
    """
    checkpoints: dict[tuple[str, str, int], Path] = {}
    pattern = re.compile(
        r"^(baseline|expanded)_(fedavg|fedprox)_e5_r10_s(\d+)(?:_retry\d+)?$",
        re.IGNORECASE,
    )

    for ckpt in sorted(base_dir.rglob("final_model_state_dict.pt")):
        run_dir = ckpt.parent
        manifest_path = run_dir / "run_manifest.json"

        cfg = algo = None
        seed = epochs = rounds = None
        status = "completed"

        if manifest_path.is_file():
            try:
                m = json.loads(manifest_path.read_text(encoding="utf-8"))
                cfg = str(m.get("FeatureConfig", m.get("feature_config", ""))).lower()
                algo = str(m.get("Algorithm", m.get("algorithm", ""))).lower()
                seed = m.get("Seed", m.get("seed"))
                epochs = m.get("LocalEpochs", m.get("local_epochs"))
                rounds = m.get("RoundsConfigured", m.get("rounds"))
                status = str(m.get("Status", m.get("status", "completed"))).lower()
            except Exception:
                pass

        if cfg not in CONFIGS or algo not in ALGOS or seed is None:
            match = pattern.match(run_dir.name)
            if match:
                cfg = match.group(1).lower()
                algo = match.group(2).lower()
                seed = int(match.group(3))
                epochs = 5
                rounds = 10

        if (
            cfg in CONFIGS
            and algo in ALGOS
            and seed in SEEDS
            and int(epochs) == 5
            and int(rounds) == 10
            and status == "completed"
        ):
            checkpoints[(cfg, algo, int(seed))] = ckpt

    expected_keys = {
        (cfg, algo, seed)
        for cfg in CONFIGS
        for algo in ALGOS
        for seed in SEEDS
    }
    missing = sorted(expected_keys - set(checkpoints.keys()))
    if missing:
        all_ckpts = [str(p.parent.relative_to(base_dir)) for p in base_dir.rglob("final_model_state_dict.pt")]
        raise FileNotFoundError(
            f"Found {len(checkpoints)}/40 confirmatory checkpoints. Missing {len(missing)}: {missing[:8]}...\n"
            f"All checkpoint folders detected under {base_dir}: {all_ckpts[:15]}"
        )

    print(f"Located all 40 confirmatory checkpoints (sample dir: {next(iter(checkpoints.values())).parent.parent})")
    return checkpoints


class NDHSMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def load_checkpoint_weights(ckpt_path: Path, in_dim: int) -> NDHSMLP:
    model = NDHSMLP(in_dim)
    raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    tensors = list(raw_sd.values())
    expected_shapes = [
        (16, in_dim),
        (16,),
        (8, 16),
        (8,),
        (1, 8),
        (1,),
    ]
    actual_shapes = [tuple(t.shape) for t in tensors]
    if actual_shapes != expected_shapes:
        raise ValueError(
            f"Unexpected state_dict shapes in {ckpt_path}: {actual_shapes} vs {expected_shapes}"
        )
    target_keys = list(model.state_dict().keys())
    mapped_sd = dict(zip(target_keys, tensors))
    model.load_state_dict(mapped_sd)
    model.eval()
    return model


def load_npz_split(npz_map: dict[str, Path], config: str, split: str):
    path = npz_map[f"{config}_{split}.npz"]
    with np.load(path, allow_pickle=True) as d:
        X = np.asarray(d["X"], dtype=np.float32)
        y = np.asarray(d["y"], dtype=np.float32).reshape(-1).astype(np.int64)
        regions = np.asarray(d["v024"], dtype=np.int64).reshape(-1)
    return X, y, regions


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    balanced_acc = 0.5 * (sensitivity + specificity)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    auroc = roc_auc_score(y_true, probs) if len(np.unique(y_true)) == 2 else np.nan
    return {
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced_acc),
        "auroc": float(auroc),
        "macro_f1": float(macro_f1),
    }


# -------------------------------------------------------------------------
# 2. Evaluate All 40 Frozen Checkpoints Across Validation & Test Splits
# -------------------------------------------------------------------------
npz_files = find_npz_files(SCRIPT_DIR)
ckpt_map = find_confirmatory_checkpoints(SCRIPT_DIR)

records = []

for config, in_dim in CONFIGS.items():
    for split in ["validation", "test"]:
        X_np, y_np, reg_np = load_npz_split(npz_files, config, split)
        X_tensor = torch.from_numpy(X_np)

        for algo in ALGOS:
            for seed in SEEDS:
                model = load_checkpoint_weights(ckpt_map[(config, algo, seed)], in_dim)
                with torch.no_grad():
                    probs = torch.sigmoid(model(X_tensor)).numpy()

                # Pooled row
                pooled_m = compute_binary_metrics(y_np, probs, THRESHOLD)
                records.append({
                    "config": config,
                    "split": split,
                    "algorithm": algo,
                    "seed": seed,
                    "region_id": 0,
                    "region": "Pooled",
                    **pooled_m,
                })

                # Per-zone rows
                for reg_id, reg_name in REGIONS.items():
                    mask = reg_np == reg_id
                    reg_m = compute_binary_metrics(y_np[mask], probs[mask], THRESHOLD)
                    records.append({
                        "config": config,
                        "split": split,
                        "algorithm": algo,
                        "seed": seed,
                        "region_id": reg_id,
                        "region": reg_name,
                        **reg_m,
                    })

df_all = pd.DataFrame(records)
df_all.to_csv(OUT_DIR / "all_40_checkpoints_val_test_metrics.csv", index=False)

# -------------------------------------------------------------------------
# 3. PRIORITY 1: Table 5 Per-Zone Rows (Held-Out Test Split, Mean ± SD)
# -------------------------------------------------------------------------
test_regional = df_all[(df_all["split"] == "test") & (df_all["region_id"] > 0)].copy()

table5_summary = (
    test_regional
    .groupby(["config", "algorithm", "region_id", "region"], as_index=False)
    .agg(
        bal_acc_mean=("balanced_accuracy", "mean"),
        bal_acc_sd=("balanced_accuracy", lambda s: s.std(ddof=1)),
        sens_mean=("sensitivity", "mean"),
        sens_sd=("sensitivity", lambda s: s.std(ddof=1)),
        spec_mean=("specificity", "mean"),
        spec_sd=("specificity", lambda s: s.std(ddof=1)),
        auroc_mean=("auroc", "mean"),
        auroc_sd=("auroc", lambda s: s.std(ddof=1)),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", lambda s: s.std(ddof=1)),
    )
)
table5_summary.to_csv(OUT_DIR / "table5_federated_per_zone_test.csv", index=False)

print("\n=== PRIORITY 1: TABLE 5 FEDERATED PER-ZONE TEST METRICS ===")
for _, r in table5_summary.iterrows():
    print(
        f"{r['config']:8s} | {r['algorithm']:7s} | {r['region']:13s} | "
        f"BalAcc={r['bal_acc_mean']:.4f}±{r['bal_acc_sd']:.4f} | "
        f"Sens={r['sens_mean']:.4f}±{r['sens_sd']:.4f} | "
        f"Spec={r['spec_mean']:.4f}±{r['spec_sd']:.4f} | "
        f"AUROC={r['auroc_mean']:.4f}±{r['auroc_sd']:.4f}"
    )

# -------------------------------------------------------------------------
# 4. PRIORITY 2 & 3: Per-Seed Regional Dispersion & 0.70311 Precision Audit
# -------------------------------------------------------------------------
seed_disp = (
    df_all[df_all["region_id"] > 0]
    .groupby(["config", "split", "algorithm", "seed"], as_index=False)
    .agg(
        mean_regional_f1=("macro_f1", "mean"),
        sd_regional_f1=("macro_f1", lambda s: s.std(ddof=1)),
        worst_regional_f1=("macro_f1", "min"),
        best_regional_f1=("macro_f1", "max"),
    )
)
seed_disp["max_min_gap"] = seed_disp["best_regional_f1"] - seed_disp["worst_regional_f1"]

pooled_only = df_all[df_all["region_id"] == 0][
    ["config", "split", "algorithm", "seed", "macro_f1"]
].rename(columns={"macro_f1": "pooled_macro_f1"})

seed_table4 = seed_disp.merge(pooled_only, on=["config", "split", "algorithm", "seed"])
seed_table4.to_csv(OUT_DIR / "per_seed_table4_federated_metrics.csv", index=False)

exp_fp_test = seed_table4[
    (seed_table4["config"] == "expanded")
    & (seed_table4["split"] == "test")
    & (seed_table4["algorithm"] == "fedprox")
]
print("\n=== PRIORITY 2: AUDIT OF EXPANDED FEDPROX MEAN REGIONAL MACRO-F1 ===")
print(f"Exact 10-seed mean: {exp_fp_test['mean_regional_f1'].mean():.10f}")
print(f"Exact 10-seed SD  : {exp_fp_test['mean_regional_f1'].std(ddof=1):.10f}")
print("Per-seed values   :", [round(x, 6) for x in exp_fp_test["mean_regional_f1"]])

print("\n=== PRIORITY 3: MEASURED TABLE 4 FEDERATED ROWS (TEST SPLIT, MEAN ± SD) ===")
test_t4_summary = (
    seed_table4[seed_table4["split"] == "test"]
    .groupby(["config", "algorithm"], as_index=False)
    .agg(
        pooled_f1_mean=("pooled_macro_f1", "mean"),
        pooled_f1_sd=("pooled_macro_f1", lambda s: s.std(ddof=1)),
        reg_mean_mean=("mean_regional_f1", "mean"),
        reg_mean_sd=("mean_regional_f1", lambda s: s.std(ddof=1)),
        reg_sd_mean=("sd_regional_f1", "mean"),
        reg_sd_sd=("sd_regional_f1", lambda s: s.std(ddof=1)),
        worst_mean=("worst_regional_f1", "mean"),
        worst_sd=("worst_regional_f1", lambda s: s.std(ddof=1)),
        gap_mean=("max_min_gap", "mean"),
        gap_sd=("max_min_gap", lambda s: s.std(ddof=1)),
    )
)
for _, r in test_t4_summary.iterrows():
    print(
        f"{r['config']:8s} | {r['algorithm']:7s} | "
        f"Pooled={r['pooled_f1_mean']:.4f}±{r['pooled_f1_sd']:.4f} | "
        f"RegMean={r['reg_mean_mean']:.5f}±{r['reg_mean_sd']:.4f} | "
        f"RegSD={r['reg_sd_mean']:.4f}±{r['reg_sd_sd']:.4f} | "
        f"Worst={r['worst_mean']:.4f}±{r['worst_sd']:.4f} | "
        f"Gap={r['gap_mean']:.4f}±{r['gap_sd']:.4f}"
    )

# -------------------------------------------------------------------------
# 5. PRIORITY 5: Paired Tests Across Seeds (Baseline vs. Expanded on Val & Test)
# -------------------------------------------------------------------------
print("\n=== PRIORITY 5: PAIRED SEED TESTS FOR DISPERSION WIDENING (BASELINE -> EXPANDED) ===")
for split in ["validation", "test"]:
    for algo in ALGOS:
        sub = seed_table4[(seed_table4["split"] == split) & (seed_table4["algorithm"] == algo)]
        piv = sub.pivot(index="seed", columns="config", values="sd_regional_f1").loc[SEEDS]
        diff = piv["expanded"] - piv["baseline"]
        t_stat, p_val = stats.ttest_rel(piv["expanded"], piv["baseline"])
        w_stat, w_pval = stats.wilcoxon(piv["expanded"], piv["baseline"])
        print(
            f"{split:10s} | {algo:7s} | "
            f"Base SD={piv['baseline'].mean():.4f}±{piv['baseline'].std(ddof=1):.4f} -> "
            f"Exp SD={piv['expanded'].mean():.4f}±{piv['expanded'].std(ddof=1):.4f} | "
            f"Delta={diff.mean():+.4f} | paired t={t_stat:.3f} (p={p_val:.4f}), "
            f"Wilcoxon p={w_pval:.4f}"
        )