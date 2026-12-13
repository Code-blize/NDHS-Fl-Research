import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

ROOT = Path(r"C:\Users\usher\Documents\NDHS-Fl-Research")
BENCH_SCRIPTS = ROOT / "scripts" / "experiments" / "benchmarks"
BENCH_VAL_DIR = ROOT / "experiments" / "benchmarks" / "phase7_2_seeds_42_51"
NPZ_DIR = ROOT / "data" / "processed" / "model_inputs" / "05_preprocessed"
OUT_DIR = ROOT / "revision_audit_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Index all .py directories (non-archive first, archive second) so moved imports resolve automatically
SKIP = {".git", "__pycache__", ".venv", "venv", "node_modules"}
py_dirs = sorted(
    {p.parent for p in ROOT.rglob("*.py") if not any(part in SKIP for part in p.parts)},
    key=lambda d: ("archive" in d.parts, str(d)),
)
sys.path.insert(0, str(BENCH_SCRIPTS))
for d in py_dirs:
    if str(d) not in sys.path:
        sys.path.append(str(d))

import phase7_1_baseline_benchmarks as bench  # noqa: E402
import canonical_federated_implementation_v1_1 as canonical  # noqa: E402


# Point partition loader directly to NPZ_DIR so moved relative paths cannot fail
def _load_partition_direct(cfg: str, split: str):
    d = np.load(NPZ_DIR / f"{cfg}_{split}.npz", allow_pickle=True)
    return d["X"], d["y"], d["v024"], d["source_row_id"]


canonical.load_partition = _load_partition_direct

CONFIGS = ("baseline", "expanded")
SEEDS = list(range(42, 52))
REGIONS = {
    1: "North Central",
    2: "North East",
    3: "North West",
    4: "South East",
    5: "South South",
    6: "South West",
}


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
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


def eval_predictions(
    rows: list,
    config: str,
    split: str,
    model_name: str,
    seed: int,
    y_true: np.ndarray,
    probs: np.ndarray,
    reg_ids: np.ndarray,
) -> None:
    rows.append({
        "config": config, "split": split, "algorithm": model_name, "seed": seed,
        "region_id": 0, "region": "Pooled", **compute_metrics(y_true, probs),
    })
    for rid, rname in REGIONS.items():
        m = reg_ids == rid
        rows.append({
            "config": config, "split": split, "algorithm": model_name, "seed": seed,
            "region_id": rid, "region": rname, **compute_metrics(y_true[m], probs[m]),
        })


# -------------------------------------------------------------------------
# 1. Verify exact reproduction on Validation, then compute Held-Out Test
# -------------------------------------------------------------------------
bench_rows = []
for cfg in CONFIGS:
    X_train, y_train, train_reg, _ = canonical.load_partition(cfg, "train")
    X_val, y_val, val_reg, _ = canonical.load_partition(cfg, "validation")
    X_test, y_test, test_reg, _ = canonical.load_partition(cfg, "test")

    X_val = np.asarray(X_val, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.float32).reshape(-1).astype(np.int64)
    val_reg = np.asarray(val_reg, dtype=np.int64).reshape(-1)

    X_test = np.asarray(X_test, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=np.float32).reshape(-1).astype(np.int64)
    test_reg = np.asarray(test_reg, dtype=np.int64).reshape(-1)

    for seed in SEEDS:
        # A. Centralized Logistic Regression
        lr = LogisticRegression(max_iter=2000, random_state=seed, solver="lbfgs")
        lr.fit(X_train, y_train.astype(int))
        eval_predictions(bench_rows, cfg, "validation", "centralized_lr", seed, y_val, lr.predict_proba(X_val)[:, 1], val_reg)
        eval_predictions(bench_rows, cfg, "test", "centralized_lr", seed, y_test, lr.predict_proba(X_test)[:, 1], test_reg)

        # B. Centralized MLP
        c_mlp = bench.train_mlp(X_train, y_train, seed=seed)
        eval_predictions(bench_rows, cfg, "validation", "centralized_mlp", seed, y_val, bench.mlp_predict_proba(c_mlp, X_val), val_reg)
        eval_predictions(bench_rows, cfg, "test", "centralized_mlp", seed, y_test, bench.mlp_predict_proba(c_mlp, X_test), test_reg)

        # C. Local-Only MLP (trained independently per geopolitical zone)
        for rid, rname in REGIONS.items():
            tr_m = train_reg == rid
            va_m = val_reg == rid
            te_m = test_reg == rid
            l_mlp = bench.train_mlp(X_train[tr_m], y_train[tr_m], seed=seed + rid)
            bench_rows.append({
                "config": cfg, "split": "validation", "algorithm": "local_only_mlp", "seed": seed,
                "region_id": rid, "region": rname, **compute_metrics(y_val[va_m], bench.mlp_predict_proba(l_mlp, X_val[va_m])),
            })
            bench_rows.append({
                "config": cfg, "split": "test", "algorithm": "local_only_mlp", "seed": seed,
                "region_id": rid, "region": rname, **compute_metrics(y_test[te_m], bench.mlp_predict_proba(l_mlp, X_test[te_m])),
            })

df_bench = pd.DataFrame(bench_rows)

# Cross-check against saved validation_metrics_seed42..51.csv
saved_val = pd.concat(
    [pd.read_csv(BENCH_VAL_DIR / f"validation_metrics_seed{s}.csv") for s in SEEDS],
    ignore_index=True,
)
saved_val["algorithm"] = saved_val["model"].replace({"centralized_logistic_regression": "centralized_lr"})
saved_val["region_id"] = saved_val["region_id"].fillna(0).astype(int)
chk = df_bench[df_bench["split"] == "validation"].merge(
    saved_val,
    left_on=["config", "algorithm", "seed", "region_id"],
    right_on=["configuration", "algorithm", "seed", "region_id"],
    suffixes=("_recomputed", "_saved"),
)
max_err = np.max(np.abs(chk["macro_f1_recomputed"] - chk["macro_f1_saved"]))
print(f"=== 1. BENCHMARK REPRODUCTION CHECK (400 VAL RECORDS): MAX DIFF = {max_err:.2e} ===")

# -------------------------------------------------------------------------
# 2. Combine Benchmarks + 40 Confirmatory Federated Models
# -------------------------------------------------------------------------
df_fl = pd.read_csv(OUT_DIR / "confirmatory_40_val_test_exact.csv")
df_all = pd.concat([df_bench, df_fl], ignore_index=True)
df_all.to_csv(OUT_DIR / "unified_all_paradigms_val_test.csv", index=False)

ALGO_ORDER = ["centralized_lr", "centralized_mlp", "local_only_mlp", "fedavg", "fedprox"]

# -------------------------------------------------------------------------
# 3. Unified Table 4 (Validation & Held-Out Test Across All 5 Paradigms)
# -------------------------------------------------------------------------
print("\n=== 2. UNIFIED TABLE 4: ALL PARADIGMS (VALIDATION & TEST) ===")
per_seed_all = {}
for split in ["validation", "test"]:
    reg_sub = df_all[(df_all["split"] == split) & (df_all["region_id"] > 0)]
    pool_sub = df_all[(df_all["split"] == split) & (df_all["region_id"] == 0)][
        ["config", "algorithm", "seed", "macro_f1", "balanced_accuracy"]
    ].rename(columns={"macro_f1": "pooled_f1", "balanced_accuracy": "pooled_ba"})

    ps = (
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
        .merge(pool_sub, on=["config", "algorithm", "seed"], how="left")
    )
    ps.to_csv(OUT_DIR / f"unified_table4_per_seed_{split}.csv", index=False)
    per_seed_all[split] = ps

    print(f"\n--- SPLIT: {split.upper()} ---")
    for cfg in CONFIGS:
        for algo in ALGO_ORDER:
            g = ps[(ps["config"] == cfg) & (ps["algorithm"] == algo)]
            pool_str = (
                f"{g['pooled_f1'].mean():.4f}±{g['pooled_f1'].std(ddof=1):.4f}"
                if g["pooled_f1"].notna().all()
                else "     N/A     "
            )
            print(
                f"{cfg:8s} | {algo:15s} | PooledF1={pool_str} | "
                f"RegMeanF1={g['reg_f1_mean'].mean():.4f}±{g['reg_f1_mean'].std(ddof=1):.4f} | "
                f"SD(ddof0)={g['reg_f1_sd_ddof0'].mean():.4f}±{g['reg_f1_sd_ddof0'].std(ddof=1):.4f} | "
                f"SD(ddof1)={g['reg_f1_sd_ddof1'].mean():.4f}±{g['reg_f1_sd_ddof1'].std(ddof=1):.4f} | "
                f"WorstF1={g['worst_f1'].mean():.4f}±{g['worst_f1'].std(ddof=1):.4f} | "
                f"GapF1={g['gap_f1'].mean():.4f}±{g['gap_f1'].std(ddof=1):.4f}"
            )

# -------------------------------------------------------------------------
# 4. Unified Table 5 (Held-Out Test Per-Zone Metrics for Centralized & Local-Only)
# -------------------------------------------------------------------------
t5_bench = (
    df_bench[(df_bench["split"] == "test") & (df_bench["region_id"] > 0)]
    .groupby(["config", "algorithm", "region_id", "region"], as_index=False)
    .agg(
        bal_acc_m=("balanced_accuracy", "mean"), bal_acc_s=("balanced_accuracy", lambda s: s.std(ddof=1)),
        sens_m=("sensitivity", "mean"), sens_s=("sensitivity", lambda s: s.std(ddof=1)),
        spec_m=("specificity", "mean"), spec_s=("specificity", lambda s: s.std(ddof=1)),
        auroc_m=("auroc", "mean"), auroc_s=("auroc", lambda s: s.std(ddof=1)),
        f1_m=("macro_f1", "mean"), f1_s=("macro_f1", lambda s: s.std(ddof=1)),
    )
)
t5_bench.to_csv(OUT_DIR / "table5_centralized_and_local_only_test.csv", index=False)

print("\n=== 3. TABLE 5: CENTRALIZED & LOCAL-ONLY PER-ZONE TEST METRICS ===")
for cfg in CONFIGS:
    for algo in ["centralized_lr", "centralized_mlp", "local_only_mlp"]:
        sub = t5_bench[(t5_bench["config"] == cfg) & (t5_bench["algorithm"] == algo)]
        for _, r in sub.iterrows():
            print(
                f"{r['config']:8s} | {r['algorithm']:15s} | {r['region']:13s} | "
                f"BalAcc={r['bal_acc_m']:.4f}±{r['bal_acc_s']:.4f} | "
                f"Sens={r['sens_m']:.4f}±{r['sens_s']:.4f} | "
                f"Spec={r['spec_m']:.4f}±{r['spec_s']:.4f} | "
                f"AUROC={r['auroc_m']:.4f}±{r['auroc_s']:.4f} | "
                f"MacroF1={r['f1_m']:.4f}±{r['f1_s']:.4f}"
            )

# -------------------------------------------------------------------------
# 5. Paired Seed-Level Comparisons (Held-Out Test)
# -------------------------------------------------------------------------
print("\n=== 4. PAIRED SEED-LEVEL TESTS ON HELD-OUT TEST (N=10 SEEDS) ===")
ps_test = per_seed_all["test"]

print("\n[A] Regional Dispersion Shift (Baseline -> Expanded, ddof=0):")
for algo in ALGO_ORDER:
    piv = ps_test[ps_test["algorithm"] == algo].pivot(index="seed", columns="config", values="reg_f1_sd_ddof0").loc[SEEDS]
    diff = piv["expanded"] - piv["baseline"]
    t_s, p_t = stats.ttest_rel(piv["expanded"], piv["baseline"])
    _, p_w = stats.wilcoxon(piv["expanded"], piv["baseline"])
    print(
        f"  {algo:15s}: {piv['baseline'].mean():.4f} -> {piv['expanded'].mean():.4f} "
        f"(delta={diff.mean():+.4f}, t={t_s:.3f}, p={p_t:.4f}, Wilcoxon p={p_w:.4f})"
    )

print("\n[B] Pairwise Comparisons vs FedProx on Held-Out Test:")
pairs = [
    ("fedprox", "centralized_mlp", ["pooled_f1", "reg_f1_mean", "reg_f1_sd_ddof0", "worst_f1"]),
    ("fedprox", "local_only_mlp", ["reg_f1_mean", "reg_f1_sd_ddof0", "worst_f1"]),
    ("fedprox", "fedavg", ["pooled_f1", "reg_f1_mean", "reg_f1_sd_ddof0", "worst_f1"]),
]
for cfg in CONFIGS:
    print(f"  -- Feature Config: {cfg.upper()} --")
    for a1, a2, metrics in pairs:
        for m in metrics:
            v1 = ps_test[(ps_test["config"] == cfg) & (ps_test["algorithm"] == a1)].set_index("seed").loc[SEEDS, m]
            v2 = ps_test[(ps_test["config"] == cfg) & (ps_test["algorithm"] == a2)].set_index("seed").loc[SEEDS, m]
            d = v1 - v2
            t_s, p_t = stats.ttest_rel(v1, v2)
            _, p_w = stats.wilcoxon(v1, v2)
            print(
                f"    {a1} - {a2:15s} | {m:15s}: delta={d.mean():+.4f}±{d.std(ddof=1):.4f} "
                f"(t={t_s:.3f}, p={p_t:.4f}, Wilcoxon p={p_w:.4f})"
            )