from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score

# Active project paths (explicitly excluding archive\implementation_versions)
ROOT = Path(r"C:\Users\usher\Documents\NDHS-Fl-Research")
META_PATH = ROOT / "data" / "processed" / "02_clean_datasets" / "survey_design_metadata.csv"
DATA_DIR = ROOT / "data" / "processed" / "model_inputs" / "05_preprocessed"
RUNS_DIR = (
    ROOT
    / "src"
    / "federated"
    / "09_flower_implementation_v1_2_1"
    / "outputs"
    / "confirmatory_v2_seeds_42_51"
)

SEEDS = list(range(42, 52))
ALGS = ("fedavg", "fedprox")
ZONES = {
    1: "North Central",
    2: "North East",
    3: "North West",
    4: "South East",
    5: "South South",
    6: "South West",
}
SE_ZONE_ID = 4


def verify_required_paths() -> None:
    missing = [p for p in (META_PATH, DATA_DIR, RUNS_DIR) if not p.exists()]
    if missing:
        msg = "\n  ".join(str(p) for p in missing)
        raise FileNotFoundError(f"Required path(s) not found:\n  {msg}")


def normalize_id(series_or_array) -> pd.Series:
    return (
        pd.Series(series_or_array)
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )


def load_npz(config: str, split: str):
    path = DATA_DIR / f"{config}_{split}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    with np.load(path, allow_pickle=True) as d:
        required = {"X", "y", "v024", "source_row_id"}
        found = set(d.files)
        if not required.issubset(found):
            raise KeyError(
                f"{path.name} missing keys {sorted(required - found)}; found {sorted(found)}"
            )
        X = np.asarray(d["X"], dtype=np.float32)
        y = np.asarray(d["y"], dtype=int).ravel()
        v024 = np.asarray(d["v024"], dtype=int).ravel()
        row_id = normalize_id(d["source_row_id"].ravel()).to_numpy()
    return X, y, v024, row_id


def load_metadata() -> pd.DataFrame:
    meta = pd.read_csv(META_PATH)
    cols = set(meta.columns)
    for req in ("source_row_id", "v021", "v022"):
        if req not in cols:
            raise KeyError(
                f"{META_PATH.name} missing column '{req}'; found {sorted(cols)}"
            )
    if "survey_weight" in cols:
        weight = pd.to_numeric(meta["survey_weight"], errors="raise")
    elif "v005" in cols:
        weight = pd.to_numeric(meta["v005"], errors="raise") / 1_000_000.0
    else:
        raise KeyError(
            f"{META_PATH.name} needs 'survey_weight' or 'v005'; found {sorted(cols)}"
        )
    out = pd.DataFrame(
        {
            "source_row_id": normalize_id(meta["source_row_id"]),
            "v021": meta["v021"],
            "v022": meta["v022"],
            "survey_weight": weight,
        }
    )
    if out["source_row_id"].duplicated().any():
        raise ValueError("Duplicate source_row_id values found in survey_design_metadata.csv")
    return out


def predict_probs(ckpt_path: Path, X: np.ndarray) -> np.ndarray:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]

    items = [(k, v) for k, v in state.items() if isinstance(v, torch.Tensor)]
    expected_shapes = [
        (16, X.shape[1]), (16,),
        (8, 16), (8,),
        (1, 8), (1,),
    ]
    actual_shapes = [tuple(t.shape) for _, t in items]
    if actual_shapes != expected_shapes:
        raise ValueError(
            f"Unexpected checkpoint layout in {ckpt_path}:\n"
            f"  keys={[k for k, _ in items]}\n"
            f"  actual_shapes={actual_shapes}\n"
            f"  expected_shapes={expected_shapes}"
        )

    (_, w1), (_, b1), (_, w2), (_, b2), (_, w3), (_, b3) = items
    x_t = torch.from_numpy(X).float()
    with torch.no_grad():
        h = torch.relu(F.linear(x_t, w1.float(), b1.float()))
        h = torch.relu(F.linear(h, w2.float(), b2.float()))
        logits = F.linear(h, w3.float(), b3.float()).squeeze(-1).numpy()
    return expit(logits)


def fit_intercept_shift(y: np.ndarray, p: np.ndarray, eps: float = 1e-6) -> float:
    """Calibration-in-the-large recalibration: logit(P(Y=1)) = a + logit(p)."""
    z = logit(np.clip(p, eps, 1.0 - eps))

    def nll(params):
        a = params[0]
        return float(np.sum(np.logaddexp(0.0, a + z) - y * (a + z)))

    res = minimize(nll, x0=[0.0], method="L-BFGS-B", bounds=[(-20.0, 20.0)])
    return float(res.x[0])


def best_ba_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.linspace(0.05, 0.95, 181)
    scores = [balanced_accuracy_score(y, (p >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(scores))])


def paired_t_summary(a: np.ndarray, b: np.ndarray) -> dict:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b
    n = diff.size
    mean_diff = float(diff.mean())
    sd_diff = float(diff.std(ddof=1))
    se_diff = sd_diff / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    p_val = float(stats.ttest_rel(a, b).pvalue)
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": mean_diff,
        "ci_low": mean_diff - t_crit * se_diff,
        "ci_high": mean_diff + t_crit * se_diff,
        "p_value": p_val,
    }


def regional_ba_sd(
    y: np.ndarray,
    preds: np.ndarray,
    zones: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> float:
    bas = []
    for zid in sorted(ZONES):
        m = zones == zid
        w = None if sample_weight is None else sample_weight[m]
        bas.append(balanced_accuracy_score(y[m], preds[m], sample_weight=w))
    return float(np.std(bas, ddof=0))


def stratified_psu_bootstrap_diff(
    df: pd.DataFrame,
    val_a: np.ndarray,
    val_b: np.ndarray,
    subset_mask: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> tuple[float, float, float, int]:
    """Stratified PSU (v021 inside v022) bootstrap for mean(val_a - val_b) on subset_mask."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(val_a, dtype=float) - np.asarray(val_b, dtype=float)
    mask = np.asarray(subset_mask, dtype=bool)
    pos = np.arange(len(df))

    strata_clusters = []
    for _, sdf in df.assign(_pos=pos).groupby("v022", sort=False):
        clusters = [grp["_pos"].to_numpy() for _, grp in sdf.groupby("v021", sort=False)]
        strata_clusters.append(clusters)

    boot_stats = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        picked = []
        for clusters in strata_clusters:
            choices = rng.integers(0, len(clusters), size=len(clusters))
            picked.extend(clusters[i] for i in choices)
        idx = np.concatenate(picked)
        sub = idx[mask[idx]]
        boot_stats[b] = np.nan if sub.size == 0 else diff[sub].mean()

    valid = boot_stats[~np.isnan(boot_stats)]
    return (
        float(valid.mean()),
        float(np.percentile(valid, 2.5)),
        float(np.percentile(valid, 97.5)),
        int(n_boot - valid.size),
    )


def main() -> None:
    verify_required_paths()
    print(f"META_PATH: {META_PATH}")
    print(f"DATA_DIR:  {DATA_DIR}")
    print(f"RUNS_DIR:  {RUNS_DIR}\n")

    meta = load_metadata()
    X_val, y_val, z_val, id_val = load_npz("expanded", "validation")
    X_tst, y_tst, z_tst, id_tst = load_npz("expanded", "test")

    val_meta = pd.DataFrame(
        {"source_row_id": id_val, "y": y_val, "zone": z_val}
    ).merge(meta, on="source_row_id", how="left", validate="one_to_one")
    tst_meta = pd.DataFrame(
        {"source_row_id": id_tst, "y": y_tst, "zone": z_tst}
    ).merge(meta, on="source_row_id", how="left", validate="one_to_one")

    if val_meta[["v021", "v022", "survey_weight"]].isna().any().any():
        raise ValueError("Missing survey metadata after merging validation source_row_id")
    if tst_meta[["v021", "v022", "survey_weight"]].isna().any().any():
        raise ValueError("Missing survey metadata after merging test source_row_id")

    unique_zones = sorted(set(np.unique(z_val)).union(np.unique(z_tst)))
    if unique_zones != sorted(ZONES):
        raise ValueError(f"Unexpected v024 zone codes {unique_zones}; expected {sorted(ZONES)}")

    print("=== Observed Zone Counts & Prevalence (verify v024 mapping) ===")
    for zid, zname in ZONES.items():
        mv, mt = z_val == zid, z_tst == zid
        print(
            f"  {zid} {zname:<14} | Val n={mv.sum():4d} (home={(y_val[mv]==0).sum():4d}, prev={y_val[mv].mean():.3f})"
            f" | Test n={mt.sum():4d} (home={(y_tst[mt]==0).sum():4d}, prev={y_tst[mt].mean():.3f})"
        )

    # Track per-woman mean home-detection indicators across seeds in SE test for PSU bootstrap
    se_mask_tst = z_tst == SE_ZONE_ID
    se_df = tst_meta.loc[se_mask_tst].copy().reset_index(drop=True)
    se_home_mask = se_df["y"].to_numpy() == 0
    se_hits = {
        alg: {
            pol: np.zeros(int(se_mask_tst.sum()), dtype=float)
            for pol in ("t05", "tzone", "recal_05")
        }
        for alg in ALGS
    }

    rows = []
    for seed in SEEDS:
        for alg in ALGS:
            ckpt = RUNS_DIR / f"expanded_{alg}_e5_r10_s{seed}" / "final_model_state_dict.pt"
            pv = predict_probs(ckpt, X_val)
            pt = predict_probs(ckpt, X_tst)

            t_glob = best_ba_threshold(y_val, pv)

            for zid, zname in ZONES.items():
                mv, mt = z_val == zid, z_tst == zid
                yv, yt = y_val[mv], y_tst[mt]
                pv_z, pt_z = pv[mv], pt[mt]

                t_zone = best_ba_threshold(yv, pv_z)
                a_zone = fit_intercept_shift(yv, pv_z)
                pt_recal = expit(logit(np.clip(pt_z, 1e-6, 1.0 - 1e-6)) + a_zone)

                pred_t05 = (pt_z >= 0.5).astype(int)
                pred_tglob = (pt_z >= t_glob).astype(int)
                pred_tzone = (pt_z >= t_zone).astype(int)
                pred_recal = (pt_recal >= 0.5).astype(int)

                if zid == SE_ZONE_ID:
                    se_hits[alg]["t05"] += (pred_t05 == 0).astype(float) / len(SEEDS)
                    se_hits[alg]["tzone"] += (pred_tzone == 0).astype(float) / len(SEEDS)
                    se_hits[alg]["recal_05"] += (pred_recal == 0).astype(float) / len(SEEDS)

                home_t = yt == 0
                rows.append(
                    {
                        "seed": seed,
                        "alg": alg,
                        "zone_id": zid,
                        "zone": zname,
                        "n_test": int(mt.sum()),
                        "n_home_test": int(home_t.sum()),
                        "obs_prev_val": float(yv.mean()),
                        "mean_prob_val": float(pv_z.mean()),
                        "cal_gap_val": float(pv_z.mean() - yv.mean()),
                        "obs_prev_test": float(yt.mean()),
                        "mean_prob_test": float(pt_z.mean()),
                        "cal_gap_test": float(pt_z.mean() - yt.mean()),
                        "brier_raw_test": float(brier_score_loss(yt, pt_z)),
                        "brier_recal_test": float(brier_score_loss(yt, pt_recal)),
                        "auroc_test": float(roc_auc_score(yt, pt_z)),
                        "t_glob": t_glob,
                        "t_zone": t_zone,
                        "intercept_shift": a_zone,
                        "ba_t05": float(balanced_accuracy_score(yt, pred_t05)),
                        "ba_tglob": float(balanced_accuracy_score(yt, pred_tglob)),
                        "ba_tzone": float(balanced_accuracy_score(yt, pred_tzone)),
                        "ba_recal_05": float(balanced_accuracy_score(yt, pred_recal)),
                        "spec_home_t05": float(np.mean(pred_t05[home_t] == 0)),
                        "spec_home_tzone": float(np.mean(pred_tzone[home_t] == 0)),
                        "spec_home_recal_05": float(np.mean(pred_recal[home_t] == 0)),
                    }
                )

    res = pd.DataFrame(rows)
    out_raw = ROOT / "revision_calibration_threshold_summary.csv"
    res.to_csv(out_raw, index=False)

    zone_cols = [
        "obs_prev_test",
        "mean_prob_test",
        "cal_gap_test",
        "brier_raw_test",
        "brier_recal_test",
        "auroc_test",
        "t_zone",
        "intercept_shift",
        "ba_t05",
        "ba_tglob",
        "ba_tzone",
        "ba_recal_05",
        "spec_home_t05",
        "spec_home_tzone",
        "spec_home_recal_05",
    ]
    zone_means = res.groupby(["alg", "zone"])[zone_cols].mean().round(3)
    out_zone = ROOT / "revision_calibration_threshold_zone_means.csv"
    zone_means.to_csv(out_zone)

    print("\n=== Test Per-Zone Calibration & Threshold Means (Expanded, 10 Seeds) ===")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(zone_means)

    # Seed-level regional robustness across policies (directly answers C.1)
    pol_rows = []
    for (seed, alg), grp in res.groupby(["seed", "alg"]):
        for pol in ("t05", "tglob", "tzone", "recal_05"):
            bas = grp[f"ba_{pol}"].to_numpy()
            pol_rows.append(
                {
                    "seed": seed,
                    "alg": alg,
                    "policy": pol,
                    "reg_ba_sd": float(np.std(bas, ddof=0)),
                    "worst_ba": float(bas.min()),
                    "reg_ba_range": float(bas.max() - bas.min()),
                }
            )
    pol_df = pd.DataFrame(pol_rows)
    out_pol = ROOT / "revision_regional_robustness_by_policy.csv"
    pol_df.to_csv(out_pol, index=False)

    print("\n=== Test Regional Robustness by Policy: Paired FedProx - FedAvg (10 Seeds) ===")
    for pol in ("t05", "tglob", "tzone", "recal_05"):
        sub = pol_df[pol_df["policy"] == pol]
        pa = sub[sub["alg"] == "fedavg"].sort_values("seed")
        pp = sub[sub["alg"] == "fedprox"].sort_values("seed")
        print(f"  Policy: {pol}")
        for metric in ("reg_ba_sd", "worst_ba", "reg_ba_range"):
            s = paired_t_summary(pp[metric].to_numpy(), pa[metric].to_numpy())
            print(
                f"    {metric:<12} | FedAvg={s['mean_b']:.4f} FedProx={s['mean_a']:.4f} "
                f"| diff={s['mean_diff']:+.4f} [{s['ci_low']:+.4f}, {s['ci_high']:+.4f}] p={s['p_value']:.4g}"
            )

    print("\n=== Stratified PSU Cluster Bootstrap (2,000 resamples): SE Test Home Specificity ===")
    for pol in ("t05", "tzone", "recal_05"):
        pt_est = float(se_hits["fedprox"][pol][se_home_mask].mean() - se_hits["fedavg"][pol][se_home_mask].mean())
        b_mean, b_lo, b_hi, n_drop = stratified_psu_bootstrap_diff(
            se_df, se_hits["fedprox"][pol], se_hits["fedavg"][pol], se_home_mask, n_boot=2000, seed=2026
        )
        drop_note = f" (dropped {n_drop} NaN)" if n_drop else ""
        print(
            f"  {pol:<8} | obs seed-mean diff={pt_est:+.4f} | boot mean={b_mean:+.4f} "
            f"95% CI [{b_lo:+.4f}, {b_hi:+.4f}]{drop_note}"
        )

    # C.3: Paired test of Expanded vs Baseline FedAvg regional BA SD across all 4 evaluations
    base_val_path = DATA_DIR / "baseline_validation.npz"
    base_tst_path = DATA_DIR / "baseline_test.npz"
    if base_val_path.exists() and base_tst_path.exists():
        print("\n=== C.3: Paired FedAvg Regional BA SD (Expanded - Baseline, 10 Seeds) ===")
        Xb_val, yb_val, zb_val, idb_val = load_npz("baseline", "validation")
        Xb_tst, yb_tst, zb_tst, idb_tst = load_npz("baseline", "test")

        # Verify row alignment with expanded splits so DHS weights match
        assert np.array_equal(id_val, idb_val), "Validation source_row_id order mismatch"
        assert np.array_equal(id_tst, idb_tst), "Test source_row_id order mismatch"

        w_val = val_meta["survey_weight"].to_numpy(dtype=float)
        w_tst = tst_meta["survey_weight"].to_numpy(dtype=float)

        sds = {k: [] for k in ("val_unw", "tst_unw", "val_wtd", "tst_wtd")}
        sds_b = {k: [] for k in ("val_unw", "tst_unw", "val_wtd", "tst_wtd")}
        for seed in SEEDS:
            ckpt_e = RUNS_DIR / f"expanded_fedavg_e5_r10_s{seed}" / "final_model_state_dict.pt"
            ckpt_b = RUNS_DIR / f"baseline_fedavg_e5_r10_s{seed}" / "final_model_state_dict.pt"
            pe_v = (predict_probs(ckpt_e, X_val) >= 0.5).astype(int)
            pe_t = (predict_probs(ckpt_e, X_tst) >= 0.5).astype(int)
            pb_v = (predict_probs(ckpt_b, Xb_val) >= 0.5).astype(int)
            pb_t = (predict_probs(ckpt_b, Xb_tst) >= 0.5).astype(int)

            sds["val_unw"].append(regional_ba_sd(y_val, pe_v, z_val))
            sds["tst_unw"].append(regional_ba_sd(y_tst, pe_t, z_tst))
            sds["val_wtd"].append(regional_ba_sd(y_val, pe_v, z_val, w_val))
            sds["tst_wtd"].append(regional_ba_sd(y_tst, pe_t, z_tst, w_tst))

            sds_b["val_unw"].append(regional_ba_sd(yb_val, pb_v, zb_val))
            sds_b["tst_unw"].append(regional_ba_sd(yb_tst, pb_t, zb_tst))
            sds_b["val_wtd"].append(regional_ba_sd(yb_val, pb_v, zb_val, w_val))
            sds_b["tst_wtd"].append(regional_ba_sd(yb_tst, pb_t, zb_tst, w_tst))

        for key, label in (
            ("val_unw", "Validation, unweighted"),
            ("tst_unw", "Test, unweighted      "),
            ("val_wtd", "Validation, weighted  "),
            ("tst_wtd", "Test, weighted        "),
        ):
            s = paired_t_summary(sds[key], sds_b[key])
            print(
                f"  {label} | Base={s['mean_b']:.4f} Exp={s['mean_a']:.4f} "
                f"| diff={s['mean_diff']:+.4f} [{s['ci_low']:+.4f}, {s['ci_high']:+.4f}] p={s['p_value']:.4g}"
            )
    else:
        print("\n[Note] Skipped C.3 (baseline_validation.npz / baseline_test.npz not found in DATA_DIR).")

    print(
        f"\nSaved aggregate CSVs:\n  {out_raw}\n  {out_zone}\n  {out_pol}"
    )


if __name__ == "__main__":
    main()
