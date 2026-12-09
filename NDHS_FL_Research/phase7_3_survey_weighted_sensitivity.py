import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(".")


def find_file(exact_name: str, fallback_glob: str | None = None) -> Path | None:
    exact = sorted(ROOT.rglob(exact_name))
    if exact:
        return exact[0]
    if fallback_glob:
        fb = sorted(ROOT.rglob(fallback_glob))
        if fb:
            return fb[0]
    return None


def build_mlp_from_state_dict(state_dict: dict) -> tuple[nn.Module, int]:
    """Reconstructs input -> 16 -> 8 -> 1 ReLU MLP regardless of layer attribute names."""
    weight_keys = [k for k, v in state_dict.items() if k.endswith("weight") and v.ndim == 2]
    bias_keys = [k for k, v in state_dict.items() if k.endswith("bias") and v.ndim == 1]
    in_dim = state_dict[weight_keys[0]].shape[1]

    model = nn.Sequential(
        nn.Linear(in_dim, 16),
        nn.ReLU(),
        nn.Linear(16, 8),
        nn.ReLU(),
        nn.Linear(8, 1),
    )
    linear_layers = [m for m in model if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for layer, wk, bk in zip(linear_layers, weight_keys, bias_keys):
            layer.weight.copy_(state_dict[wk])
            layer.bias.copy_(state_dict[bk])
    model.eval()
    return model, in_dim


def parse_run_metadata(ckpt_path: Path, in_dim: int) -> dict:
    """Extracts algorithm and seed from path or sibling JSON manifest; infers feature set from input dim."""
    feature_set = "baseline" if in_dim == 15 else ("expanded" if in_dim == 51 else f"dim_{in_dim}")
    search_blob = str(ckpt_path).lower()

    for jf in sorted(ckpt_path.parent.glob("*.json")):
        try:
            search_blob += " " + jf.read_text(encoding="utf-8", errors="ignore").lower()
        except Exception:
            pass

    if "fedprox" in search_blob:
        algorithm = "FedProx"
    elif "fedavg" in search_blob:
        algorithm = "FedAvg"
    else:
        raise ValueError(f"Cannot infer algorithm for checkpoint: {ckpt_path}")

    seed_match = re.search(r'"seed"\s*:\s*(\d+)', search_blob) or re.search(r"seed[_-]?(\d+)", search_blob)
    if not seed_match:
        raise ValueError(f"Cannot infer seed for checkpoint: {ckpt_path}")
    seed = int(seed_match.group(1))
    return {"feature_set": feature_set, "algorithm": algorithm, "seed": seed}


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, weights: np.ndarray | None = None) -> dict:
    y_pred = (y_prob >= 0.5).astype(int)
    pos_mask = y_true == 1
    neg_mask = y_true == 0

    if weights is None:
        acc = accuracy_score(y_true, y_pred)
        sens = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        spec = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
        ba = balanced_accuracy_score(y_true, y_pred)
        mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        auroc = roc_auc_score(y_true, y_prob)
        auprc = average_precision_score(y_true, y_prob)
        brier = brier_score_loss(y_true, y_prob)
    else:
        acc = accuracy_score(y_true, y_pred, sample_weight=weights)
        sens = np.average(y_pred[pos_mask] == 1, weights=weights[pos_mask])
        spec = np.average(y_pred[neg_mask] == 0, weights=weights[neg_mask])
        ba = 0.5 * (sens + spec)
        mf1 = f1_score(y_true, y_pred, average="macro", sample_weight=weights, zero_division=0)
        auroc = roc_auc_score(y_true, y_prob, sample_weight=weights)
        auprc = average_precision_score(y_true, y_prob, sample_weight=weights)
        brier = brier_score_loss(y_true, y_prob, sample_weight=weights)

    return {
        "accuracy": acc,
        "sensitivity": sens,
        "specificity": spec,
        "balanced_accuracy": ba,
        "macro_f1": mf1,
        "auroc": auroc,
        "auprc": auprc,
        "brier": brier,
    }


def evaluate_split(split_name: str, npz_map: dict, ckpt_paths: list[Path], meta_df: pd.DataFrame) -> pd.DataFrame:
    loaded_data = {}
    for fset, p in npz_map.items():
        if p is None or not p.exists():
            print(f"Skipping {split_name} ({fset}): NPZ file not found.")
            return pd.DataFrame()
        arr = np.load(p, allow_pickle=True)
        df_ids = pd.DataFrame({
            "source_row_id": arr["source_row_id"].astype(int),
            "v024_npz": arr["v024"].astype(int),
        })
        merged = df_ids.merge(meta_df, on="source_row_id", how="left")
        assert len(merged) == len(df_ids), f"Row mismatch on {split_name} {fset}"
        assert merged["survey_weight"].notna().all(), f"Missing survey weights on {split_name} {fset}"
        assert (merged["v024_npz"] == merged["v024"]).all(), f"Region mismatch on {split_name} {fset}"

        loaded_data[fset] = {
            "X": torch.tensor(arr["X"], dtype=torch.float32),
            "y": arr["y"].astype(int),
            "v024": merged["v024"].to_numpy(),
            "v021": merged["v021"].to_numpy(),
            "v022": merged["v022"].to_numpy(),
            "w": merged["survey_weight"].to_numpy(),
        }

    rows = []
    for ckpt in ckpt_paths:
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        model, in_dim = build_mlp_from_state_dict(sd)
        info = parse_run_metadata(ckpt, in_dim)
        d = loaded_data[info["feature_set"]]

        with torch.no_grad():
            probs = torch.sigmoid(model(d["X"]).squeeze(-1)).numpy()

        for scheme, w_vec in [("Unweighted", None), ("SurveyWeighted", d["w"])]:
            pooled = compute_metrics(d["y"], probs, w_vec)
            reg_bas, reg_mf1s = [], []
            for zone in sorted(np.unique(d["v024"])):
                mask = d["v024"] == zone
                rm = compute_metrics(d["y"][mask], probs[mask], None if w_vec is None else w_vec[mask])
                reg_bas.append(rm["balanced_accuracy"])
                reg_mf1s.append(rm["macro_f1"])

            rows.append({
                "split": split_name,
                "weighting": scheme,
                **info,
                **pooled,
                "regional_ba_sd": float(np.std(reg_bas, ddof=0)),
                "worst_region_ba": float(np.min(reg_bas)),
                "regional_ba_range": float(np.max(reg_bas) - np.min(reg_bas)),
                "mean_regional_macro_f1": float(np.mean(reg_mf1s)),
            })
    return pd.DataFrame(rows)


def paired_summary(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "accuracy", "balanced_accuracy", "macro_f1", "auroc", "auprc", "brier",
        "regional_ba_sd", "worst_region_ba", "regional_ba_range", "mean_regional_macro_f1",
    ]
    out = []
    for (split, weighting, fset), grp in df.groupby(["split", "weighting", "feature_set"]):
        piv = grp.pivot(index="seed", columns="algorithm", values=metrics)
        for m in metrics:
            diff = piv[(m, "FedProx")] - piv[(m, "FedAvg")]
            n = len(diff)
            mean_d = diff.mean()
            sd_d = diff.std(ddof=1)
            se_d = sd_d / np.sqrt(n)
            t_crit = stats.t.ppf(0.975, df=n - 1)
            p_val = stats.ttest_1samp(diff, 0.0).pvalue
            out.append({
                "split": split,
                "weighting": weighting,
                "feature_set": fset,
                "metric": m,
                "fedavg_mean": piv[(m, "FedAvg")].mean(),
                "fedprox_mean": piv[(m, "FedProx")].mean(),
                "mean_diff_prox_minus_avg": mean_d,
                "ci95_low": mean_d - t_crit * se_d,
                "ci95_high": mean_d + t_crit * se_d,
                "p_value": p_val,
            })
    return pd.DataFrame(out)


if __name__ == "__main__":
    meta_path = find_file("survey_design_metadata.csv")
    assert meta_path is not None, "Could not locate survey_design_metadata.csv anywhere under ROOT."
    print("Found metadata:", meta_path)

    val_files = {
        "baseline": find_file("baseline_validation.npz"),
        "expanded": find_file("expanded_validation.npz"),
    }
    test_files = {
        "baseline": find_file("baseline_test.npz"),
        "expanded": find_file("expanded_test.npz"),
    }
    print("Validation NPZs:", val_files)
    print("Test NPZs:", test_files)

    all_ckpts = sorted(ROOT.rglob("final_model_state_dict.pt"))
    conf_ckpts = [p for p in all_ckpts if "confirmatory_v2_seeds_42_51" in str(p).lower()]
    ckpts = conf_ckpts if len(conf_ckpts) == 40 else all_ckpts
    print(f"Found {len(ckpts)} confirmatory checkpoints.")
    assert len(ckpts) == 40, f"Expected 40 checkpoints, found {len(ckpts)}"

    meta_df = pd.read_csv(meta_path)
    val_res = evaluate_split("validation", val_files, ckpts, meta_df)
    test_res = evaluate_split("test", test_files, ckpts, meta_df)
    all_res = pd.concat([val_res, test_res], ignore_index=True)

    summary_df = paired_summary(all_res)
    all_res.to_csv("phase7_3_run_level_weighted_and_unweighted.csv", index=False)
    summary_df.to_csv("phase7_3_paired_comparisons_summary.csv", index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    print("\n=== PAIRED COMPARISONS (FedProx - FedAvg) ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))