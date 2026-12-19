"""
generate_figures_and_ablations.py
Publication figures (D.2) and mechanistic ablation runner (C.5) for:
  "Federated Learning Under Geographic Structural Heterogeneity (2018 NDHS)"

Usage examples:
  # Figures 1 & 3 immediately from embedded verified Table 1 / 3 / 7 / 9 values:
  python generate_figures_and_ablations.py --mode figures --out-dir figures/

  # All four figures when local CSVs / shapefile are supplied:
  python generate_figures_and_ablations.py --mode figures --out-dir figures/ \
      --shapefile data/nigeria_zones.shp \
      --round-csv data/round_metrics.csv \
      --preds-csv data/expanded_r10_predictions.csv

  # Mechanistic ablations (C.5): no_socio | no_access | no_socio_or_access | mu_sweep | local_epochs
  python generate_figures_and_ablations.py --mode ablation \
      --ablation no_socio \
      --train-npz 05_preprocessed/expanded_train.npz \
      --val-npz 05_preprocessed/expanded_validation.npz \
      --feature-names-json 05_preprocessed/expanded_feature_names.json \
      --out-dir outputs/ablations/no_socio
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PALETTE = {
    "fedavg": "#0072B2",
    "fedprox": "#D55E00",
    "baseline": "#56B4E9",
    "expanded": "#009E73",
    "neutral": "#4D4D4D",
}

ZONE_ORDER = [
    "North Central", "North East", "North West",
    "South East", "South South", "South West",
]


def set_pub_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
    })


TABLE1_DEFAULT = pd.DataFrame([
    {"zone": "North Central", "abbr": "NC", "n": 3838, "prevalence_pct": 52.03,
     "outcome_js": 0.007330, "mmd2_base": 0.002327, "mmd2_exp": 0.011836},
    {"zone": "North East",    "abbr": "NE", "n": 4498, "prevalence_pct": 25.99,
     "outcome_js": 0.020695, "mmd2_base": 0.010286, "mmd2_exp": 0.029523},
    {"zone": "North West",    "abbr": "NW", "n": 6307, "prevalence_pct": 15.68,
     "outcome_js": 0.062523, "mmd2_base": 0.017257, "mmd2_exp": 0.066556},
    {"zone": "South East",    "abbr": "SE", "n": 2338, "prevalence_pct": 80.71,
     "outcome_js": 0.118117, "mmd2_base": 0.029465, "mmd2_exp": 0.102690},
    {"zone": "South South",   "abbr": "SS", "n": 2050, "prevalence_pct": 48.68,
     "outcome_js": 0.003274, "mmd2_base": 0.016978, "mmd2_exp": 0.051556},
    {"zone": "South West",    "abbr": "SW", "n": 2411, "prevalence_pct": 81.34,
     "outcome_js": 0.122553, "mmd2_base": 0.034352, "mmd2_exp": 0.103236},
])

PAIRED_DEFAULT = pd.DataFrame([
    {"panel": "Regional BA SD (lower favors FedProx)", "label": "Val | Baseline (10 seeds)",
     "diff": -0.00005, "ci_low": -0.00154, "ci_high": 0.00144, "feature": "Baseline"},
    {"panel": "Regional BA SD (lower favors FedProx)", "label": "Val | Baseline (8 seeds)",
     "diff": 0.00008, "ci_low": -0.00183, "ci_high": 0.00199, "feature": "Baseline"},
    {"panel": "Regional BA SD (lower favors FedProx)", "label": "Test | Baseline (10 seeds)",
     "diff": 0.00074, "ci_low": -0.00039, "ci_high": 0.00188, "feature": "Baseline"},
    {"panel": "Regional BA SD (lower favors FedProx)", "label": "Val Wtd | Baseline",
     "diff": -0.00037, "ci_low": -0.00170, "ci_high": 0.00095, "feature": "Baseline"},
    {"panel": "Regional BA SD (lower favors FedProx)", "label": "Test Wtd | Baseline",
     "diff": 0.00088, "ci_low": -0.00041, "ci_high": 0.00218, "feature": "Baseline"},
    {"panel": "Regional BA SD (lower favors FedProx)", "label": "Val | Expanded (10 seeds)",
     "diff": -0.01598, "ci_low": -0.01898, "ci_high": -0.01298, "feature": "Expanded"},
    {"panel": "Regional BA SD (lower favors FedProx)", "label": "Val | Expanded (8 seeds)",
     "diff": -0.01642, "ci_low": -0.02028, "ci_high": -0.01256, "feature": "Expanded"},
    {"panel": "Regional BA SD (lower favors FedProx)", "label": "Test | Expanded (10 seeds)",
     "diff": -0.00762, "ci_low": -0.00973, "ci_high": -0.00552, "feature": "Expanded"},
    {"panel": "Regional BA SD (lower favors FedProx)", "label": "Val Wtd | Expanded",
     "diff": -0.00788, "ci_low": -0.01084, "ci_high": -0.00491, "feature": "Expanded"},
    {"panel": "Regional BA SD (lower favors FedProx)", "label": "Test Wtd | Expanded",
     "diff": -0.00639, "ci_low": -0.00954, "ci_high": -0.00324, "feature": "Expanded"},
    {"panel": "Worst-Region BA (higher favors FedProx)", "label": "Val | Baseline (10 seeds)",
     "diff": -0.00391, "ci_low": -0.00722, "ci_high": -0.00059, "feature": "Baseline"},
    {"panel": "Worst-Region BA (higher favors FedProx)", "label": "Val | Baseline (8 seeds)",
     "diff": -0.00444, "ci_low": -0.00823, "ci_high": -0.00064, "feature": "Baseline"},
    {"panel": "Worst-Region BA (higher favors FedProx)", "label": "Test | Baseline (10 seeds)",
     "diff": -0.00153, "ci_low": -0.00556, "ci_high": 0.00250, "feature": "Baseline"},
    {"panel": "Worst-Region BA (higher favors FedProx)", "label": "Val Wtd | Baseline",
     "diff": -0.00175, "ci_low": -0.00428, "ci_high": 0.00078, "feature": "Baseline"},
    {"panel": "Worst-Region BA (higher favors FedProx)", "label": "Test Wtd | Baseline",
     "diff": -0.00217, "ci_low": -0.00543, "ci_high": 0.00108, "feature": "Baseline"},
    {"panel": "Worst-Region BA (higher favors FedProx)", "label": "Val | Expanded (10 seeds)",
     "diff": 0.04021, "ci_low": 0.02974, "ci_high": 0.05067, "feature": "Expanded"},
    {"panel": "Worst-Region BA (higher favors FedProx)", "label": "Val | Expanded (8 seeds)",
     "diff": 0.04376, "ci_low": 0.03185, "ci_high": 0.05566, "feature": "Expanded"},
    {"panel": "Worst-Region BA (higher favors FedProx)", "label": "Test | Expanded (10 seeds)",
     "diff": 0.03717, "ci_low": 0.02661, "ci_high": 0.04773, "feature": "Expanded"},
    {"panel": "Worst-Region BA (higher favors FedProx)", "label": "Val Wtd | Expanded",
     "diff": 0.00380, "ci_low": 0.00024, "ci_high": 0.00735, "feature": "Expanded"},
    {"panel": "Worst-Region BA (higher favors FedProx)", "label": "Test Wtd | Expanded",
     "diff": 0.01058, "ci_low": 0.00040, "ci_high": 0.02076, "feature": "Expanded"},
])


def plot_fig1_zones(
    zone_df: pd.DataFrame, out_path: Path,
    shapefile: Optional[Path] = None, zone_col: str = "zone",
) -> None:
    df = zone_df.copy()
    if shapefile is not None and shapefile.exists():
        import geopandas as gpd
        gdf = gpd.read_file(shapefile)
        merged = gdf.merge(df, left_on=zone_col, right_on="zone", how="left")
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
        specs = [
            ("prevalence_pct", "Facility Delivery (%)", "YlGnBu"),
            ("outcome_js", "Outcome JS Divergence (base-2)", "OrRd"),
            ("mmd2_exp", "Expanded RBF-MMD² (51 inputs)", "PuRd"),
        ]
        for ax, (col, title, cmap) in zip(axes, specs):
            merged.plot(column=col, cmap=cmap, legend=True, linewidth=0.7,
                        edgecolor="white", ax=ax, legend_kwds={"shrink": 0.72})
            for _, row in merged.iterrows():
                pt = row.geometry.representative_point()
                txt = (f"{row['abbr']}\n{row[col]:.1f}%"
                       if col == "prevalence_pct"
                       else f"{row['abbr']}\n{row[col]:.3f}")
                ax.text(pt.x, pt.y, txt, ha="center", va="center",
                        fontsize=7, fontweight="bold", color="#111111")
            ax.set_title(title)
            ax.set_axis_off()
        fig.tight_layout(rect=[0, 0, 1, 0.93])
    else:
        df = df.sort_values("prevalence_pct", ascending=True)
        fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), sharey=True)
        y = np.arange(len(df))

        axes[0].barh(y, df["prevalence_pct"], color=PALETTE["fedavg"], alpha=0.88)
        for i, (pct, n) in enumerate(zip(df["prevalence_pct"], df["n"])):
            axes[0].text(pct + 1.8, i, f"{pct:.1f}% (n={n:,})", va="center", fontsize=7.5)
        axes[0].set_xlim(0, 128)
        axes[0].set_xticks([0, 20, 40, 60, 80, 100])
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(df["zone"])
        axes[0].set_xlabel("Facility Delivery Prevalence (%)")
        axes[0].set_title("A. Client Size & Outcome Skew", pad=8)

        axes[1].barh(y, df["outcome_js"], color=PALETTE["fedprox"], alpha=0.88)
        axes[1].set_xlim(0, 0.14)
        axes[1].set_xlabel("Base-2 JS Divergence vs. Pooled")
        axes[1].set_title("B. Outcome-Distribution Skew", pad=8)

        h = 0.35
        axes[2].barh(y - h / 2, df["mmd2_base"], height=h,
                     color=PALETTE["baseline"], label="Baseline (15 inputs)")
        axes[2].barh(y + h / 2, df["mmd2_exp"], height=h,
                     color=PALETTE["expanded"], label="Expanded (51 inputs)")
        axes[2].set_xlim(0, 0.118)
        axes[2].set_xlabel("RBF-MMD² (within-space only)")
        axes[2].set_title("C. Covariate Shift (Training Splits)", pad=8)
        axes[2].legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2,
            fontsize=8, frameon=False, columnspacing=1.0, handletextpad=0.4,
        )
        fig.subplots_adjust(left=0.11, right=0.98, top=0.81, bottom=0.22, wspace=0.14)

    fig.suptitle(
        "Geographic Structural Heterogeneity Across Nigeria’s Six Geopolitical Zones (2018 NDHS, N = 21,442)",
        y=0.96, fontsize=11, fontweight="bold",
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig2_learning_curves(round_csv: Path, out_path: Path) -> None:
    """Expected columns: feature_config, algorithm, seed, round, region, macro_f1, balanced_accuracy, specificity."""
    df = pd.read_csv(round_csv)
    exp = df[df["feature_config"].str.lower() == "expanded"].copy()
    exp["algorithm"] = exp["algorithm"].str.lower()

    pooled = exp[exp["region"].str.lower() == "pooled"]
    reg = exp[exp["region"].isin(ZONE_ORDER)]
    reg_sd = (reg.groupby(["algorithm", "seed", "round"])["balanced_accuracy"]
              .agg(lambda s: float(np.std(s.values, ddof=0)))
              .reset_index(name="reg_ba_sd"))
    se = reg[reg["region"] == "South East"]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    for alg, label in [("fedavg", "FedAvg (μ = 0)"), ("fedprox", "FedProx (μ = 0.01)")]:
        c = PALETTE[alg]
        for ax, sub, col, title, ylabel in [
            (axes[0], pooled[pooled["algorithm"] == alg], "macro_f1",
             "A. Pooled Validation Macro-F1", "Macro-F1"),
            (axes[1], reg_sd[reg_sd["algorithm"] == alg], "reg_ba_sd",
             "B. Cross-Regional BA SD (ddof = 0)", "BA SD (lower = more equitable)"),
            (axes[2], se[se["algorithm"] == alg], "specificity",
             "C. South East Home-Delivery Specificity", "Specificity"),
        ]:
            g = sub.groupby("round")[col].agg(["mean", "std"]).reset_index()
            ax.plot(g["round"], g["mean"], marker="o", ms=3.5, lw=1.8, color=c, label=label)
            ax.fill_between(g["round"], g["mean"] - g["std"], g["mean"] + g["std"], color=c, alpha=0.18)
            ax.set_title(title)
            ax.set_xlabel("Communication Round")
            ax.set_ylabel(ylabel)
            ax.set_xticks(range(1, 11))

    axes[0].legend(loc="lower right")
    fig.suptitle("Expanded Configuration (51 Inputs): Round 1–10 Validation Trajectories (Mean ± 1 Seed SD, n = 10)",
                 y=1.03, fontsize=11, fontweight="bold")
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig3_forest(paired_df: pd.DataFrame, out_path: Path) -> None:
    panels = list(paired_df["panel"].unique())
    fig, axes = plt.subplots(1, len(panels), figsize=(11.6, 5.0), sharey=True)
    if len(panels) == 1:
        axes = [axes]

    for idx, (ax, panel) in enumerate(zip(axes, panels)):
        sub = paired_df[paired_df["panel"] == panel].iloc[::-1].reset_index(drop=True)
        y = np.arange(len(sub))
        for i, row in sub.iterrows():
            color = PALETTE["baseline"] if row["feature"] == "Baseline" else PALETTE["expanded"]
            ax.plot([row["ci_low"], row["ci_high"]], [i, i], color=color, lw=2.2)
            ax.scatter([row["diff"]], [i], color=color, s=40, zorder=4)
        ax.axvline(0.0, color=PALETTE["neutral"], ls="--", lw=1.0)
        # Dotted divider wherever feature group changes (Baseline vs Expanded)
        for i in range(1, len(sub)):
            if sub.loc[i, "feature"] != sub.loc[i - 1, "feature"]:
                ax.axhline(i - 0.5, color="#BDBDBD", ls=":", lw=0.9, zorder=0)
        ax.set_yticks(y)
        if idx == 0:
            ax.set_yticklabels(sub["label"], fontsize=8.5)
        else:
            ax.tick_params(axis="y", labelleft=False, length=0)
        ax.set_xlabel("Paired Difference (FedProx − FedAvg, 95% CI)")
        ax.set_title(panel, fontsize=9.8, pad=8)

    if len(axes) == 2:
        axes[0].set_xlim(-0.022, 0.004)
        axes[1].set_xlim(-0.012, 0.060)

    handles = [
        plt.Line2D([0], [0], color=PALETTE["baseline"], marker="o", lw=2.2, label="Baseline (15 inputs)"),
        plt.Line2D([0], [0], color=PALETTE["expanded"], marker="o", lw=2.2, label="Expanded (51 inputs)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.90),
               ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.78, bottom=0.13, wspace=0.08)
    fig.suptitle(
        "Paired Regional Robustness Effects at Fixed t = 0.5\n"
        "(Validation, Test, 8-Seed, and Survey-Weighted Analyses)",
        y=0.985, fontsize=10.8, fontweight="bold",
    )
    fig.savefig(out_path)
    plt.close(fig)

def calibration_stats(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Dict[str, object]:
    from sklearn.linear_model import LogisticRegression

    eps = 1e-6
    p = np.clip(y_prob.astype(float), eps, 1.0 - eps)
    logit_p = np.log(p / (1.0 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs")
    lr.fit(logit_p, y_true.astype(int))
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_pred, bin_obs = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if mask.sum() > 0:
            mp, mo = float(p[mask].mean()), float(y_true[mask].mean())
            ece += (mask.sum() / len(p)) * abs(mo - mp)
            bin_pred.append(mp)
            bin_obs.append(mo)
    return {"slope": slope, "intercept": intercept, "ece": float(ece),
            "bin_pred": bin_pred, "bin_obs": bin_obs}


def plot_fig4_calibration(preds_csv: Path, out_path: Path, n_bins: int = 10) -> None:
    """Expected columns: algorithm, zone, y_true, y_prob."""
    df = pd.read_csv(preds_csv)
    df["algorithm"] = df["algorithm"].str.lower()
    scopes = [("Pooled", df), ("South East", df[df["zone"] == "South East"]),
              ("South West", df[df["zone"] == "South West"])]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9), sharex=True, sharey=True)
    for ax, (title, sub) in zip(axes, scopes):
        ax.plot([0, 1], [0, 1], ls="--", color=PALETTE["neutral"], lw=1.0, label="Perfect calibration")
        for alg, label in [("fedavg", "FedAvg"), ("fedprox", "FedProx")]:
            s = sub[sub["algorithm"] == alg]
            if len(s) == 0:
                continue
            st = calibration_stats(s["y_true"].values, s["y_prob"].values, n_bins=n_bins)
            ax.plot(st["bin_pred"], st["bin_obs"], marker="o", ms=4, lw=1.7, color=PALETTE[alg],
                    label=f"{label}: int={st['intercept']:+.2f}, slp={st['slope']:.2f}, ECE={st['ece']:.3f}")
        ax.set_title(title)
        ax.set_xlabel("Mean Predicted Probability")
        ax.legend(loc="upper left", fontsize=6.8)
    axes[0].set_ylabel("Observed Facility-Delivery Rate")
    fig.suptitle("Expanded Configuration (Round 10): Reliability Diagrams (10 Equal-Width Bins)",
                 y=1.03, fontsize=11, fontweight="bold")
    fig.savefig(out_path)
    plt.close(fig)


def build_drop_mask(feature_names: Sequence[str], prefixes_to_drop: Sequence[str]) -> np.ndarray:
    keep = np.ones(len(feature_names), dtype=bool)
    for i, name in enumerate(feature_names):
        if any(name == p or name.startswith(f"{p}_") for p in prefixes_to_drop):
            keep[i] = False
    return keep


def run_ablation(args: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    with open(args.feature_names_json, "r", encoding="utf-8") as f:
        feature_names: List[str] = json.load(f)

    tr = np.load(args.train_npz, allow_pickle=True)
    va = np.load(args.val_npz, allow_pickle=True)
    X_tr, y_tr, z_tr = tr["X"].astype(np.float32), tr["y"].astype(np.float32), tr["v024"].astype(int)
    X_va, y_va, z_va = va["X"].astype(np.float32), va["y"].astype(np.float32), va["v024"].astype(int)

    if len(feature_names) != X_tr.shape[1]:
        raise ValueError(f"feature_names length ({len(feature_names)}) != X_tr columns ({X_tr.shape[1]}).")

    drop_map = {
        "full": [],
        "no_socio": ["v130", "v131"],
        "no_access": ["m14_1", "v467d"],
        "no_socio_or_access": ["v130", "v131", "m14_1", "v467d"],
        "mu_sweep": [],
        "local_epochs": [],
    }
    prefixes = drop_map[args.ablation]
    keep = build_drop_mask(feature_names, prefixes)
    dropped_cols = [c for c, k in zip(feature_names, keep) if not k]
    if prefixes and not dropped_cols:
        raise ValueError(f"No columns matched prefixes {prefixes}; inspect {args.feature_names_json}.")

    X_tr, X_va = X_tr[:, keep], X_va[:, keep]
    in_dim = X_tr.shape[1]
    mu_grid = [0.0, 1e-4, 1e-3, 1e-2, 0.1, 0.5] if args.ablation == "mu_sweep" else [0.0, 0.01]
    e_grid = [1, 5, 10] if args.ablation == "local_epochs" else [5]

    class MLP(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x).squeeze(-1)

    def eval_zones(model: nn.Module) -> Dict[str, float]:
        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(torch.from_numpy(X_va))).numpy()
        preds = (probs >= 0.5).astype(int)
        bas, out = [], {}
        for z in range(1, 7):
            m = z_va == z
            yt, yp = y_va[m].astype(int), preds[m]
            tp = int(((yt == 1) & (yp == 1)).sum())
            tn = int(((yt == 0) & (yp == 0)).sum())
            fp = int(((yt == 0) & (yp == 1)).sum())
            fn = int(((yt == 1) & (yp == 0)).sum())
            sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
            ba = 0.5 * (sens + spec)
            bas.append(ba)
            out[f"spec_z{z}"] = spec
            out[f"ba_z{z}"] = ba
        out.update({"reg_ba_sd": float(np.std(bas, ddof=0)),
                    "worst_ba": float(np.min(bas)),
                    "ba_range": float(np.max(bas) - np.min(bas))})
        return out

    rows = []
    client_counts = {z: int((z_tr == z).sum()) for z in range(1, 7)}
    n_total = sum(client_counts.values())

    for local_e in e_grid:
        for seed in args.seeds:
            torch.manual_seed(seed)
            init_state = {k: v.detach().clone() for k, v in MLP(in_dim).state_dict().items()}
            for mu in mu_grid:
                global_state = {k: v.clone() for k, v in init_state.items()}
                for rnd in range(1, args.rounds + 1):
                    agg = {k: torch.zeros_like(v) for k, v in global_state.items()}
                    for z in range(1, 7):
                        torch.manual_seed(seed * 10000 + z * 100 + rnd)
                        local_model = MLP(in_dim)
                        local_model.load_state_dict(global_state)
                        ref_params = [p.detach().clone() for p in local_model.parameters()]
                        opt = torch.optim.Adam(local_model.parameters(), lr=args.lr)
                        loss_fn = nn.BCEWithLogitsLoss()
                        mz = z_tr == z
                        dl = DataLoader(TensorDataset(torch.from_numpy(X_tr[mz]), torch.from_numpy(y_tr[mz])),
                                        batch_size=args.batch_size, shuffle=True)
                        local_model.train()
                        for _ in range(local_e):
                            for xb, yb in dl:
                                opt.zero_grad()
                                loss = loss_fn(local_model(xb), yb)
                                if mu > 0.0:
                                    loss = loss + 0.5 * mu * sum(((p - p0) ** 2).sum() for p, p0 in zip(local_model.parameters(), ref_params))
                                loss.backward()
                                opt.step()
                        w = client_counts[z] / n_total
                        for k, v in local_model.state_dict().items():
                            agg[k] += w * v.detach()
                    global_state = agg
                m = MLP(in_dim)
                m.load_state_dict(global_state)
                res = eval_zones(m)
                res.update({"ablation": args.ablation, "dropped_n": len(dropped_cols),
                            "in_dim": in_dim, "mu": mu, "local_epochs": local_e,
                            "rounds": args.rounds, "seed": seed})
                rows.append(res)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / f"ablation_{args.ablation}_results.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {len(rows)} ablation runs (dropped {len(dropped_cols)} cols: {dropped_cols}) -> {out_csv}")


def main() -> None:
    set_pub_style()
    p = argparse.ArgumentParser(description="NDHS-FL D.2 Figures & C.5 Mechanistic Ablations")
    p.add_argument("--mode", choices=["figures", "ablation"], required=True)
    p.add_argument("--out-dir", type=Path, default=Path("figures"))
    p.add_argument("--zone-csv", type=Path, default=None)
    p.add_argument("--shapefile", type=Path, default=None)
    p.add_argument("--round-csv", type=Path, default=None)
    p.add_argument("--paired-csv", type=Path, default=None)
    p.add_argument("--preds-csv", type=Path, default=None)
    p.add_argument("--ablation", choices=["full", "no_socio", "no_access", "no_socio_or_access", "mu_sweep", "local_epochs"], default="no_socio")
    p.add_argument("--train-npz", type=Path, default=None)
    p.add_argument("--val-npz", type=Path, default=None)
    p.add_argument("--feature-names-json", type=Path, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 52)))
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "figures":
        plot_fig1_zones(pd.read_csv(args.zone_csv) if args.zone_csv else TABLE1_DEFAULT,
                        args.out_dir / "fig1_zone_heterogeneity.png", shapefile=args.shapefile)
        plot_fig3_forest(pd.read_csv(args.paired_csv) if args.paired_csv else PAIRED_DEFAULT,
                         args.out_dir / "fig3_forest_paired_effects.png")
        print("Wrote fig1_zone_heterogeneity.png and fig3_forest_paired_effects.png")
        if args.round_csv and args.round_csv.exists():
            plot_fig2_learning_curves(args.round_csv, args.out_dir / "fig2_learning_curves.png")
            print("Wrote fig2_learning_curves.png")
        if args.preds_csv and args.preds_csv.exists():
            plot_fig4_calibration(args.preds_csv, args.out_dir / "fig4_calibration.png")
            print("Wrote fig4_calibration.png")
    else:
        for req in [args.train_npz, args.val_npz, args.feature_names_json]:
            if req is None or not req.exists():
                raise FileNotFoundError(f"Missing required ablation input: {req}")
        run_ablation(args)


if __name__ == "__main__":
    main()
