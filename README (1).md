# Federated Learning Under Geographic Structural Heterogeneity: FedAvg vs. FedProx Across Nigeria's Six Geopolitical Zones

[![Python 3.12.10](https://img.shields.io/badge/Python-3.12.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.15.0](https://img.shields.io/badge/PyTorch-2.15.0%2Bcpu-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flower 1.43.0](https://img.shields.io/badge/Flower-1.43.0%20(v1.2.1)-007ACC)](https://flower.ai/)
[![Dataset: 2018 NDHS](https://img.shields.io/badge/Dataset-2018%20NDHS%20(N%3D21%2C442)-2E8B57)](https://dhsprogram.com/)

Empirical benchmark and statistical evaluation examining how naturally occurring **non-IID geographic heterogeneity** across Nigeria's six geopolitical zones affects decentralized model optimization and cross-regional equity in maternal healthcare prediction.

---

## Overview

In multi-site healthcare applications, aggregating patient records centrally is often restricted by governance and confidentiality requirements. While **Federated Learning (FL)** enables collaborative training without centralizing raw records, participating sites frequently differ in sample size (*quantity skew*), predictor distributions (*covariate shift*), and outcome rates (*label distribution skew*).

Using **$21{,}442$ birth records** from the **2018 Nigeria Demographic and Health Survey (NDHS)** Individual Recode (`NGIR7BFL.DTA`), this repository models Nigeria's six geopolitical zones (`v024`) as six decentralized federated clients classifying health-facility versus home delivery (`facility_delivery`). Across **$40$ paired confirmatory runs** ($2\text{ feature sets} \times 2\text{ algorithms} \times 10\text{ matched seeds}$ `42–51`), we evaluate **FedAvg** ($\mu = 0$) against **FedProx** ($\mu = 0.01$) across both pooled performance and regional equity endpoints—including held-out cluster-grouped generalization and complex survey-weighted sensitivity analyses.

### Key Empirical Findings

1. **Extreme Natural Non-IID Structure:** Facility-delivery prevalence spans **$65.66\text{ percentage points}$** across geopolitical zones, from **$15.68\%$** in the North West ($n = 6{,}307$) and **$25.99\%$** in the North East ($n = 4{,}498$) to **$80.71\%$** in the South East ($n = 2{,}338$) and **$81.34\%$** in the South West ($n = 2{,}411$), compared with $41.98\%$ pooled.
2. **Feature-Configuration-Dependent Regional Robustness:**
   * **Baseline Features ($6$ raw $\rightarrow 15$ processed inputs):** FedAvg and FedProx show virtually identical pooled macro-F1 ($75.11\%$ vs. $75.12\%$ validation; $74.53\%$ vs. $74.52\%$ test) and indistinguishable regional balanced-accuracy dispersion ($\Delta\text{SD} = -0.00005$, $p = 0.938$ on validation; $+0.00074$, $p = 0.172$ on test).
   * **Expanded Features ($14$ raw $\rightarrow 51$ processed inputs):** Expanding the feature space lifts pooled validation macro-F1 by **$+4.83$ to $+5.06\text{ percentage points}$** ($p < 0.001$). Within this richer representation, **FedProx ($\mu = 0.01$)** reduces cross-regional balanced-accuracy dispersion by **$31.7\%$ on validation** ($\Delta\text{SD} = -0.01598$, $95\%$ CI $[-0.01898, -0.01298]$, $p < 0.0001$) and **$12.0\%$ on held-out test data** ($\Delta\text{SD} = -0.00762$, $95\%$ CI $[-0.00973, -0.00552]$, $p = 0.00002$), while boosting worst-region balanced accuracy by **$+3.72\text{ percentage points}$** out of sample ($p = 0.00002$).
3. **Robustness to Complex Survey Design Weights:** Linking frozen Round-10 predictions one-to-one via `source_row_id` to normalized DHS sampling weights (`v005 / 1,000,000`) confirms that Expanded FedProx retains statistically significant reductions in regional balanced-accuracy SD on both validation ($\Delta = -0.00788$, $p = 0.00020$) and held-out test partitions ($\Delta = -0.00639$, $p = 0.00131$).

---

## Data & Access Instructions

> **Note on Data Governance:** Raw NDHS microdata files (`NGIR7BFL.DTA`) are not redistributed in this repository in compliance with The DHS Program's data-use agreement.

1. **Request Access:** Register and request the **2018 Nigeria DHS (NGIR7BFL.DTA)** dataset from [The DHS Program](https://dhsprogram.com/data/available-datasets.cfm).
2. **Cohort Filtering:**
   * Raw Individual Recode: $41{,}821$ respondent records, $5{,}394$ variables (indexed immediately with deterministic `source_row_id`).
   * Excluded $20{,}029$ records lacking a valid/applicable `m15_1` (place of delivery) response and $350$ records coded `96` (`"Other"`).
   * **Final Analytic Sample:** $N = 21{,}442$ births ($12{,}441$ home deliveries [`11`, `12`]; $9{,}001$ facility deliveries [`21–23`, `26`, `31`, `36`]).
3. **Leakage-Safe Partitioning:**
   * Grouped by DHS Primary Sampling Unit (`v021`) and jointly stratified by `v024 × facility_delivery` using `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)`.
   * **Train (Folds 2–4):** $12{,}851$ records ($836$ PSUs)
   * **Validation (Fold 1):** $4{,}299$ records ($279$ PSUs)
   * **Held-Out Test (Fold 0):** $4{,}292$ records ($274$ PSUs, zero PSU overlap)

### Regional Client Profile & Non-IID Diagnostics

| Geopolitical Zone (`v024`) | Total $n$ | Home ($0$) | Facility ($1$) | Prevalence (%) | Outcome JS Div. | Baseline $\text{MMD}^2$ | Expanded $\text{MMD}^2$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **North Central (NC)** | 3,838 | 1,841 | 1,997 | 52.03 | 0.007330 | 0.002327 | 0.011836 |
| **North East (NE)** | 4,498 | 3,329 | 1,169 | 25.99 | 0.020695 | 0.010286 | 0.029523 |
| **North West (NW)** | 6,307 | 5,318 | 989 | 15.68 | 0.062523 | 0.017257 | 0.066556 |
| **South East (SE)** | 2,338 | 451 | 1,887 | 80.71 | 0.118117 | 0.029465 | 0.102690 |
| **South South (SS)** | 2,050 | 1,052 | 998 | 48.68 | 0.003274 | 0.016978 | 0.051556 |
| **South West (SW)** | 2,411 | 450 | 1,961 | 81.34 | 0.122553 | 0.034352 | 0.103236 |
| **Pooled Sample** | **21,442** | **12,441** | **9,001** | **41.98** | **—** | **—** | **—** |

---

## Experimental Protocol & Architecture

* **Co-Primary Predictor Sets (Training-Only Preprocessing):**
  * **Baseline ($6$ raw $\rightarrow 15$ processed inputs):** Maternal age at birth (`age_at_birth`), urban/rural residence (`v025`), maternal education (`v106`), household wealth quintile (`v190`), current working status (`v714`), and birth order (`bord_01`).
  * **Expanded ($14$ raw $\rightarrow 51$ processed inputs):** Baseline features plus antenatal care visits (`m14_1` + missingness indicator), perceived distance barrier (`v467d`), newspaper/radio/TV exposure (`v157–v159`), partner's education (`v701`), religion (`v130`), and ethnicity (`v131`).
* **Model Architecture:** Two-hidden-layer MLP (`input → 16 → 8 → 1`, ReLU hidden activations, linear logit output; $369$ parameters in Baseline, $961$ in Expanded).
* **Federated Setup:**
  * **Framework:** Flower `1.43.0` (canonical implementation `v1.2.1`), PyTorch `2.15.0+cpu`, Python `3.12.10`.
  * **Schedule:** $T = 10$ communication rounds, $K = 6$ regional clients ($100\%$ participation), $E = 5$ local epochs per round, batch size $32$, Adam (`lr = 0.001`, reset per client-round), `BCEWithLogitsLoss`, sample-size-weighted server aggregation ($n_k / N$).
  * **Confirmatory Factorial Design:** `FedAvg` ($\mu = 0$) vs. `FedProx` ($\mu = 0.01$) across $10$ matched initializations (`seeds 42–51`, $40$ runs total), plus an 8-seed sensitivity subset (`seeds 44–51`) and DHS survey-weighted evaluation (`v005 / 1,000,000`, PSU `v021`, stratum `v022`).

---

## Summary of Confirmatory Results (Round 10)

### Held-Out Test Set Paired Comparisons (`FedProx − FedAvg`, $n = 4{,}292$)

| Feature Set | Metric | FedAvg Mean | FedProx Mean | Mean Diff ($\Delta$) | 95% CI | $p$-value |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | Pooled Macro-F1 | 0.74532 | 0.74525 | $-0.00008$ | $[-0.00139, +0.00124]$ | 0.89960 |
| **Baseline** | Pooled AUROC | 0.82434 | 0.82489 | $+0.00055$ | $[+0.00017, +0.00093]$ | 0.01004 |
| **Baseline** | Regional BA SD ($	ext{ddof}=0$) | 0.04776 | 0.04850 | $+0.00074$ | $[-0.00039, +0.00188]$ | 0.17192 |
| **Baseline** | Worst-Region BA | 0.55069 | 0.54916 | $-0.00153$ | $[-0.00556, +0.00250]$ | 0.41174 |
| **Expanded** | Pooled Macro-F1 | 0.79454 | 0.79678 | $+0.00224$ | $[+0.00039, +0.00409]$ | 0.02288 |
| **Expanded** | Pooled AUROC | 0.87258 | 0.87403 | $+0.00145$ | $[+0.00095, +0.00194]$ | 0.00010 |
| **Expanded** | **Regional BA SD ($	ext{ddof}=0$)** | **0.06345** | **0.05583** | **$-0.00762$** | **$[-0.00973, -0.00552]$** | **0.00002** |
| **Expanded** | **Worst-Region BA** | **0.57235** | **0.60952** | **$+0.03717$** | **$[+0.02661, +0.04773]$** | **0.00002** |
| **Expanded** | **Regional BA Range** | **0.17407** | **0.14244** | **$-0.03163$** | **$[-0.03892, -0.02434]$** | **< 0.00001** |
| **Expanded** | **Mean Regional Macro-F1** | **0.66924** | **0.68439** | **$+0.01515$** | **$[+0.01192, +0.01837]$** | **< 0.00001** |

---

## Repository Structure

*(Update paths below to match your exact local directory layout)*

```text
NDHS-Fl-Research/
├── data/
│   ├── raw/                        # Place NGIR7BFL.DTA here (git-ignored)
│   └── processed/                  # Leakage-safe splits & survey_design_metadata.csv
├── src/
│   ├── preprocessing.py            # Cohort filtering, source_row_id, StratifiedGroupKFold
│   ├── heterogeneity.py            # Base-2 JS divergence & RBF-kernel MMD^2 diagnostics
│   ├── model.py                    # Two-hidden-layer MLP architecture
│   ├── client.py                   # Flower client with FedAvg & FedProx proximal objective
│   ├── server.py                   # Sample-size-weighted aggregation & round evaluation
│   └── evaluate.py                 # Unweighted & survey-weighted regional statistical tests
├── experiments/
│   └── run_confirmatory.py         # 40-run factorial runner (2 configs × 2 algos × 10 seeds)
├── results/
│   ├── validation/                 # Round-10 validation metrics & 8-seed sensitivity logs
│   ├── test/                       # Frozen held-out test evaluations
│   └── survey_weighted/            # Phase 7.3 v005-weighted sensitivity outputs
├── manuscript/
│   └── NDHS_Federated_Learning_Manuscript_v2.tex
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Environment Setup

```bash
git clone https://github.com/Code-blize/NDHS-Fl-Research.git
cd NDHS-Fl-Research

python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Reproducing the Confirmatory Pipeline

```bash
# 1. Prepare cohort & PSU-grouped stratified splits (requires NGIR7BFL.DTA)
python src/preprocessing.py --input data/raw/NGIR7BFL.DTA --seed 2026

# 2. Compute pre-training non-IID diagnostics (JS divergence & RBF MMD^2)
python src/heterogeneity.py --seeds 2027 2028 2029 2030 2031 2032

# 3. Run the 40 paired confirmatory Flower experiments (seeds 42-51)
python experiments/run_confirmatory.py --rounds 10 --local-epochs 5 --mu 0.01

# 4. Evaluate held-out test generalization & DHS survey-weighted sensitivity
python src/evaluate.py --split test --weights v005
```

---

## Limitations & Ethical Considerations

* **Simulated Geopolitical Clients:** Clients represent administrative geopolitical zones partitioned from cross-sectional survey data rather than live hospital or state health-facility servers.
* **Privacy Scope:** Federated partitioning keeps raw records local during training, but neither differential privacy nor cryptographic secure aggregation is applied; federated data locality alone does not provide formal privacy guarantees.
* **Sociodemographic Covariates:** Ethnicity (`v131`) and religion (`v130`) reflect geographic settlement and health-infrastructure stratification in Nigeria rather than intrinsic causal effects.

---

## Citation

If you use this code or experimental benchmark in your research, please cite:

```bibtex
@misc{obasiuzoma2026ndhsfl,
  author       = {Obasi-Uzoma, Blessing},
  title        = {Federated Learning Under Geographic Structural Heterogeneity: A Comparative Study of FedAvg and FedProx Across Nigeria's Six Geopolitical Zones},
  year         = {2026},
  howpublished = {\url{https://github.com/Code-blize/NDHS-Fl-Research}}
}
```

## License

This project is released under the **MIT License** (see `LICENSE` for details). The 2018 Nigeria Demographic and Health Survey dataset remains subject to [The DHS Program Terms of Use](https://dhsprogram.com/data/terms-of-use.cfm).
