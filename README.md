# Federated Learning Under Geographic Structural Heterogeneity (2018 NDHS)

Empirical comparison of **FedAvg** ($\mu = 0$) and **FedProx** ($\mu = 0.01$) across Nigeria's six geopolitical zones using **21,442 birth records** from the 2018 Nigeria Demographic and Health Survey (NDHS) to classify facility-based versus home delivery (`facility_delivery`).

This repository contains the reproducible pipeline, Flower (`1.43.0`, implementation `v1.2.1`) simulation package, audit scripts, and experiment artifacts backing the manuscript:

> **Federated Learning Under Geographic Structural Heterogeneity: A Comparative Study of FedAvg and FedProx Across Nigeria’s Six Geopolitical Zones** — Blessing Obasi-Uzoma (Independent Researcher, Nigeria)

---

## Key Findings

Evaluating **40 paired confirmatory runs** (2 feature configurations × 2 algorithms × 10 matched seeds `42–51`; 10 communication rounds × 5 local epochs) alongside 10-seed centralized and local-only validation benchmarks shows that **FedProx's regional-robustness benefit is feature-configuration-dependent rather than universal**:

* **Expanding predictors boosts pooled accuracy but widens unconstrained regional disparity.** Moving from the Baseline (`15` processed inputs) to the Expanded (`51` processed inputs) specification lifted pooled validation macro-F1 by **+4.83 pp** under FedAvg (`75.11% → 79.93%`, $p < 0.001$) and **+5.06 pp** under FedProx (`75.12% → 80.18%`, $p < 0.001$), while increasing held-out test regional balanced-accuracy SD under FedAvg from `0.04776` to `0.06345`.
* **Baseline features (15 inputs, 401 parameters): no dispersion advantage.** FedAvg and FedProx produced nearly identical pooled macro-F1 and cross-regional balanced-accuracy dispersion on both validation ($\Delta\text{SD} = -0.00005$, $p = 0.938$) and held-out test data ($\Delta\text{SD} = +0.00074$, $p = 0.172$).
* **Expanded features (51 inputs, 977 parameters): substantial regional equity gains under FedProx.**
  * **Validation:** Regional balanced-accuracy SD dropped **31.7%** (`0.05037 → 0.03439`; $\Delta = -0.01598$, 95% CI $[-0.01898, -0.01298]$, $p < 0.0001$), and worst-region balanced accuracy rose **+4.02 pp** (`0.60081 → 0.64102`), reversing South East home-delivery specificity collapse (`0.210 → 0.404`).
  * **Held-out test (`n = 4,292`, 274 PSUs):** Regional balanced-accuracy SD dropped **12.0%** (`0.06345 → 0.05583`; $\Delta = -0.00762$, 95% CI $[-0.00973, -0.00552]$, $p = 0.00002$), and worst-region balanced accuracy rose **+3.72 pp** (`0.57235 → 0.60952`), lifting South East home-delivery specificity from `0.157` to `0.288`.
  * **8-seed sensitivity (excluding pilot-overlapping seeds `42–43`):** Confirmed the same pattern (Expanded validation $\Delta\text{SD} = -0.01642$, worst-region BA $+0.04376$; Baseline $\Delta\text{SD} = +0.00008$).
  * **Survey-weighted sensitivity (`v005 / 1,000,000`):** Expanded FedProx retained lower regional BA SD on validation ($\Delta = -0.00788$, $p = 0.00020$) and test ($\Delta = -0.00639$, $p = 0.00131$), higher worst-region BA (`+0.00380` val, $p = 0.03882$; `+0.01058` test, $p = 0.04323$), and higher mean regional macro-F1 (`+0.01859` val; `+0.01343` test), though the survey-weighted range CI crossed zero (`-0.00308` val; `-0.00870` test).
* **Pooled metrics obscure regional gaps—and trade off across criteria.** On Expanded validation data, pooled macro-F1 differed by only `+0.25 pp` (`80.18%` vs. `79.93%`) while worst-region balanced accuracy differed by `+4.02 pp`. Pooled validation AUPRC was slightly lower for Expanded FedProx (`83.35%` vs. `83.72%`, $p = 4.88 \times 10^{-6}$), with no significant AUPRC difference on held-out test data ($p = 0.439$).

---

## Results Summary

### Validation Benchmarks (10 Matched Seeds `42–51`, `n = 4,299`)

| Feature Set | Model Family | Pooled Macro-F1 (%) | Regional BA SD | Worst-Region BA | BA Range |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Baseline | Centralized Logistic | 75.69 (0.00) | 0.04326 | 0.56058 | 0.13702 |
| Baseline | Centralized MLP | 75.39 (0.16) | 0.04392 | 0.56134 | 0.13405 |
| Baseline | Local-Only MLPs | 78.38 (0.17) | 0.05321 | 0.54868 | 0.17404 |
| Baseline | FedAvg ($\mu = 0$) | 75.11 (0.30) | 0.04469 | 0.57363 | 0.13275 |
| Baseline | FedProx ($\mu = 0.01$) | 75.12 (0.28) | 0.04464 | 0.56972 | 0.13308 |
| Expanded | Centralized Logistic | 79.63 (0.00) | 0.04120 | 0.62311 | 0.11168 |
| Expanded | Centralized MLP | 80.12 (0.43) | 0.03823 | 0.63658 | 0.10741 |
| Expanded | Local-Only MLPs | 80.16 (0.21) | 0.05093 | 0.60433 | 0.14785 |
| Expanded | FedAvg ($\mu = 0$) | 79.93 (0.24) | 0.05037 | 0.60081 | 0.14215 |
| Expanded | **FedProx ($\mu = 0.01$)** | **80.18 (0.23)** | **0.03439** | **0.64102** | **0.10104** |

### Held-Out Test Set: Paired Differences (`FedProx − FedAvg`, `n = 4,292`, 274 PSUs)

| Feature Set | Metric | FedAvg Mean | FedProx Mean | Mean Diff | 95% CI | p-value |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline | Pooled Accuracy | 0.75529 | 0.75515 | −0.00014 | [−0.00147, +0.00119] | 0.81727 |
| Baseline | Pooled Macro-F1 | 0.74532 | 0.74525 | −0.00008 | [−0.00139, +0.00124] | 0.89960 |
| Baseline | Regional BA SD | 0.04776 | 0.04850 | +0.00074 | [−0.00039, +0.00188] | 0.17192 |
| Baseline | Worst-Region BA | 0.55069 | 0.54916 | −0.00153 | [−0.00556, +0.00250] | 0.41174 |
| Baseline | Regional BA Range | 0.15491 | 0.15682 | +0.00191 | [−0.00237, +0.00619] | 0.33951 |
| Expanded | Pooled Accuracy | 0.80154 | 0.80366 | +0.00212 | [+0.00040, +0.00384] | 0.02113 |
| Expanded | Pooled Macro-F1 | 0.79454 | 0.79678 | +0.00224 | [+0.00039, +0.00409] | 0.02288 |
| Expanded | Pooled AUROC | 0.87258 | 0.87403 | +0.00145 | [+0.00095, +0.00194] | 0.00010 |
| Expanded | Pooled AUPRC | 0.82884 | 0.82848 | −0.00037 | [−0.00139, +0.00066] | 0.43902 |
| Expanded | Regional BA SD | 0.06345 | 0.05583 | −0.00762 | [−0.00973, −0.00552] | 0.00002 |
| Expanded | Worst-Region BA | 0.57235 | 0.60952 | +0.03717 | [+0.02661, +0.04773] | 0.00002 |
| Expanded | Regional BA Range | 0.17407 | 0.14244 | −0.03163 | [−0.03892, −0.02434] | < 0.00001 |
| Expanded | Mean Regional Macro-F1 | 0.66924 | 0.68439 | +0.01515 | [+0.01192, +0.01837] | < 0.00001 |

*(Regional BA SD uses population SD, `ddof = 0`, across the six geopolitical zones. Expanded test Brier score improved from `0.14139` to `0.14057`, $\Delta = -0.00082$, $p = 0.00033$. Note: the validation comparison table excludes per-seed SDs for federated regional aggregates where they were not separately archived in the summary table.)*

---

## Study Design & Client Heterogeneity

### Dataset & Partitioning
* **Source:** 2018 NDHS Individual Recode (`NGIR7BFL.DTA`; `41,821` rows, `5,394` variables). Raw data is **not** distributed in this repository.
* **Target (`facility_delivery`):** Binary indicator from `m15_1` (most recent live birth in the five years preceding the survey). After excluding `20,029` invalid/non-applicable responses and `350` code-`96` ("Other") records, the final sample is **$N = 21,442$** (`12,441` home deliveries, `58.02%`; `9,001` facility deliveries, `41.98%`).
* **Row provenance:** A deterministic `source_row_id` assigned prior to filtering links all partitions 1-to-1 with DHS survey-design variables (`v005 / 1,000,000`, PSU `v021`, stratum `v022` across `74` strata).
* **Leakage-safe split:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)`, grouped by PSU (`v021`) and stratified by `v024 × facility_delivery` with zero PSU overlap:
  * **Train (Folds 2–4):** `12,851` (`59.93%`, `836` PSUs)
  * **Validation (Fold 1):** `4,299` (`20.05%`, `279` PSUs)
  * **Held-out Test (Fold 0):** `4,292` (`20.02%`, `274` PSUs) — sealed until evaluation of the frozen Round-10 checkpoints.

### Geopolitical-Zone Clients (`v024` codes 1–6)

`v024` is used strictly for client partitioning and regional evaluation, never as a model input feature.

| Geopolitical Zone (`v024`) | Total `n` | Home (`0`) | Facility (`1`) | Prev. (%) | Outcome JS | Baseline MMD² | Expanded MMD² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| North Central (NC) | 3,838 | 1,841 | 1,997 | 52.03 | 0.007330 | 0.002327 | 0.011836 |
| North East (NE) | 4,498 | 3,329 | 1,169 | 25.99 | 0.020695 | 0.010286 | 0.029523 |
| North West (NW) | 6,307 | 5,318 | 989 | 15.68 | 0.062523 | 0.017257 | 0.066556 |
| South East (SE) | 2,338 | 451 | 1,887 | 80.71 | 0.118117 | 0.029465 | 0.102690 |
| South South (SS) | 2,050 | 1,052 | 998 | 48.68 | 0.003274 | 0.016978 | 0.051556 |
| South West (SW) | 2,411 | 450 | 1,961 | 81.34 | 0.122553 | 0.034352 | 0.103236 |
| **Pooled Analytic Sample** | **21,442** | **12,441** | **9,001** | **41.98** | — | — | — |

*(Base-2 JS divergence is relative to the pooled outcome distribution. Biased V-statistic RBF MMD² with $\gamma = 0.02$ was estimated on training splits only, 1,000 samples per side, seeds `2027–2032`; compare values within each feature column rather than across dimensions.)*

### Feature Configurations & Model Protocol
* **Baseline (6 raw → 15 processed inputs; 401 MLP parameters):** `age_at_birth` ($\lfloor(\text{b3\_01} - \text{v011})/12\rfloor$), `v025` (residence), `v106` (maternal education), `v190` (wealth quintile), `v714` (working status), `bord_01` (birth order).
* **Expanded (14 raw → 51 processed inputs; 977 MLP parameters):** Baseline predictors plus `m14_1` (ANC visits, code `98` imputed using training-set median with explicit missingness indicator), `v467d` (distance barrier), `v157`–`v159` (newspaper, radio, TV), `v701` (partner's education), `v130` (religion), `v131` (ethnicity).
* **Architecture & Optimization:** Two-hidden-layer ReLU MLP (`input → 16 → 8 → 1`, single logit), `BCEWithLogitsLoss`, Adam (`lr = 0.001`, re-initialized per client each round / every 5 epochs), batch size `32`, classification threshold `0.5`, no class weighting or resampling.
* **Federated Training:** $T = 10$ rounds, $E = 5$ local epochs, full participation ($K = 6$ clients), sample-size-weighted aggregation (`num-examples`). FedProx adds the proximal penalty $\frac{\mu}{2}\Vert{}w - w_t\Vert{}_2^2$ with $\mu = 0.01$.
* **Reference Validation Benchmarks (10 seeds `42–51`, 400 records):** Centralized Logistic Regression (L-BFGS, `max_iter=2000`), Centralized MLP (`50` epochs, Adam reset every `5` epochs), and six independent Local-Only MLPs (`50` epochs, Adam reset every `5` epochs).

---

## Repository Structure

```text
NDHS-Fl-Research/
├── NDHS_FL_Research/
│   ├── 01_data_audit/
│   ├── 02_clean_datasets/
│   ├── 03_partitions/
│   ├── 04_preprocessing_audit/
│   ├── 05_preprocessed/                   # baseline/expanded .npz partitions (train, val, test)
│   ├── 06_runtime_pilot/
│   ├── 07_heterogeneity/                  # JS divergence & MMD² manifests/diagnostics
│   ├── 08_canonical_implementation_v1/    # Earlier standalone canonical implementation
│   ├── 09_canonical_implementation_v1_1/  # Integrated evaluator v1.1 runs
│   ├── 09_flower_implementation_v1/       # Earlier Flower implementation builds
│   ├── 09_flower_implementation_v1_1/
│   ├── 09_flower_implementation_v1_2/
│   ├── 09_flower_implementation_v1_2_1/   # Confirmatory Flower v1.2.1 package
│   │   ├── ndhs_flower/                   # client_app, server_app, strategy, model, training,
│   │   │                                  # data_loader, evaluation, reproducibility
│   │   ├── stage_A/                       # Pilot configs (10 rounds, 1 local epoch)
│   │   ├── stage_B/                       # Pilot configs (10 rounds, 5 & 10 local epochs)
│   │   ├── stage_C/                       # Pilot configs (25 rounds, 5 local epochs)
│   │   ├── tests/                         # Config guards, core, FedProx μ, strategy contract tests
│   │   ├── pyproject.toml                 # Authoritative Flower CLI run configuration
│   │   ├── configuration_freeze_candidate.csv
│   │   ├── confirmatory_outputs_sha256_inventory.csv
│   │   └── heldout_test_evaluation_package/
│   └── 10_phase5_pilot/
├── canonical_federated_implementation_v1_1.py
├── evaluate_model_v1_1.py
├── audit_evaluation_v1_1.py
└── controlled metric validation.py
```

*(Versions `v1.0`–`v1.2` and `stage_A/`–`stage_C/` are retained for auditability and version history; the manuscript's confirmatory runs use `09_flower_implementation_v1_2_1`.)*

---

## Reproducing the Confirmatory Flower Package (`v1.2.1`)

**Verified runtime environment:** Python `3.12.10` · PyTorch `2.15.0+cpu` · Flower `1.43.0` · CPU execution (deterministic PyTorch algorithms enabled).

1. **Install and run unit tests** from inside `NDHS_FL_Research/09_flower_implementation_v1_2_1/`:
   ```bash
   pip install -e . --no-deps
   pytest ./tests -v
   ```
2. **Update data paths** in `pyproject.toml` (or your `.toml` run-config file) so `train` and `validation` point to your local `05_preprocessed/{baseline,expanded}_{train,validation}.npz` files.
3. **Run via the Flower CLI** (each run exclusively creates its output directory and refuses to overwrite existing directories; `run_manifest.json` logs software versions, configuration, parameter hashes, completion status, and per-round participation):
   ```bash
   flwr run . local --stream
   ```
4. **Override settings for a distinct run** using a fresh output directory:
   ```bash
   flwr run . local --stream --run-config "algorithm='fedprox' proximal-mu=0.01 output-dir='outputs/custom_run'"
   ```

*(Each confirmatory configuration runs 10 rounds × 5 local epochs across matched seeds `42–51` with `server-side` validation; the held-out test partition is never loaded during training.)*

---

## Key Implementation & Audit Guarantees

* Explicit six-region reply validation across `v024` codes `1–6` (`NC, NE, NW, SE, SS, SW`), checking error messages, record keys, and partition-to-region alignment.
* Exclusive output directory creation to prevent overwriting historical or pilot artifacts.
* Deterministic seed derivation by base seed, region ID, and communication round.
* Matched FedAvg/FedProx global initializations verified across `20/20` seed–configuration pairs.
* Validation and held-out metrics audited independently (`evaluate_model_v1_1.py` / `audit_evaluation_v1_1.py`), including calibration, log-loss vs. `sklearn`, ECE binning, and single-class `NaN` handling.

---

## Methodological Limitations & Data Access

* **Simulated six-client setup:** Clients are geopolitical-zone partitions of one cross-sectional survey (2018 NDHS), not independent hospital systems; raw `NGIR7BFL.DTA` must be obtained separately from The DHS Program under its data-use terms.
* **Retrospective classification:** Expanded predictors such as `m14_1` (ANC visits) and `v467d` (perceived distance) reflect retrospective survey reporting rather than prospective prediction at pregnancy onset.
* **Sociodemographic clustering:** `v130` (religion) and `v131` (ethnicity) reflect structural and geographic stratification in Nigeria rather than intrinsic or causal effects of identity.
* **Privacy & preprocessing:** Data locality alone does not provide formal privacy guarantees; neither differential privacy nor secure aggregation was implemented, and scaling/median imputation parameters were fitted on the pooled training split for schema consistency across clients.
* **Inference & chronology:** Confidence intervals reflect optimization variability across 10 seeds conditional on one fixed PSU-grouped split at a single fixed threshold (`0.5`) and single FedProx setting ($\mu = 0.01$). The formal statistical analysis plan was approved on **16 November 2026** after confirmatory training began and is reported as a post-hoc confirmatory analysis plan rather than a prospective preregistration.

---

## Citation

If you reference this code or analysis, please cite the accompanying manuscript:

```bibtex
@misc{obasiuzoma2026ndhs_fl,
  author = {Obasi-Uzoma, Blessing},
  title  = {Federated Learning Under Geographic Structural Heterogeneity: A Comparative Study of FedAvg and FedProx Across Nigeria's Six Geopolitical Zones},
  year   = {2026},
  url    = {[https://github.com/Code-blize/NDHS-Fl-Research](https://github.com/Code-blize/NDHS-Fl-Research)}
}
```
