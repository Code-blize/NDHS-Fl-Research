# Repository file register

This register is a migration aid, not a claim that files have already been moved. Update it as each existing root-level artifact is inspected and relocated.

| Existing root-level artifact / pattern | Intended destination | Handling |
|---|---|---|
| `notebook.ipynb` | `notebooks/` | Inspect cells and outputs first; classify as exploration, preprocessing or analysis. |
| `canonical_federated_implementation_*.py` | `src/federated/` or `archive/legacy-code/` | Identify the canonical version before moving; retain superseded variants. |
| `audit_*.py`, `sw*_integrity_check.py` | `scripts/audits/` | Preserve exact audit outputs and record what each script validates. |
| `evaluate_model_*.py`, metric-validation scripts | `src/evaluation/` or `scripts/analysis/` | Separate reusable functions from one-off scripts. |
| `phase7_1_*.py`, `phase7_2_*.py` | `scripts/experiments/` or `archive/legacy-code/` | Keep their relationship to pilot and corrected benchmark runs explicit. |
| `phase7_*benchmark*.zip`, benchmark output folders | `experiments/benchmarks/` | Preserve each archive; document seeds, model type, optimizer schedule and correction status. |
| Confirmatory metrics, manifests and checkpoint archives | `experiments/confirmatory/` and `experiments/manifests/` | Keep the frozen 40-run experiment separate from pilots and benchmarks. |
| `phase7_3_*.csv` and survey-weighted reports | `experiments/sensitivity/` and `results/metrics/` | Preserve run-level files; place derived manuscript tables separately. |
| `NDHS_Phase7_Calculated_Results_Report.md` | `results/reports/` | Keep prior versions and record date/version. |
| Research roadmap and decision records | `docs/roadmap/`, `docs/decisions/` | Preserve the change register; do not silently replace historical decisions. |
| Manuscript PDF/DOCX files | `manuscript/drafts/`, `manuscript/submitted/` | Label draft/version/date; never overwrite an actual submitted copy. |
| `.zip` candidate implementation builds | `archive/legacy-code/` | Retain as historical snapshots unless verified as active dependencies. |
| Python cache / temporary files | Do not version | Remove from tracking only after confirming they are generated and reproducible. |

## Migration checklist

- [ ] Inventory every root-level file and directory.
- [ ] Identify canonical code versions and mark superseded variants.
- [ ] Identify benchmark runs and confirm optimizer/protocol matching.
- [ ] Identify confirmatory run artifacts and preserve their manifests.
- [ ] Map survey-weighted outputs and report versions.
- [ ] Move files in small, reviewable commits.
- [ ] Update import paths, notebook paths and documentation after moves.
- [ ] Verify the repository still runs from a clean checkout.
