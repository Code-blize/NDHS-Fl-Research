# NDHS Federated Learning Research

Research repository for the study of federated learning under geographic structural heterogeneity across Nigeria's six geopolitical zones using the 2018 Nigeria Demographic and Health Survey (NDHS).

## Repository organization

The repository is being organized by research function and evidence provenance. Existing root-level files are retained during the transition; do not assume they have already been moved into the folders below.

```text
NDHS-Fl-Research/
├── README.md
├── .gitignore
├── configs/
│   ├── experiment/              # Frozen model, optimizer, seed and evaluation settings
│   └── environment/             # requirements, package versions, environment exports
├── data/
│   ├── raw/                     # Original DHS files; do not commit restricted microdata
│   ├── interim/                 # Temporary, auditable intermediate tables
│   ├── processed/               # Final analytic and model-ready datasets
│   └── metadata/                # Codebooks, variable maps, survey design metadata
├── notebooks/
│   ├── exploration/             # Exploratory analysis only
│   ├── preprocessing/           # Dataset construction and preprocessing
│   └── analysis/                # Results analysis and figures
├── src/
│   ├── data/                    # Data loading, validation and preprocessing
│   ├── models/                  # MLP and reference model definitions
│   ├── federated/               # Flower clients, strategies and FedAvg/FedProx
│   ├── benchmarks/              # Centralized and local-only reference models
│   ├── evaluation/              # Metrics, regional and survey-weighted evaluation
│   └── utils/                   # Shared helpers and reproducibility utilities
├── scripts/
│   ├── audits/                  # Integrity, partition and manifest audits
│   ├── experiments/             # Reproducible experiment entry points
│   └── analysis/                # Tables, statistical tests and plots
├── experiments/
│   ├── pilots/                  # Preliminary runs; never mix with confirmatory runs
│   ├── benchmarks/              # Centralized and local-only benchmark runs
│   ├── confirmatory/            # Frozen FedAvg/FedProx confirmatory runs
│   ├── sensitivity/              # Seed, survey-weight and other sensitivity analyses
│   └── manifests/               # Run manifests, checksums and provenance records
├── results/
│   ├── tables/                  # Manuscript-ready tables (CSV/LaTeX)
│   ├── figures/                 # Manuscript-ready figures
│   ├── metrics/                 # Consolidated metrics and paired comparisons
│   └── reports/                 # Phase reports and interpretation notes
├── manuscript/
│   ├── drafts/                  # Editable manuscript drafts
│   ├── submitted/               # Exact submitted versions
│   ├── supplements/             # Appendices and supplementary material
│   └── reviews/                 # Reviewer feedback and response documents
├── docs/
│   ├── roadmap/                 # Research roadmap and phase plans
│   ├── decisions/               # Decision log and methodological change register
│   ├── protocols/               # Frozen analysis and experimental protocols
│   └── data-dictionary/         # Variable definitions and coding decisions
├── archive/
│   ├── legacy-code/             # Superseded code retained for traceability
│   ├── legacy-results/          # Superseded or exploratory outputs
│   └── previous-drafts/         # Older reports and manuscript versions
└── .github/
    └── workflows/               # Optional CI and reproducibility checks
```

## Important evidence-management rules

1. **Do not overwrite historical runs.** Keep pilot, benchmark, confirmatory and sensitivity outputs separate.
2. **Keep source data protected.** DHS microdata may be subject to access and redistribution restrictions. Do not commit the original `.DTA` file, respondent-level extracts, or other restricted data. Store these locally and document the authorized source and required filenames.
3. **Keep generated outputs reproducible.** Every experiment should have its configuration, seed, code version, manifest and output summary recorded.
4. **Preserve provenance.** Do not rename or move an artifact until its role and relationship to a run have been established. Record moves in the change log.
5. **Distinguish confirmatory from exploratory work.** The primary 40-run FedAvg/FedProx experiment must remain identifiable and separate from pilot work and reference benchmarks.
6. **Do not treat folder names as evidence of completion.** An analysis is complete only when its code, outputs, validation and documentation support that status.

## Current repository transition

The repository currently contains files at the root from several research phases, including implementation candidates, notebooks, Phase 7 benchmark artifacts, Phase 7.3 survey-weighted outputs and integrity-check scripts. These are intentionally not moved by this organization-only update.

Use [REPOSITORY_FILE_REGISTER.md](REPOSITORY_FILE_REGISTER.md) to map existing files into their intended destinations before moving anything.

## Suggested workflow

- Put new reusable Python modules in `src/`.
- Put executable entry-point scripts in `scripts/`.
- Put experiment outputs under the matching `experiments/` category.
- Put only reviewed, manuscript-ready outputs in `results/`.
- Keep the latest manuscript in `manuscript/drafts/`; preserve submitted versions under `manuscript/submitted/`.
- Record methodological decisions in `docs/decisions/`.

