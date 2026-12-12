# Flower Confirmatory Configuration Package v1

## Purpose
This package contains the proposed confirmatory run matrix and 40 distinct Flower TOML run configurations for the NDHS six-region federated-learning study.

**Status: CANDIDATE ONLY — DO NOT LAUNCH TRAINING YET.**

The package is separate from the historical PyTorch branch and from Flower pilot outputs. It does not modify implementation source, pilot configurations, data, or prior outputs.

## Prespecified design
- Feature configurations: baseline (15 processed inputs), expanded (51 processed inputs)
- Algorithms: FedAvg and FedProx
- Seeds: 1001–1010 (10 seeds)
- Communication rounds: 10
- Local epochs: 5
- Batch size: 32
- Learning rate: 0.001
- FedAvg proximal-mu: 0.0
- FedProx proximal-mu: 0.01
- Six regional clients, full participation
- Sample-size-weighted aggregation (`num-examples`)
- Validation data only during training/model selection
- Test data reserved for final confirmatory evaluation

Total planned runs: 2 feature configurations × 2 algorithms × 10 seeds = 40.

## Matching requirement
For each feature configuration and seed, the FedAvg and FedProx runs must start from identical initial global parameters. The run manifests must be checked to confirm matching `initial_parameters_sha256` values within each pair.

## Paths
The TOML files use the existing project data paths:
- `05_preprocessed/baseline_train.npz`
- `05_preprocessed/baseline_validation.npz`
- `05_preprocessed/expanded_train.npz`
- `05_preprocessed/expanded_validation.npz`

Each run has a unique output directory under `outputs/confirmatory_v1/`.

## Before any training
1. Copy `configs/` and `confirmatory_run_matrix.csv` into the Flower v1.2.1 project folder, keeping the package contents unchanged.
2. Verify all referenced training and validation files exist.
3. Verify the candidate configs match the installed Flower app configuration schema.
4. Run a configuration-only audit; do not launch any training.
5. Hash the final source files and all 40 TOML files, and create the formal freeze manifest.
6. Obtain explicit approval of the completed freeze before launching confirmatory training.

## Important
- Do not use test data in any run configuration.
- Do not change seeds, hyperparameters, output paths, or source code after the freeze without a versioned amendment.
- Do not merge Flower results with historical PyTorch results.
- These configurations are candidates and are not yet frozen or authorized for execution.
