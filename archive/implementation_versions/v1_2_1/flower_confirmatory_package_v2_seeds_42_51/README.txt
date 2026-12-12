# Flower Confirmatory Configuration Package v2 — Seeds 42–51

**Status: CANDIDATE ONLY. Do not launch training until the configuration freeze is approved.**

## Design
- Feature configurations: baseline (15 processed inputs), expanded (51 processed inputs)
- Algorithms: FedAvg and FedProx
- Confirmatory seed list: 42, 43, 44, 45, 46, 47, 48, 49, 50, 51
- Communication rounds: 10
- Local epochs: 5
- Batch size: 32
- Learning rate: 0.001
- FedAvg proximal-mu: 0.0
- FedProx proximal-mu: 0.01
- Six regional clients, full participation
- Sample-size-weighted aggregation (`num-examples`)
- Validation data for training/model selection
- Test partition reserved for final evaluation

Total planned runs: 2 feature configurations × 2 algorithms × 10 seeds = 40.

## Pilot overlap and sensitivity analysis
Seeds 42 and 43 were used during pilot work and also appear in this prespecified confirmatory seed list. Their inclusion is deliberate for continuity, but they are not independent of pilot-based configuration selection.

Primary confirmatory summaries will report all ten prespecified seeds. A prespecified sensitivity analysis will repeat the relevant summaries using seeds 44–51 only. Results for seeds 42 and 43 must not be selectively omitted or replaced based on their performance.

## Matching requirement
For each feature configuration and seed, FedAvg and FedProx must begin from identical initial global parameters. Verify paired `initial_parameters_sha256` values in run manifests.

## Data paths
- `05_preprocessed/baseline_train.npz`
- `05_preprocessed/baseline_validation.npz`
- `05_preprocessed/expanded_train.npz`
- `05_preprocessed/expanded_validation.npz`

Each run has a unique output directory under `outputs/confirmatory_v2_seeds_42_51/`.

## Before training
1. Copy this package into the Flower v1.2.1 project directory.
2. Run `audit_confirmatory_configs.py` to verify all configs and data paths.
3. Hash the final implementation source and all confirmatory configurations.
4. Complete the formal freeze manifest and obtain explicit approval.
5. Only then begin confirmatory runs, one at a time with manifest audits.

No test-data path is included in any training configuration.
Do not modify the frozen source/configurations without a versioned amendment.
Keep Flower outputs separate from historical PyTorch outputs.
