HELD-OUT TEST EVALUATION RUNNER

Contents:
- run_heldout_test_evaluation.py
- reproducibility.py (the exact file supplied for the frozen Flower v1.2.1 implementation)

Requirements:
- Run this in the dedicated Flower Python 3.12 virtual environment.
- Packages used: numpy, pandas, torch, scikit-learn.
- The heldout_test_evaluation_package.zip prepared earlier must be available.

Suggested Windows PowerShell use:
1. Extract this runner bundle into:
   C:\Users\usher\Documents\NDHS-Fl-Research\NDHS_FL_Research\09_flower_implementation_v1_2_1\
2. Ensure heldout_test_evaluation_package.zip is in the same folder.
3. Run:

.\.venv\Scripts\python.exe .\run_heldout_test_evaluation.py `
  .\heldout_test_evaluation_package.zip `
  .\outputs\heldout_test_evaluation_v1

The runner refuses to overwrite an existing output folder.
It evaluates the 40 saved final-round models, does not retrain them,
and writes pooled plus six-region test metrics (280 rows), an audit JSON,
and an SHA-256 inventory.

Do not use the test results to change models, hyperparameters, or checkpoints.
