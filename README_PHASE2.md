# Phase 2: Dung Beetle Optimizer feature selection

Run from the project root:

```powershell
..\.venv\Scripts\python.exe src\select_features_phase2.py
```

The script reads Phase 1 train and validation arrays only. It runs MEALPY's
`OriginalDBO` with `TransferBinaryVar`, so each candidate is a binary vector
(1 = keep feature, 0 = discard feature). DBO's rolling/dancing, breeding,
small-beetle foraging, and thief-beetle position updates are supplied by
MEALPY. The Phase 1 test splits are not read.

Two minimization objectives are run per dataset:

- Baseline: `0.9 * error_rate + 0.1 * selected_feature_fraction`.
- Macro-F1 variant: `0.9 * (1 - macro_F1) + 0.1 * selected_feature_fraction`.

The wrapper model is an Extra Trees classifier with balanced class weights.
For the search, each dataset uses a deterministic class-capped subset of the
Phase 1 train and validation splits; all examples are retained for classes
smaller than the cap. The defaults are up to 2,000 training and 250 validation
rows per class, population 8, eight epochs, and 32 trees. This keeps the CSE
search practical while retaining every rare-class example in the search
subsets. For final reporting, the classifier is fit on the same capped
training sample and evaluated across the full validation split; the test
split remains reserved for later evaluation.

The search budget is a reproducible Phase 2 baseline, not a claim of a global
optimum. Increase `--population` and `--epochs` for later convergence and
stability studies.

Outputs:

- `artifacts/phase2/*_mask.npy`: binary selected-feature mask.
- `artifacts/phase2/*_selected_features.json`: feature names, fitness, and
  search-sample metrics for the best candidate found.
- `artifacts/phase2/phase2_run_metadata.json`: optimizer, seed, classifier,
  objectives, and run settings.
- `reports/phase2/*_convergence.csv` and `*_dbo_convergence.png`: best-so-far
  fitness history and convergence charts.
- `reports/phase2/phase2_dbo_summary.csv`: selected feature counts and search
  fitness by dataset/objective.
- `reports/phase2/phase2_full_validation_metrics.csv` and
  `phase2_per_class_validation_metrics.csv`: full-validation results.

Install the project-pinned Phase 2 dependencies with:

```powershell
..\.venv\Scripts\python.exe -m pip install -r requirements-phase2.txt
```

## Completed run

The completed baseline run used population 8, eight epochs, seed 2026, and 32
Extra Trees per fitness evaluation. These are validation screening results,
not test-set scores or evidence of a global optimum.

| Dataset | Fitness objective | Selected features | Full-validation accuracy | Full-validation macro-F1 |
|---|---|---:|---:|---:|
| NSL-KDD | Error rate | 20 / 120 | 0.9674 | 0.8215 |
| NSL-KDD | Macro-F1 | 50 / 120 | 0.9762 | 0.8704 |
| CSE-CIC-IDS2018 | Error rate | 6 / 69 | 0.7616 | 0.5961 |
| CSE-CIC-IDS2018 | Macro-F1 | 5 / 69 | 0.7014 | 0.5779 |

The macro-F1 objective improved full-validation macro-F1 on NSL-KDD in this
run, but not on CSE-CIC-IDS2018. The CSE search objective is scored on the
class-capped validation sample, so its ranking did not transfer perfectly to
the naturally imbalanced full validation set. Review the per-class report and
repeat the search with larger or repeated samples before using the mask as a
final modeling decision.
