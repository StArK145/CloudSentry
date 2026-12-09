# Phase 1 preprocessing

The reproducible preprocessing entry point is `src/preprocess_phase1.py`.
From this directory, run:

```powershell
..\.venv\Scripts\python.exe src\preprocess_phase1.py
```

It reads the original NSL-KDD text files and the ten CSE-CIC-IDS2018 Parquet
files from `datasets/`, writes split arrays and fitted preprocessing objects to
`artifacts/`, and writes audit and split reports to `reports/`. CSE processing
is batch-based because the combined data is larger than memory-friendly
notebook workflows.

## Decisions recorded

- NSL-KDD attack labels are grouped into Normal, DoS, Probe, R2L, and U2R.
- The official NSL-KDD train and test source files are combined before a
  stratified 70/15/15 split, as required by the Phase 1 split brief.
- CSE rows containing missing or non-finite values are discarded. Exact full
  row duplicates are removed globally across all ten source files before
  stratification; the target label is part of the duplicate key.
- Constant feature columns are removed. One-hot encoders and MinMax scalers are
  fitted on each training split only and then applied to validation and test.
- The split seed is 42. Integer row counts mean the requested percentages are
  as close as possible for each class, not always mathematically exact.

## Outputs

- NSL-KDD 5-class arrays: `artifacts/nsl_X_*_5class.npy` and
  `artifacts/nsl_y_*_5class.npy`, plus Pandas-readable
  `artifacts/nsl_*_5class.parquet` splits.
- CSE-CIC-IDS2018 arrays: `artifacts/cic_X_*.npy` and `artifacts/cic_y_*.npy`,
  plus Pandas-readable `artifacts/cic_{train,validation,test}.parquet` splits.
- Fitted preprocessing objects and JSON metadata are beside the arrays.
- Cleaning, duplicate, and per-split class count reports are in `reports/`.
  `nsl_5class_cleaning_summary.csv` and `cic_ids2018_cleaning_summary.csv`
  give the before/after row totals.

The `datasets/` source files and large generated `.npy` arrays are excluded
from Git. The script, documentation, and compact reports/metadata are tracked.
The Parquet splits are also generated locally and excluded from Git due to
their size.

Validation and test values can fall outside `[0, 1]` when they exceed the
minimum or maximum observed in the training split. This follows from fitting
MinMax scaling on training data only and avoids fitting preprocessing on
held-out data.
