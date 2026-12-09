"""Reproducible Phase 1 preprocessing for NSL-KDD and CSE-CIC-IDS2018.

Run from the repository root with:
    python src/preprocess_phase1.py

Outputs are written beneath artifacts/ and reports/. CSE data is processed in
batches to avoid loading the full dataset into RAM.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
NSL_DIR = DATA_DIR / "NSL-KDD"
CIC_DIR = DATA_DIR / "CSE-CIC-IDS2018" / "original_parquet"
SEED = 42
BATCH_SIZE = 50_000

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

ATTACK_TO_FAMILY = {
    **dict.fromkeys(
        ["back", "land", "neptune", "pod", "smurf", "teardrop", "apache2",
         "udpstorm", "processtable", "mailbomb"], "DoS"
    ),
    **dict.fromkeys(["ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"], "Probe"),
    **dict.fromkeys(
        ["ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy",
         "warezclient", "warezmaster", "sendmail", "named", "snmpgetattack",
         "snmpguess", "xlock", "xsnoop", "worm"], "R2L"
    ),
    **dict.fromkeys(
        ["buffer_overflow", "loadmodule", "perl", "rootkit", "httptunnel",
         "ps", "sqlattack", "xterm"], "U2R"
    ),
}
CLASS_ORDER = ["Normal", "DoS", "Probe", "R2L", "U2R"]

NSL_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "class", "difficulty",
]


def map_nsl_labels(labels: pd.Series) -> pd.Series:
    raw = labels.astype("string").str.strip().str.lower()
    mapped = raw.map(ATTACK_TO_FAMILY).fillna(raw.map({"normal": "Normal"}))
    unknown = sorted(raw[mapped.isna()].dropna().unique().tolist())
    if unknown:
        raise ValueError(f"Unmapped NSL-KDD labels: {unknown}")
    return mapped.astype("string").rename("class_5")


def save_nsl() -> dict:
    train = pd.read_csv(NSL_DIR / "KDDTrain+.txt", header=None, names=NSL_COLUMNS)
    test = pd.read_csv(NSL_DIR / "KDDTest+.txt", header=None, names=NSL_COLUMNS)
    combined = pd.concat([train, test], ignore_index=True)
    before = len(combined)

    numeric = combined.select_dtypes(include="number").columns
    missing_or_nonfinite = combined.isna().any(axis=1) | ~np.isfinite(
        combined[numeric].to_numpy(dtype=np.float64)
    ).all(axis=1)
    invalid_rows_removed = int(missing_or_nonfinite.sum())
    combined = combined.loc[~missing_or_nonfinite].copy()
    rows_before_deduplication = len(combined)
    combined = combined.drop_duplicates().reset_index(drop=True)
    duplicates_removed = rows_before_deduplication - len(combined)
    cleaned_rows = len(combined)
    y = map_nsl_labels(combined["class"])
    X = combined.drop(columns=["class", "difficulty"])
    constant_features = [
        column for column in X.columns
        if X[column].nunique(dropna=False) <= 1
    ]
    X = X.drop(columns=constant_features)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )

    categorical = ["protocol_type", "service", "flag"]
    numeric_features = [c for c in X.columns if c not in categorical]
    preprocessor = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                           dtype=np.float32), categorical),
            ("numeric", MinMaxScaler(), numeric_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    X_train_out = preprocessor.fit_transform(X_train).astype(np.float32, copy=False)
    X_val_out = preprocessor.transform(X_val).astype(np.float32, copy=False)
    X_test_out = preprocessor.transform(X_test).astype(np.float32, copy=False)
    feature_names = preprocessor.get_feature_names_out().tolist()

    nsl_splits = [("train", X_train_out, y_train), ("validation", X_val_out, y_val),
                  ("test", X_test_out, y_test)]
    for name, array, labels in nsl_splits:
        np.save(ARTIFACT_DIR / f"nsl_X_{name}_5class.npy", array)
        np.save(ARTIFACT_DIR / f"nsl_y_{name}_5class.npy", labels.to_numpy(dtype=str))
        frame = pd.DataFrame(array, columns=feature_names)
        frame["class_5"] = labels.to_numpy(dtype=str)
        frame.to_parquet(ARTIFACT_DIR / f"nsl_{name}_5class.parquet", index=False, compression="zstd")

    joblib.dump(preprocessor, ARTIFACT_DIR / "nsl_5class_preprocessor.joblib")
    metadata = {
        "dataset": "NSL-KDD",
        "source_files": ["KDDTrain+.txt", "KDDTest+.txt"],
        "target": "class_5",
        "label_mapping": {"Normal": ["normal"], **{
            family: sorted(name for name, value in ATTACK_TO_FAMILY.items() if value == family)
            for family in ["DoS", "Probe", "R2L", "U2R"]
        }},
        "split": "combined official train and test files, stratified 70/15/15",
        "random_state": SEED,
        "rows_before_cleaning": before,
        "rows_removed_missing_or_nonfinite": invalid_rows_removed,
        "duplicates_removed_after_combining_source_files": duplicates_removed,
        "rows_after_cleaning": cleaned_rows,
        "constant_features_removed": constant_features,
        "features": feature_names,
        "feature_count": len(feature_names),
        "classes": CLASS_ORDER,
        "scaler_fit": "training split only",
        "output_dtype": "float32",
    }
    (ARTIFACT_DIR / "nsl_5class_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    _write_label_counts("nsl_5class_split_label_counts.csv", [
        ("train", y_train), ("validation", y_val), ("test", y_test)
    ])
    pd.DataFrame([{
        "rows_before": before,
        "missing_or_nonfinite_rows_removed": invalid_rows_removed,
        "duplicate_rows_removed_after_combining_source_files": duplicates_removed,
        "rows_after": cleaned_rows,
    }]).to_csv(REPORT_DIR / "nsl_5class_cleaning_summary.csv", index=False)
    return {"rows": cleaned_rows, "features": len(feature_names), "classes": y.value_counts().to_dict()}


def _write_label_counts(filename: str, splits: list[tuple[str, pd.Series]]) -> None:
    pieces = []
    for name, labels in splits:
        counts = labels.value_counts().rename_axis("Label").reset_index(name="count")
        counts.insert(0, "split", name)
        pieces.append(counts)
    pd.concat(pieces, ignore_index=True).to_csv(REPORT_DIR / filename, index=False)


def save_cic() -> dict:
    """Clean, globally deduplicate, stratify, scale, and save CSE-CIC-IDS2018."""
    files = sorted(CIC_DIR.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No CSE-CIC-IDS2018 parquet files in {CIC_DIR}")

    # Pass 1: audit usable rows, calculate row hashes across *all* source files,
    # and identify constants. Hashing the complete row includes its Label.
    all_hashes: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    rows_before = rows_nonfinite = 0
    feature_columns = [c for c in pq.ParquetFile(files[0]).schema.names if c != "Label"]
    minima = pd.Series(np.inf, index=feature_columns, dtype="float64")
    maxima = pd.Series(-np.inf, index=feature_columns, dtype="float64")
    quality_rows = []

    for file in files:
        hashes_file, labels_file = [], []
        missing_count = inf_count = 0
        for batch in pq.ParquetFile(file).iter_batches(batch_size=BATCH_SIZE):
            df = batch.to_pandas()
            rows_before += len(df)
            missing = df.isna().any(axis=1).to_numpy()
            numeric = df[feature_columns].select_dtypes(include="number")
            finite = np.isfinite(numeric.to_numpy(dtype=np.float64)).all(axis=1)
            missing_count += int(df.isna().sum().sum())
            inf_count += int(np.isinf(numeric.to_numpy(dtype=np.float64)).sum())
            good = ~missing & finite
            rows_nonfinite += int((~good).sum())
            usable = df.loc[good]
            if len(usable):
                hashes_file.append(pd.util.hash_pandas_object(usable, index=False).to_numpy(dtype=np.uint64))
                labels_file.append(usable["Label"].astype(str).to_numpy(dtype=object))
                nums = usable[feature_columns].select_dtypes(include="number")
                minima.loc[nums.columns] = np.minimum(minima.loc[nums.columns], nums.min())
                maxima.loc[nums.columns] = np.maximum(maxima.loc[nums.columns], nums.max())
        quality_rows.append({"file": file.name, "rows_checked": pq.ParquetFile(file).metadata.num_rows,
                             "missing_cells": missing_count, "infinite_numeric_cells": inf_count})
        all_hashes.append(np.concatenate(hashes_file) if hashes_file else np.empty(0, dtype=np.uint64))
        all_labels.append(np.concatenate(labels_file) if labels_file else np.empty(0, dtype=object))

    hashes = np.concatenate(all_hashes)
    labels = np.concatenate(all_labels)
    # Hash-level duplicate removal across every source file; original order is
    # retained, and labels are included in the complete-row hash.
    _, first_positions = np.unique(hashes, return_index=True)
    keep = np.zeros(len(hashes), dtype=bool)
    keep[first_positions] = True
    duplicate_count = int(len(hashes) - keep.sum())
    clean_labels = labels[keep].astype(str)
    del hashes, labels, all_hashes, all_labels
    gc.collect()

    # Map each kept row to (source file id, original row index). A second scan
    # avoids materializing the entire feature table in memory.
    kept_positions = np.flatnonzero(keep)
    row_file_ids = np.empty(len(kept_positions), dtype=np.uint8)
    row_numbers = np.empty(len(kept_positions), dtype=np.int32)
    kept_cursor = 0
    global_pos = 0
    per_file_kept = []
    for file_id, file in enumerate(files):
        count_kept = 0
        row_no = 0
        for batch in pq.ParquetFile(file).iter_batches(batch_size=BATCH_SIZE):
            df = batch.to_pandas()
            numeric = df[feature_columns].select_dtypes(include="number")
            good = ~df.isna().any(axis=1).to_numpy() & np.isfinite(numeric.to_numpy(dtype=np.float64)).all(axis=1)
            n = len(df)
            local_hashes = pd.util.hash_pandas_object(df.loc[good], index=False).to_numpy(dtype=np.uint64)
            local_positions = np.flatnonzero(good)
            for offset, _row_hash in zip(local_positions, local_hashes):
                if kept_cursor < len(kept_positions) and kept_positions[kept_cursor] == global_pos:
                    row_file_ids[kept_cursor] = file_id
                    row_numbers[kept_cursor] = row_no + int(offset)
                    kept_cursor += 1
                    count_kept += 1
                global_pos += 1
            row_no += n
        per_file_kept.append(count_kept)

    if kept_cursor != len(kept_positions) or global_pos != len(keep):
        raise RuntimeError("Global row/hash alignment failed while building cleaned manifest")

    classes, label_codes = np.unique(clean_labels, return_inverse=True)
    idx = np.arange(len(clean_labels))
    train_idx, remainder = train_test_split(
        idx, test_size=0.30, random_state=SEED, stratify=label_codes
    )
    val_idx, test_idx = train_test_split(
        remainder, test_size=0.50, random_state=SEED, stratify=label_codes[remainder]
    )
    split_codes = np.full(len(clean_labels), -1, dtype=np.int8)
    split_codes[train_idx] = 0
    split_codes[val_idx] = 1
    split_codes[test_idx] = 2
    split_names = np.array(["train", "validation", "test"], dtype=object)
    manifest = pd.DataFrame({
        "file_id": np.asarray(row_file_ids, dtype=np.uint8),
        "file": [files[int(i)].name for i in row_file_ids],
        "row_number": np.asarray(row_numbers, dtype=np.int32),
        "Label": clean_labels,
        "split": split_names[split_codes],
    })
    manifest_path = ARTIFACT_DIR / "cic_split_manifest.parquet"
    manifest.to_parquet(manifest_path, index=False)

    constant_features = minima.index[minima.eq(maxima)].tolist()
    feature_names = [name for name in feature_columns if name not in constant_features]
    scaler = MinMaxScaler()
    manifest_split = manifest["split"].to_numpy()
    # Fit only on train rows. Iterate by source file and read source batches.
    for file_id, file in enumerate(files):
        mf = manifest.loc[manifest.file_id == file_id].sort_values("row_number")
        train_rows = np.sort(mf.loc[mf.split == "train", "row_number"].to_numpy())
        position = 0
        for batch in pq.ParquetFile(file).iter_batches(batch_size=BATCH_SIZE, columns=feature_columns):
            end = position + batch.num_rows
            lo = np.searchsorted(train_rows, position, side="left")
            hi = np.searchsorted(train_rows, end, side="left")
            if hi > lo:
                offsets = train_rows[lo:hi] - position
                frame = batch.to_pandas().iloc[offsets][feature_names]
                scaler.partial_fit(frame.to_numpy(dtype=np.float64))
            position = end

    split_sizes = manifest.split.value_counts().to_dict()
    x_out = {s: np.lib.format.open_memmap(ARTIFACT_DIR / f"cic_X_{s}.npy", mode="w+",
              dtype=np.float32, shape=(int(split_sizes[s]), len(feature_names))) for s in split_sizes}
    y_out = {s: np.lib.format.open_memmap(ARTIFACT_DIR / f"cic_y_{s}.npy", mode="w+",
              dtype="<U64", shape=(int(split_sizes[s]),)) for s in split_sizes}
    positions = {s: 0 for s in split_sizes}
    parquet_writers = {}

    for file_id, file in enumerate(files):
        mf = manifest.loc[manifest.file_id == file_id].sort_values("row_number")
        kept_numbers = mf.row_number.to_numpy()
        split_values = mf.split.to_numpy()
        kept_labels = mf.Label.to_numpy(dtype=str)
        manifest_position = 0
        row_start = 0
        for batch in pq.ParquetFile(file).iter_batches(batch_size=BATCH_SIZE, columns=feature_columns):
            row_end = row_start + batch.num_rows
            lo = np.searchsorted(kept_numbers, row_start, side="left")
            hi = np.searchsorted(kept_numbers, row_end, side="left")
            if hi > lo:
                offsets = kept_numbers[lo:hi] - row_start
                frame = batch.to_pandas().iloc[offsets][feature_names]
                transformed = scaler.transform(frame.to_numpy(dtype=np.float64)).astype(np.float32)
                labels_batch = kept_labels[lo:hi]
                splits_batch = split_values[lo:hi]
                for split in split_sizes:
                    mask = splits_batch == split
                    n = int(mask.sum())
                    if n:
                        start = positions[split]
                        x_out[split][start:start+n] = transformed[mask]
                        y_out[split][start:start+n] = labels_batch[mask]
                        positions[split] += n
                        parquet_frame = pd.DataFrame(transformed[mask], columns=feature_names)
                        parquet_frame["Label"] = labels_batch[mask]
                        parquet_table = pa.Table.from_pandas(parquet_frame, preserve_index=False)
                        if split not in parquet_writers:
                            parquet_writers[split] = pq.ParquetWriter(
                                ARTIFACT_DIR / f"cic_{split}.parquet",
                                parquet_table.schema,
                                compression="zstd",
                            )
                        parquet_writers[split].write_table(parquet_table)
            row_start = row_end
        manifest_position += len(mf)

    for split in split_sizes:
        x_out[split].flush()
        y_out[split].flush()
    for writer in parquet_writers.values():
        writer.close()
    del x_out, y_out
    gc.collect()

    joblib.dump(scaler, ARTIFACT_DIR / "cic_minmax_scaler.joblib")
    metadata = {
        "dataset": "CSE-CIC-IDS2018", "source_files": [f.name for f in files],
        "target_column": "Label", "feature_count": len(feature_names), "feature_names": feature_names,
        "constant_features_removed": constant_features, "rows_before_cleaning": rows_before,
        "rows_removed_nonfinite_or_missing": rows_nonfinite, "duplicates_removed_global": duplicate_count,
        "rows_after_cleaning": len(clean_labels), "split": "stratified 70/15/15",
        "random_state": SEED, "scaling": "MinMaxScaler fitted on training split only",
        "output_dtype": "float32", "classes": classes.tolist(),
    }
    (ARTIFACT_DIR / "cic_preprocessing_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    label_pieces = []
    for split in ["train", "validation", "test"]:
        counts = manifest.loc[manifest.split == split, "Label"].value_counts().rename_axis("Label").reset_index(name="count")
        counts.insert(0, "split", split)
        label_pieces.append(counts)
    pd.concat(label_pieces, ignore_index=True).to_csv(REPORT_DIR / "cic_split_label_counts.csv", index=False)
    pd.DataFrame(quality_rows).to_csv(REPORT_DIR / "cic_ids2018_quality_audit.csv", index=False)
    pd.DataFrame([{"rows_before": rows_before, "missing_or_nonfinite_rows_removed": rows_nonfinite,
                   "duplicate_rows_removed_global": duplicate_count, "rows_after": len(clean_labels)}]).to_csv(
        REPORT_DIR / "cic_ids2018_cleaning_summary.csv", index=False
    )
    dup_report = pd.DataFrame([{"file": f.name, "rows": pq.ParquetFile(f).metadata.num_rows,
                                "rows_retained_after_global_cleaning": retained,
                                "duplicate_rows_removed_from_this_file":
                                    pq.ParquetFile(f).metadata.num_rows - retained}
                               for f, retained in zip(files, per_file_kept)])
    dup_report.to_csv(REPORT_DIR / "cic_ids2018_duplicate_audit.csv", index=False)
    return {"rows": len(clean_labels), "features": len(feature_names), "duplicates_removed": duplicate_count,
            "nonfinite_rows_removed": rows_nonfinite, "classes": len(classes), "splits": split_sizes}


def main() -> None:
    print("Processing NSL-KDD five-class splits...")
    nsl = save_nsl()
    print(json.dumps(nsl, indent=2))
    print("Processing CSE-CIC-IDS2018 splits (large dataset; batch processed)...")
    cic = save_cic()
    print(json.dumps(cic, indent=2))
    print("Phase 1 preprocessing finished.")


if __name__ == "__main__":
    main()
