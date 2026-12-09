"""Phase 2 binary feature selection with MEALPY's Dung Beetle Optimizer.

Run from the project root:
    ..\\.venv\\Scripts\\python.exe src\\select_features_phase2.py

Fitness evaluations use deterministic class-capped samples from the saved
training and validation splits. Test splits are not read by this script.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mealpy import DBO, TransferBinaryVar
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
PHASE2_DIR = ARTIFACT_DIR / "phase2"
PHASE2_REPORT_DIR = REPORT_DIR / "phase2"
ALPHA = 0.90
SEED = 2026


def load_dataset(dataset: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    """Load only train/validation arrays and metadata; never load test labels."""
    if dataset == "nsl":
        x_train_path = ARTIFACT_DIR / "nsl_X_train_5class.npy"
        y_train_path = ARTIFACT_DIR / "nsl_y_train_5class.npy"
        x_val_path = ARTIFACT_DIR / "nsl_X_validation_5class.npy"
        y_val_path = ARTIFACT_DIR / "nsl_y_validation_5class.npy"
        metadata_path = ARTIFACT_DIR / "nsl_5class_metadata.json"
        name = "NSL-KDD"
    else:
        x_train_path = ARTIFACT_DIR / "cic_X_train.npy"
        y_train_path = ARTIFACT_DIR / "cic_y_train.npy"
        x_val_path = ARTIFACT_DIR / "cic_X_validation.npy"
        y_val_path = ARTIFACT_DIR / "cic_y_validation.npy"
        metadata_path = ARTIFACT_DIR / "cic_preprocessing_metadata.json"
        name = "CSE-CIC-IDS2018"

    required = [x_train_path, y_train_path, x_val_path, y_val_path, metadata_path]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing Phase 1 artifact(s): " + ", ".join(missing))

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    feature_names = metadata.get("features", metadata.get("feature_names"))
    if not feature_names:
        raise ValueError(f"No feature names recorded in {metadata_path}")
    X_train = np.load(x_train_path, mmap_mode="r")
    y_train = np.load(y_train_path, mmap_mode="r")
    X_val = np.load(x_val_path, mmap_mode="r")
    y_val = np.load(y_val_path, mmap_mode="r")
    if X_train.shape[1] != len(feature_names) or X_val.shape[1] != len(feature_names):
        raise ValueError(f"Feature metadata does not match {name} feature arrays")
    return X_train, y_train, X_val, y_val, list(feature_names), [name]


def class_capped_indices(labels: np.ndarray, cap_per_class: int, seed: int) -> np.ndarray:
    """Keep all rare-class rows and sample up to cap rows from common classes."""
    rng = np.random.default_rng(seed)
    chosen: list[np.ndarray] = []
    for label in np.unique(labels):
        class_indices = np.flatnonzero(labels == label)
        count = min(len(class_indices), cap_per_class)
        chosen.append(rng.choice(class_indices, size=count, replace=False))
    indices = np.concatenate(chosen).astype(np.int64, copy=False)
    indices.sort()
    return indices


class FeatureSubsetEvaluator:
    """Cached wrapper fitness for accuracy-error and macro-F1 objectives."""

    def __init__(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_validation: np.ndarray,
        y_validation: np.ndarray,
        feature_count: int,
        seed: int,
        trees: int,
        full_validation: bool = False,
    ) -> None:
        self.X_train = X_train
        self.y_train = y_train
        self.X_validation = X_validation
        self.y_validation = y_validation
        self.feature_count = feature_count
        self.seed = seed
        self.trees = trees
        self.classes = np.unique(y_train)
        self.cache: dict[bytes, dict[str, Any]] = {}
        self.full_validation = full_validation

    def metrics(self, solution: np.ndarray) -> dict[str, Any]:
        mask = np.asarray(solution, dtype=np.uint8).astype(bool)
        if not mask.any():
            # The transfer variable is configured to disallow empty solutions;
            # retain a defensive fallback in case a library version differs.
            mask[int(np.argmax(np.asarray(solution)))] = True
        key = np.packbits(mask).tobytes()
        if key in self.cache:
            return self.cache[key]

        model = ExtraTreesClassifier(
            n_estimators=self.trees,
            max_features="sqrt",
            min_samples_leaf=1,
            class_weight="balanced",
            n_jobs=-1,
            random_state=self.seed,
        )
        model.fit(self.X_train[:, mask], self.y_train)
        prediction = model.predict(self.X_validation[:, mask])
        result = {
            "mask": mask.copy(),
            "selected_count": int(mask.sum()),
            "accuracy": float(accuracy_score(self.y_validation, prediction)),
            "macro_f1": float(f1_score(
                self.y_validation, prediction, labels=self.classes,
                average="macro", zero_division=0,
            )),
            "per_class": classification_report(
                self.y_validation, prediction, labels=self.classes,
                output_dict=True, zero_division=0,
            ),
        }
        result["error_rate"] = 1.0 - result["accuracy"]
        self.cache[key] = result
        return result

    def objective(self, metric: str):
        if metric == "error_rate":
            score_name = "error_rate"
        elif metric == "macro_f1":
            score_name = "macro_f1"
        else:
            raise ValueError(f"Unsupported objective: {metric}")

        def evaluate(solution: np.ndarray) -> float:
            result = self.metrics(solution)
            predictive_loss = result["error_rate"] if score_name == "error_rate" else 1.0 - result["macro_f1"]
            complexity = result["selected_count"] / self.feature_count
            return float(ALPHA * predictive_loss + (1.0 - ALPHA) * complexity)

        return evaluate


def optimize_one(
    dataset_key: str,
    dataset_name: str,
    metric: str,
    evaluator: FeatureSubsetEvaluator,
    feature_names: list[str],
    pop_size: int,
    epochs: int,
    seed: int,
) -> dict[str, Any]:
    problem = {
        "bounds": TransferBinaryVar(
            n_vars=len(feature_names), name="feature_mask", tf_func="vstf_04", all_zeros=False
        ),
        "obj_func": evaluator.objective(metric),
        "minmax": "min",
        "name": f"{dataset_name}_{metric}_feature_selection",
    }
    optimizer = DBO.OriginalDBO(epoch=epochs, pop_size=pop_size, verbose=False)
    # MEALPY 3.x seeds both its optimizer RNG and the Problem decision-variable
    # RNG through solve(seed=...). Passing seed to the constructor alone does
    # not seed the search in every supported release.
    best = optimizer.solve(problem, seed=seed)
    mask = np.asarray(best.solution, dtype=np.uint8)
    if not mask.any():
        raise RuntimeError(f"DBO produced an empty feature mask for {dataset_name}/{metric}")
    measured = evaluator.metrics(mask)
    objective_score = float(best.target.fitness)
    prefix = f"{dataset_key}_{metric}"

    np.save(PHASE2_DIR / f"{prefix}_mask.npy", mask)
    selected = [name for name, keep in zip(feature_names, mask) if keep]
    result = {
        "dataset": dataset_name,
        "objective": metric,
        "alpha": ALPHA,
        "seed": seed,
        "population_size": pop_size,
        "epochs": epochs,
        "fitness": objective_score,
        "accuracy_on_search_validation_sample": measured["accuracy"],
        "macro_f1_on_search_validation_sample": measured["macro_f1"],
        "error_rate_on_search_validation_sample": measured["error_rate"],
        "selected_feature_count": len(selected),
        "total_feature_count": len(feature_names),
        "selected_features": selected,
    }
    (PHASE2_DIR / f"{prefix}_selected_features.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    convergence = np.asarray(optimizer.history.list_global_best_fit, dtype=float)
    pd.DataFrame({"epoch": np.arange(1, len(convergence) + 1), "best_fitness": convergence}).to_csv(
        PHASE2_REPORT_DIR / f"{prefix}_convergence.csv", index=False
    )
    result["convergence"] = convergence
    result["mask"] = mask
    result["selected_features"] = selected
    result["search_sample_metrics"] = measured
    return result


def evaluate_final_full_validation(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    mask: np.ndarray,
    dataset: str,
    objective: str,
    seed: int,
    trees: int,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model = ExtraTreesClassifier(
        n_estimators=trees, max_features="sqrt", min_samples_leaf=1,
        class_weight="balanced", n_jobs=-1, random_state=seed,
    )
    model.fit(X_train[:, mask.astype(bool)], y_train)
    pred = model.predict(X_val[:, mask.astype(bool)])
    overall = {
        "dataset": dataset,
        "objective": objective,
        "validation_rows": len(y_val),
        "accuracy_full_validation": float(accuracy_score(y_val, pred)),
        "macro_f1_full_validation": float(f1_score(y_val, pred, average="macro", zero_division=0)),
        "selected_feature_count": int(mask.sum()),
    }
    per_class = classification_report(y_val, pred, output_dict=True, zero_division=0)
    class_rows = []
    for label, values in per_class.items():
        if label in {"accuracy", "macro avg", "weighted avg"}:
            continue
        class_rows.append({
            "dataset": dataset,
            "objective": objective,
            "class": label,
            "precision": float(values["precision"]),
            "recall": float(values["recall"]),
            "f1_score": float(values["f1-score"]),
            "support": int(values["support"]),
        })
    return overall, class_rows


def run_dataset(
    dataset_key: str,
    pop_size: int,
    epochs: int,
    train_cap: int,
    validation_cap: int,
    trees: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    X_train_full, y_train_full, X_val_full, y_val_full, feature_names, name_list = load_dataset(dataset_key)
    dataset_name = name_list[0]
    train_indices = class_capped_indices(y_train_full, train_cap, seed)
    val_indices = class_capped_indices(y_val_full, validation_cap, seed + 1)
    X_train = np.asarray(X_train_full[train_indices], dtype=np.float32)
    y_train = y_train_full[train_indices]
    X_val = np.asarray(X_val_full[val_indices], dtype=np.float32)
    y_val = y_val_full[val_indices]
    evaluator = FeatureSubsetEvaluator(
        X_train, y_train, X_val, y_val, len(feature_names), seed, trees
    )

    print(
        f"{dataset_name}: search samples train={len(y_train):,}, "
        f"validation={len(y_val):,}, classes={len(np.unique(y_train))}, "
        f"features={len(feature_names)}",
        flush=True,
    )
    results: list[dict[str, Any]] = []
    for offset, metric in enumerate(["error_rate", "macro_f1"]):
        print(f"  Running DBO objective: {metric}", flush=True)
        results.append(optimize_one(
            dataset_key, dataset_name, metric, evaluator, feature_names,
            pop_size, epochs, seed + offset,
        ))

    final_metrics, class_metrics = [], []
    for result in results:
        print(f"  Full validation evaluation: {result['objective']}", flush=True)
        overall, by_class = evaluate_final_full_validation(
            X_train, y_train, X_val_full, y_val_full, result["mask"],
            dataset_name, result["objective"], seed + 100 + len(final_metrics), trees,
        )
        final_metrics.append(overall)
        class_metrics.extend(by_class)

    return results, final_metrics, class_metrics


def plot_convergence(dataset_key: str, dataset_name: str, results: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for result in results:
        ax.plot(
            np.arange(1, len(result["convergence"]) + 1), result["convergence"],
            marker="o", label=result["objective"],
        )
    ax.set_title(f"{dataset_name}: DBO feature-selection convergence")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best-so-far fitness (lower is better)")
    ax.grid(True, alpha=0.3)
    ax.legend(title="Fitness objective")
    fig.savefig(PHASE2_REPORT_DIR / f"{dataset_key}_dbo_convergence.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", "nsl", "cic"], default="all")
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--train-cap", type=int, default=2000,
                        help="Maximum train rows per class used during fitness search")
    parser.add_argument("--validation-cap", type=int, default=250,
                        help="Maximum validation rows per class used during fitness search")
    parser.add_argument("--trees", type=int, default=32)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.population < 5 or args.epochs < 1 or args.train_cap < 1 or args.validation_cap < 1 or args.trees < 1:
        parser.error("population must be >=5; epochs, caps, and trees must be >=1")

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    PHASE2_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    keys = ["nsl", "cic"] if args.dataset == "all" else [args.dataset]
    all_results, full_metrics, per_class_metrics = [], [], []
    for key in keys:
        results, final, per_class = run_dataset(
            key, args.population, args.epochs, args.train_cap, args.validation_cap,
            args.trees, args.seed,
        )
        all_results.extend(results)
        full_metrics.extend(final)
        per_class_metrics.extend(per_class)
        plot_convergence(key, results[0]["dataset"], results)

    summary_rows = []
    for result in all_results:
        summary_rows.append({
            key: value for key, value in result.items()
            if key not in {"convergence", "mask", "selected_features", "search_sample_metrics"}
        })
    pd.DataFrame(summary_rows).to_csv(PHASE2_REPORT_DIR / "phase2_dbo_summary.csv", index=False)
    pd.DataFrame(full_metrics).to_csv(PHASE2_REPORT_DIR / "phase2_full_validation_metrics.csv", index=False)
    pd.DataFrame(per_class_metrics).to_csv(PHASE2_REPORT_DIR / "phase2_per_class_validation_metrics.csv", index=False)

    run_metadata = {
        "library": "MEALPY OriginalDBO",
        "mealpy_version": "3.1.0",
        "mealpy_source_commit": "46b9850bdd6949a992372d03ed280b6302807d8d",
        "classifier": "ExtraTreesClassifier(n_estimators=trees, max_features='sqrt', class_weight='balanced')",
        "objectives": {
            "error_rate": "0.9 * (1 - validation accuracy) + 0.1 * selected-feature fraction",
            "macro_f1": "0.9 * (1 - validation macro-F1) + 0.1 * selected-feature fraction",
        },
        "alpha": ALPHA,
        "population_size": args.population,
        "epochs": args.epochs,
        "train_cap_per_class": args.train_cap,
        "validation_cap_per_class": args.validation_cap,
        "estimator_trees": args.trees,
        "seed": args.seed,
        "search_sample_note": "Class-capped subset of Phase 1 train/validation only; all rows retained for classes smaller than the cap.",
        "final_metrics_note": "Full validation metrics are reported after feature selection; test splits were not read or used.",
        "test_split_accessed": False,
        "experiments": [
            {key: value for key, value in result.items() if key not in {"convergence", "mask", "search_sample_metrics"}}
            for result in all_results
        ],
    }
    (PHASE2_DIR / "phase2_run_metadata.json").write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
    print("Phase 2 completed.")
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
