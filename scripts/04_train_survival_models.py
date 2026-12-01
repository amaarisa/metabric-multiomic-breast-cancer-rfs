#!/usr/bin/env python3
"""Train first-pass multi-omic RFS models with leakage-controlled preprocessing.

Place this file at: <project_root>/scripts/04_train_survival_models.py

Inputs:
  outputs/features/*.csv.gz
  outputs/splits/split_primary.csv
  outputs/splits/split_primary_methylation.csv

Method:
  * Outer train/test partitions are read from Script 03.
  * Alpha is selected on an inner validation partition drawn only from outer train.
  * Imputation, clinical encoding, variance filtering, and scaling are fitted only
    on the relevant training partition.
  * High-dimensional continuous modalities use a pre-specified top-variance cap.
  * Coxnet elastic-net models are refitted on the full outer training set.

This is an initial benchmark, not a final clinical model. The untouched outer test
set is used once per experiment. More extensive nested-CV and external validation
should follow before publication or clinical interpretation.
"""
from __future__ import annotations

import gc
import json
import math
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import (
    concordance_index_censored,
    cumulative_dynamic_auc,
)
from sksurv.util import Surv

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FEATURES = OUT / "features"
SPLITS = OUT / "splits"
MODELS = OUT / "models"
RESULTS = OUT / "results"
MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 2026
INNER_VALIDATION_FRACTION = 0.20
L1_RATIO = 0.90
N_ALPHAS = 40
MAX_ITER = 200_000
TOL = 1e-6
MAX_MISSING_FRACTION = 0.30
TOP_VARIANCE_FEATURES = {
    "mutations": None,      # retain all non-constant mutation indicators
    "CNA": 1500,
    "RNA": 1500,
    "methylation": 1000,
}
BOOTSTRAP_REPLICATES = 300

MATRIX_FILES = {
    "clinical": "clinical_primary.csv.gz",
    "mutations": "mutations_primary.csv.gz",
    "CNA": "cna_primary.csv.gz",
    "RNA": "rna_primary.csv.gz",
    "methylation": "methylation_primary_subset.csv.gz",
}

PRIMARY_EXPERIMENTS = [
    ("clinical_only", ["clinical"], "split_primary.csv"),
    ("clinical_plus_mutations", ["clinical", "mutations"], "split_primary.csv"),
    ("clinical_plus_CNA", ["clinical", "CNA"], "split_primary.csv"),
    ("clinical_plus_RNA", ["clinical", "RNA"], "split_primary.csv"),
    (
        "core_multiomic",
        ["clinical", "mutations", "CNA", "RNA"],
        "split_primary.csv",
    ),
]

METHYLATION_EXPERIMENTS = [
    # These two models deliberately use the identical methylation-subset split.
    (
        "core_multiomic_matched_methyl_subset",
        ["clinical", "mutations", "CNA", "RNA"],
        "split_primary_methylation.csv",
    ),
    (
        "full_multiomic_with_methylation",
        ["clinical", "mutations", "CNA", "RNA", "methylation"],
        "split_primary_methylation.csv",
    ),
]


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def load_split(filename: str) -> pd.DataFrame:
    path = SPLITS / filename
    require_file(path)
    frame = pd.read_csv(path, dtype={"PATIENT_ID": "string", "SAMPLE_ID": "string"})
    required = {"PATIENT_ID", "SAMPLE_ID", "RFS_MONTHS", "RFS_EVENT", "SPLIT"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{filename} is missing columns: {sorted(missing)}")
    if frame["SAMPLE_ID"].duplicated().any():
        raise ValueError(f"Duplicate SAMPLE_ID values in {filename}")
    if not set(frame["SPLIT"].unique()).issubset({"train", "test"}):
        raise ValueError(f"Unexpected SPLIT labels in {filename}")
    frame["RFS_MONTHS"] = pd.to_numeric(frame["RFS_MONTHS"], errors="coerce")
    frame["RFS_EVENT"] = pd.to_numeric(frame["RFS_EVENT"], errors="coerce")
    if frame[["RFS_MONTHS", "RFS_EVENT"]].isna().any().any():
        raise ValueError(f"Non-numeric survival outcomes in {filename}")
    if not frame["RFS_EVENT"].isin([0, 1]).all():
        raise ValueError(f"RFS_EVENT must contain only 0/1 in {filename}")
    if (frame["RFS_MONTHS"] < 0).any():
        raise ValueError(f"Negative RFS_MONTHS values in {filename}")
    return frame


def load_feature_matrices() -> dict[str, pd.DataFrame]:
    blocks: dict[str, pd.DataFrame] = {}
    for modality, filename in MATRIX_FILES.items():
        path = FEATURES / filename
        require_file(path)
        print(f"Loading {modality}: {filename}", flush=True)
        if modality == "clinical":
            frame = pd.read_csv(
                path,
                compression="gzip",
                index_col="SAMPLE_ID",
                low_memory=False,
            )
        else:
            # The first CSV column is the string SAMPLE_ID index, not a numeric
            # predictor. A scalar dtype=np.float32 is applied to that column too
            # by pandas and causes errors such as "could not convert MB-0002".
            # Apply float32 only to feature columns and leave SAMPLE_ID as text.
            header = pd.read_csv(
                path, compression="gzip", nrows=0
            ).columns.astype(str).tolist()
            if not header or header[0] != "SAMPLE_ID":
                raise ValueError(
                    f"Expected first column 'SAMPLE_ID' in {filename}; "
                    f"found {header[:5]}"
                )
            numeric_dtypes = {
                column: np.float32
                for column in header
                if column != "SAMPLE_ID"
            }
            frame = pd.read_csv(
                path,
                compression="gzip",
                index_col="SAMPLE_ID",
                dtype=numeric_dtypes,
                low_memory=False,
            )
        frame.index = frame.index.astype(str)
        frame.index.name = "SAMPLE_ID"
        if frame.index.duplicated().any():
            raise ValueError(f"Duplicate SAMPLE_ID rows in {filename}")
        blocks[modality] = frame
        print(f"  Loaded {frame.shape[0]:,} rows x {frame.shape[1]:,} columns")
    return blocks


def _clean_category(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if text.lower() in {"", "na", "n/a", "nan", "none", "null"}:
        return None
    return text


def fit_clinical_block(train_frame: pd.DataFrame) -> dict[str, Any]:
    """Fit numeric imputation/scaling and categorical one-hot mappings on train only."""
    state: dict[str, Any] = {"kind": "clinical", "numeric": {}, "categorical": {}}
    for column in train_frame.columns:
        series = train_frame[column]
        nonmissing = series.notna()
        if not nonmissing.any():
            continue

        converted = pd.to_numeric(series, errors="coerce")
        numeric_ratio = converted.notna().sum() / max(1, int(nonmissing.sum()))
        is_numeric = pd.api.types.is_numeric_dtype(series) or numeric_ratio >= 0.95

        if is_numeric:
            values = converted.to_numpy(dtype=np.float64)
            finite = np.isfinite(values)
            if not finite.any():
                continue
            median = float(np.nanmedian(values[finite]))
            imputed = np.where(finite, values, median)
            variance = float(np.var(imputed))
            if not math.isfinite(variance) or variance <= 1e-12:
                continue
            mean = float(np.mean(imputed))
            scale = float(np.std(imputed))
            if scale <= 1e-12:
                continue
            state["numeric"][str(column)] = {
                "median": median,
                "mean": mean,
                "scale": scale,
            }
        else:
            categories = [_clean_category(v) for v in series.tolist()]
            present = [v for v in categories if v is not None]
            if not present:
                continue
            mode = pd.Series(present, dtype="string").mode().iloc[0]
            filled = [v if v is not None else str(mode) for v in categories]
            levels = sorted(set(filled))
            if len(levels) <= 1:
                continue
            # Store one-hot scaling statistics from the training partition only.
            level_stats = {}
            for level in levels:
                indicator = np.fromiter(
                    (1.0 if value == level else 0.0 for value in filled),
                    dtype=np.float64,
                )
                level_mean = float(np.mean(indicator))
                level_scale = float(np.std(indicator))
                if level_scale > 1e-12:
                    level_stats[level] = {
                        "mean": level_mean,
                        "scale": level_scale,
                    }
            if not level_stats:
                continue
            # Retain all observed levels; elastic-net regularization handles
            # the resulting one-hot dependence. Unseen test levels map to zeros.
            state["categorical"][str(column)] = {
                "mode": str(mode),
                "levels": levels,
                "level_stats": level_stats,
            }
    return state


def transform_clinical_block(
    frame: pd.DataFrame, state: dict[str, Any]
) -> tuple[np.ndarray, list[str]]:
    arrays: list[np.ndarray] = []
    names: list[str] = []

    for column, info in state["numeric"].items():
        if column in frame.columns:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64, copy=True)
        else:
            values = np.full(len(frame), np.nan, dtype=np.float64)
        values[~np.isfinite(values)] = info["median"]
        values = (values - info["mean"]) / info["scale"]
        arrays.append(values.astype(np.float32).reshape(-1, 1))
        names.append(column)

    for column, info in state["categorical"].items():
        if column in frame.columns:
            values = [_clean_category(v) for v in frame[column].tolist()]
        else:
            values = [None] * len(frame)
        values = [v if v is not None else info["mode"] for v in values]
        for level in info["levels"]:
            stats = info["level_stats"].get(level)
            if stats is None:
                continue
            encoded = np.fromiter((1.0 if v == level else 0.0 for v in values), dtype=np.float32)
            # Use training-partition statistics; never estimate scaling from
            # validation or test rows.
            scaled = (encoded - stats["mean"]) / stats["scale"]
            arrays.append(scaled.reshape(-1, 1).astype(np.float32))
            names.append(f"{column}={level}")

    if not arrays:
        return np.empty((len(frame), 0), dtype=np.float32), []
    return np.hstack(arrays), names


def fit_numeric_block(
    train_frame: pd.DataFrame,
    modality: str,
    max_features: int | None,
) -> dict[str, Any]:
    """Fit train-only median imputation, missingness filter and variance cap."""
    values = train_frame.to_numpy(dtype=np.float32, copy=True)
    finite = np.isfinite(values)
    missing_fraction = 1.0 - finite.mean(axis=0)
    medians = np.zeros(values.shape[1], dtype=np.float32)
    for j in range(values.shape[1]):
        column = values[:, j]
        good = np.isfinite(column)
        if good.any():
            medians[j] = np.median(column[good])

    imputed = np.where(finite, values, medians.reshape(1, -1))
    variances = np.var(imputed, axis=0, dtype=np.float64)
    eligible = np.flatnonzero(
        (missing_fraction <= MAX_MISSING_FRACTION)
        & np.isfinite(variances)
        & (variances > 1e-12)
    )
    if max_features is not None and len(eligible) > max_features:
        order = np.argsort(variances[eligible])[::-1]
        eligible = eligible[order[:max_features]]

    if len(eligible) == 0:
        raise ValueError(f"No usable {modality} features remain after QC filters")

    selected = imputed[:, eligible]
    means = selected.mean(axis=0, dtype=np.float64).astype(np.float32)
    scales = selected.std(axis=0, dtype=np.float64).astype(np.float32)
    scales[scales <= 1e-8] = 1.0

    return {
        "kind": "numeric",
        "modality": modality,
        "columns": train_frame.columns.astype(str).to_numpy(),
        "medians": medians,
        "selected_indices": eligible.astype(np.int32),
        "means": means,
        "scales": scales,
        "missing_fraction": missing_fraction.astype(np.float32),
        "variance": variances.astype(np.float32),
        "selected_features": train_frame.columns[eligible].astype(str).tolist(),
    }


def transform_numeric_block(
    frame: pd.DataFrame, state: dict[str, Any]
) -> tuple[np.ndarray, list[str]]:
    columns = state["columns"].tolist()
    # Preserve training columns/order even if a CSV was externally modified.
    frame = frame.reindex(columns=columns)
    values = frame.to_numpy(dtype=np.float32, copy=True)
    finite = np.isfinite(values)
    imputed = np.where(finite, values, state["medians"].reshape(1, -1))
    selected = imputed[:, state["selected_indices"]]
    scaled = (selected - state["means"].reshape(1, -1)) / state["scales"].reshape(1, -1)
    return scaled.astype(np.float32, copy=False), state["selected_features"]


def fit_design(
    blocks: dict[str, pd.DataFrame],
    modalities: list[str],
    fit_ids: list[str],
    transform_ids: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    fit_arrays: list[np.ndarray] = []
    transform_arrays: list[np.ndarray] = []
    feature_names: list[str] = []
    state: dict[str, Any] = {"modalities": modalities, "blocks": {}}

    for modality in modalities:
        frame = blocks[modality]
        missing_fit = sorted(set(fit_ids) - set(frame.index))
        missing_transform = sorted(set(transform_ids) - set(frame.index))
        if missing_fit or missing_transform:
            raise ValueError(
                f"{modality}: missing rows; fit={missing_fit[:5]}, transform={missing_transform[:5]}"
            )
        fit_frame = frame.loc[fit_ids]
        transform_frame = frame.loc[transform_ids]

        if modality == "clinical":
            block_state = fit_clinical_block(fit_frame)
            x_fit, names = transform_clinical_block(fit_frame, block_state)
            x_transform, _ = transform_clinical_block(transform_frame, block_state)
        else:
            block_state = fit_numeric_block(
                fit_frame, modality, TOP_VARIANCE_FEATURES.get(modality)
            )
            x_fit, names = transform_numeric_block(fit_frame, block_state)
            x_transform, _ = transform_numeric_block(transform_frame, block_state)

        if x_fit.shape[1] == 0:
            raise ValueError(f"No features created for modality {modality}")
        state["blocks"][modality] = block_state
        fit_arrays.append(x_fit)
        transform_arrays.append(x_transform)
        feature_names.extend([f"{modality.upper()}::{name}" for name in names])
        print(
            f"    {modality}: {len(names):,} retained features "
            f"(from {frame.shape[1]:,})",
            flush=True,
        )

    x_fit_all = np.hstack(fit_arrays).astype(np.float32, copy=False)
    x_transform_all = np.hstack(transform_arrays).astype(np.float32, copy=False)
    if not np.isfinite(x_fit_all).all() or not np.isfinite(x_transform_all).all():
        raise ValueError("Non-finite values remain after preprocessing")
    return x_fit_all, x_transform_all, feature_names, state


def make_y(frame: pd.DataFrame) -> np.ndarray:
    return Surv.from_arrays(
        event=frame["RFS_EVENT"].astype(bool).to_numpy(),
        time=frame["RFS_MONTHS"].astype(float).to_numpy(),
    )


def c_index(y: np.ndarray, risk: np.ndarray) -> float:
    return float(concordance_index_censored(y["event"], y["time"], risk)[0])


def bootstrap_c_index(
    y: np.ndarray, risk: np.ndarray, seed: int, repetitions: int = BOOTSTRAP_REPLICATES
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    scores: list[float] = []
    n = len(risk)
    for _ in range(repetitions):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y["event"][idx])) < 2:
            continue
        try:
            value = c_index(y[idx], risk[idx])
            if math.isfinite(value):
                scores.append(value)
        except ValueError:
            continue
    if len(scores) < 20:
        return float("nan"), float("nan")
    lower, upper = np.quantile(scores, [0.025, 0.975])
    return float(lower), float(upper)


def select_alpha(
    blocks: dict[str, pd.DataFrame],
    modalities: list[str],
    train_frame: pd.DataFrame,
    seed: int,
) -> tuple[float, dict[str, Any], list[str], float]:
    fit_part, valid_part = train_test_split(
        train_frame,
        test_size=INNER_VALIDATION_FRACTION,
        random_state=seed,
        stratify=train_frame["RFS_EVENT"].astype(int),
    )
    fit_ids = fit_part["SAMPLE_ID"].astype(str).tolist()
    valid_ids = valid_part["SAMPLE_ID"].astype(str).tolist()

    print(f"    Inner alpha-selection split: fit={len(fit_ids):,}, validation={len(valid_ids):,}")
    x_fit, x_valid, names, _ = fit_design(blocks, modalities, fit_ids, valid_ids)
    y_fit = make_y(fit_part)
    y_valid = make_y(valid_part)

    estimator = CoxnetSurvivalAnalysis(
        n_alphas=N_ALPHAS,
        l1_ratio=L1_RATIO,
        alpha_min_ratio="auto",
        max_iter=MAX_ITER,
        tol=TOL,
        fit_baseline_model=False,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimator.fit(x_fit, y_fit)

    scores: list[tuple[float, float]] = []
    for alpha in estimator.alphas_:
        risk = estimator.predict(x_valid, alpha=float(alpha))
        score = c_index(y_valid, risk)
        scores.append((float(alpha), score))

    # Highest validation C-index wins; np.argmax selects the first (stronger-
    # regularized) alpha in a tie because the Coxnet path is descending.
    score_values = np.array([entry[1] for entry in scores], dtype=float)
    if not np.isfinite(score_values).any():
        raise RuntimeError("No finite validation concordance scores for alpha selection")
    best_idx = int(np.nanargmax(score_values))
    best_alpha, best_score = scores[best_idx]
    print(
        f"    Selected alpha={best_alpha:.6g} | inner validation C-index={best_score:.4f} "
        f"| path values={len(scores)}"
    )
    if caught:
        print(f"    Note: {len(caught)} convergence/fit warning(s) during alpha selection.")

    del x_fit, x_valid, estimator
    gc.collect()
    return best_alpha, {"validation_scores": scores}, names, best_score


def evaluate_dynamic_auc(
    y_train: np.ndarray, y_test: np.ndarray, risk: np.ndarray
) -> dict[str, float]:
    results: dict[str, float] = {}
    candidate_times = [60.0, 120.0]
    min_train = float(np.min(y_train["time"]))
    max_train = float(np.max(y_train["time"]))
    valid_times = [t for t in candidate_times if min_train < t < max_train]
    if not valid_times:
        return results
    try:
        aucs, mean_auc = cumulative_dynamic_auc(y_train, y_test, risk, np.asarray(valid_times))
        for time, value in zip(valid_times, aucs):
            results[f"AUC_{int(time)}m"] = float(value)
        results["mean_dynamic_AUC"] = float(mean_auc)
    except Exception as exc:  # Keep the main C-index result if IPCW AUC is unsupported.
        print(f"    Dynamic AUC unavailable: {exc}")
    return results


def run_experiment(
    name: str,
    modalities: list[str],
    split_filename: str,
    blocks: dict[str, pd.DataFrame],
    seed: int,
) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print(f"EXPERIMENT: {name}")
    print("Modalities:", ", ".join(modalities))
    print("Split:", split_filename)
    split = load_split(split_filename)
    train_frame = split.loc[split["SPLIT"] == "train"].reset_index(drop=True)
    test_frame = split.loc[split["SPLIT"] == "test"].reset_index(drop=True)
    print(f"Outer train={len(train_frame):,} | untouched test={len(test_frame):,}")

    best_alpha, tuning, _, inner_c = select_alpha(
        blocks, modalities, train_frame, seed
    )

    train_ids = train_frame["SAMPLE_ID"].astype(str).tolist()
    test_ids = test_frame["SAMPLE_ID"].astype(str).tolist()
    x_train, x_test, feature_names, prep_state = fit_design(
        blocks, modalities, train_ids, test_ids
    )
    y_train = make_y(train_frame)
    y_test = make_y(test_frame)

    final_model = CoxnetSurvivalAnalysis(
        n_alphas=N_ALPHAS,
        l1_ratio=L1_RATIO,
        alpha_min_ratio="auto",
        max_iter=MAX_ITER,
        tol=TOL,
        fit_baseline_model=True,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        final_model.fit(x_train, y_train)

    final_idx = int(np.argmin(np.abs(np.log(final_model.alphas_) - np.log(best_alpha))))
    final_alpha = float(final_model.alphas_[final_idx])
    risk_test = final_model.predict(x_test, alpha=final_alpha)
    score = c_index(y_test, risk_test)
    ci_low, ci_high = bootstrap_c_index(y_test, risk_test, seed + 101)
    dynamic = evaluate_dynamic_auc(y_train, y_test, risk_test)

    coef = final_model.coef_[:, final_idx]
    coefficient_frame = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coef.astype(float),
        "absolute_coefficient": np.abs(coef.astype(float)),
    }).sort_values("absolute_coefficient", ascending=False)
    coefficient_path = RESULTS / f"coefficients_{name}.csv.gz"
    coefficient_frame.to_csv(coefficient_path, index=False, compression="gzip")

    prediction_frame = test_frame[["PATIENT_ID", "SAMPLE_ID", "RFS_MONTHS", "RFS_EVENT"]].copy()
    prediction_frame["risk_score"] = risk_test
    prediction_frame["risk_rank_percentile"] = pd.Series(risk_test).rank(pct=True).to_numpy()
    prediction_path = RESULTS / f"predictions_{name}.csv"
    prediction_frame.to_csv(prediction_path, index=False)

    model_bundle = {
        "model": final_model,
        "selected_alpha": final_alpha,
        "feature_names": feature_names,
        "preprocessing_state": prep_state,
        "modalities": modalities,
        "l1_ratio": L1_RATIO,
        "training_sample_ids": train_ids,
        "test_sample_ids": test_ids,
        "method_note": (
            "RFS Coxnet model; all preprocessing fitted on outer training data; "
            "CNA/RNA/methylation selected by training-set variance only."
        ),
    }
    model_path = MODELS / f"coxnet_{name}.joblib"
    joblib.dump(model_bundle, model_path, compress=3)

    result: dict[str, Any] = {
        "experiment": name,
        "modalities": "+".join(modalities),
        "split_file": split_filename,
        "n_train": len(train_frame),
        "n_test": len(test_frame),
        "n_features_after_preprocessing": len(feature_names),
        "l1_ratio": L1_RATIO,
        "selected_alpha_inner": best_alpha,
        "selected_alpha_final": final_alpha,
        "inner_validation_c_index": inner_c,
        "test_harrell_c_index": score,
        "test_c_index_bootstrap_95ci_low": ci_low,
        "test_c_index_bootstrap_95ci_high": ci_high,
        "nonzero_coefficients": int(np.count_nonzero(np.abs(coef) > 1e-10)),
        "model_file": str(model_path),
        "prediction_file": str(prediction_path),
        "coefficient_file": str(coefficient_path),
    }
    result.update(dynamic)
    print(f"\n  TEST Harrell C-index: {score:.4f} (bootstrap 95% CI {ci_low:.4f}–{ci_high:.4f})")
    for metric, value in dynamic.items():
        print(f"  {metric}: {value:.4f}")
    print(f"  Features used: {len(feature_names):,}; nonzero coefficients: {result['nonzero_coefficients']:,}")
    print(f"  Saved model: {model_path}")
    print(f"  Saved predictions: {prediction_path}")
    print(f"  Saved coefficients: {coefficient_path}")
    if caught:
        print(f"  Note: {len(caught)} convergence/fit warning(s) during final fit.")

    # Keep a compact path record for reproducibility.
    tuning_path = RESULTS / f"alpha_validation_{name}.json"
    with open(tuning_path, "w", encoding="utf-8") as f:
        json.dump(tuning, f, indent=2)

    del x_train, x_test, final_model, model_bundle, coefficient_frame, prediction_frame
    gc.collect()
    return result


def main() -> None:
    print("===== METABRIC COXNET SURVIVAL BENCHMARK =====")
    print("RFS endpoint: event=1 means recurrence; event=0 is right-censored.")
    print("Preprocessing is fitted only on training partitions.")
    print(
        "Variance caps:",
        {k: v for k, v in TOP_VARIANCE_FEATURES.items()},
        "(None means retain all non-constant features)",
    )
    print("Loading feature matrices; this may require several hundred MB of RAM.")
    blocks = load_feature_matrices()

    results: list[dict[str, Any]] = []
    experiment_number = 0
    for name, modalities, split_file in PRIMARY_EXPERIMENTS + METHYLATION_EXPERIMENTS:
        experiment_number += 1
        result = run_experiment(
            name,
            modalities,
            split_file,
            blocks,
            RANDOM_SEED,
        )
        results.append(result)
        pd.DataFrame(results).to_csv(RESULTS / "coxnet_ablation_results.csv", index=False)

    summary_path = RESULTS / "coxnet_ablation_results.csv"
    pd.DataFrame(results).to_csv(summary_path, index=False)
    print("\n===== BENCHMARK COMPLETE =====")
    print(f"Results table: {summary_path}")
    print(pd.DataFrame(results)[[
        "experiment", "n_test", "n_features_after_preprocessing",
        "test_harrell_c_index", "test_c_index_bootstrap_95ci_low",
        "test_c_index_bootstrap_95ci_high", "nonzero_coefficients",
    ]].to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}")
        raise
