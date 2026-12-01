#!/usr/bin/env python3
"""Quality-check integrated METABRIC matrices and create reproducible splits.

Expected location: <project_root>/scripts/03_quality_control_and_splits.py
Expected inputs: outputs/cohort_primary_complete.csv,
                 outputs/cohort_primary_complete_methylation.csv,
                 outputs/features/*.csv.gz

This script DOES NOT impute, scale, select features, or train models. Those
operations must be fitted on training folds only in the modelling pipeline.
"""
from __future__ import annotations

import gc
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FEATURES = OUT / "features"
SPLITS = OUT / "splits"
QC = OUT / "quality_control"
SPLITS.mkdir(parents=True, exist_ok=True)
QC.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
TEST_FRACTION = 0.20

MATRIX_FILES = {
    "clinical": "clinical_primary.csv.gz",
    "mutations": "mutations_primary.csv.gz",
    "CNA": "cna_primary.csv.gz",
    "RNA": "rna_primary.csv.gz",
    "methylation": "methylation_primary_subset.csv.gz",
}


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def load_manifest(path: Path) -> pd.DataFrame:
    require_file(path)
    df = pd.read_csv(path, dtype={"PATIENT_ID": "string", "SAMPLE_ID": "string"})
    if "SAMPLE_ID" not in df or df["SAMPLE_ID"].isna().any():
        raise ValueError(f"Invalid SAMPLE_ID column in {path.name}")
    if df["SAMPLE_ID"].duplicated().any():
        raise ValueError(f"Duplicate SAMPLE_ID values in {path.name}")
    return df


def load_outcomes() -> pd.DataFrame:
    path = FEATURES / "outcomes_primary.csv.gz"
    require_file(path)
    df = pd.read_csv(path, dtype={"PATIENT_ID": "string", "SAMPLE_ID": "string"})
    required = {"PATIENT_ID", "SAMPLE_ID", "RFS_MONTHS", "RFS_EVENT"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Outcome file missing columns: {sorted(missing)}")
    if df["SAMPLE_ID"].duplicated().any():
        raise ValueError("Duplicate SAMPLE_ID values in outcomes_primary.csv.gz")
    df["RFS_MONTHS"] = pd.to_numeric(df["RFS_MONTHS"], errors="coerce")
    df["RFS_EVENT"] = pd.to_numeric(df["RFS_EVENT"], errors="coerce")
    valid_event = df["RFS_EVENT"].isin([0, 1])
    valid_time = df["RFS_MONTHS"].notna() & np.isfinite(df["RFS_MONTHS"]) & (df["RFS_MONTHS"] >= 0)
    df["SURVIVAL_VALID"] = valid_event & valid_time
    return df


def audit_matrix(modality: str, filename: str, expected_ids: set[str]) -> tuple[dict, list[dict]]:
    path = FEATURES / filename
    require_file(path)
    print(f"\nAuditing {modality}: {filename}", flush=True)
    frame = pd.read_csv(path, compression="gzip", index_col=0, low_memory=False)
    frame.index = frame.index.astype(str)
    frame.index.name = "SAMPLE_ID"

    if frame.index.duplicated().any():
        duplicates = frame.index[frame.index.duplicated()].unique().tolist()[:10]
        raise ValueError(f"{modality} has duplicate sample IDs: {duplicates}")

    actual_ids = set(frame.index)
    if actual_ids != expected_ids:
        only_expected = sorted(expected_ids - actual_ids)[:10]
        only_actual = sorted(actual_ids - expected_ids)[:10]
        raise ValueError(
            f"{modality} row IDs do not match expected cohort. "
            f"Missing examples={only_expected}; extra examples={only_actual}"
        )

    n_rows, n_cols = frame.shape
    if modality == "clinical":
        print("  Clinical predictors included:")
        for col in frame.columns:
            print(f"    - {col}")
    missing_counts = frame.isna().sum(axis=0)
    unique_counts = frame.nunique(axis=0, dropna=True)
    total_missing = int(missing_counts.sum())
    all_missing = int(missing_counts.eq(n_rows).sum())
    constant = int(unique_counts.le(1).sum())

    feature_rows = []
    for col in frame.columns:
        miss = int(missing_counts[col])
        nunique = int(unique_counts[col])
        feature_rows.append({
            "modality": modality,
            "feature": str(col),
            "missing_count": miss,
            "missing_fraction": miss / n_rows if n_rows else np.nan,
            "unique_nonmissing_values": nunique,
            "is_constant_or_all_missing": int(nunique <= 1),
            "is_all_missing": int(miss == n_rows),
        })

    non_numeric_cells = 0
    fractional_cna_cells = 0
    invalid_mutation_values = 0
    numeric = None

    if modality != "clinical":
        numeric = frame.apply(pd.to_numeric, errors="coerce")
        conversion_failures = numeric.isna() & frame.notna()
        non_numeric_cells = int(conversion_failures.to_numpy().sum())
        values = numeric.to_numpy(dtype=np.float32, copy=False)
        if modality == "CNA":
            finite = values[np.isfinite(values)]
            fractional_cna_cells = int(np.count_nonzero(np.abs(finite - np.rint(finite)) > 1e-5))
        elif modality == "mutations":
            finite = values[np.isfinite(values)]
            invalid_mutation_values = int(np.count_nonzero(~np.isin(finite, [0.0, 1.0])))
        del numeric, values

    summary = {
        "modality": modality,
        "rows": n_rows,
        "features": n_cols,
        "missing_cells": total_missing,
        "missing_fraction": total_missing / (n_rows * n_cols) if n_rows and n_cols else 0.0,
        "all_missing_features": all_missing,
        "constant_or_all_missing_features": constant,
        "non_numeric_cells_in_numeric_modality": non_numeric_cells,
        "fractional_CNA_cells_after_duplicate_gene_collapse": fractional_cna_cells,
        "mutation_values_not_0_or_1": invalid_mutation_values,
        "row_id_match": True,
    }

    print(
        f"  {n_rows:,} rows x {n_cols:,} features | "
        f"missing={total_missing:,} | constant/all-missing={constant:,}"
    )
    if modality == "CNA":
        print(f"  Fractional CNA values (from duplicate-symbol averaging): {fractional_cna_cells:,}")
    if modality == "mutations":
        print(f"  Mutation values outside 0/1: {invalid_mutation_values:,}")

    del frame, missing_counts, unique_counts
    gc.collect()
    return summary, feature_rows


def stratified_split(ids: np.ndarray, events: np.ndarray, seed: int) -> np.ndarray:
    """Return labels aligned to ids; split event and censored strata separately."""
    rng = np.random.default_rng(seed)
    labels = np.full(len(ids), "train", dtype=object)
    for event_value in (0, 1):
        positions = np.flatnonzero(events == event_value)
        if len(positions) < 2:
            raise ValueError(f"Not enough samples in RFS_EVENT={event_value} for a split")
        shuffled = rng.permutation(positions)
        n_test = max(1, int(math.ceil(len(shuffled) * TEST_FRACTION)))
        if n_test >= len(shuffled):
            n_test = len(shuffled) - 1
        labels[shuffled[:n_test]] = "test"
    return labels


def make_split(name: str, outcomes: pd.DataFrame, allowed_ids: set[str], seed: int) -> pd.DataFrame:
    eligible = outcomes.loc[
        outcomes["SURVIVAL_VALID"] & outcomes["SAMPLE_ID"].isin(allowed_ids),
        ["PATIENT_ID", "SAMPLE_ID", "RFS_MONTHS", "RFS_EVENT"],
    ].copy()
    eligible = eligible.sort_values("SAMPLE_ID").reset_index(drop=True)
    if eligible.empty:
        raise ValueError(f"No survival-eligible samples for split {name}")

    ids = eligible["SAMPLE_ID"].astype(str).to_numpy()
    events = eligible["RFS_EVENT"].astype(int).to_numpy()
    eligible["SPLIT"] = stratified_split(ids, events, seed)
    out_path = SPLITS / f"split_{name}.csv"
    eligible.to_csv(out_path, index=False)

    print(f"\n{name} split: {len(eligible):,} survival-eligible samples")
    for part in ("train", "test"):
        sub = eligible.loc[eligible["SPLIT"] == part]
        event_count = int((sub["RFS_EVENT"] == 1).sum())
        censored_count = int((sub["RFS_EVENT"] == 0).sum())
        print(
            f"  {part}: n={len(sub):,}, events={event_count:,}, "
            f"censored={censored_count:,}, median RFS={sub['RFS_MONTHS'].median():.2f} months"
        )
    print(f"  Saved: {out_path}")
    return eligible


def main() -> None:
    print("===== METABRIC FEATURE QUALITY CONTROL =====")
    primary_manifest = load_manifest(OUT / "cohort_primary_complete.csv")
    methyl_manifest = load_manifest(OUT / "cohort_primary_complete_methylation.csv")
    outcomes = load_outcomes()

    primary_ids = set(primary_manifest["SAMPLE_ID"].astype(str))
    methyl_ids = set(methyl_manifest["SAMPLE_ID"].astype(str))
    if not methyl_ids.issubset(primary_ids):
        raise ValueError("Methylation manifest contains samples outside primary cohort")

    expected = {
        "clinical": primary_ids,
        "mutations": primary_ids,
        "CNA": primary_ids,
        "RNA": primary_ids,
        "methylation": methyl_ids,
    }

    qc_summaries = []
    feature_summaries = []
    for modality, filename in MATRIX_FILES.items():
        summary, feature_rows = audit_matrix(modality, filename, expected[modality])
        qc_summaries.append(summary)
        feature_summaries.extend(feature_rows)

    qc_path = QC / "modality_summary.csv"
    pd.DataFrame(qc_summaries).to_csv(qc_path, index=False)
    feature_path = QC / "feature_summary.csv.gz"
    pd.DataFrame(feature_summaries).to_csv(feature_path, index=False, compression="gzip")
    print(f"\nSaved modality QC: {qc_path}")
    print(f"Saved feature QC: {feature_path}")

    eligible_ids = set(outcomes.loc[outcomes["SURVIVAL_VALID"], "SAMPLE_ID"].astype(str))
    primary_split = make_split("primary", outcomes, primary_ids, RANDOM_SEED)
    methyl_split = make_split("primary_methylation", outcomes, methyl_ids, RANDOM_SEED + 1)

    # A paired core-only baseline split on the exact methylation subset permits
    # fair comparison against the model that additionally includes methylation.
    print("\nThe methylation comparison uses the same patient split for all models")
    print("trained/evaluated within the methylation-available subset.")

    # Confirm the one primary-cohort patient with an unknown RFS status is not
    # silently assigned to train/test; it remains in feature matrices for provenance.
    excluded = sorted(primary_ids - eligible_ids)
    print(f"\nPrimary cohort rows excluded from survival modelling: {len(excluded)}")
    print(f"Excluded SAMPLE_IDs: {excluded}")
    zero_time = outcomes.loc[
        outcomes["SURVIVAL_VALID"] & outcomes["RFS_MONTHS"].eq(0),
        "SAMPLE_ID",
    ].astype(str).tolist()
    print(f"Zero-month follow-up retained (scikit-survival permits time=0 by default): {zero_time}")

    print("\n===== QUALITY CONTROL AND SPLITS COMPLETE =====")
    print(f"QC outputs: {QC}")
    print(f"Split outputs: {SPLITS}")
    print("No imputation, scaling, feature selection, or model fitting was performed.")


if __name__ == "__main__":
    main()
