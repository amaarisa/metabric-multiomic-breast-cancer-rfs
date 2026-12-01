#!/usr/bin/env python3
"""Integrate METABRIC modalities for the official complete-case cohort.

Expected location: <project_root>/scripts/02_integrate_modalities.py
Expected input files: <project_root>/brca_metabric/*
Output: <project_root>/outputs/features/*.csv.gz

This script creates separate, sample-aligned feature matrices. It deliberately
keeps modalities separate and does not perform feature selection or model fitting.
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "brca_metabric"
OUT = ROOT / "outputs" / "features"
OUT.mkdir(parents=True, exist_ok=True)

PRIMARY_MANIFEST = ROOT / "outputs" / "cohort_primary_complete.csv"
METHYLATION_MANIFEST = ROOT / "outputs" / "cohort_primary_complete_methylation.csv"

# Baseline clinical/pathology variables available at diagnosis. Deliberately
# exclude survival outcomes, vital status, post-diagnosis treatments, molecular
# subtype labels, and TMB (which belongs to the molecular/genomic track).
PATIENT_FEATURES = [
    "AGE_AT_DIAGNOSIS",
    "LYMPH_NODES_EXAMINED_POSITIVE",
    "NPI",
    "CELLULARITY",
    "COHORT",
    "ER_IHC",
    "HER2_SNP6",
    "INFERRED_MENOPAUSAL_STATE",
    "SEX",
    "LATERALITY",
]

SAMPLE_FEATURES = [
    "CANCER_TYPE_DETAILED",
    "ER_STATUS",
    "HER2_STATUS",
    "GRADONCOTREE_CODE",
    "PR_STATUS",
    "SAMPLE_TYPE",
    "TUMOR_SIZE",
    "TUMOR_STAGE",
]


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def read_manifest(path: Path) -> pd.DataFrame:
    require_file(path)
    frame = pd.read_csv(path, dtype={"PATIENT_ID": "string", "SAMPLE_ID": "string"})
    required = {"PATIENT_ID", "SAMPLE_ID", "RFS_MONTHS", "RFS_STATUS_RAW", "RFS_EVENT"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest {path.name} is missing columns: {sorted(missing)}")
    if frame["SAMPLE_ID"].duplicated().any():
        raise ValueError(f"Duplicate SAMPLE_ID values in {path.name}")
    return frame


def read_cbio_clinical(path: Path) -> pd.DataFrame:
    require_file(path)
    # cBioPortal clinical files have four metadata/comment rows before the header.
    return pd.read_csv(path, sep="\t", skiprows=4, dtype="string", low_memory=False)


def write_matrix(frame: pd.DataFrame, filename: str) -> None:
    if frame.index.name != "SAMPLE_ID":
        frame.index.name = "SAMPLE_ID"
    path = OUT / filename
    frame.to_csv(path, compression="gzip", index=True, index_label="SAMPLE_ID")
    print(f"Saved {filename}: {frame.shape[0]:,} samples x {frame.shape[1]:,} features")


def load_gene_matrix(
    filename: str,
    sample_ids: list[str],
    prefix: str,
    gene_column: str = "Hugo_Symbol",
) -> pd.DataFrame:
    """Load a genes-by-samples cBioPortal matrix and return samples-by-genes."""
    path = DATA / filename
    require_file(path)

    header = pd.read_csv(path, sep="\t", nrows=0).columns.astype(str).tolist()
    if gene_column not in header:
        raise ValueError(f"{gene_column!r} not found in {filename}")

    header_set = set(header)
    missing_samples = sorted(set(sample_ids) - header_set)
    if missing_samples:
        raise ValueError(
            f"{filename} is missing {len(missing_samples)} cohort samples. "
            f"Examples: {missing_samples[:10]}"
        )

    # Read only the selected cohort columns, not all samples in the study.
    sample_columns = [column for column in header if column in set(sample_ids)]
    usecols = [gene_column] + sample_columns
    dtype = {column: np.float32 for column in sample_columns}

    print(f"Reading {filename} for {len(sample_columns):,} samples ...", flush=True)
    matrix = pd.read_csv(
        path,
        sep="\t",
        usecols=usecols,
        dtype=dtype,
        low_memory=False,
    )

    genes = matrix[gene_column].astype("string").fillna("UNKNOWN_GENE")
    matrix = matrix.drop(columns=[gene_column])
    matrix.index = genes

    # Some assay files can contain repeated gene symbols/probes. Collapse them
    # to one gene-level feature using the mean across probes.
    if matrix.index.has_duplicates:
        duplicate_count = int(matrix.index.duplicated(keep="first").sum())
        print(f"  Collapsing {duplicate_count:,} duplicate gene-symbol rows by mean")
        matrix = matrix.groupby(level=0, sort=False).mean()

    # Ensure a stable and explicit sample order matching the manifest.
    matrix = matrix.reindex(columns=sample_ids)
    matrix = matrix.apply(pd.to_numeric, errors="coerce").astype(np.float32)
    sample_by_gene = matrix.transpose()
    sample_by_gene.index = sample_by_gene.index.astype(str)
    sample_by_gene.index.name = "SAMPLE_ID"
    sample_by_gene.columns = [f"{prefix}{str(gene)}" for gene in sample_by_gene.columns]

    del matrix
    gc.collect()
    return sample_by_gene


def make_clinical_features(
    primary_ids: list[str],
) -> pd.DataFrame:
    patient = read_cbio_clinical(DATA / "data_clinical_patient.txt")
    sample = read_cbio_clinical(DATA / "data_clinical_sample.txt")

    for col in ("PATIENT_ID",):
        if col not in patient.columns or col not in sample.columns:
            raise ValueError(f"Expected {col} column in clinical files")
    if "SAMPLE_ID" not in sample.columns:
        raise ValueError("SAMPLE_ID missing from data_clinical_sample.txt")

    if patient["PATIENT_ID"].duplicated().any():
        raise ValueError("Duplicate PATIENT_ID in data_clinical_patient.txt")
    if sample["SAMPLE_ID"].duplicated().any():
        raise ValueError("Duplicate SAMPLE_ID in data_clinical_sample.txt")

    patient = patient.set_index("PATIENT_ID", drop=True)
    sample = sample.set_index("SAMPLE_ID", drop=True)

    missing_sample_ids = sorted(set(primary_ids) - set(sample.index.astype(str)))
    if missing_sample_ids:
        raise ValueError(f"Clinical sample table missing IDs: {missing_sample_ids[:10]}")

    rows: list[dict[str, object]] = []
    for sample_id in primary_ids:
        sample_row = sample.loc[sample_id]
        patient_id = str(sample_row["PATIENT_ID"])
        if patient_id not in patient.index:
            raise ValueError(f"Patient {patient_id} for sample {sample_id} not found")
        patient_row = patient.loc[patient_id]

        record: dict[str, object] = {"SAMPLE_ID": sample_id}
        for col in PATIENT_FEATURES:
            if col in patient.columns:
                record[f"CLIN_{col}"] = patient_row[col]
        for col in SAMPLE_FEATURES:
            if col in sample.columns:
                record[f"PATH_{col}"] = sample_row[col]
        rows.append(record)

    features = pd.DataFrame(rows).set_index("SAMPLE_ID")
    features.index = features.index.astype(str)
    features.index.name = "SAMPLE_ID"
    return features


def make_mutation_features(sample_ids: list[str]) -> pd.DataFrame:
    path = DATA / "data_mutations.txt"
    require_file(path)

    print("Reading mutation records ...", flush=True)
    # The first line is a cBioPortal comment with the sequenced-sample list.
    mutations = pd.read_csv(
        path,
        sep="\t",
        skiprows=1,
        usecols=["Hugo_Symbol", "Tumor_Sample_Barcode", "Variant_Classification"],
        dtype="string",
        low_memory=False,
    )
    mutations = mutations.dropna(subset=["Hugo_Symbol", "Tumor_Sample_Barcode"])
    mutations["Hugo_Symbol"] = mutations["Hugo_Symbol"].str.strip()
    mutations["Tumor_Sample_Barcode"] = mutations["Tumor_Sample_Barcode"].str.strip()
    mutations = mutations[
        mutations["Tumor_Sample_Barcode"].isin(set(sample_ids))
        & mutations["Hugo_Symbol"].ne("")
    ]

    genes = sorted(mutations["Hugo_Symbol"].dropna().unique().tolist())
    sample_position = {sample_id: i for i, sample_id in enumerate(sample_ids)}
    gene_position = {gene: j for j, gene in enumerate(genes)}
    values = np.zeros((len(sample_ids), len(genes)), dtype=np.uint8)

    pairs = mutations[["Tumor_Sample_Barcode", "Hugo_Symbol"]].drop_duplicates()
    for sample_id, gene in pairs.itertuples(index=False, name=None):
        i = sample_position.get(sample_id)
        j = gene_position.get(gene)
        if i is not None and j is not None:
            values[i, j] = 1

    frame = pd.DataFrame(
        values,
        index=pd.Index(sample_ids, name="SAMPLE_ID"),
        columns=[f"MUT_{gene}" for gene in genes],
    )

    # A zero here means no mutation record was reported in the supplied MAF
    # for a sample confirmed by the METABRIC_173 panel matrix. It is not a
    # claim that the patient is biologically mutation-free.
    print(
        "  Cohort samples with no mutation rows (zero-filled within confirmed panel):",
        int((frame.sum(axis=1) == 0).sum()),
    )
    del mutations, pairs, values
    gc.collect()
    return frame


def main() -> None:
    require_file(DATA / "data_gene_panel_matrix.txt")
    primary_manifest = read_manifest(PRIMARY_MANIFEST)
    methyl_manifest = read_manifest(METHYLATION_MANIFEST)

    primary_ids = primary_manifest["SAMPLE_ID"].astype(str).tolist()
    methyl_ids = methyl_manifest["SAMPLE_ID"].astype(str).tolist()

    # Confirm that every primary cohort sample has an explicit panel assignment.
    panel = pd.read_csv(DATA / "data_gene_panel_matrix.txt", sep="\t", dtype="string")
    if not {"SAMPLE_ID", "mutations"}.issubset(panel.columns):
        raise ValueError("Unexpected data_gene_panel_matrix.txt columns")
    panel_map = dict(zip(panel["SAMPLE_ID"].astype(str), panel["mutations"].astype(str)))
    uncovered = [sid for sid in primary_ids if panel_map.get(sid) != "METABRIC_173"]
    if uncovered:
        raise ValueError(
            f"{len(uncovered)} primary cohort samples lack METABRIC_173 panel assignment. "
            f"Examples: {uncovered[:10]}"
        )

    print("===== INTEGRATING PRIMARY COMPLETE COHORT =====")
    print(f"Primary cohort samples: {len(primary_ids):,}")
    print(f"Methylation-available primary samples: {len(methyl_ids):,}")

    # Save the outcomes/IDs separately from predictors to reduce leakage risk.
    outcome_columns = [
        "PATIENT_ID", "SAMPLE_ID", "RFS_MONTHS", "RFS_STATUS_RAW",
        "RFS_EVENT", "SURVIVAL_ELIGIBLE", "ZERO_MONTH_FOLLOWUP",
    ]
    outcome = primary_manifest[[c for c in outcome_columns if c in primary_manifest.columns]].copy()
    outcome.to_csv(OUT / "outcomes_primary.csv.gz", index=False, compression="gzip")
    print(f"Saved outcomes_primary.csv.gz: {len(outcome):,} rows")

    clinical = make_clinical_features(primary_ids)
    write_matrix(clinical, "clinical_primary.csv.gz")
    del clinical
    gc.collect()

    mutations = make_mutation_features(primary_ids)
    write_matrix(mutations, "mutations_primary.csv.gz")
    del mutations
    gc.collect()

    cna = load_gene_matrix("data_cna.txt", primary_ids, "CNA_")
    write_matrix(cna, "cna_primary.csv.gz")
    del cna
    gc.collect()

    rna = load_gene_matrix("data_mrna_illumina_microarray.txt", primary_ids, "RNA_")
    write_matrix(rna, "rna_primary.csv.gz")
    del rna
    gc.collect()

    # Methylation is prepared for the 1,378-sample intersection within the
    # official 1,866-sample primary cohort, not for the expanded 1,406 cohort.
    if not set(methyl_ids).issubset(set(primary_ids)):
        raise ValueError("Methylation manifest contains samples outside primary cohort")
    methylation = load_gene_matrix(
        "data_methylation_promoters_rrbs.txt", methyl_ids, "METHYL_"
    )
    write_matrix(methylation, "methylation_primary_subset.csv.gz")
    del methylation
    gc.collect()

    print("\n===== INTEGRATION COMPLETE =====")
    print(f"Feature files saved under: {OUT}")
    print("Modalities remain separate; no feature selection or model fitting was performed.")
    print("Outcomes are stored separately from predictor matrices.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
