#!/usr/bin/env python3
"""Rebuild the primary CNA matrix without averaging duplicate gene-symbol rows.

Place at <project_root>/scripts/02b_rebuild_cna_preserving_duplicate_rows.py
Run after Script 02 and before re-running Script 03.

cBioPortal CNA calls are discrete (-2, -1, 0, 1, 2). The integration script's
mean aggregation created fractional values for duplicate gene symbols. This
script instead retains every source row and suffixes repeated symbols so that
no CNA call is averaged away.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import gc

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "brca_metabric"
OUT = ROOT / "outputs" / "features"
MANIFEST = ROOT / "outputs" / "cohort_primary_complete.csv"
SOURCE = DATA / "data_cna.txt"
DEST = OUT / "cna_primary.csv.gz"


def main() -> None:
    for path in (SOURCE, MANIFEST):
        if not path.exists():
            raise FileNotFoundError(path)

    manifest = pd.read_csv(MANIFEST, dtype={"SAMPLE_ID": "string"})
    sample_ids = manifest["SAMPLE_ID"].astype(str).tolist()
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Duplicate sample IDs in primary cohort manifest")

    header = pd.read_csv(SOURCE, sep="\t", nrows=0).columns.astype(str).tolist()
    if "Hugo_Symbol" not in header:
        raise ValueError("Hugo_Symbol column not found in data_cna.txt")
    missing = sorted(set(sample_ids) - set(header))
    if missing:
        raise ValueError(f"{len(missing)} cohort samples missing from CNA file: {missing[:10]}")

    usecols = ["Hugo_Symbol"] + sample_ids
    dtype = {sample_id: np.float32 for sample_id in sample_ids}
    print(f"Reading source CNA calls for {len(sample_ids):,} patients ...", flush=True)
    frame = pd.read_csv(
        SOURCE,
        sep="\t",
        usecols=usecols,
        dtype=dtype,
        low_memory=False,
    )

    counts: Counter[str] = Counter()
    feature_names: list[str] = []
    raw_genes = frame["Hugo_Symbol"].astype("string").fillna("UNKNOWN_GENE").tolist()
    for row_number, gene in enumerate(raw_genes, start=1):
        gene = str(gene).strip() or f"UNKNOWN_GENE_ROW{row_number}"
        counts[gene] += 1
        occurrence = counts[gene]
        if occurrence == 1:
            feature_names.append(f"CNA_{gene}")
        else:
            feature_names.append(f"CNA_{gene}__DUP{occurrence}")

    values = frame[sample_ids].to_numpy(dtype=np.float32, copy=True)
    unique_calls = set(np.unique(values[np.isfinite(values)]).tolist())
    allowed = {-2.0, -1.0, 0.0, 1.0, 2.0}
    unexpected = sorted(unique_calls - allowed)
    if unexpected:
        raise ValueError(f"Unexpected non-discrete CNA calls in source: {unexpected[:20]}")

    sample_by_feature = pd.DataFrame(
        values.T,
        index=pd.Index(sample_ids, name="SAMPLE_ID"),
        columns=feature_names,
    )
    sample_by_feature.to_csv(DEST, compression="gzip", index=True, index_label="SAMPLE_ID")

    duplicate_rows = sum(count - 1 for count in counts.values() if count > 1)
    duplicate_symbols = sum(1 for count in counts.values() if count > 1)
    print("\n===== CNA REBUILD COMPLETE =====")
    print(f"Patients: {sample_by_feature.shape[0]:,}")
    print(f"Source CNA rows / retained features: {sample_by_feature.shape[1]:,}")
    print(f"Gene symbols with duplicate rows: {duplicate_symbols}")
    print(f"Additional duplicate rows preserved: {duplicate_rows}")
    print(f"Discrete CNA calls observed: {sorted(unique_calls)}")
    print(f"Saved: {DEST}")
    print("Duplicate gene-symbol rows are preserved as separate features; no averaging performed.")

    del frame, values, sample_by_feature
    gc.collect()


if __name__ == "__main__":
    main()
