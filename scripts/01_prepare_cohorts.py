#!/usr/bin/env python3
"""Create METABRIC cohort manifests from cBioPortal clinical and case-list files.

Expected project layout:
  <project_root>/brca_metabric/*
  <project_root>/brca_metabric/case_lists/*
  <project_root>/scripts/01_prepare_cohorts.py

No patient-level source data is committed to Git. Download the METABRIC study
locally before running this script.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "brca_metabric"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def read_case_list(filename: str) -> set[str]:
    path = DATA / "case_lists" / filename
    if not path.exists():
        raise FileNotFoundError(path)
    ids: set[str] = set()
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if line.startswith("case_list_ids:"):
                ids.update(line.split(":", 1)[1].split())
    if not ids:
        raise ValueError(f"No case_list_ids found in {path}")
    return ids


def read_matrix_ids(filename: str, start_col: int) -> set[str]:
    path = DATA / filename
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig") as handle:
        header = handle.readline().rstrip("\r\n").split("\t")
    return set(header[start_col:])


def read_cbio_clinical(filename: str) -> list[dict[str, str]]:
    path = DATA / filename
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for _ in range(4):
            next(handle, None)
        return list(csv.DictReader(handle, delimiter="\t"))


def main() -> None:
    patient_rows = read_cbio_clinical("data_clinical_patient.txt")
    sample_rows = read_cbio_clinical("data_clinical_sample.txt")
    patients = {
        str(row["PATIENT_ID"]).strip(): row
        for row in patient_rows if row.get("PATIENT_ID")
    }
    sample_to_patient = {
        str(row["SAMPLE_ID"]).strip(): str(row["PATIENT_ID"]).strip()
        for row in sample_rows
        if row.get("SAMPLE_ID") and row.get("PATIENT_ID")
    }
    clinical_ids = set(sample_to_patient)

    sequenced = read_case_list("cases_sequenced.txt")
    official_complete = read_case_list("cases_complete.txt")
    cna_ids = read_matrix_ids("data_cna.txt", 2)
    rna_ids = read_matrix_ids("data_mrna_illumina_microarray.txt", 2)
    methylation_ids = read_matrix_ids("data_methylation_promoters_rrbs.txt", 1)

    panel_path = DATA / "data_gene_panel_matrix.txt"
    if not panel_path.exists():
        raise FileNotFoundError(panel_path)
    with panel_path.open(encoding="utf-8-sig", newline="") as handle:
        panel_rows = list(csv.DictReader(handle, delimiter="\t"))
    panel_map = {
        str(row["SAMPLE_ID"]).strip(): str(row.get("mutations", "")).strip()
        for row in panel_rows if row.get("SAMPLE_ID")
    }
    panel_ids = {sample for sample, panel in panel_map.items() if panel and panel != "NA"}

    mutation_records: set[str] = set()
    mutation_path = DATA / "data_mutations.txt"
    with mutation_path.open(encoding="utf-8-sig", newline="") as handle:
        next(handle, None)  # cBioPortal #Sequenced_Samples comment/header
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            sample = (row.get("Tumor_Sample_Barcode") or "").strip()
            if sample:
                mutation_records.add(sample)

    expanded = clinical_ids & sequenced & panel_ids & cna_ids & rna_ids
    primary = official_complete & expanded
    cohorts = {
        "cohort_primary_complete.csv": primary,
        "cohort_expanded_matrix.csv": expanded,
        "cohort_primary_complete_methylation.csv": primary & methylation_ids,
        "cohort_expanded_methylation.csv": expanded & methylation_ids,
    }

    print("===== METABRIC COHORT PREPARATION =====")
    print(f"Clinical samples: {len(clinical_ids):,}")
    print(f"Official sequenced/panel samples: {len(sequenced & panel_ids):,}")
    print(f"Samples with mutation records: {len(mutation_records & panel_ids):,}")
    print(f"Panel samples without mutation rows: {len(panel_ids - mutation_records):,}")
    print(f"MAF records outside official panel: {len(mutation_records - panel_ids):,}")

    for filename, sample_ids in cohorts.items():
        records = []
        for sample_id in sorted(sample_ids):
            patient_id = sample_to_patient[sample_id]
            clinical = patients.get(patient_id)
            if clinical is None:
                raise ValueError(f"No patient-level clinical record for {patient_id}")
            status = (clinical.get("RFS_STATUS") or "").strip()
            raw_months = (clinical.get("RFS_MONTHS") or "").strip()
            try:
                months = float(raw_months)
            except (ValueError, TypeError):
                months = None
            event = 1 if status == "1:Recurred" else 0 if status == "0:Not Recurred" else None
            valid_time = months is not None and months >= 0
            records.append({
                "PATIENT_ID": patient_id,
                "SAMPLE_ID": sample_id,
                "PANEL": panel_map.get(sample_id, ""),
                "HAS_MUTATION_RECORD": int(sample_id in mutation_records),
                "RFS_MONTHS": months,
                "RFS_STATUS_RAW": status,
                "RFS_EVENT": "" if event is None else event,
                "SURVIVAL_ELIGIBLE": int(event is not None and valid_time),
                "ZERO_MONTH_FOLLOWUP": int(valid_time and months == 0),
            })
        frame = pd.DataFrame(records)
        if frame.empty:
            raise ValueError(f"Cohort {filename} is empty")
        destination = OUT / filename
        frame.to_csv(destination, index=False)
        valid = frame[frame["SURVIVAL_ELIGIBLE"] == 1]
        outcomes = Counter(frame["RFS_STATUS_RAW"].astype(str))
        print(f"\n{filename}: {len(frame):,} samples")
        print(f"  RFS status counts: {dict(outcomes)}")
        print(f"  Survival-eligible rows: {len(valid):,}")
        print(f"  Saved: {destination}")

    print("\nCohort manifests generated. Source data remains local and unmodified.")


if __name__ == "__main__":
    main()
