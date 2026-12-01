#!/usr/bin/env python3
"""Paired bootstrap comparison of held-out METABRIC Coxnet predictions.

Run from anywhere inside the project after Script 04 has completed:
    python scripts/07_paired_model_comparison.py

The script compares models only when their predictions contain the same
held-out SAMPLE_IDs, and resamples those patients in paired fashion.
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "results"
N_BOOTSTRAP = 3000
SEED = 20261123

REQUIRED = ["SAMPLE_ID", "RFS_MONTHS", "RFS_EVENT", "risk_score"]
COMPARISONS = [
    ("clinical_only", "clinical_plus_mutations", "Clinical + mutations vs clinical"),
    ("clinical_only", "clinical_plus_CNA", "Clinical + CNA vs clinical"),
    ("clinical_only", "clinical_plus_RNA", "Clinical + RNA vs clinical"),
    ("clinical_plus_RNA", "core_multiomic", "Core multi-omic vs clinical + RNA"),
    (
        "core_multiomic_matched_methyl_subset",
        "full_multiomic_with_methylation",
        "Full multi-omic + methylation vs matched core",
    ),
]


def load_prediction(name: str) -> pd.DataFrame:
    path = RESULTS / f"predictions_{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")
    frame = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    if frame["SAMPLE_ID"].duplicated().any():
        raise ValueError(f"Duplicate SAMPLE_ID rows in {path.name}")
    frame = frame[REQUIRED].copy()
    frame["SAMPLE_ID"] = frame["SAMPLE_ID"].astype(str)
    frame["RFS_MONTHS"] = pd.to_numeric(frame["RFS_MONTHS"], errors="coerce")
    frame["RFS_EVENT"] = pd.to_numeric(frame["RFS_EVENT"], errors="coerce")
    frame["risk_score"] = pd.to_numeric(frame["risk_score"], errors="coerce")
    frame = frame.dropna(subset=["RFS_MONTHS", "RFS_EVENT", "risk_score"])
    frame["RFS_EVENT"] = frame["RFS_EVENT"].astype(int).astype(bool)
    if not set(frame["RFS_EVENT"].unique()).issubset({False, True}):
        raise ValueError(f"Unexpected event coding in {path.name}")
    if (frame["RFS_MONTHS"] < 0).any():
        raise ValueError(f"Negative follow-up time in {path.name}")
    return frame


def c_index(frame: pd.DataFrame, score_col: str = "risk_score") -> float:
    return float(
        concordance_index_censored(
            frame["RFS_EVENT"].to_numpy(dtype=bool),
            frame["RFS_MONTHS"].to_numpy(dtype=float),
            frame[score_col].to_numpy(dtype=float),
        )[0]
    )


def paired_bootstrap_delta(
    merged: pd.DataFrame,
    reference_col: str,
    candidate_col: str,
    n_bootstrap: int,
    seed: int,
) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(seed)
    n = len(merged)
    deltas: list[float] = []
    event = merged["RFS_EVENT"].to_numpy(dtype=bool)
    time = merged["RFS_MONTHS"].to_numpy(dtype=float)
    ref = merged[reference_col].to_numpy(dtype=float)
    cand = merged[candidate_col].to_numpy(dtype=float)

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        try:
            c_ref = concordance_index_censored(event[idx], time[idx], ref[idx])[0]
            c_cand = concordance_index_censored(event[idx], time[idx], cand[idx])[0]
        except (ValueError, ZeroDivisionError):
            continue
        if np.isfinite(c_ref) and np.isfinite(c_cand):
            deltas.append(float(c_cand - c_ref))

    return np.asarray(deltas, dtype=float), len(deltas)


def main() -> None:
    print("===== PAIRED COXNET TEST-SET COMPARISONS =====")
    print(f"Bootstrap replicates requested: {N_BOOTSTRAP:,}")
    print("Positive delta means the candidate model has a higher C-index.")
    print("These are paired, test-set comparisons; they do not replace external validation.\n")

    cache: dict[str, pd.DataFrame] = {}
    rows: list[dict] = []

    for i, (reference, candidate, label) in enumerate(COMPARISONS):
        if reference not in cache:
            cache[reference] = load_prediction(reference)
        if candidate not in cache:
            cache[candidate] = load_prediction(candidate)

        ref = cache[reference].rename(columns={"risk_score": "risk_reference"})
        cand = cache[candidate].rename(columns={"risk_score": "risk_candidate"})
        merged = ref.merge(
            cand[["SAMPLE_ID", "RFS_MONTHS", "RFS_EVENT", "risk_candidate"]],
            on="SAMPLE_ID",
            how="inner",
            suffixes=("_ref", "_cand"),
            validate="one_to_one",
        )

        # Verify shared test population and identical outcomes.
        if len(merged) != len(ref) or len(merged) != len(cand):
            raise ValueError(
                f"Test patient sets differ for '{label}': "
                f"reference={len(ref)}, candidate={len(cand)}, overlap={len(merged)}."
            )
        if not np.allclose(
            merged["RFS_MONTHS_ref"].to_numpy(dtype=float),
            merged["RFS_MONTHS_cand"].to_numpy(dtype=float),
            equal_nan=True,
        ):
            raise ValueError(f"RFS_MONTHS differ between models for '{label}'")
        if not np.array_equal(
            merged["RFS_EVENT_ref"].to_numpy(dtype=bool),
            merged["RFS_EVENT_cand"].to_numpy(dtype=bool),
        ):
            raise ValueError(f"RFS_EVENT differs between models for '{label}'")

        # Normalize outcome column names for the metric function.
        merged["RFS_MONTHS"] = merged["RFS_MONTHS_ref"]
        merged["RFS_EVENT"] = merged["RFS_EVENT_ref"].astype(bool)

        ref_c = c_index(merged.rename(columns={"risk_reference": "risk_score"}))
        cand_c = c_index(merged.rename(columns={"risk_candidate": "risk_score"}))
        delta = cand_c - ref_c
        boot, valid_boot = paired_bootstrap_delta(
            merged,
            "risk_reference",
            "risk_candidate",
            N_BOOTSTRAP,
            SEED + i,
        )
        if valid_boot < 100:
            raise RuntimeError(
                f"Only {valid_boot} valid bootstrap replicates for '{label}'."
            )
        lo, hi = np.quantile(boot, [0.025, 0.975])
        prob_positive = float(np.mean(boot > 0))

        rows.append({
            "comparison": label,
            "reference_model": reference,
            "candidate_model": candidate,
            "n_test": len(merged),
            "reference_c_index": ref_c,
            "candidate_c_index": cand_c,
            "delta_candidate_minus_reference": delta,
            "paired_bootstrap_95ci_low": float(lo),
            "paired_bootstrap_95ci_high": float(hi),
            "bootstrap_fraction_delta_positive": prob_positive,
            "valid_bootstrap_replicates": valid_boot,
        })

        print(label)
        print(f"  Test patients: {len(merged)}")
        print(f"  Reference C-index: {ref_c:.4f}")
        print(f"  Candidate C-index: {cand_c:.4f}")
        print(f"  Paired delta: {delta:+.4f}")
        print(f"  Paired bootstrap 95% CI: {lo:+.4f} to {hi:+.4f}")
        print(f"  Bootstrap fraction delta > 0: {prob_positive:.3f}")
        print()

    output = RESULTS / "paired_model_comparisons.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Saved paired comparison table: {output}")
    print("Interpretation: a paired 95% interval spanning zero does not establish a reliable difference.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
