# Initial METABRIC Coxnet benchmark (preliminary)

These are the first held-out test-set results reported by the project run. The primary endpoint is relapse-free survival (RFS), with recurrence coded as the event and non-recurrence treated as right-censored.

| Experiment | Test n | Harrell C-index | Bootstrap 95% CI |
|---|---:|---:|---:|
| Clinical only | 374 | 0.6622 | 0.6159–0.7045 |
| Clinical + mutations | 374 | 0.6613 | 0.6153–0.7065 |
| Clinical + CNA | 374 | 0.6677 | 0.6168–0.7089 |
| Clinical + RNA | 374 | 0.6813 | 0.6339–0.7251 |
| Core multi-omic (clinical + DNA + CNA + RNA) | 374 | 0.6806 | 0.6333–0.7248 |
| Core, methylation-matched subset | 276 | 0.6717 | 0.6169–0.7170 |
| Full model including methylation | 276 | 0.6370 | 0.5775–0.6861 |

## Paired test-set comparisons

| Comparison | Delta in C-index | Paired bootstrap 95% CI |
|---|---:|---:|
| Clinical + mutations vs clinical | -0.0010 | -0.0139 to +0.0123 |
| Clinical + CNA vs clinical | +0.0054 | -0.0052 to +0.0164 |
| Clinical + RNA vs clinical | +0.0191 | -0.0015 to +0.0385 |
| Core multi-omic vs clinical + RNA | -0.0008 | -0.0027 to +0.0009 |
| Full + methylation vs matched core | -0.0347 | -0.0795 to +0.0101 |

## Interpretation and limitations

- Clinical + RNA had the highest point estimate in this initial benchmark, but the paired 95% confidence interval for its improvement over clinical-only includes zero. Do not describe the improvement as statistically established.
- Adding all modalities did not improve the point estimate over clinical + RNA in this split.
- The methylation-augmented model performed worse in this run and produced a convergence/fit warning; investigate missingness, feature processing and regularization before drawing biological conclusions.
- These are internal METABRIC results from one held-out split, not external validation or evidence of clinical utility.
- The displayed risk score is a relative Cox model score, not a calibrated recurrence probability. Estimated survival probabilities are model estimates and have not been established as calibrated individual prognoses.
- A separate repeated/nested cross-validation analysis and independent external validation remain pending.
