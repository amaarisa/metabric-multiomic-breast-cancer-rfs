# Project status at initial repository snapshot

## Implemented
- METABRIC cohort selection and patient-level manifest creation.
- Integration of clinical/pathology, panel mutation, CNA, mRNA expression and promoter methylation features.
- CNA duplicate-symbol handling that preserves source rows as separate features.
- Feature QC and fixed train/test split generation.
- Initial seven-experiment Coxnet RFS benchmark.
- Paired bootstrap comparisons on shared held-out test subjects.
- Streamlit survival explorer connected to a patient-profile-prefill ASCO RAG workflow.

## Pending / research limitations
- Repeated or nested cross-validation for robustness.
- Investigation of methylation missingness and Coxnet convergence.
- Random Survival Forest and other survival model benchmarks.
- More advanced multimodal fusion experiments.
- Molecular attribution/explainability integration into the RAG prompt.
- External validation on an independent cohort such as TCGA-BRCA, with a carefully harmonised endpoint and features.
- Calibration and clinical utility evaluation before any clinical claims.
