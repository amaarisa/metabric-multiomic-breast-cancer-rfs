# METABRIC Multi-Omic Breast Cancer RFS Research Pipeline

A research prototype that integrates clinical and molecular data from the cBioPortal METABRIC breast cancer study, trains Cox Elastic Net survival models, compares modality combinations, and provides a Streamlit interface that can pass a selected METABRIC patient's profile and model context to an ASCO-guideline RAG assistant.

> **Research use only.** This project is not clinically validated and must not be used to make patient-care decisions. Model outputs are exploratory retrospective estimates, not medical advice or calibrated individual prognoses.

## What is included

- Patient cohort manifest preparation from cBioPortal case lists and clinical files.
- Clinical, mutation, CNA, RNA and methylation feature-matrix integration.
- CNA rebuilding that preserves duplicate gene-symbol rows rather than averaging discrete CNA calls.
- Feature-quality checks and reproducible train/test split generation.
- Cox Elastic Net (Coxnet) survival-model benchmark with training-only preprocessing and feature selection.
- Paired bootstrap comparison of held-out predictions.
- Streamlit application for patient-level retrospective model exploration and optional ASCO RAG retrieval.
- A summary of the initial benchmark results in `docs/initial_benchmark_results.md`.

## Repository layout

```text
metabric-multiomic-rfs/
├── brca_metabric/                 # Put raw cBioPortal study data here locally (ignored by Git)
├── outputs/                       # Generated patient-level data/models (ignored by Git)
├── scripts/
│   ├── 01_prepare_cohorts.py
│   ├── 02_integrate_modalities.py
│   ├── 02b_rebuild_cna_preserving_duplicate_rows.py
│   ├── 03_quality_control_and_splits.py
│   ├── 04_train_survival_models.py
│   └── 07_paired_model_comparison.py
├── BCPFiles/
│   ├── app.py
│   └── chroma_db/                 # Populate locally; ignored by Git
├── docs/
└── requirements*.txt
```

## Requirements

- macOS or Linux (commands below use macOS zsh).
- Python 3.12 is the environment used in the original development run.
- Git and Git LFS are not required for this repository because raw data and trained model binaries are not committed.
- A Groq API key is optional for the ASCO LLM response-generation tab; the survival-model explorer can run without it if the local model artifacts and feature matrices exist.

## 1. Create a virtual environment

From the repository root:

```bash
python3 -m venv .venv-survival
source .venv-survival/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use `python -m streamlit ...` after activating the environment so the app uses the same Python interpreter that has `scikit-survival` installed.

## 2. Download METABRIC locally

Download the `brca_metabric` study from cBioPortal/Datahub and extract its contents into the repository's `brca_metabric/` directory. The directory should contain files including:

- `data_clinical_patient.txt`
- `data_clinical_sample.txt`
- `data_mutations.txt`
- `data_gene_panel_matrix.txt`
- `data_cna.txt`
- `data_mrna_illumina_microarray.txt`
- `data_methylation_promoters_rrbs.txt`
- `case_lists/cases_complete.txt`, `cases_sequenced.txt`, `cases_mRNA.txt`, `cases_cna.txt`, and related case lists

The original project used this download URL:

```bash
curl -fL -o brca_metabric.tar.gz https://datahub.assets.cbioportal.org/brca_metabric.tar.gz
tar -xzf brca_metabric.tar.gz --strip-components=1 -C brca_metabric
```

Check the archive contents before extraction. Do not push the raw data to GitHub; respect cBioPortal's data-use terms.

## 3. Run the data pipeline

Run these from the repository root, with `.venv-survival` activated:

```bash
python scripts/01_prepare_cohorts.py
python scripts/02_integrate_modalities.py
python scripts/02b_rebuild_cna_preserving_duplicate_rows.py
python scripts/03_quality_control_and_splits.py
python scripts/04_train_survival_models.py
python scripts/07_paired_model_comparison.py
```

The first four scripts prepare cohort manifests, align matrices, rebuild CNA calls without averaging duplicate rows, audit feature quality and create reproducible splits. Script 04 trains the initial Coxnet benchmark and saves model bundles, predictions, coefficients and summary metrics. Script 07 compares held-out predictions using paired bootstrap resampling.

All generated outputs are written beneath `outputs/`. That directory is excluded from version control because it contains patient-level and derived research data and potentially large binary models.

## 4. Run the Streamlit application

The app is in `BCPFiles/app.py`. It expects generated features and Coxnet model bundles under `<project root>/outputs/`, and the ChromaDB collection under `BCPFiles/chroma_db/`.

Set the project root explicitly, then launch:

```bash
export METABRIC_PROJECT_ROOT="$(pwd)"
export GROQ_API_KEY="your_groq_api_key"   # optional; needed for Groq response generation
python -m streamlit run BCPFiles/app.py
```

Alternatively, put `GROQ_API_KEY` in a local `.streamlit/secrets.toml` file. Never commit that file. The app can display survival-model predictions without Groq, but ASCO RAG response generation requires both the local ChromaDB collection and a valid Groq key.

The app restricts its patient selector to patients in the corresponding held-out test split, for demonstration. The survival score is a relative Cox linear predictor; it is not a probability. Model-estimated RFS curves are preliminary and not calibrated for individual clinical use.

## 5. Reproducing the original local setup

If this repository is cloned into `~/Documents/metabric_multiomic`, the app's default project-root path resolves automatically. Otherwise use `METABRIC_PROJECT_ROOT` as shown above.

The local METABRIC data, generated matrices, trained `.joblib` model bundles, prediction files, and `chroma_db/` must be recreated or restored locally; they are intentionally not tracked in Git.

## Initial benchmark

The first internal held-out benchmark is summarised in [`docs/initial_benchmark_results.md`](docs/initial_benchmark_results.md). Clinical + RNA had the highest point-estimate C-index (0.6813), compared with clinical-only (0.6622). The paired bootstrap confidence interval for the difference crossed zero, so this is a promising trend, not a statistically established gain. Repeated/nested cross-validation and external validation remain pending.

## Security and data handling

- Do not commit API keys, `.env`, `.streamlit/secrets.toml`, patient-level matrices, cohort manifests, model predictions, trained model artifacts, raw METABRIC files, or the local ChromaDB database.
- Before publishing, inspect `git status` and `git diff --cached --name-only`.
- The included GitHub publishing helper creates a **private** repository by default.

## Citation

The METABRIC study is distributed via cBioPortal and is associated with the original METABRIC publications. Cite the relevant study publications and cBioPortal in any academic report according to your institution's citation style. Confirm exact bibliographic metadata from the study's `meta_study.txt` and official publication records.
