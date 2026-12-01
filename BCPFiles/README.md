# Streamlit application and local RAG store

`app.py` is the integrated research dashboard. The `chroma_db/` directory is intentionally not included: populate it locally with the ASCO guideline collection that you are authorised to use. It is ignored by Git because it may contain source guideline text.

The app reads model artifacts and feature matrices from the project root (configured via `METABRIC_PROJECT_ROOT`) and reads ChromaDB from `BCPFiles/chroma_db/`.
