#!/usr/bin/env bash
set -euo pipefail

REPO_NAME="${1:-metabric-multiomic-breast-cancer-rfs}"

if ! command -v git >/dev/null 2>&1; then
  echo "Git is required. Install Xcode Command Line Tools with: xcode-select --install" >&2
  exit 1
fi
if ! command -v gh >/dev/null 2>&1; then
  echo "GitHub CLI is required. Install it with: brew install gh" >&2
  exit 1
fi
if ! gh auth status >/dev/null 2>&1; then
  echo "Authenticate first with: gh auth login" >&2
  exit 1
fi

if [[ -d .git ]]; then
  echo "This folder already has a .git directory. To avoid publishing old commits or previously tracked data, use a clean project folder or inspect the existing repository manually." >&2
  exit 1
fi
git init

git branch -M main
git add .

# Refuse to publish local patient data, generated model artifacts, or secrets.
staged="$(git diff --cached --name-only)"
tracked="$(git ls-files --cached)"
while IFS= read -r file; do
  [[ -z "$file" ]] && continue
  case "$file" in
    brca_metabric/*) [[ "$file" == "brca_metabric/README.md" ]] || { echo "Blocked raw study file: $file" >&2; exit 1; } ;;
    outputs/*) [[ "$file" == "outputs/README.md" ]] || { echo "Blocked generated output: $file" >&2; exit 1; } ;;
    BCPFiles/chroma_db/*) echo "Blocked local ChromaDB file: $file" >&2; exit 1 ;;
    .env|*/.env|.streamlit/secrets.toml|*/.streamlit/secrets.toml) echo "Blocked secret file: $file" >&2; exit 1 ;;
    *.joblib|*.pkl|*.pickle|*.csv|*.csv.gz|*.parquet|*.tar.gz|*.mov|*.mp4) echo "Blocked generated or large data file: $file" >&2; exit 1 ;;
  esac
done <<< "$tracked"

if git diff --cached --quiet; then
  echo "Nothing to commit. Check that the source files were extracted into this project root." >&2
  exit 1
fi

echo "Files staged for the initial commit:"
git diff --cached --name-only
echo
read -r -p "Review the list above. Create and push PRIVATE repo '$REPO_NAME'? [y/N] " answer
if [[ "${answer,,}" != "y" && "${answer,,}" != "yes" ]]; then
  echo "Cancelled. Nothing was committed or pushed."
  exit 0
fi
echo "Creating a PRIVATE GitHub repository named: $REPO_NAME"
git commit -m "Initial commit: METABRIC multi-omic RFS research pipeline"
gh repo create "$REPO_NAME" --private --source=. --remote=origin --push

echo
echo "Private GitHub repository created and pushed:"
git remote get-url origin
