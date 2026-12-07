#!/bin/sh
set -eu

PROJECT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PROJECT_NAME="${1:-heart-disease-prediction-gdeepak}"

if ! command -v npx >/dev/null 2>&1; then
  echo "Node.js/npm is required for Wrangler. Install the current Node.js LTS release first." >&2
  exit 1
fi

echo "Deploying the static website and Gemini Pages Function to: $PROJECT_NAME"
echo "Raw data, notebooks, and training artifacts are excluded."
cd "$PROJECT_DIR"
exec npx --yes wrangler pages deploy static --project-name "$PROJECT_NAME" --branch main
