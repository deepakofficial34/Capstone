#!/bin/sh
set -eu
PROJECT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
if [ ! -f "$PROJECT_DIR/artifacts/models/best_model.joblib" ]; then
  echo "Saved model not found. Train it once with: python3.11 src/train.py" >&2
  exit 1
fi
if [ -x "$PROJECT_DIR/.venv/bin/python" ]; then
  PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
elif command -v python3.11 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3.11)"
else
  echo "Python 3.11 was not found. Install dependencies from requirements.txt." >&2
  exit 1
fi
cd "$PROJECT_DIR"
exec "$PYTHON_BIN" src/server.py 8501
