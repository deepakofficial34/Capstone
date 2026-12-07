#!/bin/sh
set -eu

PROJECT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$PROJECT_DIR"

fail() {
  echo "Preflight failed: $1" >&2
  exit 1
}

for path in \
  static/index.html static/styles.css static/app.js static/embedded_data.js \
  static/eda_data.js static/histograms.js static/_headers \
  static/assets/model_comparison.png static/assets/roc_curves.png \
  static/assets/correlation_heatmap.png \
  static/assets/heart-3d.png functions/api/health-advice.js wrangler.jsonc; do
  [ -s "$path" ] || fail "required deployment file is missing or empty: $path"
done

for command_name in python3 node; do
  command -v "$command_name" >/dev/null 2>&1 || fail "$command_name is required for the deployment preflight"
done

python3 - <<'PY'
import json
from pathlib import Path

root = Path.cwd()
html = (root / "static/index.html").read_text(encoding="utf-8")
site_source = "\n".join(path.read_text(encoding="utf-8") for path in (root / "static").rglob("*") if path.is_file() and path.suffix in {".html", ".js", ".css"})
config = json.loads((root / "wrangler.jsonc").read_text(encoding="utf-8"))
assert config.get("name") == "heart-disease-prediction-gdeepak", "unexpected Pages project name"
assert config.get("pages_build_output_dir") == "./static", "Pages output must be ./static"
assert config.get("secrets", {}).get("required") == ["GEMINI_API_KEY"], "Gemini key must be a required secret"
for asset in (
    "styles.css", "app.js", "embedded_data.js", "eda_data.js", "histograms.js",
    "assets/model_comparison.png", "assets/roc_curves.png",
    "assets/correlation_heatmap.png", "assets/heart-3d.png",
):
    assert asset in site_source, f"website source does not reference expected asset: {asset}"
forbidden_suffixes = {".csv", ".joblib", ".ipynb", ".pkl", ".parquet"}
for path in (root / "static").rglob("*"):
    if path.is_file() and path.suffix.lower() in forbidden_suffixes:
        raise AssertionError(f"private/training file would be published: {path.relative_to(root)}")
print("Static asset references and Pages configuration are valid.")
PY

sh -n deploy_cloudflare_pages.sh || fail "deployment script has a shell syntax error"
node --check static/app.js || fail "website JavaScript has a syntax error"
node --check functions/api/health-advice.js || fail "Gemini function has a syntax error"

if grep -REn 'AIza[0-9A-Za-z_-]{20,}' static functions; then
  fail "a Gemini API key-like value appears in public or server source; remove it and rotate the key"
fi

file_count="$(find static -type f | wc -l | tr -d ' ')"
size="$(du -sh static | awk '{print $1}')"
echo "Preflight passed. Upload directory: static/ ($file_count files, $size)."
echo "Pages Function source: functions/api/health-advice.js"
echo "No deployment was started."
