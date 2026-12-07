"""Small local web server. Request values are held in memory and never saved."""
from __future__ import annotations
import json
import mimetypes
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from explain import exact_interventional_shap

FEATURES = ["age", "gender", "height", "weight", "ap_hi", "ap_lo",
            "cholesterol", "gluc", "smoke", "alco", "active"]
DISPLAY = ["Age", "Gender", "Height", "Weight", "Systolic BP", "Diastolic BP",
           "Cholesterol", "Glucose", "Smoking", "Alcohol", "Physical activity"]
RANGES = {"age": (18, 100), "gender": (1, 2), "height": (120, 220), "weight": (30, 250),
          "ap_hi": (70, 250), "ap_lo": (40, 180), "cholesterol": (1, 3), "gluc": (1, 3),
          "smoke": (0, 1), "alco": (0, 1), "active": (0, 1)}
MODEL_PATH = ROOT / "artifacts/models/best_model.joblib"
BG_PATH = ROOT / "artifacts/results/shap_background.csv"
EVAL_PATH = ROOT / "artifacts/results/evaluation.json"
SUMMARY_PATH = ROOT / "artifacts/results/dataset_summary.json"
EDA_PATH = ROOT / "artifacts/results/eda_summary.json"
GLOBAL_SHAP_PATH = ROOT / "artifacts/results/global_shap_importance.json"
MODEL_CACHE = None
BACKGROUND_CACHE = None


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "static"), **kwargs)

    def log_message(self, fmt, *args):
        # No query body, free-text health note, or patient feature values are logged.
        return

    def _json(self, status, obj):
        payload = json.dumps(obj, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path.startswith("/artifacts/"):
            relative = unquote(self.path.split("?", 1)[0].removeprefix("/"))
            requested = (ROOT / relative).resolve()
            if ROOT not in requested.parents or not requested.is_file():
                self._json(404, {"error": "Artifact not found"})
                return
            payload = requested.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(requested.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.path == "/api/summary":
            try:
                self._json(200, {
                    "evaluation": json.loads(EVAL_PATH.read_text()),
                    "dataset": json.loads(SUMMARY_PATH.read_text()),
                    "eda": json.loads(EDA_PATH.read_text()),
                    "global_shap": json.loads(GLOBAL_SHAP_PATH.read_text()),
                })
            except FileNotFoundError:
                self._json(503, {"error": "Model artifacts are missing. Run the training script first."})
            return
        if self.path in ("/", "/index.html"):
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/predict":
            self._json(404, {"error": "Unknown endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 2 or length > 16000:
                raise ValueError("Invalid request size")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict) or set(payload) != set(FEATURES):
                raise ValueError("Provide values for all 11 patient parameters")
            cleaned = {}
            for key in FEATURES:
                value = float(payload[key])
                low, high = RANGES[key]
                if not np.isfinite(value) or value < low or value > high:
                    raise ValueError(f"{key} must be between {low} and {high}")
                if key in ("gender", "cholesterol", "gluc", "smoke", "alco", "active") and not value.is_integer():
                    raise ValueError(f"{key} must be a valid category")
                cleaned[key] = int(value) if value.is_integer() else value
            if cleaned["ap_hi"] <= cleaned["ap_lo"]:
                raise ValueError("Systolic blood pressure must be greater than diastolic blood pressure")
            x = pd.DataFrame([{name: cleaned[name] for name in FEATURES}], columns=FEATURES)
            global MODEL_CACHE, BACKGROUND_CACHE
            if MODEL_CACHE is None:
                MODEL_CACHE = joblib.load(MODEL_PATH)
                BACKGROUND_CACHE = pd.read_csv(BG_PATH)[FEATURES].to_numpy(dtype=float)
            model, background = MODEL_CACHE, BACKGROUND_CACHE
            base, values, probability = exact_interventional_shap(
                model, x.iloc[0].to_numpy(dtype=float), background)
            contributions = [{"feature": name, "label": label, "value": float(value),
                             "direction": "increases" if value > 0 else "decreases" if value < 0 else "neutral"}
                            for name, label, value in zip(FEATURES, DISPLAY, values)]
            contributions.sort(key=lambda row: abs(row["value"]), reverse=True)
            self._json(200, {"prediction": int(probability >= 0.5), "probability": probability,
                             "baseline_probability": base, "contributions": contributions,
                             "additivity_error": float(abs(base + np.sum(values) - probability))})
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception:
            self._json(500, {"error": "Prediction could not be completed. Check that model artifacts are present."})


def main():
    host, port = "127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8501
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"Serving locally at http://{host}:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
