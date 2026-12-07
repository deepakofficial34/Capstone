"""Build factual, privacy-safe aggregates used by the interactive EDA page."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/cardio_cleaned.csv"
SUMMARY = ROOT / "artifacts/results/dataset_summary.json"
OUTPUT = ROOT / "artifacts/results/eda_summary.json"
JS_OUTPUT = ROOT / "static/eda_data.js"

NUMERIC = {
    "Age": ("age", "years", 2),
    "Height": ("height", "cm", 5),
    "Weight": ("weight", "kg", 10),
    "Body mass index": ("bmi", "kg/m²", 2),
    "Systolic pressure": ("ap_hi", "mmHg", 10),
    "Diastolic pressure": ("ap_lo", "mmHg", 10),
}
CATEGORIES = {
    "Gender": ("gender", {1: "Women", 2: "Men"}),
    "Cholesterol": ("cholesterol", {1: "Normal", 2: "Above normal", 3: "Well above normal"}),
    "Glucose": ("gluc", {1: "Normal", 2: "Above normal", 3: "Well above normal"}),
    "Smoking": ("smoke", {0: "No", 1: "Yes"}),
    "Alcohol use": ("alco", {0: "No", 1: "Yes"}),
    "Physical activity": ("active", {0: "No", 1: "Yes"}),
}


def main() -> None:
    df = pd.read_csv(DATA)
    df["bmi"] = df.weight / (df.height / 100) ** 2
    stats = {}
    histograms = {}
    by_outcome = {}
    for label, (column, unit, step) in NUMERIC.items():
        values = df[column].dropna()
        stats[label] = {
            "unit": unit, "count": int(values.size),
            "mean": float(values.mean()), "std": float(values.std()),
            "median": float(values.median()), "q1": float(values.quantile(.25)),
            "q3": float(values.quantile(.75)), "min": float(values.min()),
            "max": float(values.max()),
        }
        low = int(np.floor(values.min() / step) * step)
        high = int(np.ceil((values.max() + 1e-9) / step) * step)
        edges = np.arange(low, high + step, step, dtype=float)
        counts, edges = np.histogram(values.to_numpy(), bins=edges)
        histograms[label] = {
            "unit": unit, "step": step,
            "bins": [{"start": float(edges[i]), "end": float(edges[i+1]), "count": int(counts[i])}
                     for i in range(len(counts)) if counts[i] > 0],
        }
        by_outcome[label] = {
            "unit": unit,
            "no_disease_mean": float(df.loc[df.cardio == 0, column].mean()),
            "disease_recorded_mean": float(df.loc[df.cardio == 1, column].mean()),
            "no_disease_median": float(df.loc[df.cardio == 0, column].median()),
            "disease_recorded_median": float(df.loc[df.cardio == 1, column].median()),
        }

    categorical = {}
    for label, (column, categories) in CATEGORIES.items():
        rows = []
        for code, name in categories.items():
            group = df[df[column] == code]
            count = len(group)
            positives = int(group.cardio.sum())
            rows.append({"label": name, "count": count, "share_pct": 100 * count / len(df),
                         "disease_recorded": positives,
                         "disease_recorded_pct": 100 * positives / count if count else 0})
        categorical[label] = rows

    age_edges = [18, 30, 40, 50, 60, 70, 80, 101]
    age_labels = ["18–29", "30–39", "40–49", "50–59", "60–69", "70–79", "80+"]
    bands = pd.cut(df.age, bins=age_edges, labels=age_labels, right=False)
    age_groups = []
    for name in age_labels:
        group = df[bands == name]
        age_groups.append({"label": name, "count": len(group),
                           "disease_recorded_pct": 100 * group.cardio.mean() if len(group) else 0})

    prior = json.loads((ROOT / "artifacts/results/evaluation.json").read_text())["dataset"]
    out = {
        "rows": len(df), "raw_rows": prior["raw_rows"],
        "removed_by_validity_rules": prior["rows_removed_by_documented_validity_rules"],
        "missing_values": sum(prior["missing_values_before_cleaning"].values()),
        "exact_duplicate_rows": prior["exact_duplicate_rows_removed"],
        "numeric_stats": stats, "histograms": histograms,
        "numeric_by_outcome": by_outcome,
        "categorical": categorical, "age_groups": age_groups,
        "target": {"no_disease": int((df.cardio == 0).sum()),
                   "disease_recorded": int((df.cardio == 1).sum())},
    }
    OUTPUT.write_text(json.dumps(out, indent=2))
    JS_OUTPUT.write_text("window.CAPSTONE_EDA=" + json.dumps(out, separators=(",", ":")) + ";\n")
    print(f"Wrote EDA aggregates for {len(df):,} cleaned records to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
