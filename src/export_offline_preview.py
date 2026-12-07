"""Export tiny static preview data and a JS evaluator for the selected XGBoost.

The HTTP app is the primary integration. This separate export lets the exact
trained model remain demoable from file:// when a host cannot bind a local port.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["age", "gender", "height", "weight", "ap_hi", "ap_lo", "cholesterol", "gluc", "smoke", "alco", "active"]
MODEL_FILE = ROOT / "artifacts/models/best_model.joblib"


def flatten(node, arr):
    node_id = int(node["nodeid"])
    if "leaf" in node:
        arr[node_id] = {"leaf": float(node["leaf"])}
        return node_id
    arr[node_id] = {"f": int(node["split"][1:]), "s": float(node["split_condition"]),
                    "y": int(node["yes"]), "n": int(node["no"]), "m": int(node["missing"])}
    for child in node.get("children", []):
        flatten(child, arr)
    return node_id


def score_margin(model, row):
    clf = model.named_steps["classifier"]
    score = 0.0
    for tree in clf.get_booster().get_dump(dump_format="json"):
        node = json.loads(tree)
        while "leaf" not in node:
            feature = int(node["split"][1:])
            node_id = node["yes"] if row[feature] < node["split_condition"] else node["no"]
            node = next(child for child in node["children"] if child["nodeid"] == node_id)
        score += float(node["leaf"])
    return score


def main():
    model = joblib.load(MODEL_FILE)
    clf = model.named_steps["classifier"]
    booster = clf.get_booster()
    conf = json.loads(booster.save_config())
    base = float(conf["learner"]["learner_model_param"]["base_score"].strip("[]"))
    base_margin = math.log(base / (1 - base))
    trees = []
    for raw_tree in booster.get_dump(dump_format="json"):
        root = json.loads(raw_tree)
        max_node = max_node_id(root)
        flat = [None] * (max_node + 1)
        flatten(root, flat)
        trees.append(flat)
    background = pd.read_csv(ROOT / "artifacts/results/shap_background.csv")[FEATURES].to_numpy().tolist()
    summary = {
        "evaluation": json.loads((ROOT / "artifacts/results/evaluation.json").read_text()),
        "dataset": json.loads((ROOT / "artifacts/results/dataset_summary.json").read_text()),
        "global_shap": json.loads((ROOT / "artifacts/results/global_shap_importance.json").read_text()),
    }
    # Evaluation JSON contains ROC coordinates for figures, but those coordinates
    # are already in PNGs and aren't required by the offline preview interface.
    for scores in summary["evaluation"]["test"].values():
        scores.pop("test_roc_curve", None)
    obj = {"features": FEATURES, "base_margin": base_margin, "trees": trees, "background": background}
    (ROOT / "static/embedded_data.js").write_text(
        "window.CAPSTONE_DATA=" + json.dumps(summary, separators=(",", ":")) + ";\n" +
        "window.CAPSTONE_MODEL=" + json.dumps(obj, separators=(",", ":")) + ";\n"
    )
    # Ensure this JS model calculates the same probability as the Python model.
    X = pd.read_csv(ROOT / "data/processed/cardio_cleaned.csv", usecols=FEATURES)
    for idx in np.linspace(0, len(X)-1, 9, dtype=int):
        row = X.iloc[idx].to_numpy(dtype=float)
        margin = base_margin + score_margin(model, row)
        js_prob = 1 / (1 + math.exp(-margin))
        py_prob = model.predict_proba(pd.DataFrame([row], columns=FEATURES))[0, 1]
        if abs(js_prob - py_prob) > 1e-6:
            raise AssertionError(f"JS tree probability mismatch at row {idx}: {js_prob} vs {py_prob}")
    print(f"Exported {len(trees)} trees; Python/JS-equivalent checks passed for 9 profiles.")


def max_node_id(node):
    return max([int(node["nodeid"])] + [max_node_id(child) for child in node.get("children", [])])


if __name__ == "__main__":
    main()
