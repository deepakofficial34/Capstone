"""Train and evaluate the five traditional classifiers for the capstone.

Run from the project root with: .venv/bin/python src/train.py
The script never downloads data or writes visitor data. All splits are stratified,
and preprocessing is fitted inside each training pipeline to avoid leakage.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
import nbformat
import nbclient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from explain import global_importance

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/cardio_train.csv"
PROCESSED = ROOT / "data/processed/cardio_cleaned.csv"
MODEL_DIR = ROOT / "artifacts/models"
RESULT_DIR = ROOT / "artifacts/results"
FIG_DIR = ROOT / "artifacts/figures"
FEATURES = ["age", "gender", "height", "weight", "ap_hi", "ap_lo",
            "cholesterol", "gluc", "smoke", "alco", "active"]
DISPLAY = ["Age", "Gender", "Height", "Weight", "Systolic BP", "Diastolic BP",
           "Cholesterol", "Glucose", "Smoking", "Alcohol", "Physical activity"]
TARGET = "cardio"
SEED = 42


def prepare_data() -> tuple[pd.DataFrame, dict]:
    if not RAW.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW}\nDownload cardio_train.csv from the cited Kaggle dataset and place it in data/raw/."
        )
    data = pd.read_csv(RAW, sep=None, engine="python")
    data.columns = [str(c).strip().lower() for c in data.columns]
    # Kaggle's original file is semicolon-separated; delimiter auto-detection
    # also accepts the same data when it has been resaved as a comma CSV.
    required = {"id", *FEATURES, TARGET}
    missing_cols = sorted(required - set(data.columns))
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")
    initial_rows = len(data)
    null_counts = data[list(required)].isna().sum().to_dict()
    data = data.drop_duplicates().copy()
    exact_duplicates_removed = initial_rows - len(data)

    # Invalid codes and physiologically impossible measurements are excluded.
    # The bounds are conservative cleaning rules, not clinical diagnostic cutoffs.
    valid = (
        data.age.between(18 * 365, 100 * 365) &
        data.height.between(120, 220) &
        data.weight.between(30, 250) &
        data.ap_hi.between(70, 250) &
        data.ap_lo.between(40, 180) &
        (data.ap_hi > data.ap_lo) &
        data.gender.isin([1, 2]) & data.cholesterol.isin([1, 2, 3]) &
        data.gluc.isin([1, 2, 3]) & data.smoke.isin([0, 1]) &
        data.alco.isin([0, 1]) & data.active.isin([0, 1]) & data[TARGET].isin([0, 1])
    )
    cleaned = data.loc[valid].copy()
    # Convert age to years for a more useful interface while preserving a clear
    # mapping from the Kaggle feature (days) to the deployed feature (years).
    cleaned["age"] = (cleaned["age"] / 365.25).round(2)
    # ID is retained in raw data for provenance and intentionally excluded from X.
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(PROCESSED, index=False)
    info = {
        "source": "Kaggle Cardiovascular Disease Dataset by Svetlana Ulianova",
        "source_url": "https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset",
        "raw_rows": int(initial_rows), "clean_rows": int(len(cleaned)),
        "exact_duplicate_rows_removed": int(exact_duplicates_removed),
        "rows_removed_by_documented_validity_rules": int(len(data) - len(cleaned)),
        "missing_values_before_cleaning": {str(k): int(v) for k, v in null_counts.items()},
        "target_distribution": {str(k): int(v) for k, v in cleaned[TARGET].value_counts().sort_index().items()},
        "cleaning_bounds": {
            "age_years": "18 to 100", "height_cm": "120 to 220", "weight_kg": "30 to 250",
            "systolic_mmhg": "70 to 250", "diastolic_mmhg": "40 to 180",
            "systolic_greater_than_diastolic": True,
            "categorical_codes": "gender 1/2; cholesterol and glucose 1/2/3; binary features and target 0/1"
        },
    }
    return cleaned, info


def pipeline_for(model, scaled: bool) -> Pipeline:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))] +
                       ([ ("scaler", StandardScaler()) ] if scaled else []))
    pre = ColumnTransformer([("numeric", numeric, FEATURES)], remainder="drop")
    return Pipeline([("preprocess", pre), ("classifier", model)])


def metric_row(y, pred, prob) -> dict:
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)),
    }


def main() -> None:
    for folder in (MODEL_DIR, RESULT_DIR, FIG_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    data, data_info = prepare_data()
    X, y = data[FEATURES].copy(), data[TARGET].astype(int)
    # 70 / 15 / 15 split. The test partition is isolated until final reporting.
    X_train, X_hold, y_train, y_hold = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_hold, y_hold, test_size=0.50, random_state=SEED, stratify=y_hold)
    # The interactive and global explanations use only training-partition rows
    # as their reference/background data, never validation or test records.
    bg_parts = [X_train.loc[y_train == cls].sample(n=4, random_state=SEED + int(cls))
                for cls in (0, 1)]
    background = pd.concat(bg_parts).sort_index()
    background.to_csv(RESULT_DIR / "shap_background.csv", index=False)
    models = {
        "Logistic Regression": pipeline_for(LogisticRegression(max_iter=1500, class_weight=None, random_state=SEED), True),
        "K-Nearest Neighbours": pipeline_for(KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1), True),
        "Decision Tree": pipeline_for(DecisionTreeClassifier(max_depth=8, min_samples_leaf=30, class_weight=None, random_state=SEED), False),
        "Random Forest": pipeline_for(RandomForestClassifier(n_estimators=180, max_depth=14, min_samples_leaf=8, n_jobs=-1, random_state=SEED), False),
        "XGBoost": pipeline_for(XGBClassifier(n_estimators=180, max_depth=4, learning_rate=0.06,
                                subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
                                eval_metric="logloss", n_jobs=4, random_state=SEED,
                                verbosity=0), False),
    }
    models_out, scores = {}, {}
    for name, model in models.items():
        print(f"Fitting {name} ...", flush=True)
        model.fit(X_train, y_train)
        vp = model.predict(X_val)
        vprob = model.predict_proba(X_val)[:, 1]
        scores[name] = {"validation": metric_row(y_val, vp, vprob)}
        models_out[name] = model

    # Select by validation ROC-AUC before touching the independent test results.
    selected = max(scores, key=lambda name: scores[name]["validation"]["roc_auc"])
    print(f"Selected on validation ROC-AUC: {selected}", flush=True)
    for name, model in models_out.items():
        pred, prob = model.predict(X_test), model.predict_proba(X_test)[:, 1]
        scores[name]["test"] = metric_row(y_test, pred, prob)
        scores[name]["test_confusion_matrix"] = confusion_matrix(y_test, pred, labels=[0, 1]).tolist()
        fpr, tpr, _ = roc_curve(y_test, prob)
        scores[name]["test_roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        safe_name = name.lower().replace(" ", "_").replace("-", "")
        joblib.dump(model, MODEL_DIR / f"{safe_name}.joblib", compress=3)

    best_name = selected.lower().replace(" ", "_").replace("-", "")
    best_path = MODEL_DIR / "best_model.joblib"
    joblib.dump(models_out[selected], best_path, compress=3)
    print("Computing exact interventional SHAP global importance ...", flush=True)
    global_rows = X_train.sample(n=min(40, len(X_train)), random_state=SEED)
    global_shap = global_importance(models_out[selected], global_rows, background)
    results = {"selection_metric": "validation ROC-AUC", "selected_model": selected,
               "seed": SEED, "split": {"train": 0.70, "validation": 0.15, "test": 0.15},
               "validation": {n: v["validation"] for n, v in scores.items()},
               "test": {n: {k: v for k, v in row.items() if k != "validation"} for n, row in scores.items()},
               "dataset": data_info,
               "feature_names": FEATURES, "display_names": DISPLAY,
               "global_shap_importance": {n: float(v) for n, v in zip(DISPLAY, global_shap)},
               "preprocessing": "Median imputation and StandardScaler inside Logistic Regression and KNN pipelines; tree models use median imputation; all fit on training split only.",
               "software_versions": {"python": platform.python_version(), "numpy": np.__version__,
                                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                                     "xgboost": xgboost.__version__, "joblib": joblib.__version__,
                                     "matplotlib": matplotlib.__version__, "nbformat": nbformat.__version__,
                                     "nbclient": nbclient.__version__}}
    (RESULT_DIR / "evaluation.json").write_text(json.dumps(results, indent=2))
    (RESULT_DIR / "feature_spec.json").write_text(json.dumps({
        "features": FEATURES, "display_names": dict(zip(FEATURES, DISPLAY)),
        "units": {"age": "years", "gender": "coded category", "height": "cm", "weight": "kg",
                  "ap_hi": "mmHg", "ap_lo": "mmHg", "cholesterol": "1 normal; 2 above; 3 well above",
                  "gluc": "1 normal; 2 above; 3 well above", "smoke": "0 no; 1 yes",
                  "alco": "0 no; 1 yes", "active": "0 no; 1 yes"},
        "input_ranges": {"age": [18, 100], "gender": [1, 2], "height": [120, 220], "weight": [30, 250],
                         "ap_hi": [70, 250], "ap_lo": [40, 180], "cholesterol": [1, 3], "gluc": [1, 3],
                         "smoke": [0, 1], "alco": [0, 1], "active": [0, 1]},
        "selected_model": selected, "model_file": "best_model.joblib"
    }, indent=2))
    (RESULT_DIR / "environment.json").write_text(json.dumps(results["software_versions"], indent=2))

    # Persist only factual dataset summaries used by the UI.
    summary = {
        "rows": int(len(data)), "columns": int(len(FEATURES) + 1),
        "disease_count": int(y.sum()), "no_disease_count": int((1-y).sum()),
        "age_years_mean": float(X.age.mean()), "age_years_median": float(X.age.median()),
        "bmi_mean": float((X.weight / (X.height / 100) ** 2).mean()),
        "features": FEATURES, "display_names": DISPLAY,
        "target_distribution": data[TARGET].value_counts().sort_index().to_dict(),
    }
    (RESULT_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    (RESULT_DIR / "global_shap_importance.json").write_text(json.dumps(
        {n: float(v) for n, v in zip(DISPLAY, global_shap)}, indent=2))
    write_figures(data, scores, selected)
    print(json.dumps({"selected_model": selected, "test_metrics": scores[selected]["test"],
                      "records_after_cleaning": len(data)}, indent=2), flush=True)


def write_figures(data: pd.DataFrame, scores: dict, selected: str) -> None:
    plt.rcParams.update({"figure.facecolor": "#f6f5f2", "axes.facecolor": "#f6f5f2",
                         "axes.edgecolor": "#d7d5d0", "axes.labelcolor": "#343b3e",
                         "xtick.color": "#687174", "ytick.color": "#687174", "text.color": "#20282b"})
    fig, ax = plt.subplots(figsize=(6, 4)); counts = data[TARGET].value_counts().sort_index()
    ax.bar(["No CVD", "CVD present"], counts.values, color=["#8ca6a0", "#c07d61"], width=.55)
    ax.set_ylabel("Records"); ax.set_title("Target class distribution", loc="left", weight="bold")
    fig.tight_layout(); fig.savefig(FIG_DIR / "class_distribution.png", dpi=150); plt.close(fig)
    features_num = data[FEATURES].copy(); features_num["age"] = features_num.age / 365.25
    fig, ax = plt.subplots(figsize=(9, 7)); corr = features_num.corr(numeric_only=True)
    im = ax.imshow(corr, cmap="RdYlBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)), DISPLAY, rotation=45, ha="right")
    ax.set_yticks(range(len(FEATURES)), DISPLAY); fig.colorbar(im, ax=ax, shrink=.8)
    ax.set_title("Feature correlation", loc="left", weight="bold"); fig.tight_layout()
    fig.savefig(FIG_DIR / "correlation_heatmap.png", dpi=150); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].hist(features_num.age, bins=28, color="#607d78", edgecolor="white"); axs[0].set_title("Age distribution")
    axs[0].set_xlabel("Age (years)"); axs[1].hist(features_num.ap_hi, bins=30, color="#c07d61", edgecolor="white")
    axs[1].set_title("Systolic pressure distribution"); axs[1].set_xlabel("mmHg")
    fig.tight_layout(); fig.savefig(FIG_DIR / "feature_distributions.png", dpi=150); plt.close(fig)
    names = list(scores)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in [(axs[0], "accuracy", "Test accuracy"), (axs[1], "f1", "Test F1-score")]:
        vals = [scores[n]["test"][key] for n in names]
        ax.barh(names, vals, color=["#c07d61" if n == selected else "#8ca6a0" for n in names])
        ax.set_xlim(0, 1); ax.set_title(title); ax.grid(axis="x", alpha=.18)
    fig.tight_layout(); fig.savefig(FIG_DIR / "model_comparison.png", dpi=150); plt.close(fig)
    fig, axs = plt.subplots(1, 5, figsize=(15, 3))
    for ax, name in zip(axs, names):
        cm = np.asarray(scores[name]["test_confusion_matrix"])
        ax.imshow(cm, cmap="Greens", vmin=0); ax.set_title(name, fontsize=8)
        ax.set_xticks([0,1], ["No", "Yes"], fontsize=7); ax.set_yticks([0,1], ["No", "Yes"], fontsize=7)
        for (i,j), val in np.ndenumerate(cm): ax.text(j, i, str(val), ha="center", va="center", fontsize=8)
    fig.suptitle("Independent test confusion matrices"); fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrices.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    for name in names:
        roc = scores[name]["test_roc_curve"]
        ax.plot(roc["fpr"], roc["tpr"], label=f"{name} ({scores[name]['test']['roc_auc']:.3f})", lw=1.6)
    ax.plot([0,1],[0,1],"--",color="#777",lw=1); ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Independent test ROC curves")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG_DIR / "roc_curves.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
