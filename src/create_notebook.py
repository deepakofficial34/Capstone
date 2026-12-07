"""Build the reproducible project notebook from the canonical training code."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
nb.metadata.update({"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                    "language_info": {"name": "python", "version": "3.11.3"}})
cells = [
nbf.v4.new_markdown_cell("""# Cardiovascular Disease Prediction Using Machine Learning

**G.Deepak · MSA25007 · MSc AI & ML · IIIT Lucknow**

This executed notebook documents the end-to-end experiment. It calls the canonical training implementation in `src/train.py`, so the notebook and website use the same cleaning rules, splits, models, saved artifacts, and evaluation results.

**Dataset source:** [Svetlana Ulianova, Cardiovascular Disease Dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset). The public source page reports 70,000 records and 11 predictors plus the target. Kaggle lists the license as unknown; check the source terms before redistribution.

**Scope:** Academic ML prototype only, not a clinically validated diagnostic system. Model feature contributions are predictive associations, not causal or medical conclusions."""),
nbf.v4.new_code_cell("""from pathlib import Path
import sys, json, time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Image

ROOT = Path.cwd()
if not (ROOT / 'src' / 'train.py').exists():
    ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / 'src'))
import train
from explain import exact_interventional_shap
print('Project root:', ROOT)
print('Python:', sys.version.split()[0])"""),
nbf.v4.new_markdown_cell("## 1. Inspect the original dataset\n\nThe Kaggle CSV is semicolon-separated. It is preserved in `data/raw/`; the patient ID is retained for provenance but excluded from model inputs."""),
nbf.v4.new_code_cell("""raw = pd.read_csv(ROOT / 'data/raw/cardio_train.csv', sep=';')
print('Original shape:', raw.shape)
print('Exact duplicate rows:', int(raw.duplicated().sum()))
print('Total missing cells:', int(raw.isna().sum().sum()))
display(raw.head())"""),
nbf.v4.new_markdown_cell("## 2. Clean and prepare\n\nExact duplicate rows are removed. Documented validity checks exclude impossible ages, measurements, blood-pressure ordering, and invalid category codes. Age is converted from days to years. Median imputation remains inside each model pipeline as a safeguard."""),
nbf.v4.new_code_cell("""cleaned, cleaning_info = train.prepare_data()
print(json.dumps(cleaning_info, indent=2))
display(cleaned[train.FEATURES + [train.TARGET]].describe().T)"""),
nbf.v4.new_markdown_cell("## 3. Exploratory data analysis\n\nThe following figures are calculated from the cleaned records."""),
nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(11, 4))
counts = cleaned.cardio.value_counts().sort_index()
axes[0].bar(['No CVD', 'CVD present'], counts.values, color=['#8ca6a0', '#c07d61'])
axes[0].set_title('Target class distribution'); axes[0].set_ylabel('Records')
axes[1].hist(cleaned.age, bins=28, color='#607d78', edgecolor='white')
axes[1].set_title('Age distribution'); axes[1].set_xlabel('Age (years)')
plt.tight_layout(); plt.show()

eda_features = cleaned[train.FEATURES].copy()
corr = eda_features.corr()
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(corr, cmap='RdYlBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(train.FEATURES)), train.DISPLAY, rotation=45, ha='right')
ax.set_yticks(range(len(train.FEATURES)), train.DISPLAY)
ax.set_title('Feature correlation'); fig.colorbar(im, ax=ax, shrink=.8)
fig.tight_layout(); plt.show()"""),
nbf.v4.new_markdown_cell("## 4. Stratified split and model comparison\n\nThe canonical script makes a stratified 70/15/15 train, validation, and test split with seed 42. Imputers and scalers fit only on training rows. Validation ROC-AUC selects the model; the test split is used afterward for final metrics. No over-sampling or extensive tuning is used."""),
nbf.v4.new_code_cell("""# Reproduces and saves all experiment artifacts used by the local website.
train.main()"""),
nbf.v4.new_code_cell("""results = json.loads((ROOT / 'artifacts/results/evaluation.json').read_text())
rows = []
for model_name in results['validation']:
    row = {'Model': model_name, 'Validation ROC-AUC': results['validation'][model_name]['roc_auc']}
    row.update({f'Test {k.title()}': v for k, v in results['test'][model_name]['test'].items()})
    rows.append(row)
table = pd.DataFrame(rows).sort_values('Validation ROC-AUC', ascending=False).reset_index(drop=True)
print('Selected model by validation ROC-AUC:', results['selected_model'])
display(table.style.format({c:'{:.4f}' for c in table.columns if c != 'Model'}))"""),
nbf.v4.new_markdown_cell("## 5. Held-out model diagnostics\n\nConfusion matrices and ROC curves below are calculated from the independent test split."""),
nbf.v4.new_code_cell("""for filename in ['model_comparison.png', 'confusion_matrices.png', 'roc_curves.png']:
    print(filename)
    display(Image(filename=str(ROOT / 'artifacts/figures' / filename)))"""),
nbf.v4.new_markdown_cell("## 6. Exact interventional SHAP explanation\n\nFor 11 features, the code enumerates all 2¹¹ coalitions and averages over eight training-partition background rows. This gives exact Shapley values for the stated empirical interventional game and model probability output. The attribution sum should equal the prediction minus the reference expectation, up to floating-point error."""),
nbf.v4.new_code_cell("""from pathlib import Path
best = __import__('joblib').load(ROOT / 'artifacts/models/best_model.joblib')
background = pd.read_csv(ROOT / 'artifacts/results/shap_background.csv')[train.FEATURES].to_numpy()
example = cleaned[train.FEATURES].iloc[0]
base_probability, shap_values, predicted_probability = exact_interventional_shap(best, example.to_numpy(), background)
contributions = pd.DataFrame({'Feature': train.DISPLAY, 'SHAP value (probability points)': shap_values})
contributions['Absolute importance'] = contributions['SHAP value (probability points)'].abs()
contributions = contributions.sort_values('Absolute importance', ascending=False)
display(contributions)
print('Reference probability:', base_probability)
print('Model probability:', predicted_probability)
print('Baseline + SHAP sum:', base_probability + float(shap_values.sum()))
print('Additivity error:', abs(base_probability + float(shap_values.sum()) - predicted_probability))"""),
nbf.v4.new_markdown_cell("## 7. Global SHAP feature importance"),
nbf.v4.new_code_cell("""global_values = json.loads((ROOT / 'artifacts/results/global_shap_importance.json').read_text())
global_series = pd.Series(global_values).sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
global_series.plot.barh(ax=ax, color='#607c74')
ax.set_xlabel('Mean absolute SHAP value (probability scale)')
ax.set_title('Global feature importance on training sample')
fig.tight_layout(); plt.show()"""),
nbf.v4.new_markdown_cell("## Limitations and interpretation\n\nThis dataset contains examination records collected at one point in time and a recorded binary target. Outlier removal uses documented plausibility limits; alternative limits can change the retained cohort and scores. The selected probability is not a calibrated clinical risk score. SHAP explains model behavior for a specified background distribution and does not establish causation. The test results describe this random holdout only, not external clinical generalization."""),
]
nb.cells = cells
nbf.write(nb, ROOT / 'notebooks/modeling_and_eda.ipynb')
print('Created', ROOT / 'notebooks/modeling_and_eda.ipynb')
