# Cardiovascular Disease Prediction Using Machine Learning

**G.Deepak · MSA25007 · MSc AI & ML · IIIT Lucknow**

An academic, local-first ML application comparing five traditional binary classifiers on the public Cardiovascular Disease Dataset. It includes preprocessing, exploratory data analysis, validation-based model selection, independent test metrics, and exact interventional SHAP explanations.

> **Scope:** This is an academic ML prototype, not a clinically validated diagnostic system. Its probability estimates describe model output on this dataset, and feature contributions are predictive associations, not medical causes.

## Start the local website

The saved model is included, so restarting the website does not retrain anything.

```sh
cd ~/Desktop/Capstone
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./start.sh
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). Stop the server with `Ctrl+C`. The server binds to loopback only; it is not public. Profile inputs are processed in memory and are not saved. The prepared ₹0 public option runs model inference in the visitor's browser. Only when the visitor presses **Get heart health guidance**, the three strongest SHAP feature names and their directions, plus any optional note they entered, are sent to Google Gemini through the server-side API function. Raw measurements and the exact probability are not sent; the project does not store or log note contents. Google may process prompts and responses under its free API terms. See `DEPLOYMENT.md` for setup and secret handling. No public deployment has been created.

For a no-server Safari preview, open `static/index.html` directly. The offline preview uses the exported tree representation of the same saved XGBoost model and computes the same exact 2¹¹-coalition SHAP explanation in the browser. The AI advice button shows fixed educational suggestions when the Gemini API is not configured or its free quota is unavailable; it labels these as non-LLM fallback content.

## Reproduce the experiment

The original downloaded file is preserved at `data/raw/cardio_train.csv`. From the project directory:

```sh
python src/train.py
python src/build_eda_summary.py
```

The pinned versions are in `requirements.txt`. The project was trained with Python 3.11.3, NumPy 1.26.4, pandas 2.0.1, scikit-learn 1.2.2, XGBoost 3.1.3, joblib 1.2.0, and Matplotlib 3.11.2. The notebook is `notebooks/modeling_and_eda.ipynb`.

## Dataset, cleaning, and split

Source: [Svetlana Ulianova's Cardiovascular Disease Dataset on Kaggle](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset). Kaggle describes 70,000 medical examination records with 11 inputs and a binary target. Its license is listed as unknown on the source page, so confirm any redistribution terms before publishing the data. The dataset is included locally for project reproducibility.

The downloaded file had 70,000 rows, 13 columns, no missing values, and zero exact duplicate rows. The cleaning script removed 1,386 records under the documented plausibility/code rules in `artifacts/results/evaluation.json`, leaving 68,614. It excludes biologically implausible values and invalid category codes, converts age from days to years, preserves the original ID in the cleaned data, and excludes ID from model inputs. Imputation is retained inside pipelines as a safeguard. Logistic Regression and KNN pipelines include StandardScaler; tree models use median imputation without scaling. Each preprocessing step is fit on training data only.

The cleaned data was split with stratification and seed 42 into 70% train, 15% validation, and 15% test. Validation ROC-AUC chose the winning model. The independent test set was used only for final evaluation. No oversampling or class balancing was applied.

## Training and feature preparation details

The Dataset page reports data quality, descriptive statistics, distributions for age, height, weight, derived BMI, and both blood-pressure features, category frequencies for all coded and binary inputs, group summaries by recorded outcome, age-band comparisons, and a Pearson correlation heatmap. `src/build_eda_summary.py` generates the compact aggregates in `artifacts/results/eda_summary.json` and `static/eda_data.js`; it does not train models. BMI is descriptive only and is not used as a model input. Outcome-group differences are descriptive, not causal or individual risk estimates. PCA was not used: all 11 original input features were retained. One-hot encoding was not used; binary and coded categorical inputs remain numeric, with cholesterol and glucose representing ordered levels. Median imputation is placed inside each pipeline, and StandardScaler is applied only to Logistic Regression and KNN. Preprocessing is learned from the training partition only. Neural-network epochs do not apply to these traditional algorithms; Random Forest and XGBoost use 180 trees and 180 boosting rounds respectively. The experiment uses modest fixed settings rather than an extensive hyperparameter search.

## Measured results

**Selected model:** XGBoost, by validation ROC-AUC (0.8042). Its independent test ROC-AUC was 0.7978.

| Model | Validation ROC-AUC | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7931 | 0.7245 | 0.7508 | 0.6632 | 0.7043 | 0.7881 |
| K-Nearest Neighbours | 0.7743 | 0.7075 | 0.7131 | 0.6838 | 0.6981 | 0.7690 |
| Decision Tree | 0.7943 | 0.7247 | 0.7354 | 0.6927 | 0.7134 | 0.7897 |
| Random Forest | 0.8030 | 0.7330 | 0.7519 | 0.6870 | 0.7180 | 0.7962 |
| XGBoost | **0.8042** | 0.7312 | 0.7517 | 0.6819 | 0.7151 | **0.7978** |

Metrics, confusion matrices, ROC points, and dataset summaries are saved in `artifacts/results/evaluation.json` and related JSON files. Plots in `artifacts/figures/` are generated by the training script.

## Explanation method

`src/explain.py` computes exact interventional Shapley values for the selected model's class-1 probability by enumerating all 2¹¹ feature coalitions and averaging over eight persisted reference rows sampled from the training split. The values sum to the prediction minus the reference expectation (verified numerically); the web app reports the additivity check through the API. The global chart is mean absolute SHAP value on a 40-row representative sample from training data. This is the exact Shapley value solution for the empirical interventional game used here, implemented directly to keep the interactive app fast and dependency-light. It is not a clinical explanation or causal analysis.

## File map

```text
data/raw/                 Original Kaggle CSV
data/processed/           Cleaned CSV
notebooks/                Executed EDA and modeling notebook
src/train.py              Cleaning, split, five-model training, metrics, figures
src/build_eda_summary.py  Reproducible descriptive EDA aggregates for the website
src/explain.py            Exact interventional Shapley calculation
src/server.py             Local JSON API and static-file server
static/                   Responsive frontend, styles, and interactive charts
functions/api/            Server-side Gemini endpoint; key is never in frontend code
wrangler.jsonc            Cloudflare Pages config and required secret name
artifacts/models/          Five pipelines and best_model.joblib
artifacts/results/         Evaluation, feature specification, background, EDA and summaries
artifacts/figures/         EDA and model evaluation graphics
requirements.txt           Tested dependency versions
start.sh                   Local startup command, no model retraining
deploy_cloudflare_pages.sh Manual zero-cost Pages deployment
```

## Acknowledgements

Dataset: Svetlana Ulianova's Kaggle Cardiovascular Disease Dataset. ML components use pandas, NumPy, scikit-learn, XGBoost, and joblib; visualizations use Matplotlib. The project source and interface were written for this capstone; no third-party project code was copied. The server uses Python's standard-library HTTP server. The notebook uses Jupyter/nbformat tooling.
