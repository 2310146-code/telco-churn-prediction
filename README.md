# Telecom Customer Churn Prediction

Data mining course project (Applied Data Mining).

**Team:** Mo'Ayyad Samarat, Ehab Gabae, Abdullah Ayyad

**Goal:** predict whether a telecom customer will churn, using Python and Scikit-learn on the IBM Telco Customer Churn dataset (7,043 customers, 21 columns).

## Files
| File | What it is |
| --- | --- |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Raw dataset (Kaggle: blastchar/telco-customer-churn) |
| `churn_starter_notebook.ipynb` | Phase 1: starter notebook, baseline data load |
| `etl_pipeline.py` | Phase 2: raw CSV to cleaned CSV and data dictionary |
| `telco_churn_clean.csv` | Cleaned dataset |
| `data_dictionary.csv` | Schema: every column with type, values, description and cleaning applied |
| `baseline_models.py` | Phase 2: preprocessing, baseline models and metrics |
| `baseline_results.csv` | Baseline results (dummy, Logistic Regression, Decision Tree) |
| `phase2_etl.ipynb` | Working notebook: cleaning, EDA and models |
| `eda_*.png` | EDA plots |

## How to run
1. `pip install -r requirements.txt`
2. `python etl_pipeline.py`
3. `python baseline_models.py`

Run the scripts from the folder that contains the CSV files.
