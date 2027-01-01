# Telecom Customer Churn Prediction

Data mining course project (Applied Data Mining).

**Team:** Mo'Ayyad Samarat, Ehab Gabae, Abdullah Ayyad

**Goal:** predict whether a telecom customer will churn, using Python and Scikit-learn on the IBM Telco Customer Churn dataset (7,043 customers, 21 columns).

## Phase 1 files
| File | What it is |
| --- | --- |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Raw dataset (Kaggle: blastchar/telco-customer-churn) |
| `churn_starter_notebook.ipynb` | Starter notebook, baseline data load |

## Phase 2 files
| File | What it is |
| --- | --- |
| `etl_pipeline.py` | Raw CSV to cleaned CSV and data dictionary |
| `telco_churn_clean.csv` | Cleaned dataset |
| `data_dictionary.csv` | Every column with type, values, description and cleaning applied |
| `baseline_models.py` | Preprocessing, baseline models and metrics |
| `baseline_results.csv` | Baseline results (dummy, Logistic Regression, Decision Tree) |
| `phase2_etl.ipynb` | Working notebook: cleaning, EDA and models |
| `eda_*.png` | EDA plots |

## Phase 3 files
| File | What it is |
| --- | --- |
| `feature_engineering.py` | Adds 6 engineered features and extends the data dictionary |
| `phase3_common.py` | Shared loading, train/test split and preprocessing (used by the two scripts below) |
| `feature_selection.py` | Mutual information, Random Forest importance, PCA, feature set comparison |
| `advanced_models.py` | Random Forest and XGBoost, tuning, cross-validation, threshold and error analysis |
| `telco_churn_features.csv` | Dataset with engineered features (27 columns) |
| `data_dictionary_phase3.csv` | Extended data dictionary |
| `feature_importance.csv`, `feature_importance.png`, `pca_explained_variance.png`, `feature_selection_results.csv` | Feature selection outputs |
| `model_comparison.csv`, `best_params.json`, `threshold_tradeoff.png`, `error_analysis.csv` | Model outputs |

## How to run
1. `pip install -r requirements.txt`
2. `python etl_pipeline.py`
3. `python baseline_models.py`
4. `python feature_engineering.py`
5. `python feature_selection.py`
6. `python advanced_models.py`

Run the scripts from the folder that contains the CSV files.
