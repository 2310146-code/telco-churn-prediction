"""
Baseline models for the Telco churn project (Phase 2).
Cleaned CSV -> split, preprocessing, models, metrics.
Run (after etl_pipeline.py):  python baseline_models.py
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

CLEAN_PATH = Path("telco_churn_clean.csv")
RESULTS_PATH = Path("baseline_results.csv")
NUM_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
SEED = 42


def load_data():
    if not CLEAN_PATH.exists():
        raise FileNotFoundError(f"{CLEAN_PATH} not found. Run etl_pipeline.py first.")
    data = pd.read_csv(CLEAN_PATH)
    X = data.drop(columns=["customerID", "Churn"])
    y = (data["Churn"] == "Yes").astype(int)
    return X, y


def build_preprocessor(X):
    cat_features = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat_features),
        ],
        remainder="passthrough",    # SeniorCitizen is already 0/1
    )


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"[split] train {X_train.shape}, test {X_test.shape}")
    print(f"[split] churn share: train {y_train.mean():.3f}, test {y_test.mean():.3f}")

    models = {
        "Majority class (dummy)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, class_weight="balanced", random_state=SEED),
    }

    rows = []
    for name, model in models.items():
        pipe = Pipeline([("prep", build_preprocessor(X)), ("model", model)])
        pipe.fit(X_train, y_train)      # scaler and encoder learn from training data only
        pred = pipe.predict(X_test)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
        })
        print(f"\n{name}\n{confusion_matrix(y_test, pred)}")

    results = pd.DataFrame(rows).round(3)
    results.to_csv(RESULTS_PATH, index=False)
    print("\n" + results.to_string(index=False))
    print(f"\nSaved {RESULTS_PATH}. Baseline models finished without errors.")


if __name__ == "__main__":
    main()