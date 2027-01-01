
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES_PATH = Path("telco_churn_features.csv")
SEED = 42
NUM_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "NumAddOns", "AvgMonthlyCharge"]
NEW_COLS = ["NumAddOns", "AvgMonthlyCharge", "TenureGroup",
            "HasFamily", "AutoPay", "FiberMonthToMonth"]


def load_split():
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"{FEATURES_PATH} not found. Run feature_engineering.py first.")
    data = pd.read_csv(FEATURES_PATH)
    X = data.drop(columns=["customerID", "Churn"])
    y = (data["Churn"] == "Yes").astype(int)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def build_preprocessor(X):
    num = [c for c in NUM_FEATURES if c in X.columns]
    cat = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                  sparse_output=False), cat),
        ],
        remainder="passthrough",  
        sparse_threshold=0,
    )