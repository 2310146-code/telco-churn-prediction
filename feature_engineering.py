
from pathlib import Path
import numpy as np
import pandas as pd

CLEAN_PATH = Path("telco_churn_clean.csv")
DICT_IN = Path("data_dictionary.csv")
FEATURES_PATH = Path("telco_churn_features.csv")
DICT_OUT = Path("data_dictionary_phase3.csv")

ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
              "TechSupport", "StreamingTV", "StreamingMovies"]

NEW_FEATURES = [
    ("NumAddOns",
     "Number of add-on services the customer has (0 to 6)",
     "Engineered: count of 'Yes' in OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV and StreamingMovies"),
    ("AvgMonthlyCharge",
     "Average amount paid per month of tenure so far",
     "Engineered: TotalCharges / tenure; for new customers (tenure = 0) the monthly charge is used"),
    ("TenureGroup",
     "Tenure band of the customer (0-12, 13-24, 25-48 or 49-72 months)",
     "Engineered: tenure cut into four bands"),
    ("HasFamily",
     "Whether the customer has a partner or dependents (1 = yes, 0 = no)",
     "Engineered: 1 if Partner or Dependents is 'Yes'"),
    ("AutoPay",
     "Whether the customer pays automatically by bank transfer or credit card (1 = yes, 0 = no)",
     "Engineered: 1 if PaymentMethod contains 'automatic'"),
    ("FiberMonthToMonth",
     "Whether the customer has fiber optic internet on a month-to-month contract (1 = yes, 0 = no)",
     "Engineered: 1 if InternetService is 'Fiber optic' and Contract is 'Month-to-month'"),
]


def add_features(df):
    out = df.copy()
    out["NumAddOns"] = (out[ADDON_COLS] == "Yes").sum(axis=1)

  
    avg = out["TotalCharges"] / out["tenure"].replace(0, np.nan)
    out["AvgMonthlyCharge"] = avg.fillna(out["MonthlyCharges"]).round(2)

    out["TenureGroup"] = pd.cut(
        out["tenure"], bins=[-1, 12, 24, 48, 72],
        labels=["0-12 months", "13-24 months", "25-48 months", "49-72 months"],
    ).astype(str)

    out["HasFamily"] = ((out["Partner"] == "Yes") | (out["Dependents"] == "Yes")).astype(int)
    out["AutoPay"] = out["PaymentMethod"].str.contains("automatic").astype(int)
    out["FiberMonthToMonth"] = ((out["InternetService"] == "Fiber optic")
                                & (out["Contract"] == "Month-to-month")).astype(int)

    cols = [c for c in out.columns if c != "Churn"] + ["Churn"]  
    return out[cols]


def validate(df):
    assert df.shape[1] == 21 + len(NEW_FEATURES), "unexpected number of columns"
    assert df.isna().sum().sum() == 0, "missing values found"
    assert df["NumAddOns"].between(0, 6).all(), "NumAddOns out of range"
    assert (df["AvgMonthlyCharge"] > 0).all(), "AvgMonthlyCharge must be positive"
    print(f"[validate] all checks passed ({df.shape[0]} rows, {df.shape[1]} columns)")


def values_or_range(s):
    if not pd.api.types.is_numeric_dtype(s):
        return ", ".join(sorted(s.unique()))
    if s.nunique() <= 2:
        return ", ".join(str(v) for v in sorted(s.unique()))
    return f"{s.min():g} to {s.max():g}"


def extend_dictionary(df):
    old = pd.read_csv(DICT_IN)
    rows = []
    for col, description, how in NEW_FEATURES:
        rows.append({
            "Column": col,
            "Role": "Engineered feature",
            "Type": str(df[col].dtype),
            "Allowed values / range": values_or_range(df[col]),
            "Description": description,
            "Cleaning applied": how,
        })
    target = old[old["Column"] == "Churn"]
    rest = old[old["Column"] != "Churn"]
    new = pd.concat([rest, pd.DataFrame(rows), target], ignore_index=True)
    new.to_csv(DICT_OUT, index=False)
    print(f"[dictionary] saved {DICT_OUT} ({len(new)} columns)")


def show_churn_rates(df):
    
    flag = (df["Churn"] == "Yes").astype(int)
    for col in ["TenureGroup", "NumAddOns", "FiberMonthToMonth", "AutoPay", "HasFamily"]:
        print(f"\nChurn rate (%) by {col}")
        print(flag.groupby(df[col]).mean().mul(100).round(1).to_string())


def main():
    if not CLEAN_PATH.exists():
        raise FileNotFoundError(f"{CLEAN_PATH} not found. Run etl_pipeline.py first.")
    df = add_features(pd.read_csv(CLEAN_PATH))
    validate(df)
    df.to_csv(FEATURES_PATH, index=False)
    print(f"[features] saved {FEATURES_PATH} {df.shape}")
    extend_dictionary(df)
    show_churn_rates(df)
    print("\nFeature engineering finished without errors.")


if __name__ == "__main__":
    main()