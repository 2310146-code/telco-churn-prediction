"""
ETL pipeline for the Telco churn project (Phase 2).
Raw CSV  ->  cleaned CSV + data dictionary.
Run:  python etl_pipeline.py
"""
from pathlib import Path
import pandas as pd

RAW_PATH = Path("WA_Fn-UseC_-Telco-Customer-Churn.csv")
CLEAN_PATH = Path("telco_churn_clean.csv")
DICT_PATH = Path("data_dictionary.csv")

NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
SERVICE_COLS = ["MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

DESCRIPTIONS = {
    "customerID": "Unique ID of the customer (not used for modelling)",
    "gender": "Gender of the customer (Female or Male)",
    "SeniorCitizen": "Whether the customer is a senior citizen (1 = yes, 0 = no)",
    "Partner": "Whether the customer has a partner",
    "Dependents": "Whether the customer has dependents, such as children",
    "tenure": "Number of months the customer has been with the company",
    "PhoneService": "Whether the customer has phone service",
    "MultipleLines": "Whether the customer has more than one phone line",
    "InternetService": "Type of internet service (DSL, Fiber optic, or No)",
    "OnlineSecurity": "Whether the customer has the online security add-on",
    "OnlineBackup": "Whether the customer has the online backup add-on",
    "DeviceProtection": "Whether the customer has the device protection add-on",
    "TechSupport": "Whether the customer has the tech support add-on",
    "StreamingTV": "Whether the customer streams TV through the company's internet",
    "StreamingMovies": "Whether the customer streams movies through the company's internet",
    "Contract": "Contract type (Month-to-month, One year, or Two year)",
    "PaperlessBilling": "Whether the customer receives paperless bills",
    "PaymentMethod": "How the customer pays (electronic check, mailed check, bank transfer or credit card)",
    "MonthlyCharges": "Amount charged to the customer each month",
    "TotalCharges": "Total amount charged to the customer so far",
    "Churn": "Target: whether the customer left the company (Yes or No)",
}

CLEANING_NOTES = {
    "customerID": "Dropped before modelling (identifier only)",
    "SeniorCitizen": "None (stored as 0/1, while other yes/no columns use words)",
    "MultipleLines": "'No phone service' replaced with 'No'",
    "OnlineSecurity": "'No internet service' replaced with 'No'",
    "OnlineBackup": "'No internet service' replaced with 'No'",
    "DeviceProtection": "'No internet service' replaced with 'No'",
    "TechSupport": "'No internet service' replaced with 'No'",
    "StreamingTV": "'No internet service' replaced with 'No'",
    "StreamingMovies": "'No internet service' replaced with 'No'",
    "tenure": "Checked for outliers (IQR rule): none found",
    "MonthlyCharges": "Checked for outliers (IQR rule): none found",
    "TotalCharges": "Converted from text to number; 11 blanks filled with 0 (new customers, tenure = 0); no outliers found",
    "Churn": "Kept as Yes/No in this file; converted to 1/0 later in the modelling step",
}


def extract(path):
    if not path.exists():
        raise FileNotFoundError(f"Raw file not found: {path.resolve()}")
    df = pd.read_csv(path)
    print(f"[extract] {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def clean(raw):
    df = raw.copy()

  
    before = len(df)
    df = df.drop_duplicates(subset="customerID")
    print(f"[clean] duplicate customers removed: {before - len(df)}")

   
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank = df["TotalCharges"].isna()
    print(f"[clean] blank TotalCharges: {blank.sum()}")
    df.loc[blank & (df["tenure"] == 0), "TotalCharges"] = 0.0
    if df["TotalCharges"].isna().any():
        raise ValueError("TotalCharges is missing for customers with tenure > 0")

 
    for col in SERVICE_COLS:
        df[col] = df[col].replace({"No internet service": "No", "No phone service": "No"})
    return df


def report_outliers(df):
    for col in NUM_COLS:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = ((df[col] < lower) | (df[col] > upper)).sum()
        print(f"[outliers] {col}: {n_out} outside [{lower:.2f}, {upper:.2f}]")


def validate(df):
    assert len(df) > 1000, "fewer than 1,000 rows"
    assert df.isna().sum().sum() == 0, "missing values left"
    assert df["customerID"].is_unique, "duplicate customer IDs"
    assert pd.api.types.is_float_dtype(df["TotalCharges"]), "TotalCharges is not numeric"
    for col in SERVICE_COLS:
        assert set(df[col].unique()) <= {"Yes", "No"}, f"unexpected values in {col}"
    print(f"[validate] all checks passed ({len(df)} rows, {df.shape[1]} columns)")


def values_or_range(s):
    if not pd.api.types.is_numeric_dtype(s):
        if s.nunique() > 20:
            return f"{s.nunique()} unique IDs"
        return ", ".join(sorted(s.unique()))
    if s.nunique() <= 2:
        return ", ".join(str(v) for v in sorted(s.unique()))
    return f"{s.min():g} to {s.max():g}"


def role(col):
    if col == "customerID":
        return "Identifier"
    if col == "Churn":
        return "Target"
    return "Feature"


def build_dictionary(df):
    dictionary = pd.DataFrame({
        "Column": df.columns,
        "Role": [role(c) for c in df.columns],
        "Type": [str(df[c].dtype) for c in df.columns],
        "Allowed values / range": [values_or_range(df[c]) for c in df.columns],
        "Description": [DESCRIPTIONS.get(c, "TODO") for c in df.columns],
        "Cleaning applied": [CLEANING_NOTES.get(c, "None") for c in df.columns],
    })
    assert "TODO" not in dictionary["Description"].values, "a column has no description"
    dictionary.to_csv(DICT_PATH, index=False)
    print(f"[dictionary] saved {DICT_PATH} ({len(dictionary)} columns)")


def load(df):
    df.to_csv(CLEAN_PATH, index=False)
    check = pd.read_csv(CLEAN_PATH)
    assert check.shape == df.shape, "saved file does not match"
    print(f"[load] saved {CLEAN_PATH} {check.shape}")


def main():
    raw = extract(RAW_PATH)
    df = clean(raw)
    report_outliers(df)
    validate(df)
    load(df)
    build_dictionary(df)
    print("ETL finished without errors.")


if __name__ == "__main__":
    main()