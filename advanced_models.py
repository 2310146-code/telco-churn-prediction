
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, cross_val_predict, cross_validate)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from phase3_common import SEED, NEW_COLS, load_split, build_preprocessor

warnings.filterwarnings("ignore")

RF_PARAMS = {
    "model__n_estimators": [200, 300, 500],
    "model__max_depth": [4, 6, 8, 10, None],
    "model__min_samples_leaf": [1, 3, 5, 10, 20],
    "model__max_features": ["sqrt", 0.3, 0.5],
}
XGB_PARAMS = {
    "model__n_estimators": [100, 200, 300, 500],
    "model__max_depth": [2, 3, 4, 5, 6],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__subsample": [0.6, 0.8, 1.0],
    "model__colsample_bytree": [0.6, 0.8, 1.0],
    "model__min_child_weight": [1, 3, 5],
}


def make_pipe(X, model):
    return Pipeline([("prep", build_preprocessor(X)), ("model", model)])


def metrics(y_true, pred):
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
    }


def main():
    t0 = time.time()
    X_train, X_test, y_train, y_test = load_split()
    X_train_orig, X_test_orig = X_train.drop(columns=NEW_COLS), X_test.drop(columns=NEW_COLS)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    spw = (y_train == 0).sum() / (y_train == 1).sum()   

    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                random_state=SEED, n_jobs=1)
    xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                        scale_pos_weight=spw, eval_metric="logloss",
                        random_state=SEED, n_jobs=1)

    rows = []

   
    untuned = [
        ("Majority class (dummy)", "Phase 2 features", make_pipe(X_train_orig, DummyClassifier(strategy="most_frequent")), X_train_orig, X_test_orig),
        ("Logistic Regression", "Phase 2 features", make_pipe(X_train_orig, clone(lr)), X_train_orig, X_test_orig),
        ("Decision Tree (depth 5)", "Phase 2 features", make_pipe(X_train_orig, DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=SEED)), X_train_orig, X_test_orig),
        ("Logistic Regression", "Engineered features", make_pipe(X_train, clone(lr)), X_train, X_test),
        ("Random Forest (default)", "Engineered features", make_pipe(X_train, clone(rf)), X_train, X_test),
        ("XGBoost (default)", "Engineered features", make_pipe(X_train, clone(xgb)), X_train, X_test),
    ]
    for name, feats, pipe, Xtr, Xte in untuned:
        res = cross_validate(pipe, Xtr, y_train, cv=cv, scoring="f1", n_jobs=-1)
        pipe.fit(Xtr, y_train)
        rows.append({"Model": name, "Features": feats,
                     "CV F1": res["test_score"].mean(), "CV F1 std": res["test_score"].std(),
                     **metrics(y_test, pipe.predict(Xte))})
        print(f"[untuned] {name} ({feats}) done")

    
    searches = {
        "Logistic Regression (tuned, GridSearchCV)": GridSearchCV(
            make_pipe(X_train, clone(lr)),
            {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
            scoring="f1", cv=cv, n_jobs=-1),
        "Random Forest (tuned, RandomizedSearchCV)": RandomizedSearchCV(
            make_pipe(X_train, clone(rf)), RF_PARAMS, n_iter=25,
            scoring="f1", cv=cv, random_state=SEED, n_jobs=-1),
        "XGBoost (tuned, RandomizedSearchCV)": RandomizedSearchCV(
            make_pipe(X_train, clone(xgb)), XGB_PARAMS, n_iter=30,
            scoring="f1", cv=cv, random_state=SEED, n_jobs=-1),
    }
    best_models, best_params = {}, {}
    for name, search in searches.items():
        search.fit(X_train, y_train)
        i = search.best_index_
        cv_f1 = search.cv_results_["mean_test_score"][i]
        best = search.best_estimator_
        rows.append({"Model": name, "Features": "Engineered features",
                     "CV F1": cv_f1, "CV F1 std": search.cv_results_["std_test_score"][i],
                     **metrics(y_test, best.predict(X_test))})
        best_models[name] = (best, cv_f1)
        best_params[name] = search.best_params_
        print(f"[tuned] {name}: best CV F1 = {cv_f1:.3f}")
        print("        best parameters:", search.best_params_)

    with open("best_params.json", "w") as f:
        json.dump(best_params, f, indent=2, default=str)

    final_name = max(best_models, key=lambda k: best_models[k][1])
    final_pipe = best_models[final_name][0]
    print(f"\n[final model] {final_name}")

    
    oof = cross_val_predict(clone(final_pipe), X_train, y_train, cv=cv,
                            method="predict_proba", n_jobs=-1)[:, 1]
    thresholds = np.round(np.arange(0.20, 0.81, 0.01), 2)
    curve = pd.DataFrame({
        "threshold": thresholds,
        "accuracy": [accuracy_score(y_train, oof >= t) for t in thresholds],
        "precision": [precision_score(y_train, oof >= t, zero_division=0) for t in thresholds],
        "recall": [recall_score(y_train, oof >= t) for t in thresholds],
        "f1": [f1_score(y_train, oof >= t) for t in thresholds],
    })

    both = curve[(curve["accuracy"] >= 0.80) & (curve["f1"] >= 0.60)]
    if len(both) > 0:
        chosen = float(both.loc[both["f1"].idxmax(), "threshold"])
        print(f"[threshold] thresholds that meet BOTH targets (accuracy >= 0.80 and F1 >= 0.60): "
              f"{both['threshold'].min()} to {both['threshold'].max()}; chosen = {chosen}")
    else:
        chosen = float(curve.loc[curve["f1"].idxmax(), "threshold"])
        print(f"[threshold] NO threshold meets both targets on the cross-validated predictions; "
              f"using the best-F1 threshold = {chosen}")
    f1_ok = curve[curve["f1"] >= 0.60]
    acc_ok = curve[curve["accuracy"] >= 0.80]
    if len(f1_ok) > 0:
        print(f"[threshold] best accuracy with F1 >= 0.60: {f1_ok['accuracy'].max():.3f}")
    if len(acc_ok) > 0:
        print(f"[threshold] best F1 with accuracy >= 0.80: {acc_ok['f1'].max():.3f}")

    plt.figure(figsize=(6.5, 4))
    for col in ["accuracy", "precision", "recall", "f1"]:
        plt.plot(curve["threshold"], curve[col], label=col)
    plt.axhline(0.80, linestyle="--", color="grey", linewidth=0.8)
    plt.axhline(0.60, linestyle=":", color="grey", linewidth=0.8)
    plt.axvline(chosen, color="black", linewidth=0.8)
    plt.xlabel("Decision threshold")
    plt.ylabel("Score (cross-validated, training data)")
    plt.title("Threshold trade-off")
    plt.legend()
    plt.tight_layout()
    plt.savefig("threshold_tradeoff.png", dpi=150, bbox_inches="tight")
    plt.close()

    
    proba_test = final_pipe.predict_proba(X_test)[:, 1]
    pred_default = (proba_test >= 0.5).astype(int)
    pred_final = (proba_test >= chosen).astype(int)
    rows.append({"Model": f"FINAL: {final_name}, threshold 0.50", "Features": "Engineered features",
                 "CV F1": best_models[final_name][1], "CV F1 std": np.nan,
                 **metrics(y_test, pred_default)})
    rows.append({"Model": f"FINAL: {final_name}, threshold {chosen}", "Features": "Engineered features",
                 "CV F1": best_models[final_name][1], "CV F1 std": np.nan,
                 **metrics(y_test, pred_final)})

    comparison = pd.DataFrame(rows).round(3)
    comparison = comparison.rename(columns={
        "CV F1": "CV F1 (train)", "CV F1 std": "CV F1 std (train)",
        "Accuracy": "Test Accuracy", "Precision": "Test Precision",
        "Recall": "Test Recall", "F1": "Test F1"})
    comparison.to_csv("model_comparison.csv", index=False)
    print("\n" + comparison.to_string(index=False))

    print("\nConfusion matrix, threshold 0.50:\n", confusion_matrix(y_test, pred_default))
    print(f"Confusion matrix, threshold {chosen}:\n", confusion_matrix(y_test, pred_final))

    
    test_df = X_test.copy()
    test_df["actual"] = y_test.values
    test_df["pred"] = pred_final
    out = []
    for col in ["Contract", "TenureGroup", "InternetService"]:
        for value, g in test_df.groupby(col):
            churners = int((g["actual"] == 1).sum())
            caught = int(((g["actual"] == 1) & (g["pred"] == 1)).sum())
            out.append({
                "Variable": col, "Group": value, "Customers": len(g),
                "Actual churners": churners, "Caught": caught,
                "Missed": churners - caught,
                "Recall": round(caught / churners, 3) if churners else np.nan,
                "False alarms": int(((g["actual"] == 0) & (g["pred"] == 1)).sum()),
            })
    errors = pd.DataFrame(out)
    errors.to_csv("error_analysis.csv", index=False)
    print("\nError analysis (final model, test set)")
    print(errors.to_string(index=False))

    print(f"\nAdvanced models finished without errors in {(time.time() - t0) / 60:.1f} minutes.")


if __name__ == "__main__":
    main()