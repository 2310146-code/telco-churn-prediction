
import warnings
from functools import partial
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from phase3_common import SEED, NEW_COLS, load_split, build_preprocessor

warnings.filterwarnings("ignore")


def main():
    X_train, X_test, y_train, y_test = load_split()
    X_train_orig = X_train.drop(columns=NEW_COLS)

    
    prep = build_preprocessor(X_train)
    Z = prep.fit_transform(X_train)
    full_names = prep.get_feature_names_out()
    names = [n.split("__", 1)[1] for n in full_names]
    discrete = np.array([not n.startswith("num__") for n in full_names])
    print(f"[features] {Z.shape[1]} columns after encoding")

    mi = mutual_info_classif(Z, y_train, discrete_features=discrete, random_state=SEED)
    rf = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5,
                                class_weight="balanced", random_state=SEED, n_jobs=-1)
    rf.fit(Z, y_train)

    imp = pd.DataFrame({"Feature": names,
                        "MutualInformation": mi,
                        "RF_Importance": rf.feature_importances_}).round(4)
    imp.sort_values("RF_Importance", ascending=False).to_csv("feature_importance.csv", index=False)

    print("\nTop 15 by Random Forest importance")
    print(imp.sort_values("RF_Importance", ascending=False).head(15).to_string(index=False))
    print("\nTop 15 by mutual information")
    print(imp.sort_values("MutualInformation", ascending=False).head(15).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col, title in zip(axes, ["RF_Importance", "MutualInformation"],
                              ["Random Forest importance", "Mutual information"]):
        top = imp.sort_values(col, ascending=False).head(15).iloc[::-1]
        ax.barh(top["Feature"], top[col], color="#4c78a8")
        ax.set_title(f"Top 15: {title}")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()


    pca = PCA().fit(Z)
    cum = np.cumsum(pca.explained_variance_ratio_)
    n90 = int(np.argmax(cum >= 0.90)) + 1
    n95 = int(np.argmax(cum >= 0.95)) + 1
    print(f"\n[pca] components for 90% of the variance: {n90}; for 95%: {n95} (of {Z.shape[1]})")

    plt.figure(figsize=(5.5, 3.5))
    plt.plot(range(1, len(cum) + 1), cum, marker="o", markersize=3)
    plt.axhline(0.95, linestyle="--", color="grey")
    plt.xlabel("Number of components")
    plt.ylabel("Cumulative explained variance")
    plt.title("PCA on the encoded training data")
    plt.tight_layout()
    plt.savefig("pca_explained_variance.png", dpi=150, bbox_inches="tight")
    plt.close()

    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)

    def make_pipe(X, *extra):
        return Pipeline([("prep", build_preprocessor(X)), *extra, ("model", lr)])

    setups = {
        "Phase 2 features": (X_train_orig, make_pipe(X_train_orig)),
        "+ engineered features": (X_train, make_pipe(X_train)),
        "+ engineered + SelectKBest (mutual info, k=20)": (
            X_train, make_pipe(X_train, ("select", SelectKBest(
                partial(mutual_info_classif, random_state=SEED), k=20)))),
        "+ engineered + PCA (95% variance)": (
            X_train, make_pipe(X_train, ("pca", PCA(n_components=0.95)))),
    }

    rows = []
    for name, (X, pipe) in setups.items():
        res = cross_validate(pipe, X, y_train, cv=cv, scoring=["accuracy", "f1"], n_jobs=-1)
        rows.append({
            "Feature setup": name,
            "CV accuracy": res["test_accuracy"].mean(),
            "CV accuracy std": res["test_accuracy"].std(),
            "CV F1": res["test_f1"].mean(),
            "CV F1 std": res["test_f1"].std(),
        })
    results = pd.DataFrame(rows).round(3)
    results.to_csv("feature_selection_results.csv", index=False)
    print("\nFeature set comparison (5-fold CV on the training data, Logistic Regression)")
    print(results.to_string(index=False))
    print("\nFeature selection finished without errors.")


if __name__ == "__main__":
    main()