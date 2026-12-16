"""
Phase 5 - ALS vs. healthy classification.

Trains Random Forest and SVM classifiers on the PCA-reduced expression
features (from Phase 4), separately for grey matter spots, white matter
spots, and all spots combined - since ALS pathology in this model is known
to hit ventral grey matter motor neurons hardest, a region-stratified
comparison is the anatomically informed version of the task the project
calls for.

Evaluation uses GroupKFold keyed on *section* (not spot), because spots
from the same tissue section are highly correlated pseudo-replicates - a
plain random spot-level split would leak information between train and
test and inflate accuracy.
"""
import json

import matplotlib
matplotlib.use("Agg")  # headless backend - avoids Tk crashing when combined with joblib's threaded RF fits

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, f1_score, confusion_matrix

from utils import DATA_PROCESSED, FIGURES, TABLES, MODELS

N_FOLDS = 5
RANDOM_STATE = 0

MODEL_FACTORIES = {
    "LogisticRegression": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
    "RandomForest": lambda: RandomForestClassifier(
        n_estimators=400, max_depth=12, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
    ),
    "SVM_RBF": lambda: SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=RANDOM_STATE),
}


MAX_TRAIN_SIZE = {"SVM_RBF": 6000}  # kernel SVM scales poorly past a few thousand rows


def evaluate_group_cv(X, y, groups, model_name):
    gkf = GroupKFold(n_splits=N_FOLDS)
    fold_metrics = []
    all_test_idx, all_probs = [], []
    rng = np.random.RandomState(RANDOM_STATE)
    cap = MAX_TRAIN_SIZE.get(model_name)
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        if cap and len(train_idx) > cap:
            train_idx = rng.choice(train_idx, size=cap, replace=False)
        model = MODEL_FACTORIES[model_name]()
        model.fit(X[train_idx], y[train_idx])
        proba = model.predict_proba(X[test_idx])[:, 1]
        pred = (proba >= 0.5).astype(int)

        acc = accuracy_score(y[test_idx], pred)
        f1 = f1_score(y[test_idx], pred)
        auc = roc_auc_score(y[test_idx], proba)
        fold_metrics.append({"fold": fold, "accuracy": acc, "f1": f1, "roc_auc": auc, "n_test": len(test_idx)})
        all_test_idx.append(test_idx)
        all_probs.append(proba)

    test_idx_concat = np.concatenate(all_test_idx)
    probs_concat = np.concatenate(all_probs)
    order = np.argsort(test_idx_concat)
    oof_probs = probs_concat[order]  # out-of-fold predictions, aligned to original row order
    return pd.DataFrame(fold_metrics), oof_probs


def run_for_subset(meta, X_pca, subset_name, spot_mask):
    sub_meta = meta.loc[spot_mask].reset_index(drop=True)
    X_sub = X_pca[spot_mask.values]
    y = (sub_meta["disease_label"] == "ALS").astype(int).values
    groups = sub_meta["section"].values

    print(f"\n=== {subset_name}: {len(sub_meta)} spots from {sub_meta['section'].nunique()} sections "
          f"(ALS={y.sum()}, Healthy={len(y) - y.sum()}) ===")

    all_fold_rows, roc_data = [], {}
    for model_name in MODEL_FACTORIES:
        fold_df, oof_probs = evaluate_group_cv(X_sub, y, groups, model_name)
        fold_df["model"] = model_name
        fold_df["subset"] = subset_name
        all_fold_rows.append(fold_df)
        mean_acc, mean_auc = fold_df["accuracy"].mean(), fold_df["roc_auc"].mean()
        cap_note = f", train capped at {MAX_TRAIN_SIZE[model_name]}/fold" if model_name in MAX_TRAIN_SIZE else ""
        print(f"  {model_name:18s}  acc={mean_acc:.3f}  f1={fold_df['f1'].mean():.3f}  "
              f"roc_auc={mean_auc:.3f}  (5-fold, grouped by section{cap_note})")
        fpr, tpr, _ = roc_curve(y, oof_probs)
        roc_data[model_name] = (fpr, tpr, roc_auc_score(y, oof_probs))

    # Fit final model (RandomForest, generally most robust here) on all subset data for feature importance / DE use downstream
    final_model = MODEL_FACTORIES["RandomForest"]()
    final_model.fit(X_sub, y)
    joblib.dump(final_model, MODELS / f"rf_{subset_name}.joblib")

    plt.figure(figsize=(5.5, 5))
    for model_name, (fpr, tpr, auc) in roc_data.items():
        plt.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.3)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"ROC - {subset_name} (out-of-fold, grouped by section)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES / f"roc_{subset_name}.png", dpi=130)
    plt.close()

    return pd.concat(all_fold_rows, ignore_index=True)


def main():
    X_pca = np.load(DATA_PROCESSED / "X_pca.npy")
    meta = pd.read_csv(DATA_PROCESSED / "spot_metadata.csv")
    assert len(meta) == X_pca.shape[0]

    subsets = {
        "all_spots": pd.Series(True, index=meta.index),
        "grey_matter": meta["region"] == "grey",
        "white_matter": meta["region"] == "white",
    }

    results = []
    for name, mask in subsets.items():
        subset_result = run_for_subset(meta, X_pca, name, mask)
        results.append(subset_result)
        # Save after every subset so a crash partway through doesn't lose completed work.
        pd.concat(results, ignore_index=True).to_csv(TABLES / "classification_cv_results.csv", index=False)
    results_df = pd.concat(results, ignore_index=True)

    summary = results_df.groupby(["subset", "model"])[["accuracy", "f1", "roc_auc"]].mean().round(3)
    print("\n=== Summary (mean over 5 grouped folds) ===")
    print(summary)
    summary.to_csv(TABLES / "classification_summary.csv")
    print(f"\nSaved detailed results -> {TABLES / 'classification_cv_results.csv'}")
    print(f"Saved summary -> {TABLES / 'classification_summary.csv'}")
    print(f"Saved ROC curves -> {FIGURES}")


if __name__ == "__main__":
    main()
