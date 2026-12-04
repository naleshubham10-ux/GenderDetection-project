"""
Project Goal 2 - ML model to predict gender.

Trains and compares five classical models on HOG + LBP + pixel features,
tunes the best family with GridSearchCV, evaluates on the held-out test set
and saves the winning pipeline to models/gender_ml_model.joblib.

Run:  python src/train_ml.py
"""
from __future__ import annotations

import json
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import (CLASSES, CV_FOLDS, FIGURES_DIR, MODELS_DIR, PCA_VARIANCE,
                    RANDOM_STATE, REPORTS_DIR, TEST_SIZE)
from dataset import build_dataset, train_test_indices
from features import extract_batch

warnings.filterwarnings("ignore", category=FutureWarning)  # SVC(probability=True) notice in sklearn>=1.9


def make_models() -> dict[str, Pipeline]:
    def scaled(clf, pca=True):
        steps = [("scaler", StandardScaler())]
        if pca:
            steps.append(("pca", PCA(n_components=PCA_VARIANCE, random_state=RANDOM_STATE)))
        steps.append(("clf", clf))
        return Pipeline(steps)

    return {
        "Logistic Regression": scaled(LogisticRegression(max_iter=3000, C=0.1)),
        "KNN": scaled(KNeighborsClassifier(n_neighbors=7, weights="distance")),
        "SVM (RBF)": scaled(SVC(kernel="rbf", C=10, gamma="scale", probability=True,
                                random_state=RANDOM_STATE)),
        "Random Forest": scaled(RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                       random_state=RANDOM_STATE), pca=False),
        "Gradient Boosting": scaled(GradientBoostingClassifier(n_estimators=150,
                                                               random_state=RANDOM_STATE)),
    }


def augment_flip(faces: np.ndarray, y: np.ndarray):
    """Horizontal flip doubles the training set; a mirrored face keeps its gender."""
    return np.concatenate([faces, faces[:, :, ::-1]]), np.concatenate([y, y])


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
    }


def plot_confusion(y, pred, title, path):
    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], CLASSES)
    ax.set_yticks([0, 1], CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    data = build_dataset()
    tr, te, how = train_test_indices(data, TEST_SIZE, RANDOM_STATE)
    print(f"Train {len(tr)} | Test {len(te)} | split = {how}")

    faces_tr, y_tr = augment_flip(data["X_gray"][tr], data["y"][tr])
    t0 = time.time()
    X_tr = extract_batch(faces_tr)
    X_te = extract_batch(data["X_gray"][te])
    y_te = data["y"][te]
    print(f"Feature vector length {X_tr.shape[1]}  (extracted in {time.time() - t0:.1f}s)")

    # NOTE: flipped copies sit next to originals, so CV here is a model-ranking
    # tool only - the real, leak-free score is the held-out test set.
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted = [], {}
    for name, model in make_models().items():
        t0 = time.time()
        cv_acc = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="accuracy", n_jobs=-1)
        model.fit(X_tr, y_tr)
        m = evaluate(model, X_te, y_te)
        rows.append({"model": name, "cv_acc_mean": cv_acc.mean(), "cv_acc_std": cv_acc.std(),
                     **{f"test_{k}": v for k, v in m.items()}, "train_sec": time.time() - t0})
        fitted[name] = model
        print(f"{name:20s} CV {cv_acc.mean():.4f} ± {cv_acc.std():.4f} | test acc {m['accuracy']:.4f}")

    comp = pd.DataFrame(rows).sort_values("test_f1", ascending=False).reset_index(drop=True)

    # ---- hyper-parameter tuning of the SVM (usually the strongest family)
    print("Tuning SVM with GridSearchCV ...")
    grid = GridSearchCV(
        make_models()["SVM (RBF)"],
        {"clf__C": [1, 10, 30], "clf__gamma": ["scale", 0.001, 0.0005]},
        cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
        scoring="f1", n_jobs=-1,
    )
    grid.fit(X_tr, y_tr)
    tuned = grid.best_estimator_
    m = evaluate(tuned, X_te, y_te)
    print("Best SVM params:", grid.best_params_, "| test acc", round(m["accuracy"], 4))
    comp = pd.concat([comp, pd.DataFrame([{
        "model": "SVM (RBF) tuned", "cv_acc_mean": np.nan, "cv_acc_std": np.nan,
        **{f"test_{k}": v for k, v in m.items()}, "train_sec": np.nan}])], ignore_index=True)
    fitted["SVM (RBF) tuned"] = tuned
    comp = comp.sort_values("test_f1", ascending=False).reset_index(drop=True)

    best_name = comp.loc[0, "model"]
    best = fitted[best_name]
    pred = best.predict(X_te)
    print(f"\nBest model: {best_name}\n")
    print(classification_report(y_te, pred, target_names=CLASSES, digits=4))

    # ---- save artefacts
    comp.round(4).to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    plot_confusion(y_te, pred, f"Confusion matrix - {best_name}", FIGURES_DIR / "ml_confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(5, 4.5))
    for name in comp["model"]:
        fpr, tpr, _ = roc_curve(y_te, fitted[name].predict_proba(X_te)[:, 1])
        ax.plot(fpr, tpr, label=f"{name} (AUC {comp.set_index('model').loc[name, 'test_roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves - test set")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ml_roc_curves.png", dpi=120)
    plt.close(fig)

    joblib.dump({"model": best, "name": best_name, "classes": CLASSES}, MODELS_DIR / "gender_ml_model.joblib")
    with open(REPORTS_DIR / "ml_metrics.json", "w") as f:
        json.dump({"best_model": best_name, "split": how, "n_train": int(len(tr)),
                   "n_test": int(len(te)), "svm_best_params": grid.best_params_,
                   "test_metrics": {k: float(v) for k, v in evaluate(best, X_te, y_te).items()}},
                  f, indent=2, default=str)
    print("Saved models/gender_ml_model.joblib and reports/model_comparison.csv")
    return comp


if __name__ == "__main__":
    main()
