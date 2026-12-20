"""Train and cross-validate 4 classical TF-IDF classifiers on Figure Eight train.csv (Phase 2).

Models (Plan V2.1, Section 5.2.1):
  1. logreg        : TfidfVectorizer + LogisticRegression(class_weight="balanced")
  2. linear_svc    : TfidfVectorizer + CalibratedClassifierCV(LinearSVC(class_weight="balanced"))
  3. random_forest : TfidfVectorizer + RandomForestClassifier(class_weight="balanced")
  4. xgboost       : TfidfVectorizer + XGBClassifier(sample_weight=balanced)

All vectorization, class/sample weighting, and LinearSVC probability calibration
are strictly fit inside the training split of every Stratified 5-fold CV iteration
to prevent any data leakage. After CV, each pipeline is refit on the full train.csv,
saved to models/classical/<model>.joblib, and scored on val.csv.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from xgboost import XGBClassifier

from src.config import (
    CLASSICAL_MODEL_NAMES,
    CLASSICAL_MODELS_DIR,
    CV_FOLDS,
    CV_RESULTS_PATH,
    ID_TO_LABEL,
    LABEL_NAMES,
    ML_RESULTS_DIR,
    MODEL_DISPLAY_NAMES,
    SEED,
    TFIDF_PARAMS,
    TRAIN_PATH,
    VAL_PATH,
    compute_ml_triage_priority,
    ensure_directories,
)


def compute_balanced_class_weights(y: np.ndarray) -> dict[int, float]:
    """Compute statistical balanced class weights N / (K * N_c)."""
    classes = np.arange(len(LABEL_NAMES), dtype=int)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def build_classical_pipeline(model_name: str, random_state: int = SEED) -> Pipeline:
    """Construct a leak-free TF-IDF + classifier Pipeline for one classical baseline."""
    vectorizer = TfidfVectorizer(
        ngram_range=tuple(TFIDF_PARAMS["ngram_range"]),
        max_features=int(TFIDF_PARAMS["max_features"]),
        sublinear_tf=bool(TFIDF_PARAMS["sublinear_tf"]),
        min_df=int(TFIDF_PARAMS["min_df"]),
    )

    if model_name == "logreg":
        clf: Any = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        )
    elif model_name == "linear_svc":
        base_svc = LinearSVC(
            class_weight="balanced",
            random_state=random_state,
            max_iter=5000,
        )
        # Internal 3-fold Platt calibration strictly inside whatever training set is passed to fit()
        clf = CalibratedClassifierCV(
            estimator=base_svc,
            method="sigmoid",
            cv=3,
        )
    elif model_name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
    elif model_name == "xgboost":
        clf = XGBClassifier(
            objective="multi:softprob",
            num_class=len(LABEL_NAMES),
            eval_metric="mlogloss",
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            device="cpu",
            random_state=random_state,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown classical model: {model_name}")

    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def _fit_pipeline(pipe: Pipeline, model_name: str, X_train: pd.Series, y_train: np.ndarray) -> Pipeline:
    """Fit pipeline, passing balanced sample weights inside fold for XGBoost."""
    if model_name == "xgboost":
        sw = compute_sample_weight(class_weight="balanced", y=y_train)
        pipe.fit(X_train, y_train, clf__sample_weight=sw)
    else:
        pipe.fit(X_train, y_train)
    return pipe


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    labels = list(range(len(LABEL_NAMES)))
    per_class_recall = recall_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class_f1 = f1_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    for idx, name in enumerate(LABEL_NAMES):
        metrics[f"recall_{name}"] = float(per_class_recall[idx])
        metrics[f"f1_{name}"] = float(per_class_f1[idx])
    return metrics


def _save_val_predictions(
    model_name: str,
    val_df: pd.DataFrame,
    probs: np.ndarray,
) -> Path:
    pred_ids = np.argmax(probs, axis=1).astype(int)
    pred_labels = [ID_TO_LABEL[i] for i in pred_ids]
    pred_priorities = [
        compute_ml_triage_priority(lbl, txt)
        for lbl, txt in zip(pred_labels, val_df["text_raw"].tolist())
    ]
    out = pd.DataFrame(
        {
            "id": val_df["id"].to_numpy(),
            "true_label": val_df["label"].to_numpy(),
            "true_label_id": val_df["label_id"].to_numpy(),
            "true_priority": val_df["priority"].to_numpy(),
            "pred_label": pred_labels,
            "pred_label_id": pred_ids,
            "pred_priority": pred_priorities,
            "confidence": np.max(probs, axis=1),
        }
    )
    for idx, name in enumerate(LABEL_NAMES):
        out[f"prob_{name}"] = probs[:, idx]
    out_path = ML_RESULTS_DIR / f"val_preds_{model_name}.csv"
    out.to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n")
    return out_path


def train_classical_models() -> dict[str, Any]:
    """Run 5-fold Stratified CV on train.csv, refit on full train, save models & val predictions."""
    ensure_directories()

    train_df = pd.read_csv(TRAIN_PATH, encoding="utf-8")
    val_df = pd.read_csv(VAL_PATH, encoding="utf-8")

    X_train = train_df["text_clean"].astype(str)
    y_train = train_df["label_id"].to_numpy(dtype=int)
    X_val = val_df["text_clean"].astype(str)
    y_val = val_df["label_id"].to_numpy(dtype=int)

    class_weights = compute_balanced_class_weights(y_train)
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    splits = list(skf.split(X_train, y_train))

    print("=== PHASE 2.1: CLASSICAL TF-IDF MODELS (5-FOLD STRATIFIED CV ON TRAIN) ===")
    print(f"  Train rows: {len(train_df):,} | Val rows: {len(val_df):,} | Folds: {CV_FOLDS}")
    print(
        "  Balanced class weights N/(K*N_c): "
        + ", ".join(f"{LABEL_NAMES[k]}={v:.4f}" for k, v in class_weights.items())
    )

    fold_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    val_summary: dict[str, dict[str, float]] = {}

    for model_name in CLASSICAL_MODEL_NAMES:
        print(f"\n[{model_name}] Running {CV_FOLDS}-fold Stratified CV ...")
        model_fold_metrics: list[dict[str, float]] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(splits, start=1):
            t0 = time.perf_counter()
            pipe = build_classical_pipeline(model_name, random_state=SEED + fold_idx)
            _fit_pipeline(pipe, model_name, X_train.iloc[tr_idx], y_train[tr_idx])
            fit_sec = time.perf_counter() - t0

            y_va_pred = pipe.predict(X_train.iloc[va_idx])
            m = _compute_metrics(y_train[va_idx], y_va_pred)
            m["fit_time_sec"] = float(fit_sec)
            model_fold_metrics.append(m)

            fold_row = {
                "model": model_name,
                "display_name": MODEL_DISPLAY_NAMES[model_name],
                "fold": fold_idx,
                "n_train": int(len(tr_idx)),
                "n_val": int(len(va_idx)),
                **m,
            }
            fold_rows.append(fold_row)
            print(
                f"  Fold {fold_idx}/{CV_FOLDS}: F1-macro={m['f1_macro']:.4f} | "
                f"Acc={m['accuracy']:.4f} | Recall(help_shelter)={m['recall_help_shelter']:.4f} "
                f"({fit_sec:.1f}s)"
            )

        # Aggregate 5-fold mean and sample std (ddof=1)
        metric_keys = [
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "f1_weighted",
            "recall_help_shelter",
            "recall_deliver_supply",
            "recall_close_road",
            "recall_inform_alert",
            "recall_irrelevant",
            "fit_time_sec",
        ]
        summary_row: dict[str, Any] = {
            "model": model_name,
            "display_name": MODEL_DISPLAY_NAMES[model_name],
            "n_folds": CV_FOLDS,
        }
        for key in metric_keys:
            vals = np.array([mf[key] for mf in model_fold_metrics], dtype=np.float64)
            summary_row[f"{key}_mean"] = round(float(vals.mean()), 6)
            summary_row[f"{key}_std"] = round(float(vals.std(ddof=1)), 6)
        summary_rows.append(summary_row)

        print(
            f"  -> CV 5-fold F1-macro = {summary_row['f1_macro_mean']:.4f} "
            f"± {summary_row['f1_macro_std']:.4f}"
        )

        # Refit on full train.csv and persist joblib artifact
        t_full = time.perf_counter()
        full_pipe = build_classical_pipeline(model_name, random_state=SEED)
        _fit_pipeline(full_pipe, model_name, X_train, y_train)
        full_fit_sec = time.perf_counter() - t_full

        model_path = CLASSICAL_MODELS_DIR / f"{model_name}.joblib"
        joblib.dump(full_pipe, model_path, compress=3)

        # Predict on val.csv
        val_probs = full_pipe.predict_proba(X_val)
        val_pred = np.argmax(val_probs, axis=1)
        val_m = _compute_metrics(y_val, val_pred)
        val_m["full_fit_time_sec"] = round(float(full_fit_sec), 3)
        val_summary[model_name] = val_m
        _save_val_predictions(model_name, val_df, val_probs)

        print(
            f"  -> Refit full train ({full_fit_sec:.1f}s) saved to {model_path.name} | "
            f"Val F1-macro={val_m['f1_macro']:.4f}, Recall(help_shelter)={val_m['recall_help_shelter']:.4f}"
        )

    cv_df = pd.DataFrame(summary_rows).sort_values("f1_macro_mean", ascending=False).reset_index(drop=True)
    cv_df.to_csv(CV_RESULTS_PATH, index=False, encoding="utf-8", lineterminator="\n")

    folds_detail_path = ML_RESULTS_DIR / "cv_folds_detail.csv"
    pd.DataFrame(fold_rows).to_csv(folds_detail_path, index=False, encoding="utf-8", lineterminator="\n")

    meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "cv_folds": CV_FOLDS,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "tfidf_params": TFIDF_PARAMS,
        "class_weights_balanced_train": {LABEL_NAMES[k]: round(v, 6) for k, v in class_weights.items()},
        "versions": {
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "models_saved": [str((CLASSICAL_MODELS_DIR / f"{m}.joblib").name) for m in CLASSICAL_MODEL_NAMES],
        "val_metrics_preview": val_summary,
    }
    meta_path = ML_RESULTS_DIR / "classical_train_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nSaved CV summary -> {CV_RESULTS_PATH}")
    print(f"Saved fold detail -> {folds_detail_path}")
    print(f"Saved metadata -> {meta_path}")
    return meta


def main() -> None:
    train_classical_models()


if __name__ == "__main__":
    main()
