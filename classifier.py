"""
classifier.py
-------------
Train and evaluate classifiers on top of CLIP video embeddings.

Two modes:
  1. train  — fit Logistic Regression / SVM on labeled embeddings, save model
  2. predict — load a saved model and predict on new embeddings

Usage:
  # Train
  python classifier.py train \
      --embeddings data/embeddings.npz \
      --model_out  models/classifier.pkl \
      --classifier lr          # lr | svm | mlp

  # Predict
  python classifier.py predict \
      --embeddings data/embeddings.npz \
      --model_in   models/classifier.pkl
"""

import argparse
import os
import pickle
import json
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)


CLASSIFIERS = {
    "lr": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    "svm": SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
    "mlp": MLPClassifier(
        hidden_layer_sizes=(256, 64),
        max_iter=500,
        early_stopping=True,
        random_state=42,
    ),
}


def load_embeddings(npz_path: str):
    """Load embeddings .npz and return only labeled samples."""
    data = np.load(npz_path, allow_pickle=True)
    embeddings = data["embeddings"]       # (N, 512)
    labels = data["labels"]               # (N,)
    video_names = data["video_names"]     # (N,)
    zero_shot_scores = data["zero_shot_scores"]  # (N,)

    # Keep only labeled samples (label != -1)
    mask = labels != -1
    X = embeddings[mask]
    y = labels[mask]
    names = video_names[mask]
    zs = zero_shot_scores[mask]

    print(f"Loaded {len(X)} labeled samples  (fake={y.sum()}, real={(y==0).sum()})")
    return X, y, names, zs


def build_pipeline(classifier_name: str) -> Pipeline:
    """StandardScaler -> Classifier pipeline."""
    clf = CLASSIFIERS.get(classifier_name)
    if clf is None:
        raise ValueError(f"Unknown classifier '{classifier_name}'. Choose from: {list(CLASSIFIERS)}")
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])


def train(embeddings_path: str, model_out: str, classifier_name: str = "lr", cv_folds: int = 5):
    X, y, names, zs = load_embeddings(embeddings_path)

    if len(X) < cv_folds:
        raise ValueError(f"Need at least {cv_folds} labeled samples for {cv_folds}-fold CV, got {len(X)}")

    pipeline = build_pipeline(classifier_name)

    # ── Cross-validation ──────────────────────────────────────────────────
    print(f"\nRunning {cv_folds}-fold cross-validation with {classifier_name.upper()}...")
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    cv_results = cross_validate(
        pipeline, X, y, cv=cv,
        scoring=["accuracy", "roc_auc", "neg_log_loss"],
        return_train_score=True,
    )

    cv_logloss = -cv_results["test_neg_log_loss"].mean()
    cv_logloss_std = cv_results["test_neg_log_loss"].std()

    print(f"\n{'='*50}")
    print(f"Cross-validation results ({cv_folds} folds)")
    print(f"{'='*50}")
    print(f"  Log Loss  : {cv_logloss:.4f} ± {cv_logloss_std:.4f}  <- Kaggle metric")
    print(f"  Accuracy  : {cv_results['test_accuracy'].mean():.4f} ± {cv_results['test_accuracy'].std():.4f}")
    print(f"  ROC-AUC   : {cv_results['test_roc_auc'].mean():.4f} ± {cv_results['test_roc_auc'].std():.4f}")

    # ── Zero-shot baseline comparison ────────────────────────────────────
    zs_preds = (zs > 0.5).astype(int)
    zs_acc = accuracy_score(y, zs_preds)
    try:
        zs_auc = roc_auc_score(y, zs)
        zs_ll = log_loss(y, zs)
    except Exception:
        zs_auc = float("nan")
        zs_ll = float("nan")
    print(f"\nZero-shot CLIP baseline:")
    print(f"  Log Loss  : {zs_ll:.4f}")
    print(f"  Accuracy  : {zs_acc:.4f}")
    print(f"  ROC-AUC   : {zs_auc:.4f}")

    # ── Final fit on all data ─────────────────────────────────────────────
    print(f"\nFitting final model on all {len(X)} samples...")
    pipeline.fit(X, y)

    y_pred = pipeline.predict(X)
    y_prob = pipeline.predict_proba(X)[:, 1]

    train_ll = log_loss(y, y_prob)
    print(f"\nTrain set metrics (full fit):")
    print(f"  Log Loss  : {train_ll:.4f}  <- Kaggle metric")
    print(f"  Accuracy  : {accuracy_score(y, y_pred):.4f}")
    print(f"  ROC-AUC   : {roc_auc_score(y, y_prob):.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y, y_pred, target_names=["Real", "Fake"]))
    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y, y_pred)
    print(f"  [[TN={cm[0,0]}, FP={cm[0,1]}],")
    print(f"   [FN={cm[1,0]}, TP={cm[1,1]}]]")

    # ── Save model ────────────────────────────────────────────────────────
    os.makedirs(Path(model_out).parent, exist_ok=True)
    with open(model_out, "wb") as f:
        pickle.dump(pipeline, f)

    # Save metadata
    meta = {
        "classifier": classifier_name,
        "n_samples": len(X),
        "n_fake": int(y.sum()),
        "n_real": int((y == 0).sum()),
        "cv_log_loss_mean": float(cv_logloss),
        "cv_log_loss_std": float(cv_logloss_std),
        "cv_accuracy_mean": float(cv_results["test_accuracy"].mean()),
        "cv_accuracy_std": float(cv_results["test_accuracy"].std()),
        "cv_auc_mean": float(cv_results["test_roc_auc"].mean()),
        "cv_auc_std": float(cv_results["test_roc_auc"].std()),
        "zs_log_loss": float(zs_ll),
        "zs_accuracy": float(zs_acc),
        "zs_auc": float(zs_auc),
    }
    meta_path = Path(model_out).with_suffix(".json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[OK] Model saved -> {model_out}")
    print(f"[OK] Metadata saved -> {meta_path}")
    return pipeline, meta


def predict(embeddings_path: str, model_in: str, output_path: str | None = None):
    """Load saved model and predict on all embeddings (including unlabeled)."""
    data = np.load(embeddings_path, allow_pickle=True)
    X = data["embeddings"]
    labels = data["labels"]
    video_names = data["video_names"]

    with open(model_in, "rb") as f:
        pipeline = pickle.load(f)

    y_prob = pipeline.predict_proba(X)[:, 1]
    y_pred = (y_prob > 0.5).astype(int)

    results = []
    for name, prob, pred, label in zip(video_names, y_prob, y_pred, labels):
        results.append({
            "video": str(name),
            "fake_probability": round(float(prob), 4),
            "prediction": "FAKE" if pred == 1 else "REAL",
            "true_label": "FAKE" if label == 1 else ("REAL" if label == 0 else "unknown"),
        })

    # Print summary
    print(f"\nPredictions on {len(results)} videos:")
    for r in results[:20]:  # show first 20
        marker = ""
        if r["true_label"] != "unknown":
            correct = (r["prediction"] == r["true_label"])
            marker = "[OK]" if correct else "[X]"
        print(f"  {marker} {r['video']}: {r['prediction']} ({r['fake_probability']:.3f})")

    if len(results) > 20:
        print(f"  ... and {len(results) - 20} more")

    # Evaluate if labels available
    mask = labels != -1
    if mask.sum() > 0:
        acc = accuracy_score(labels[mask], y_pred[mask])
        auc = roc_auc_score(labels[mask], y_prob[mask])
        ll = log_loss(labels[mask], y_prob[mask])
        print(f"\nLabeled subset ({mask.sum()} videos):")
        print(f"  Log Loss: {ll:.4f}  <- Kaggle metric")
        print(f"  Accuracy: {acc:.4f}  |  ROC-AUC: {auc:.4f}")

    if output_path:
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n[OK] Predictions saved -> {output_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train/predict deepfake classifier on CLIP embeddings")
    sub = parser.add_subparsers(dest="mode", required=True)

    # Train
    train_p = sub.add_parser("train")
    train_p.add_argument("--embeddings", required=True, help="Path to embeddings.npz")
    train_p.add_argument("--model_out", default="models/classifier.pkl")
    train_p.add_argument("--classifier", default="lr", choices=["lr", "svm", "mlp"],
                         help="lr=Logistic Regression, svm=SVM, mlp=Neural Net")
    train_p.add_argument("--cv_folds", type=int, default=5)

    # Predict
    pred_p = sub.add_parser("predict")
    pred_p.add_argument("--embeddings", required=True, help="Path to embeddings.npz")
    pred_p.add_argument("--model_in", required=True, help="Path to saved classifier.pkl")
    pred_p.add_argument("--output", default=None, help="Optional: save predictions to JSON")

    args = parser.parse_args()

    if args.mode == "train":
        train(args.embeddings, args.model_out, args.classifier, args.cv_folds)
    else:
        predict(args.embeddings, args.model_in, args.output)
