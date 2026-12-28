"""
AI-ENABLED CONCRETE DEFECT DETECTION, PREVENTION AND REPAIR ADVISORY APP
Future Fresh Concrete Model Training Script (train_fresh_concrete_model.py)

Trains a separate Fresh Concrete model ONLY when verified labelled data exists
in datasets/fresh_concrete/ (via datasets/prepare_fresh_concrete_dataset.py).
Uses group-aware Train/Validation/Test splits (preventing video-frame leakage),
consistent preprocessing, confusion matrix, precision/recall/F1, and accuracy reporting.
"""

import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import VotingClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler

from datasets.prepare_fresh_concrete_dataset import prepare_grouped_splits, CLASSES
import image_preprocessing as ipp

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "model"
FRESH_MODEL_PATH = MODEL_DIR / "fresh_concrete_model.joblib"
FRESH_META_PATH = MODEL_DIR / "fresh_concrete_metadata.json"


def train_fresh_concrete_model():
    print("=" * 70)
    print("FRESH CONCRETE MODEL TRAINING PIPELINE (SEPARATE FROM HARDENED CONCRETE)")
    print("=" * 70)

    manifest = prepare_grouped_splits()
    if manifest is None:
        print("\nTraining aborted safely: no verified labelled fresh concrete dataset available yet.")
        print("Current mode remains: 'Visual assessment mode – user input required.'")
        return False

    records = manifest["records"]
    X_train, y_train = [], []
    X_val, y_val = [], []
    X_test, y_test = [], []

    for rec in records:
        abs_p = ROOT_DIR / "datasets" / rec["path"]
        bgr, _ = ipp.load_image_from_path(str(abs_p), max_dim=512)
        feat = ipp.extract_concrete_features(bgr)
        if rec["split"] == "train":
            X_train.append(feat); y_train.append(rec["class_idx"])
        elif rec["split"] == "val":
            X_val.append(feat); y_val.append(rec["class_idx"])
        else:
            X_test.append(feat); y_test.append(rec["class_idx"])

    X_train, y_train = np.array(X_train), np.array(y_train)
    X_val, y_val = np.array(X_val), np.array(y_val)
    X_test, y_test = np.array(X_test), np.array(y_test)

    model = VotingClassifier(
        estimators=[
            ("lr", make_pipeline(PowerTransformer(), LogisticRegression(C=0.25, max_iter=1000, random_state=42))),
            ("et", make_pipeline(StandardScaler(), ExtraTreesClassifier(n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42))),
            ("hgb", make_pipeline(StandardScaler(), HistGradientBoostingClassifier(max_iter=150, max_depth=4, learning_rate=0.05, random_state=42))),
        ],
        voting="soft",
    )
    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)
    val_acc = float(accuracy_score(y_val, val_pred) * 100)
    test_acc = float(accuracy_score(y_test, test_pred) * 100)
    report = classification_report(y_test, test_pred, target_names=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, test_pred).tolist()

    print(f"\nValidation Accuracy: {val_acc:.2f}%")
    print(f"Hold-out Test Accuracy: {test_acc:.2f}%")
    print(classification_report(y_test, test_pred, target_names=CLASSES, zero_division=0))
    print("Confusion Matrix:\n", np.array(cm))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"classes": CLASSES, "model": model}, str(FRESH_MODEL_PATH), compress=3)
    with open(FRESH_META_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "classes": CLASSES,
            "val_accuracy_pct": round(val_acc, 2),
            "test_accuracy_pct": round(test_acc, 2),
            "classification_report": report,
            "confusion_matrix": cm,
        }, f, indent=2)
    print(f"Saved fresh concrete model to {FRESH_MODEL_PATH}")
    return True


if __name__ == "__main__":
    train_fresh_concrete_model()
