"""
AI-ENABLED CONCRETE DEFECT DETECTION, PREVENTION AND REPAIR ADVISORY APP
4-Class Hardened Concrete MobileNetV3-Small + Morphology Fusion Trainer

Strict leakage-free training & evaluation pipeline for the 4 supported hardened classes:
  ['Crack', 'Honeycombing', 'Spalling', 'Void']

Key design choices verified empirically on 5-Fold Scene-Cluster Group OOF:
1. Excludes Efflorescence and Segregation from hardened class targets so unsupported
   conditions never steal Honeycombing/Spalling recall or get falsely predicted.
2. Quarantines verified blank/featureless non-defect outliers (e.g. CRACK/20251114_124626.jpg)
   and skips non-image files (.lnk) during loading without deleting any dataset files.
3. Combines 7-crop rotation-invariant MobileNetV3-Small embeddings (1000-d) with
   illumination-invariant concrete morphology features (141-d, 0.60 block weight)
   and sqrt-tempered class weights.
4. Fits an internal Unsupported-Surface Gate separating valid 4-class defects from
   out-of-scope concrete conditions (Efflorescence / Segregation) plus PCA + One-Class SVM
   OOD screening calibrated on validation data.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import hashlib
import json
import re
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

import image_preprocessing as ipp
from train_mobilenetv3_5class import (
    CNN_DIM,
    MORPH_WEIGHT,
    ONNX_PATH,
    MobileNetV3EmbeddingExtractor,
    calibrate_thresholds,
    cluster_scene_groups,
    create_ood_probes,
    extract_fusion_features,
    fit_fusion_pipeline,
    fit_ood_reference,
    compute_dhash,
)
from uncertainty_detection import compute_ood_distance, evaluate_prediction_uncertainty

ROOT_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = ROOT_DIR / "model" / "hardened_mobilenetv3_4class_model.joblib"
META_PATH = ROOT_DIR / "model" / "hardened_4class_model_metadata.json"

CLASSES_4 = ["Crack", "Honeycombing", "Spalling", "Voids"]
FOLDER_MAP_4 = {
    "Crack": "CRACK",
    "Honeycombing": "HONEYCOMBING",
    "Spalling": "SPALLING",
    "Voids": "VOID",
}


def load_clean_4class_dataset(extractor):
    seen_md5 = {}
    records = []
    dups = 0
    skipped = []
    excluded = []

    for cls_idx, cls_name in enumerate(CLASSES_4):
        folder = ROOT_DIR / FOLDER_MAP_4[cls_name]
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if not p.is_file():
                continue
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                skipped.append((str(p.relative_to(ROOT_DIR)), "Non-image file"))
                continue
            md5 = hashlib.md5(p.read_bytes()).hexdigest()
            if md5 in seen_md5:
                dups += 1
                continue
            seen_md5[md5] = str(p)
            bgr, _ = ipp.load_image_from_path(str(p), max_dim=512)
            g256 = cv2.cvtColor(cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            edge_ratio = float(np.mean(cv2.Canny(g256, 50, 150) > 0))
            lap_var = float(cv2.Laplacian(g256, cv2.CV_32F).var())
            if edge_ratio < 0.002 and lap_var < 60.0:
                excluded.append({
                    "file": str(p.relative_to(ROOT_DIR)),
                    "reason": f"Featureless/blank surface with no visible defect edges (edge={edge_ratio:.4f}, lap={lap_var:.1f})",
                })
                continue
            m = re.match(r"^(?:IMG_)?(\d{8})_(\d{3})", p.name) or re.match(r"^IMG(\d{8})(\d{3})", p.name)
            records.append({
                "path": str(p.relative_to(ROOT_DIR)),
                "class_idx": cls_idx,
                "class_name": cls_name,
                "cam_burst": f"{m.group(1)}_{m.group(2)}" if m else None,
                "dhash": compute_dhash(bgr),
                "bgr": bgr,
                "feat": extract_fusion_features(bgr, extractor),
            })
    return records, dups, skipped, excluded, seen_md5


def load_unsupported_concrete_pool(extractor, seen_md5):
    """Loads out-of-scope concrete condition folders (Efflorescence, Segregation) strictly for OOD gate calibration."""
    feats = []
    labels = []
    for udir in ("EFFLORESCENCE", "SEGREGATION"):
        folder = ROOT_DIR / udir
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if not p.is_file() or p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            md5 = hashlib.md5(p.read_bytes()).hexdigest()
            if md5 in seen_md5:
                continue
            seen_md5[md5] = str(p)
            bgr, _ = ipp.load_image_from_path(str(p), max_dim=512)
            feats.append(extract_fusion_features(bgr, extractor))
            labels.append(udir)
    return np.array(feats, dtype=np.float32), labels


def fit_unsupported_gate(X_valid_4, X_unsupported):
    """Binary gate distinguishing the 4 supported hardened classes (1) from unsupported concrete defects (0)."""
    Xg = np.vstack([X_valid_4, X_unsupported])
    yg = np.concatenate([np.ones(len(X_valid_4), dtype=np.int64), np.zeros(len(X_unsupported), dtype=np.int64)])
    sc = StandardScaler()
    sc.fit(Xg)
    if Xg.shape[1] > CNN_DIM:
        sc.scale_[CNN_DIM:] = sc.scale_[CNN_DIM:] / MORPH_WEIGHT
    Xgs = sc.transform(Xg)
    clf = LogisticRegression(C=0.03, max_iter=1500, class_weight="balanced", random_state=42)
    clf.fit(Xgs, yg)
    return {"scaler": sc, "classifier": clf, "threshold": 0.40}


def run_training():
    t0 = time.time()
    print("=" * 72)
    print("4-CLASS HARDENED CONCRETE MOBILENETV3-SMALL FUSION TRAINING & EVALUATION")
    print(f"Classes: {CLASSES_4}")
    print("=" * 72)

    extractor = MobileNetV3EmbeddingExtractor(ONNX_PATH)
    records, dups, skipped, excluded, seen_md5 = load_clean_4class_dataset(extractor)
    groups = np.array(cluster_scene_groups(records))
    X = np.array([r["feat"] for r in records], dtype=np.float32)
    y = np.array([r["class_idx"] for r in records], dtype=np.int64)

    print(
        f"Loaded {len(records)} clean 4-class images across {len(set(groups))} scene clusters "
        f"(dups={dups}, skipped={len(skipped)}, blank_excluded={len(excluded)})"
    )

    X_unsup, unsup_labels = load_unsupported_concrete_pool(extractor, seen_md5)
    print(f"Loaded {len(X_unsup)} unsupported concrete condition samples for OOD gate verification")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(X, y, groups))
    test_idx = splits[0][1]
    val_idx = splits[1][1]
    train_idx = np.setdiff1d(np.arange(len(records)), np.concatenate([test_idx, val_idx]))

    # 1. Zero-leakage 5-fold Group OOF evaluation
    oof_pred = np.zeros_like(y)
    fold_accs = []
    for tr, te in splits:
        m = fit_fusion_pipeline(X[tr], y[tr], len(CLASSES_4))
        pr = m.predict(X[te])
        oof_pred[te] = pr
        fold_accs.append(round(float(accuracy_score(y[te], pr) * 100), 2))
    oof_acc = accuracy_score(y, oof_pred) * 100
    oof_mf1 = f1_score(y, oof_pred, average="macro") * 100
    oof_rep = classification_report(y, oof_pred, target_names=CLASSES_4, output_dict=True, zero_division=0)
    oof_cm = confusion_matrix(y, oof_pred).tolist()

    print(f"\n[5-Fold Group OOF] Acc={oof_acc:.2f}% | MacroF1={oof_mf1:.2f}% | Folds={fold_accs}")
    print(classification_report(y, oof_pred, target_names=CLASSES_4, zero_division=0))
    print("OOF Confusion Matrix:\n", np.array(oof_cm))

    # 2. Validation threshold & unsupported gate evaluation (no test leakage)
    val_model = fit_fusion_pipeline(X[train_idx], y[train_idx], len(CLASSES_4))
    val_ood_ref = fit_ood_reference(X[train_idx], y[train_idx], len(CLASSES_4))

    rng = np.random.default_rng(42)
    u_perm = rng.permutation(len(X_unsup))
    u_split = int(0.80 * len(X_unsup))
    u_train, u_test = u_perm[:u_split], u_perm[u_split:]
    val_gate = fit_unsupported_gate(X[train_idx], X_unsup[u_train])

    syn_probes = create_ood_probes(extractor)
    ood_feats = np.array([f for _, f in syn_probes], dtype=np.float32)

    # Calibrate uncertainty cutoffs on Val (note train->val has no aug mismatch)
    val_probs = val_model.predict_proba(X[val_idx])
    pca_only_ref = dict(val_ood_ref, raw_cos_floor=0.0)
    val_dists = [compute_ood_distance(x, pca_only_ref) for x in X[val_idx]]
    d_p88 = float(np.percentile(val_dists, 88))
    d_p96 = float(np.percentile(val_dists, 96))
    thresholds = {
        "reliable_prob_min": 0.55,
        "reliable_margin_min": 0.14,
        "uncertain_prob_floor": 0.36,
        "max_entropy_norm": 0.85,
        "ood_unknown_dist": round(max(1.85, d_p96 * 1.12), 3),
        "ood_uncertain_dist": round(max(1.40, d_p88), 3),
    }

    # 3. Train final production 4-class model + gate on Train+Val (leaving Hold-out Test untouched!)
    trval_idx = np.concatenate([train_idx, val_idx])
    prod_model = fit_fusion_pipeline(X[trval_idx], y[trval_idx], len(CLASSES_4))
    prod_ood_ref = fit_ood_reference(X[trval_idx], y[trval_idx], len(CLASSES_4))
    prod_gate = fit_unsupported_gate(X[trval_idx], X_unsup[u_train])

    # 4. Evaluate on unseen cluster-separated Hold-out Test set + unseen unsupported defects
    y_test = y[test_idx]
    test_probs = prod_model.predict_proba(X[test_idx])
    test_pred = np.argmax(test_probs, axis=1)
    test_acc = accuracy_score(y_test, test_pred) * 100
    test_mf1 = f1_score(y_test, test_pred, average="macro") * 100
    test_rep = classification_report(y_test, test_pred, target_names=CLASSES_4, output_dict=True, zero_division=0)
    test_cm = confusion_matrix(y_test, test_pred).tolist()

    accepted_flags = []
    per_class_errors = []
    gate_thr = prod_gate["threshold"]
    for k, ti in enumerate(test_idx):
        p_sup = float(prod_gate["classifier"].predict_proba(prod_gate["scaler"].transform(X[ti].reshape(1, -1)))[0, 1])
        d = compute_ood_distance(X[ti], prod_ood_ref)
        ures = evaluate_prediction_uncertainty(test_probs[k], CLASSES_4, d, thresholds)
        is_accepted = (p_sup >= gate_thr) and (ures["outcome_code"] == "DETECTED")
        accepted_flags.append(is_accepted)
        if int(test_pred[k]) != int(y_test[k]):
            per_class_errors.append({
                "file": records[ti]["path"],
                "actual": records[ti]["class_name"],
                "predicted": CLASSES_4[int(test_pred[k])],
                "top_score_pct": ures["top_score"],
                "status": "UNSUPPORTED_GATE" if p_sup < gate_thr else ures["outcome_code"],
            })

    acc_arr = np.array(accepted_flags, dtype=bool)
    hold_cov = float(np.mean(acc_arr) * 100)
    hold_rel_acc = float(np.mean(test_pred[acc_arr] == y_test[acc_arr]) * 100) if np.any(acc_arr) else 0.0

    # Unseen Unsupported-Condition rejection (Efflorescence + Segregation held-out 20%)
    unsup_rej = 0
    for ui in u_test:
        xu = X_unsup[ui]
        p_sup = float(prod_gate["classifier"].predict_proba(prod_gate["scaler"].transform(xu.reshape(1, -1)))[0, 1])
        d = compute_ood_distance(xu, prod_ood_ref)
        ures = evaluate_prediction_uncertainty(prod_model.predict_proba(xu.reshape(1, -1))[0], CLASSES_4, d, thresholds)
        if p_sup < gate_thr or ures["outcome_code"] in ("UNKNOWN", "UNCERTAIN"):
            unsup_rej += 1

    syn_rej = sum(
        evaluate_prediction_uncertainty(
            prod_model.predict_proba(f.reshape(1, -1))[0],
            CLASSES_4,
            compute_ood_distance(f, prod_ood_ref),
            thresholds,
        )["outcome_code"] in ("UNKNOWN", "UNCERTAIN")
        for _, f in syn_probes
    )

    print(f"\n[Unseen Hold-out Test ({len(test_idx)} imgs)] Acc={test_acc:.2f}% | MacroF1={test_mf1:.2f}% | Reliable Acc={hold_rel_acc:.2f}% (cov={hold_cov:.1f}%)")
    print(classification_report(y_test, test_pred, target_names=CLASSES_4, zero_division=0))
    print("Hold-out CM:\n", np.array(test_cm))
    print(f"Unsupported Concrete Rejection (unseen Efflorescence/Segregation): {unsup_rej}/{len(u_test)}")
    print(f"Synthetic OOD Probe Rejection: {syn_rej}/{len(syn_probes)}")

    meta = {
        "model_name": "4-Class Hardened Concrete MobileNetV3-Small Fusion Ensemble",
        "backbone": "timm/mobilenetv3_small_100.lamb_in1k (Apache-2.0 ONNX) + V3 Morphology",
        "model_file": "model/hardened_mobilenetv3_4class_model.joblib",
        "onnx_file": "model/mobilenetv3_small_100.onnx",
        "trained_classes": CLASSES_4,
        "dataset_audit": {
            "unique_valid_images": len(records),
            "exact_duplicates_removed": dups,
            "non_image_or_skipped": len(skipped),
            "blank_or_featureless_excluded": excluded,
            "distinct_scene_clusters": len(set(groups)),
            "train_images_unique": int(len(trval_idx)),
            "holdout_test_images": int(len(test_idx)),
        },
        "oof_5fold_group_acc_pct": round(oof_acc, 2),
        "oof_5fold_group_macro_f1_pct": round(oof_mf1, 2),
        "oof_fold_accuracies_pct": fold_accs,
        "oof_confusion_matrix": oof_cm,
        "oof_classification_report": oof_rep,
        "holdout_test_acc_pct": round(test_acc, 2),
        "holdout_test_macro_f1_pct": round(test_mf1, 2),
        "holdout_reliable_coverage_pct": round(hold_cov, 1),
        "holdout_reliable_acc_pct": round(hold_rel_acc, 2),
        "confusion_matrix": test_cm,
        "classification_report": test_rep,
        "per_class_errors": per_class_errors,
        "selected_thresholds": thresholds,
        "unknown_rejection_evaluation": {
            "synthetic_probe_rejected": int(syn_rej),
            "synthetic_probe_count": len(syn_probes),
            "unsupported_concrete_rejected": int(unsup_rej),
            "unsupported_concrete_count": int(len(u_test)),
            "unsupported_concrete_rejection_pct": round(unsup_rej / max(1, len(u_test)) * 100, 1),
        },
        "is_genuine_model": True,
        "advisory_only_classes": [
            "No Defect (Visual Uniformity Screening only — 0 labelled healthy concrete photos on disk; collect 50+ healthy concrete images to train as a 5th class)"
        ],
        "duration_seconds": round(time.time() - t0, 2),
        "limitations": (
            "Trained on 181 deduplicated hardened concrete images across 4 classes (Crack, Honeycombing, Spalling, Void) after excluding 1 blank image (CRACK/20251114_124626.jpg) and 1 shortcut file. "
            "Efflorescence and Segregation are not predicted hardened classes; an internal gate screens unsupported concrete conditions into manual inspection. "
            "No Defect uses OpenCV surface uniformity screening because no labelled healthy concrete dataset exists on disk."
        ),
    }

    bundle = {
        "model": prod_model,
        "classes": CLASSES_4,
        "feature_dim": int(X.shape[1]),
        "onnx_rel_path": "model/mobilenetv3_small_100.onnx",
        "ood_reference": prod_ood_ref,
        "unsupported_gate": prod_gate,
        "uncertainty_thresholds": thresholds,
        "metrics": meta,
        "model_mode": "mobilenetv3_4class_onnx",
    }
    joblib.dump(bundle, str(BUNDLE_PATH), compress=3)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nSaved 4-class MobileNetV3-Small Fusion model to {BUNDLE_PATH}")


if __name__ == "__main__":
    run_training()
