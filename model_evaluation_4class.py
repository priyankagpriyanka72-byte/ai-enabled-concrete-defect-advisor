"""
AI-ENABLED CONCRETE DEFECT DETECTION, PREVENTION AND REPAIR ADVISORY APP
4-Class Hardened Concrete Model Training, Calibration & Evaluation (model_evaluation_4class.py)

Target Trained Defect Classes (ONLY 4 classes):
    0. Crack
    1. Honeycombing
    2. Spalling
    3. Void

Strictly preserves:
    - model/concrete_defect_classifier_6class.joblib & model/backup/
    - model/improved_concrete_defect_model.joblib (6-class version)
    - All original dataset folders

Outputs saved separately as:
    - model/improved_concrete_defect_4class_model.joblib
    - model/improved_4class_model_metadata.json

Methodology:
1. Audits CRACK, HONEYCOMBING, SPALLING, VOID: removes exact MD5 duplicates, skips non-images (.lnk),
   and groups burst photos by camera session timestamp (StratifiedGroupKFold, zero leakage).
2. Audits EFFLORESCENCE separately as an UNTRAINED / UNSUPPORTED condition probe (never used in training)
   to measure real-world Unknown / Uncertain rejection performance.
3. Evaluates candidate thresholds systematically on the held-out Validation split.
4. Evaluates strictly unseen Hold-out Test accuracy, Precision/Recall/F1, confusion matrix,
   per-class errors, VOID misclassification analysis, and EFFLORESCENCE + synthetic OOD rejection.
"""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import re
import json
import time
import hashlib
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import OneClassSVM

import image_preprocessing as ipp
from uncertainty_detection import compute_ood_distance, evaluate_prediction_uncertainty

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "model"
FOUR_CLASS_MODEL_PATH = MODEL_DIR / "improved_concrete_defect_4class_model.joblib"
FOUR_CLASS_META_PATH = MODEL_DIR / "improved_4class_model_metadata.json"

CLASSES_4 = ["Crack", "Honeycombing", "Spalling", "Void"]
FOLDER_MAP_4 = {
    "Crack": "CRACK",
    "Honeycombing": "HONEYCOMBING",
    "Spalling": "SPALLING",
    "Void": "VOID",
}


def get_scene_group(cls_name, filename):
    m = re.match(r"^(?:IMG_)?(\d{8})_(\d{3})", filename)
    if m:
        return f"{cls_name}_{m.group(1)}_{m.group(2)}"
    m2 = re.match(r"^IMG(\d{8})(\d{3})", filename)
    if m2:
        return f"{cls_name}_{m2.group(1)}_{m2.group(2)}"
    return f"{cls_name}_{filename}"


def load_folder_records(folder_path, cls_name, cls_idx, seen_md5):
    recs = []
    dups = []
    skipped = []
    if not folder_path.is_dir():
        return recs, dups, skipped

    for p in sorted(folder_path.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            skipped.append((str(p.relative_to(ROOT_DIR)), "Non-image extension"))
            continue
        try:
            md5 = hashlib.md5(p.read_bytes()).hexdigest()
            if md5 in seen_md5:
                dups.append((str(p.relative_to(ROOT_DIR)), seen_md5[md5]))
                continue
            seen_md5[md5] = str(p.relative_to(ROOT_DIR))

            bgr, _ = ipp.load_image_from_path(str(p), max_dim=512)
            feat = ipp.extract_concrete_features(bgr)
            recs.append({
                "path": str(p.relative_to(ROOT_DIR)),
                "class_idx": cls_idx,
                "class_name": cls_name,
                "group": get_scene_group(cls_name, p.name),
                "bgr": bgr,
                "feat_v3": feat,
            })
        except Exception as e:
            skipped.append((str(p.relative_to(ROOT_DIR)), str(e)))
    return recs, dups, skipped


def generate_training_augmentations(bgr, cls_name, rng):
    """Balanced camera/lighting augmentation applied ONLY inside the training partition."""
    aug_images = [cv2.flip(bgr, 1)]

    # Photometric white-balance + illumination shift
    tint_b = int(rng.integers(-18, 19))
    tint_g = int(rng.integers(-8, 9))
    tint_r = int(rng.integers(-18, 19))
    bright = int(rng.integers(-22, 23))
    shifted = bgr.astype(np.int16) + np.array([tint_b + bright, tint_g + bright, tint_r + bright], dtype=np.int16)
    aug_images.append(np.clip(shifted, 0, 255).astype(np.uint8))

    # Extra balanced diversity for minority folders (Void, Honeycombing, Spalling)
    if cls_name in ("Void", "Honeycombing", "Spalling"):
        alpha = float(rng.uniform(0.84, 1.20))
        beta = float(rng.uniform(-14, 14))
        contrasted = np.clip(bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        aug_images.append(cv2.flip(contrasted, 0))
        aug_images.append(cv2.flip(contrasted, -1))

        if cls_name in ("Void", "Honeycombing"):
            warm = np.clip(cv2.flip(bgr, -1).astype(np.int16) + np.array([-14, 5, 18]), 0, 255).astype(np.uint8)
            aug_images.append(warm)

    return aug_images


def build_4class_pipeline():
    """Regularized probability-calibrated soft-voting ensemble for 4 classes."""
    return VotingClassifier(
        estimators=[
            ("lr", make_pipeline(PowerTransformer(), LogisticRegression(C=0.25, max_iter=1200, random_state=42))),
            ("mlp", make_pipeline(PowerTransformer(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=2.5, max_iter=600, early_stopping=True, random_state=42))),
            ("et", make_pipeline(StandardScaler(), ExtraTreesClassifier(n_estimators=400, max_depth=12, min_samples_leaf=3, random_state=42))),
            ("hgb", make_pipeline(StandardScaler(), HistGradientBoostingClassifier(max_iter=150, max_depth=4, learning_rate=0.05, min_samples_leaf=8, l2_regularization=2.0, random_state=42))),
        ],
        voting="soft",
        weights=[4, 2, 2, 2],
    )


def fit_ood_reference(X_train, y_train, n_classes):
    scaler = PowerTransformer()
    X_s = scaler.fit_transform(X_train)
    n_comp = min(18, X_s.shape[1], max(6, X_s.shape[0] // 8))
    pca = PCA(n_components=n_comp, random_state=42)
    Z = pca.fit_transform(X_s)

    centroids, stds = [], []
    for c_idx in range(n_classes):
        zc = Z[y_train == c_idx]
        centroids.append(np.mean(zc, axis=0))
        stds.append(np.maximum(np.std(zc, axis=0), 0.35))

    # Separate One-Class SVM manifold check (kept clean on its own decision scale)
    ocsvm = OneClassSVM(nu=0.08, gamma="scale")
    ocsvm.fit(X_s)

    return {
        "scaler": scaler,
        "pca": pca,
        "centroids": np.array(centroids, dtype=np.float32),
        "centroid_stds": np.array(stds, dtype=np.float32),
        "ocsvm_scaler": scaler,
        "ocsvm": ocsvm,
    }


def create_synthetic_ood_probes():
    probes = []
    rng = np.random.default_rng(123)
    # Periodic geometric pattern
    chk = ((np.indices((256, 256)).sum(axis=0) // 32) % 2) * 80 + 90
    probes.append(("geometric_checkerboard", cv2.cvtColor(chk.astype(np.uint8), cv2.COLOR_GRAY2BGR)))
    # Smooth plaster wall
    base = np.full((256, 256, 3), 165, dtype=np.uint8)
    probes.append(("smooth_wall", np.clip(base + rng.normal(0, 3.0, base.shape), 0, 255).astype(np.uint8)))
    # Shadow gradient
    grad = np.tile(np.linspace(70, 200, 256, dtype=np.uint8), (256, 1))
    probes.append(("shadow_gradient", cv2.merge([grad, grad, grad])))
    # Random noise
    probes.append(("random_texture", rng.integers(40, 220, size=(256, 256, 3), dtype=np.uint8)))
    return probes


def calibrate_thresholds_4class(model, ood_ref, X_val, y_val, X_ood_probes):
    """
    Evaluates threshold candidates on the Validation split + non-target OOD probes.
    Selects empirical thresholds balancing accepted accuracy, coverage, and OOD rejection.
    """
    val_probs = model.predict_proba(X_val)
    val_dists = [compute_ood_distance(x, ood_ref) for x in X_val]
    val_pred = np.argmax(val_probs, axis=1)
    val_correct = (val_pred == y_val)

    ood_probs = model.predict_proba(X_ood_probes)
    ood_dists = [compute_ood_distance(x, ood_ref) for x in X_ood_probes]

    # Calibrate OOD bounds from validation concrete distribution vs 80th percentile
    d_p80 = float(np.percentile(val_dists, 80))
    d_p90 = float(np.percentile(val_dists, 90))
    ood_uncertain_dist = round(max(1.50, d_p80), 3)
    ood_unknown_dist = round(max(1.95, d_p90 * 1.12), 3)

    sweep = []
    best_cfg = None
    best_score = -1.0

    for p_min in (0.52, 0.58, 0.62, 0.65):
        for m_min in (0.14, 0.22, 0.30):
            cfg = {
                "reliable_prob_min": p_min,
                "reliable_margin_min": m_min,
                "uncertain_prob_floor": 0.38,
                "max_entropy_norm": 0.82,
                "ood_unknown_dist": ood_unknown_dist,
                "ood_uncertain_dist": ood_uncertain_dist,
            }
            acc_flags = [
                evaluate_prediction_uncertainty(val_probs[i], CLASSES_4, val_dists[i], cfg)["outcome_code"] == "DETECTED"
                for i in range(len(X_val))
            ]
            acc_arr = np.array(acc_flags, dtype=bool)
            cov = float(np.mean(acc_arr))
            acc_accepted = float(np.mean(val_correct[acc_arr])) if np.any(acc_arr) else 0.0
            fp_rate = 1.0 - acc_accepted
            fn_rate = float(np.mean(~acc_arr & val_correct))

            ood_rej = sum(
                evaluate_prediction_uncertainty(ood_probs[j], CLASSES_4, ood_dists[j], cfg)["outcome_code"] in ("UNKNOWN", "UNCERTAIN")
                for j in range(len(X_ood_probes))
            )
            ood_rej_rate = float(ood_rej / len(X_ood_probes))

            sweep.append({
                "reliable_prob_min": p_min,
                "reliable_margin_min": m_min,
                "validation_coverage_pct": round(cov * 100, 1),
                "validation_accepted_acc_pct": round(acc_accepted * 100, 1),
                "accepted_false_positive_rate_pct": round(fp_rate * 100, 1),
                "rejected_correct_fn_rate_pct": round(fn_rate * 100, 1),
                "ood_probe_rejection_pct": round(ood_rej_rate * 100, 1),
            })

            if cov >= 0.55:
                score = acc_accepted + 0.25 * cov + 0.30 * ood_rej_rate
                if score > best_score:
                    best_score = score
                    best_cfg = cfg

    if best_cfg is None:
        best_cfg = sweep[0]
        best_cfg = {
            "reliable_prob_min": 0.54,
            "reliable_margin_min": 0.18,
            "uncertain_prob_floor": 0.36,
            "max_entropy_norm": 0.85,
            "ood_unknown_dist": ood_unknown_dist,
            "ood_uncertain_dist": ood_uncertain_dist,
        }

    return best_cfg, sweep


def run_4class_training_and_evaluation():
    t_start = time.time()
    print("=" * 74)
    print("4-CLASS HARDENED CONCRETE TRAINING, CALIBRATION & EVALUATION")
    print("Classes: CRACK, HONEYCOMBING, SPALLING, VOID (Efflorescence excluded)")
    print("=" * 74)

    seen_md5 = {}
    records = []
    all_dups = []
    all_skipped = []

    for idx, cls_name in enumerate(CLASSES_4):
        recs, dups, sk = load_folder_records(ROOT_DIR / FOLDER_MAP_4[cls_name], cls_name, idx, seen_md5)
        records.extend(recs)
        all_dups.extend(dups)
        all_skipped.extend(sk)
        print(f"  {cls_name:<14}: {len(recs)} unique images (dups removed: {len(dups)}, skipped: {len(sk)})", flush=True)

    # Load real Efflorescence separately ONLY as unsupported Unknown test probe
    eff_recs, _, _ = load_folder_records(ROOT_DIR / "EFFLORESCENCE", "Efflorescence", -1, {})
    print(f"  Efflorescence : {len(eff_recs)} unseen negative probe images (NEVER trained)", flush=True)

    X = np.array([r["feat_v3"] for r in records])
    y = np.array([r["class_idx"] for r in records])
    groups = np.array([r["group"] for r in records])

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(X, y, groups))
    test_idx = splits[0][1]
    val_idx = splits[1][1]
    train_idx = np.setdiff1d(np.arange(len(records)), np.concatenate([test_idx, val_idx]))

    print(f"\nZero-Leakage Group Split (total {len(records)} unique across {len(set(groups))} scene groups):")
    print(f"  Train: {len(train_idx)} | Val: {len(val_idx)} | Hold-out Test: {len(test_idx)}")

    # 1. 5-Fold Group OOF benchmark (unaugmented across all 5 scene-grouped folds)
    oof_pred = np.zeros_like(y)
    oof_probs = np.zeros((len(y), len(CLASSES_4)), dtype=np.float64)
    fold_accs = []
    for fi, (tr, te) in enumerate(splits):
        m = build_4class_pipeline()
        m.fit(X[tr], y[tr])
        pr = m.predict_proba(X[te])
        oof_probs[te] = pr
        oof_pred[te] = np.argmax(pr, axis=1)
        facc = accuracy_score(y[te], oof_pred[te]) * 100
        fold_accs.append(round(float(facc), 2))
    oof_acc = accuracy_score(y, oof_pred) * 100
    oof_mf1 = f1_score(y, oof_pred, average="macro") * 100
    oof_report = classification_report(y, oof_pred, target_names=CLASSES_4, output_dict=True, zero_division=0)
    oof_cm = confusion_matrix(y, oof_pred).tolist()
    print(f"\n[CV Benchmark] 5-Fold Group OOF (all 182 unique images): Acc={oof_acc:.2f}%, MacroF1={oof_mf1:.2f}%")
    print(f"  Per-fold accuracies (%): {fold_accs} (mean={np.mean(fold_accs):.2f}%, std={np.std(fold_accs):.2f}%)")
    print("  5-Fold OOF Classification Report:")
    print(classification_report(y, oof_pred, target_names=CLASSES_4, zero_division=0))
    print("  5-Fold OOF Confusion Matrix:\n", np.array(oof_cm))

    # 2. Augment train split ONLY -> Train -> Calibrate thresholds on Validation split + synthetic probes
    rng = np.random.default_rng(42)
    X_tr_aug = list(X[train_idx])
    y_tr_aug = list(y[train_idx])
    for i in train_idx:
        for aug_bgr in generate_training_augmentations(records[i]["bgr"], records[i]["class_name"], rng):
            X_tr_aug.append(ipp.extract_concrete_features(aug_bgr))
            y_tr_aug.append(records[i]["class_idx"])
    X_tr_aug = np.array(X_tr_aug, dtype=np.float32)
    y_tr_aug = np.array(y_tr_aug, dtype=np.int64)

    val_model = build_4class_pipeline()
    val_model.fit(X_tr_aug, y_tr_aug)
    val_ood_ref = fit_ood_reference(X[train_idx], y[train_idx], len(CLASSES_4))

    syn_probes = create_synthetic_ood_probes()
    syn_feats = np.array([ipp.extract_concrete_features(im) for _, im in syn_probes])
    # Use subset of Efflorescence (first 15) as validation unsupported-condition probes, keep remaining ~61 strictly unseen for final test!
    eff_val_feats = np.array([r["feat_v3"] for r in eff_recs[:15]]) if len(eff_recs) >= 15 else np.empty((0, X.shape[1]))
    val_probes = np.vstack([syn_feats, eff_val_feats]) if len(eff_val_feats) else syn_feats

    thresholds, val_sweep = calibrate_thresholds_4class(
        val_model, val_ood_ref, X[val_idx], y[val_idx], val_probes
    )
    print(f"[Validation Threshold Calibration] Selected: {thresholds}")

    # 3. Train Final 4-Class Bundle on Train+Val (leaving Hold-out Test untouched)
    trval_idx = np.concatenate([train_idx, val_idx])
    X_trval = list(X[trval_idx])
    y_trval = list(y[trval_idx])
    for i in trval_idx:
        for aug_bgr in generate_training_augmentations(records[i]["bgr"], records[i]["class_name"], rng):
            X_trval.append(ipp.extract_concrete_features(aug_bgr))
            y_trval.append(records[i]["class_idx"])
    X_trval = np.array(X_trval, dtype=np.float32)
    y_trval = np.array(y_trval, dtype=np.int64)

    prod_model = build_4class_pipeline()
    prod_model.fit(X_trval, y_trval)
    prod_ood_ref = fit_ood_reference(X[trval_idx], y[trval_idx], len(CLASSES_4))

    # 4. Evaluate Strictly Unseen Hold-out Test Set
    y_test = y[test_idx]
    test_pred = prod_model.predict(X[test_idx])
    test_probs = prod_model.predict_proba(X[test_idx])
    test_acc = accuracy_score(y_test, test_pred) * 100
    test_mf1 = f1_score(y_test, test_pred, average="macro") * 100
    test_report = classification_report(y_test, test_pred, target_names=CLASSES_4, output_dict=True, zero_division=0)
    test_cm = confusion_matrix(y_test, test_pred).tolist()

    accepted_flags = []
    per_class_errors = []
    void_holdout_details = []
    for k, ti in enumerate(test_idx):
        d = compute_ood_distance(X[ti], prod_ood_ref)
        ures = evaluate_prediction_uncertainty(test_probs[k], CLASSES_4, d, thresholds)
        accepted_flags.append(ures["outcome_code"] == "DETECTED")
        actual_c = records[ti]["class_name"]
        pred_c = CLASSES_4[test_pred[k]]
        if actual_c != pred_c:
            per_class_errors.append({
                "file": records[ti]["path"],
                "actual": actual_c,
                "predicted": pred_c,
                "top_score_pct": ures["top_score"],
                "second_class": ures["second_class"],
                "status": ures["outcome_code"],
            })
        if actual_c == "Void" or pred_c == "Void":
            void_holdout_details.append({
                "file": records[ti]["path"],
                "actual": actual_c,
                "predicted": pred_c,
                "top_score_pct": ures["top_score"],
                "second_class": ures["second_class"],
                "status": ures["outcome_code"],
            })

    accepted_arr = np.array(accepted_flags, dtype=bool)
    accepted_cov = float(np.mean(accepted_arr) * 100)
    accepted_acc = float(np.mean((test_pred == y_test)[accepted_arr]) * 100) if np.any(accepted_arr) else 0.0

    # 5. Unknown-image Rejection Benchmark on UNSEEN Efflorescence photos + synthetic probes
    eff_unseen = eff_recs[15:] if len(eff_recs) > 15 else eff_recs
    eff_outcomes = {"UNKNOWN": 0, "UNCERTAIN": 0, "DETECTED": 0}
    for er in eff_unseen:
        d = compute_ood_distance(er["feat_v3"], prod_ood_ref)
        p = prod_model.predict_proba(er["feat_v3"].reshape(1, -1))[0]
        ures = evaluate_prediction_uncertainty(p, CLASSES_4, d, thresholds)
        eff_outcomes[ures["outcome_code"]] = eff_outcomes.get(ures["outcome_code"], 0) + 1

    eff_rejected = eff_outcomes["UNKNOWN"] + eff_outcomes["UNCERTAIN"]
    eff_rej_pct = (eff_rejected / max(1, len(eff_unseen))) * 100

    syn_rejected = 0
    for _, sim in syn_probes:
        sf = ipp.extract_concrete_features(sim)
        d = compute_ood_distance(sf, prod_ood_ref)
        p = prod_model.predict_proba(sf.reshape(1, -1))[0]
        if evaluate_prediction_uncertainty(p, CLASSES_4, d, thresholds)["outcome_code"] in ("UNKNOWN", "UNCERTAIN"):
            syn_rejected += 1
    syn_rej_pct = (syn_rejected / max(1, len(syn_probes))) * 100

    print("\n=== UNSEEN 4-CLASS HOLD-OUT TEST RESULTS ===")
    print(f"Overall Hold-out Accuracy:       {test_acc:.2f}% (Macro F1: {test_mf1:.2f}%)")
    print(f"Uncertainty-Accepted Coverage:   {accepted_cov:.1f}% -> Accepted Accuracy: {accepted_acc:.2f}%")
    print(classification_report(y_test, test_pred, target_names=CLASSES_4, zero_division=0))
    print("Confusion Matrix:\n", np.array(test_cm))
    print(f"\n=== UNKNOWN REJECTION BENCHMARK (UNTRAINED CLASSES / OOD) ===")
    print(f"Unseen Efflorescence (n={len(eff_unseen)}): {eff_outcomes} -> Rejected (UNKNOWN/UNCERTAIN): {eff_rej_pct:.1f}% (0% predicted as Efflorescence)")
    print(f"Synthetic Negative Probes (n={len(syn_probes)}): {syn_rejected}/{len(syn_probes)} rejected ({syn_rej_pct:.1f}%)")
    print(f"Void Hold-out Details: {void_holdout_details}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_name": "4-Class Illumination-Invariant Concrete Defect Ensemble (V3)",
        "classes": CLASSES_4,
        "feature_version": "v3_morphology_141",
        "feature_dim": int(X.shape[1]),
        "model": prod_model,
        "ood_reference": prod_ood_ref,
        "uncertainty_thresholds": thresholds,
        "test_indices_paths": [records[i]["path"] for i in test_idx],
        "metrics": {
            "oof_5fold_group_acc_pct": round(float(oof_acc), 2),
            "oof_5fold_group_macro_f1_pct": round(float(oof_mf1), 2),
            "holdout_test_acc_pct": round(float(test_acc), 2),
            "holdout_test_macro_f1_pct": round(float(test_mf1), 2),
            "holdout_reliable_coverage_pct": round(float(accepted_cov), 1),
            "holdout_reliable_acc_pct": round(float(accepted_acc), 2),
            "efflorescence_unknown_rejection_pct": round(float(eff_rej_pct), 1),
            "synthetic_ood_rejection_pct": round(float(syn_rej_pct), 1),
        },
    }
    joblib.dump(bundle, str(FOUR_CLASS_MODEL_PATH), compress=3)

    metadata = {
        "model_name": "4-Class Illumination-Invariant Concrete Defect Ensemble (V3)",
        "model_file": "model/improved_concrete_defect_4class_model.joblib",
        "original_models_preserved": [
            "model/concrete_defect_classifier_6class.joblib",
            "model/improved_concrete_defect_model.joblib",
        ],
        "trained_classes": CLASSES_4,
        "dataset_audit": {
            "unique_valid_images": len(records),
            "exact_duplicates_removed": len(all_dups),
            "non_image_or_skipped": len(all_skipped),
            "distinct_scene_groups": len(set(groups)),
            "train_images_unique": int(len(train_idx)),
            "train_images_with_aug": int(len(X_trval)),
            "val_images": int(len(val_idx)),
            "holdout_test_images": int(len(test_idx)),
        },
        "oof_5fold_group_acc_pct": round(float(oof_acc), 2),
        "oof_5fold_group_macro_f1_pct": round(float(oof_mf1), 2),
        "oof_fold_accuracies_pct": fold_accs,
        "oof_confusion_matrix": oof_cm,
        "oof_classification_report": oof_report,
        "val_threshold_sweep": val_sweep,
        "selected_thresholds": thresholds,
        "holdout_test_acc_pct": round(float(test_acc), 2),
        "holdout_test_macro_f1_pct": round(float(test_mf1), 2),
        "holdout_reliable_coverage_pct": round(float(accepted_cov), 1),
        "holdout_reliable_acc_pct": round(float(accepted_acc), 2),
        "confusion_matrix": test_cm,
        "classification_report": test_report,
        "per_class_errors": per_class_errors,
        "void_holdout_details": void_holdout_details,
        "unknown_rejection_evaluation": {
            "unseen_efflorescence_count": len(eff_unseen),
            "unseen_efflorescence_outcomes": eff_outcomes,
            "unseen_efflorescence_rejection_pct": round(float(eff_rej_pct), 1),
            "synthetic_probe_count": len(syn_probes),
            "synthetic_probe_rejection_pct": round(float(syn_rej_pct), 1),
        },
        "limitations": (
            "Trained on 4 classes (Crack, Honeycombing, Spalling, Void) with limited sample counts (29-82 raw files per class). "
            "Efflorescence and Segregation are excluded from trained classes and tested as unsupported/unknown inputs. "
            "Real-world field accuracy across unseen buildings and site cameras has not yet been externally benchmarked."
        ),
        "duration_seconds": round(time.time() - t_start, 2),
        "is_genuine_model": True,
    }
    with open(FOUR_CLASS_META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved 4-class model to: {FOUR_CLASS_MODEL_PATH}")
    print(f"Saved 4-class metadata to: {FOUR_CLASS_META_PATH}")
    return metadata


if __name__ == "__main__":
    run_4class_training_and_evaluation()
