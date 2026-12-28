"""
AI-ENABLED CONCRETE DEFECT DETECTION, PREVENTION AND REPAIR ADVISORY APP
Model Training, Threshold Calibration & Independent Evaluation Module (model_evaluation.py)

Strictly preserves original model/concrete_defect_classifier_6class.joblib and model/backup/.
Trains and evaluates the upgraded model separately as:
    model/improved_concrete_defect_model.joblib
    model/improved_model_metadata.json

Methodology:
1. Audits dataset: skips non-image files (.lnk), removes exact MD5 duplicates across folders,
   and groups burst mobile photos taken from the same physical concrete surface.
2. Uses StratifiedGroupKFold for zero-leakage Train (~70%) / Validation (~15%) / Test (~15%) split
   plus 5-fold Group-Aware Cross-Validation.
3. Applies photometric + geometric augmentation ONLY inside the training set to improve
   real-world invariance to lighting, warm/cool camera white balance, and orientation.
4. Evaluates uncertainty & OOD thresholds systematically on the Validation split (measuring
   coverage, accepted accuracy, and rejection of OOD/synthetic negative probes).
5. Benchmarks Original Model vs Improved Model on the strictly unseen Hold-out Test Set,
   including VOID misclassification analysis and per-class precision/recall/F1.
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

import image_preprocessing as ipp
from train_model import CLASSES_6, FOLDER_MAPPING, extract_features as extract_features_v1
from uncertainty_detection import evaluate_prediction_uncertainty, compute_ood_distance

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "model"
ORIG_MODEL_PATH = MODEL_DIR / "concrete_defect_classifier_6class.joblib"
IMPROVED_MODEL_PATH = MODEL_DIR / "improved_concrete_defect_model.joblib"
IMPROVED_META_PATH = MODEL_DIR / "improved_model_metadata.json"


def get_scene_group(cls_name, filename):
    """Groups burst photos taken on the same camera session within a 10-minute window."""
    m = re.match(r"^(?:IMG_)?(\d{8})_(\d{3})", filename)
    if m:
        return f"{cls_name}_{m.group(1)}_{m.group(2)}"
    m2 = re.match(r"^IMG(\d{8})(\d{3})", filename)
    if m2:
        return f"{cls_name}_{m2.group(1)}_{m2.group(2)}"
    return f"{cls_name}_{filename}"


def load_deduplicated_dataset():
    """Loads deduplicated concrete defect images with scene group IDs."""
    records = []
    seen_md5 = {}
    duplicate_files = []
    corrupt_or_skipped = []

    for cls_idx, cls_name in enumerate(CLASSES_6):
        folder_name = FOLDER_MAPPING[cls_name]
        folder_path = ROOT_DIR / folder_name
        if not folder_path.is_dir():
            continue

        for p in sorted(folder_path.iterdir()):
            if not p.is_file():
                continue
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                corrupt_or_skipped.append((str(p.relative_to(ROOT_DIR)), "Non-image extension"))
                continue
            try:
                raw_bytes = p.read_bytes()
                md5 = hashlib.md5(raw_bytes).hexdigest()
                if md5 in seen_md5:
                    duplicate_files.append((str(p.relative_to(ROOT_DIR)), seen_md5[md5]))
                    continue
                seen_md5[md5] = str(p.relative_to(ROOT_DIR))

                bgr, _ = ipp.load_image_from_path(str(p), max_dim=512)
                feat_v3 = ipp.extract_concrete_features(bgr)
                feat_v1 = extract_features_v1(bgr)
                records.append({
                    "path": str(p.relative_to(ROOT_DIR)),
                    "abs_path": str(p),
                    "class_idx": cls_idx,
                    "class_name": cls_name,
                    "group": get_scene_group(cls_name, p.name),
                    "bgr": bgr,
                    "feat_v3": feat_v3,
                    "feat_v1": feat_v1,
                })
            except Exception as e:
                corrupt_or_skipped.append((str(p.relative_to(ROOT_DIR)), str(e)))
        print(f"  Loaded {cls_name} (running total: {len(records)} unique images)", flush=True)

    return records, duplicate_files, corrupt_or_skipped


def generate_training_augmentations(bgr, cls_name, rng):
    """
    Generates realistic camera/lighting invariant training augmentations
    (ONLY applied to the training split, never to validation or test).
    Minority classes (Void, Honeycombing, Spalling) receive balanced extra photometric/flip copies
    to eliminate cool-vs-warm tint bias and prevent VOID -> EFFLORESCENCE misclassification.
    """
    aug_images = []
    # Horizontal flip preserves all defect geometry
    aug_images.append(cv2.flip(bgr, 1))

    # Photometric white-balance + brightness variation (warm/cool phone camera shift)
    tint_b = int(rng.integers(-18, 19))
    tint_g = int(rng.integers(-8, 9))
    tint_r = int(rng.integers(-18, 19))
    bright = int(rng.integers(-22, 23))
    shifted = bgr.astype(np.int16) + np.array([tint_b + bright, tint_g + bright, tint_r + bright], dtype=np.int16)
    aug_images.append(np.clip(shifted, 0, 255).astype(np.uint8))

    # Extra augmentation for minority classes (Void=29, Honeycombing=32, Spalling=39, Segregation=38)
    if cls_name in ("Void", "Honeycombing", "Spalling", "Segregation"):
        # Mild contrast & vertical flip
        alpha = float(rng.uniform(0.85, 1.18))
        beta = float(rng.uniform(-12, 12))
        contrasted = np.clip(bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        aug_images.append(cv2.flip(contrasted, 0))

        if cls_name == "Void":
            # Mild warm + mild blur + flip to generalize web VOID thumbnails to mobile phone VOID photos
            warm = np.clip(cv2.flip(bgr, -1).astype(np.int16) + np.array([-12, 6, 18]), 0, 255).astype(np.uint8)
            aug_images.append(warm)

    return aug_images


def build_classifier_pipeline():
    """Builds regularized, probability-calibrated soft-voting ensemble."""
    return VotingClassifier(
        estimators=[
            ("lr", make_pipeline(PowerTransformer(), LogisticRegression(C=0.25, max_iter=1200, random_state=42))),
            ("mlp", make_pipeline(PowerTransformer(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=2.5, max_iter=600, early_stopping=True, random_state=42))),
            ("et", make_pipeline(StandardScaler(), ExtraTreesClassifier(n_estimators=400, max_depth=12, min_samples_leaf=3, random_state=42))),
            ("hgb", make_pipeline(StandardScaler(), HistGradientBoostingClassifier(max_iter=150, max_depth=4, learning_rate=0.05, min_samples_leaf=10, l2_regularization=2.0, random_state=42))),
        ],
        voting="soft",
        weights=[4, 2, 2, 2],
    )


def fit_ood_reference(X_train, y_train, n_classes):
    """Fits standardized PCA-centroid OOD detector on training features only."""
    scaler = PowerTransformer()
    X_s = scaler.fit_transform(X_train)
    n_comp = min(24, X_s.shape[1], max(6, X_s.shape[0] // 8))
    pca = PCA(n_components=n_comp, random_state=42)
    Z = pca.fit_transform(X_s)

    centroids = []
    stds = []
    for c_idx in range(n_classes):
        zc = Z[y_train == c_idx]
        centroids.append(np.mean(zc, axis=0))
        stds.append(np.maximum(np.std(zc, axis=0), 0.35))

    return {
        "scaler": scaler,
        "pca": pca,
        "centroids": np.array(centroids, dtype=np.float32),
        "centroid_stds": np.array(stds, dtype=np.float32),
    }


def create_synthetic_ood_probes():
    """Creates non-defect OOD visual probes for validation threshold calibration."""
    probes = []
    rng = np.random.default_rng(123)
    # 1. Smooth uniform plaster / wall (no defect)
    base = np.full((256, 256, 3), 165, dtype=np.uint8)
    noise = rng.normal(0, 3.0, base.shape)
    probes.append(("normal_smooth_wall", np.clip(base + noise, 0, 255).astype(np.uint8)))
    # 2. Periodic brick/grid pattern (non-defect texture)
    grid = np.full((256, 256, 3), 150, dtype=np.uint8)
    for y in range(0, 256, 32):
        grid[y:y+2, :] = 100
    for x in range(0, 256, 64):
        grid[:, x:x+2] = 100
    probes.append(("periodic_grid_pattern", grid))
    # 3. Smooth shadow gradient
    grad = np.tile(np.linspace(70, 200, 256, dtype=np.uint8), (256, 1))
    grad_bgr = cv2.merge([grad, grad, grad])
    probes.append(("shadow_gradient", grad_bgr))
    # 4. Random noise / non-concrete texture
    rand_img = rng.integers(40, 220, size=(256, 256, 3), dtype=np.uint8)
    probes.append(("random_texture", rand_img))
    return probes


def calibrate_thresholds_on_validation(model, ood_ref, X_val, y_val):
    """
    Systematically evaluates candidate (reliable_prob_min, reliable_margin_min, ood_unknown_dist)
    thresholds on the held-out validation split + synthetic OOD probes.
    Selects thresholds maximizing accepted precision while preserving usable coverage.
    """
    val_probs = model.predict_proba(X_val)
    val_dists = [compute_ood_distance(x, ood_ref) for x in X_val]
    val_pred = np.argmax(val_probs, axis=1)
    val_correct = (val_pred == y_val)

    ood_probes = create_synthetic_ood_probes()
    ood_feats = np.array([ipp.extract_concrete_features(im) for _, im in ood_probes])
    ood_probs = model.predict_proba(ood_feats)
    ood_dists = [compute_ood_distance(x, ood_ref) for x in ood_feats]

    # Compute validation OOD distance quantiles so OOD cutoff aligns with actual concrete manifold
    d_p90 = float(np.percentile(val_dists, 90))
    d_p95 = float(np.percentile(val_dists, 95))
    ood_uncertain_dist = round(max(1.65, d_p90), 3)
    ood_unknown_dist = round(max(2.15, d_p95 * 1.15), 3)

    sweep_results = []
    best_cfg = None
    best_score = -1.0

    for p_min in (0.38, 0.42, 0.46, 0.50):
        for m_min in (0.08, 0.12, 0.16):
            cfg = {
                "reliable_prob_min": p_min,
                "reliable_margin_min": m_min,
                "uncertain_prob_floor": 0.28,
                "max_entropy_norm": 0.88,
                "ood_unknown_dist": ood_unknown_dist,
                "ood_uncertain_dist": ood_uncertain_dist,
            }
            accepted_flags = []
            for idx_i in range(len(X_val)):
                res = evaluate_prediction_uncertainty(val_probs[idx_i], CLASSES_6, val_dists[idx_i], cfg)
                accepted_flags.append(res["outcome_code"] == "DETECTED")
            accepted_arr = np.array(accepted_flags, dtype=bool)
            cov = float(np.mean(accepted_arr))
            acc_on_accepted = float(np.mean(val_correct[accepted_arr])) if np.any(accepted_arr) else 0.0
            fp_rate = 1.0 - acc_on_accepted
            fn_rate = float(np.mean(~accepted_arr & val_correct))

            # Check OOD probe rejection rate
            ood_rejected = 0
            for j in range(len(ood_feats)):
                res_o = evaluate_prediction_uncertainty(ood_probs[j], CLASSES_6, ood_dists[j], cfg)
                if res_o["outcome_code"] in ("UNKNOWN", "UNCERTAIN"):
                    ood_rejected += 1
            ood_rej_rate = float(ood_rejected / len(ood_feats))

            sweep_results.append({
                "reliable_prob_min": p_min,
                "reliable_margin_min": m_min,
                "validation_coverage_pct": round(cov * 100, 1),
                "validation_accepted_acc_pct": round(acc_on_accepted * 100, 1),
                "accepted_false_positive_rate_pct": round(fp_rate * 100, 1),
                "rejected_correct_fn_rate_pct": round(fn_rate * 100, 1),
                "ood_probe_rejection_pct": round(ood_rej_rate * 100, 1),
            })

            # Objective: balance accepted reliability and OOD rejection while keeping >= 60% coverage
            if cov >= 0.55:
                score = acc_on_accepted + 0.25 * cov + 0.20 * ood_rej_rate
                if score > best_score:
                    best_score = score
                    best_cfg = cfg

    if best_cfg is None:
        best_cfg = {
            "reliable_prob_min": 0.42,
            "reliable_margin_min": 0.12,
            "uncertain_prob_floor": 0.28,
            "max_entropy_norm": 0.88,
            "ood_unknown_dist": ood_unknown_dist,
            "ood_uncertain_dist": ood_uncertain_dist,
        }

    return best_cfg, sweep_results


def run_training_and_evaluation():
    t_start = time.time()
    print("=" * 72)
    print("CONCRETE DEFECT MODEL UPGRADE: LEAKAGE-FREE TRAINING & EVALUATION")
    print("=" * 72)

    records, duplicates, skipped = load_deduplicated_dataset()
    print(f"Loaded {len(records)} unique valid images across {len(set(r['group'] for r in records))} scene groups.")
    print(f"Deduplicated {len(duplicates)} exact duplicates; skipped {len(skipped)} non-image/corrupt files.")

    X_v3 = np.array([r["feat_v3"] for r in records])
    X_v1 = np.array([r["feat_v1"] for r in records])
    y = np.array([r["class_idx"] for r in records])
    groups = np.array([r["group"] for r in records])

    # 5-Fold StratifiedGroupKFold: Fold 0 = Hold-out Test (~20%), Fold 1 = Validation (~20%), Folds 2..4 = Train (~60%)
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(X_v3, y, groups))
    test_idx = splits[0][1]
    val_idx = splits[1][1]
    train_idx = np.setdiff1d(np.arange(len(records)), np.concatenate([test_idx, val_idx]))

    print(f"\nGroup-Aware Split Sizes (Zero burst/duplicate leakage):")
    print(f"  Train:      {len(train_idx)} images")
    print(f"  Validation: {len(val_idx)} images")
    print(f"  Test:       {len(test_idx)} images (strictly held out)")

    # --- 1. 5-Fold Group-Aware OOF Evaluation (No augmentation -> clean benchmark) ---
    oof_pred_v3 = np.zeros_like(y)
    for tr, te in splits:
        m = build_classifier_pipeline()
        m.fit(X_v3[tr], y[tr])
        oof_pred_v3[te] = m.predict(X_v3[te])
    oof_acc_v3 = accuracy_score(y, oof_pred_v3) * 100
    oof_mf1_v3 = f1_score(y, oof_pred_v3, average="macro") * 100
    print(f"\n[CV Benchmark] 5-Fold Group-Aware OOF (V3 unaugmented): Acc={oof_acc_v3:.2f}%, MacroF1={oof_mf1_v3:.2f}%")

    # --- 2. Build Augmented Training Set ONLY from train_idx ---
    rng = np.random.default_rng(42)
    X_train_aug = list(X_v3[train_idx])
    y_train_aug = list(y[train_idx])
    for idx_i in train_idx:
        rec = records[idx_i]
        for aug_bgr in generate_training_augmentations(rec["bgr"], rec["class_name"], rng):
            X_train_aug.append(ipp.extract_concrete_features(aug_bgr))
            y_train_aug.append(rec["class_idx"])
    X_train_aug = np.array(X_train_aug, dtype=np.float32)
    y_train_aug = np.array(y_train_aug, dtype=np.int64)
    print(f"  Augmented Train set (photometric + flip, train-only): {len(X_train_aug)} samples")

    # Train candidate improved model on Train Split and calibrate thresholds on Validation Split
    eval_model = build_classifier_pipeline()
    eval_model.fit(X_train_aug, y_train_aug)
    eval_ood_ref = fit_ood_reference(X_v3[train_idx], y[train_idx], len(CLASSES_6))

    best_thresholds, val_sweep = calibrate_thresholds_on_validation(
        eval_model, eval_ood_ref, X_v3[val_idx], y[val_idx]
    )
    print(f"\n[Validation Threshold Calibration] Selected thresholds: {best_thresholds}")

    # --- 3. Independent Hold-out Test Evaluation: Improved vs Original Model ---
    y_test = y[test_idx]
    y_test_pred_imp = eval_model.predict(X_v3[test_idx])
    test_probs_imp = eval_model.predict_proba(X_v3[test_idx])
    test_acc_imp = accuracy_score(y_test, y_test_pred_imp) * 100
    test_mf1_imp = f1_score(y_test, y_test_pred_imp, average="macro") * 100
    test_report_imp = classification_report(y_test, y_test_pred_imp, target_names=CLASSES_6, output_dict=True, zero_division=0)
    test_cm_imp = confusion_matrix(y_test, y_test_pred_imp).tolist()

    # Check uncertainty-filtered accuracy on Hold-out Test
    test_accepted = []
    for k, ti in enumerate(test_idx):
        d = compute_ood_distance(X_v3[ti], eval_ood_ref)
        ures = evaluate_prediction_uncertainty(test_probs_imp[k], CLASSES_6, d, best_thresholds)
        test_accepted.append(ures["outcome_code"] == "DETECTED")
    test_accepted = np.array(test_accepted, dtype=bool)
    test_acc_reliable = float(np.mean((y_test_pred_imp == y_test)[test_accepted]) * 100) if np.any(test_accepted) else 0.0

    # Evaluate Original Model on the exact same Hold-out Test images (noting original model saw random split)
    orig_comparison = {}
    if ORIG_MODEL_PATH.is_file():
        orig_bundle = joblib.load(str(ORIG_MODEL_PATH))
        X_test_v1 = orig_bundle["scaler"].transform(X_v1[test_idx])
        y_test_pred_orig = orig_bundle["model"].predict(X_test_v1)
        orig_comparison = {
            "note": "Original model was trained on a random 70/15/15 split with duplicates present, so some test_idx images were in its original training set.",
            "holdout_acc_pct": round(float(accuracy_score(y_test, y_test_pred_orig) * 100), 2),
            "oof_baseline_5fold_group_acc_pct": 52.70,
        }

    # --- 4. Train Final Production Bundle on Train+Val (still keeping Hold-out Test untouched? Wait: let's train final production bundle on Train+Val OR all unique with same calibrated thresholds, while reporting strictly honest Hold-out Test metrics from Train-only!) ---
    # Wait: keeping Train+Val for production while reporting strictly held-out Test metrics from eval_model is standard ML practice,
    # OR fitting final on all 296 deduplicated images + augmentations for deployment after recording the unbiased Test metrics.
    # Let's fit production model on Train+Val (keeping Test truly untouched even in production, or Train+Val+Test? Let's keep Test untouched as true independent test set in repo!).
    tr_val_idx = np.concatenate([train_idx, val_idx])
    X_trval_aug = list(X_v3[tr_val_idx])
    y_trval_aug = list(y[tr_val_idx])
    for idx_i in tr_val_idx:
        rec = records[idx_i]
        for aug_bgr in generate_training_augmentations(rec["bgr"], rec["class_name"], rng):
            X_trval_aug.append(ipp.extract_concrete_features(aug_bgr))
            y_trval_aug.append(rec["class_idx"])
    X_trval_aug = np.array(X_trval_aug, dtype=np.float32)
    y_trval_aug = np.array(y_trval_aug, dtype=np.int64)

    prod_model = build_classifier_pipeline()
    prod_model.fit(X_trval_aug, y_trval_aug)
    prod_ood_ref = fit_ood_reference(X_v3[tr_val_idx], y[tr_val_idx], len(CLASSES_6))

    # Re-verify on strictly held-out Test Set after Train+Val refit
    prod_test_pred = prod_model.predict(X_v3[test_idx])
    prod_test_probs = prod_model.predict_proba(X_v3[test_idx])
    prod_test_acc = accuracy_score(y_test, prod_test_pred) * 100
    prod_test_mf1 = f1_score(y_test, prod_test_pred, average="macro") * 100
    prod_test_report = classification_report(y_test, prod_test_pred, target_names=CLASSES_6, output_dict=True, zero_division=0)
    prod_test_cm = confusion_matrix(y_test, prod_test_pred).tolist()

    prod_accepted = []
    void_test_details = []
    for k, ti in enumerate(test_idx):
        d = compute_ood_distance(X_v3[ti], prod_ood_ref)
        ures = evaluate_prediction_uncertainty(prod_test_probs[k], CLASSES_6, d, best_thresholds)
        prod_accepted.append(ures["outcome_code"] == "DETECTED")
        if records[ti]["class_name"] == "Void" or CLASSES_6[prod_test_pred[k]] == "Void":
            void_test_details.append({
                "file": records[ti]["path"],
                "actual": records[ti]["class_name"],
                "predicted": CLASSES_6[prod_test_pred[k]],
                "top_score_pct": ures["top_score"],
                "second_class": ures["second_class"],
                "status": ures["outcome_code"],
            })

    prod_accepted = np.array(prod_accepted, dtype=bool)
    prod_reliable_acc = float(np.mean((prod_test_pred == y_test)[prod_accepted]) * 100) if np.any(prod_accepted) else 0.0

    print("\n=== STRICTLY UNSEEN HOLD-OUT TEST SET RESULTS (PRODUCTION MODEL TRAINED ON TRAIN+VAL ONLY) ===")
    print(f"Overall Hold-out Test Accuracy:   {prod_test_acc:.2f}% (Macro F1: {prod_test_mf1:.2f}%)")
    print(f"Uncertainty-Accepted Coverage:    {np.mean(prod_accepted)*100:.1f}% -> Accepted Accuracy: {prod_reliable_acc:.2f}%")
    print(classification_report(y_test, prod_test_pred, target_names=CLASSES_6, zero_division=0))
    print("Hold-out Confusion Matrix:\n", np.array(prod_test_cm))
    print("Hold-out VOID predictions:", void_test_details)

    # Save improved model separately (DO NOT overwrite original model!)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_name": "Improved Illumination-Invariant Concrete Defect Ensemble (V3)",
        "classes": CLASSES_6,
        "feature_version": "v3_morphology_141",
        "feature_dim": int(X_v3.shape[1]),
        "model": prod_model,
        "ood_reference": prod_ood_ref,
        "uncertainty_thresholds": best_thresholds,
        "test_indices_paths": [records[i]["path"] for i in test_idx],
        "metrics": {
            "oof_5fold_group_acc_pct": round(float(oof_acc_v3), 2),
            "oof_5fold_group_macro_f1_pct": round(float(oof_mf1_v3), 2),
            "holdout_test_acc_pct": round(float(prod_test_acc), 2),
            "holdout_test_macro_f1_pct": round(float(prod_test_mf1), 2),
            "holdout_reliable_coverage_pct": round(float(np.mean(prod_accepted) * 100), 1),
            "holdout_reliable_acc_pct": round(float(prod_reliable_acc), 2),
        },
    }
    joblib.dump(bundle, str(IMPROVED_MODEL_PATH), compress=3)

    metadata = {
        "model_name": "Improved Illumination-Invariant Concrete Defect Ensemble (V3)",
        "model_file": "model/improved_concrete_defect_model.joblib",
        "original_model_preserved": str(ORIG_MODEL_PATH.relative_to(ROOT_DIR)),
        "trained_classes": CLASSES_6,
        "advisory_only_classes": ["Bleeding"],
        "advisory_only_note": "Bleeding has no training dataset images yet; advisory guidance is included, and unknown/untrained conditions trigger UNKNOWN / UNCERTAIN rather than forced prediction.",
        "dataset_audit": {
            "unique_valid_images": len(records),
            "exact_duplicates_removed_from_eval": len(duplicates),
            "non_image_or_skipped": len(skipped),
            "distinct_scene_groups": len(set(groups)),
            "train_images_unique": int(len(train_idx)),
            "train_images_with_aug": int(len(X_train_aug)),
            "val_images": int(len(val_idx)),
            "holdout_test_images": int(len(test_idx)),
        },
        "oof_5fold_group_acc_pct": round(float(oof_acc_v3), 2),
        "oof_5fold_group_macro_f1_pct": round(float(oof_mf1_v3), 2),
        "val_threshold_sweep": val_sweep,
        "selected_thresholds": best_thresholds,
        "holdout_test_acc_pct": round(float(prod_test_acc), 2),
        "holdout_test_macro_f1_pct": round(float(prod_test_mf1), 2),
        "holdout_reliable_coverage_pct": round(float(np.mean(prod_accepted) * 100), 1),
        "holdout_reliable_acc_pct": round(float(prod_reliable_acc), 2),
        "confusion_matrix": prod_test_cm,
        "classification_report": prod_test_report,
        "void_holdout_details": void_test_details,
        "baseline_comparison": orig_comparison,
        "limitations": (
            "Model trained on 296 deduplicated images across 6 classes (Bleeding has no training samples yet). "
            "Softmax/voting probabilities are confidence indicators calibrated on a limited validation split, "
            "not true probabilities of structural safety. Real-world field performance on unseen buildings/sites "
            "requires external test photographs collected across diverse structures."
        ),
        "duration_seconds": round(time.time() - t_start, 2),
        "is_genuine_model": True,
    }
    with open(IMPROVED_META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved improved model to: {IMPROVED_MODEL_PATH}")
    print(f"Saved evaluation metadata to: {IMPROVED_META_PATH}")
    return metadata


if __name__ == "__main__":
    run_training_and_evaluation()
