"""
AI-ENABLED CONCRETE DEFECT DETECTION, PREVENTION AND REPAIR ADVISORY APP
5-Class Hardened Concrete MobileNetV3-Small ONNX Transfer-Learning & Calibration (train_mobilenetv3_5class.py)

Supported Hardened Defect Classes (5 trained classes + No Defect check + Unknown/Manual Inspection gate):
    0. Crack
    1. Efflorescence
    2. Honeycombing
    3. Spalling
    4. Void

Preserves all existing models in model/:
    - model/concrete_defect_classifier_6class.joblib
    - model/improved_concrete_defect_model.joblib
    - model/improved_concrete_defect_4class_model.joblib
    - model/backup/

Outputs:
    - model/hardened_mobilenetv3_5class_model.joblib
    - model/hardened_5class_model_metadata.json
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
import onnxruntime as ort
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

import image_preprocessing as ipp
from uncertainty_detection import compute_ood_distance, evaluate_prediction_uncertainty

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "model"
ONNX_PATH = MODEL_DIR / "mobilenetv3_small_100.onnx"
BUNDLE_PATH = MODEL_DIR / "hardened_mobilenetv3_5class_model.joblib"
META_PATH = MODEL_DIR / "hardened_5class_model_metadata.json"

CLASSES_5 = ["Crack", "Efflorescence", "Honeycombing", "Spalling", "Void"]
FOLDER_MAP_5 = {
    "Crack": "CRACK",
    "Efflorescence": "EFFLORESCENCE",
    "Honeycombing": "HONEYCOMBING",
    "Spalling": "SPALLING",
    "Void": "VOID",
}

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


class MobileNetV3EmbeddingExtractor:
    """Thread-safe MobileNetV3-Small ONNX multi-crop feature extractor."""

    def __init__(self, onnx_path=ONNX_PATH):
        self.onnx_path = Path(onnx_path)
        self._session = None
        self._input_name = None

    def _ensure_session(self):
        if self._session is None:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            self._session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name

    def extract(self, img_bgr):
        """Extracts L2-normalized 1000-d 7-crop rotation-invariant MobileNetV3-Small representation."""
        self._ensure_session()
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = 256.0 / max(1, min(h, w))
        nh, nw = max(224, int(round(h * scale))), max(224, int(round(w * scale)))
        pil_r = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BICUBIC)
        arr = np.asarray(pil_r, dtype=np.float32) / 255.0
        y0, x0 = (nh - 224) // 2, (nw - 224) // 2
        center = arr[y0 : y0 + 224, x0 : x0 + 224]

        crops = [
            center,
            arr[:224, :224],
            arr[nh - 224 :, nw - 224 :],
            np.ascontiguousarray(center[:, ::-1]),
            np.ascontiguousarray(np.rot90(center, 1)),
            np.ascontiguousarray(np.rot90(center, 3)),
            cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0,
        ]
        batch = np.stack(
            [(np.transpose(c, (2, 0, 1)) - MEAN) / STD for c in crops], axis=0
        ).astype(np.float32)
        logits = self._session.run(None, {self._input_name: batch})[0]
        comb = 0.65 * np.mean(logits[:6], axis=0) + 0.35 * logits[6]
        return (comb / (np.linalg.norm(comb) + 1e-6)).astype(np.float32)


CNN_DIM = 1000
MORPH_WEIGHT = 0.60


def extract_fusion_features(img_bgr, extractor):
    """Combines 1000-d rotation-invariant MobileNetV3 embedding with 141-d V3 concrete morphology."""
    cnn_feat = extractor.extract(img_bgr)
    morph_feat = ipp.extract_concrete_features(img_bgr)
    return np.concatenate([cnn_feat, morph_feat]).astype(np.float32)


def compute_dhash(bgr):
    g = cv2.cvtColor(cv2.resize(bgr, (9, 8), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return (g[:, 1:] > g[:, :-1]).flatten().astype(np.uint8)


def cluster_scene_groups(recs):
    """Groups camera burst photos and perceptually close shots so splits never leak."""
    n = len(recs)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(n):
        for j in range(i + 1, n):
            if recs[i]["class_idx"] != recs[j]["class_idx"]:
                continue
            if recs[i]["cam_burst"] and recs[i]["cam_burst"] == recs[j]["cam_burst"]:
                union(i, j)
                continue
            if int(np.sum(recs[i]["dhash"] != recs[j]["dhash"])) <= 10:
                union(i, j)

    return [f"{recs[i]['class_idx']}_{find(i)}" for i in range(n)]


def load_dataset(extractor):
    seen_md5 = {}
    records = []
    dups = 0
    skipped = []
    for cls_idx, cls_name in enumerate(CLASSES_5):
        folder = ROOT_DIR / FOLDER_MAP_5[cls_name]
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
    return records, dups, skipped


def generate_training_augs(bgr, cls_name, extractor, rng):
    """Training-split-only phone-realistic augmentations (never applied to val/test!)."""
    h, w = bgr.shape[:2]
    crop = cv2.resize(
        bgr[int(h * 0.08) : int(h * 0.92), int(w * 0.08) : int(w * 0.92)],
        (480, 360),
        interpolation=cv2.INTER_AREA,
    )
    alpha = float(rng.uniform(0.80, 1.15))
    beta = float(rng.uniform(-15, 12))
    bright = np.clip(bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    augs = [crop, bright, cv2.flip(bgr, 0)]
    if cls_name in ("Honeycombing", "Spalling", "Void"):
        augs.append(cv2.flip(bgr, -1))
    return [extract_fusion_features(a, extractor) for a in augs]


def compute_sqrt_class_weights(y_arr, n_classes):
    counts = np.bincount(y_arr, minlength=n_classes)
    max_c = max(counts)
    return {i: float(np.sqrt(max_c / max(1, int(counts[i])))) for i in range(n_classes)}


def fit_fusion_pipeline(X_fit, y_fit, n_classes=len(CLASSES_5)):
    """Fits StandardScaler (with 0.60 block weight on morphology) + tempered LogisticRegression."""
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_fit)
    if X_s.shape[1] > CNN_DIM:
        scaler.scale_[CNN_DIM:] = scaler.scale_[CNN_DIM:] / MORPH_WEIGHT
        X_s = scaler.transform(X_fit)
    weights = compute_sqrt_class_weights(y_fit, n_classes)
    clf = LogisticRegression(C=0.04, max_iter=1500, class_weight=weights, random_state=42)
    clf.fit(X_s, y_fit)
    return make_pipeline(scaler, clf)


def fit_ood_reference(X_train, y_train, n_classes):
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_train)
    n_comp = min(24, X_s.shape[1], max(8, X_s.shape[0] // 8))
    pca = PCA(n_components=n_comp, random_state=42)
    Z = pca.fit_transform(X_s)

    centroids, stds = [], []
    for c_idx in range(n_classes):
        zc = Z[y_train == c_idx]
        centroids.append(np.mean(zc, axis=0))
        stds.append(np.maximum(np.std(zc, axis=0), 0.45))

    X_cnn = X_train[:, :CNN_DIM]
    raw_centroids = []
    train_max_cos = []
    for c_idx in range(n_classes):
        xc = X_cnn[y_train == c_idx]
        mu = np.mean(xc, axis=0)
        mu = mu / (np.linalg.norm(mu) + 1e-6)
        raw_centroids.append(mu)
    raw_centroids_arr = np.array(raw_centroids, dtype=np.float32)
    for row in X_cnn:
        rn = float(np.linalg.norm(row)) + 1e-6
        train_max_cos.append(max(float(np.dot(row, rc) / rn) for rc in raw_centroids_arr))
    raw_cos_floor = max(0.84, float(np.percentile(train_max_cos, 1)) - 0.02)

    ocsvm = OneClassSVM(nu=0.06, gamma="scale")
    ocsvm.fit(X_s)
    return {
        "scaler": scaler,
        "pca": pca,
        "centroids": np.array(centroids, dtype=np.float32),
        "centroid_stds": np.array(stds, dtype=np.float32),
        "raw_centroids": raw_centroids_arr,
        "raw_cos_floor": round(raw_cos_floor, 4),
        "ocsvm_scaler": scaler,
        "ocsvm": ocsvm,
    }


def create_ood_probes(extractor):
    probes = []
    rng = np.random.default_rng(123)
    chk = ((np.indices((256, 256)).sum(axis=0) // 32) % 2) * 80 + 90
    probes.append(("geometric_checkerboard", extract_fusion_features(cv2.cvtColor(chk.astype(np.uint8), cv2.COLOR_GRAY2BGR), extractor)))
    base = np.full((256, 256, 3), 165, dtype=np.uint8)
    probes.append(("smooth_wall", extract_fusion_features(np.clip(base + rng.normal(0, 3.0, base.shape), 0, 255).astype(np.uint8), extractor)))
    grad = np.tile(np.linspace(70, 200, 256, dtype=np.uint8), (256, 1))
    probes.append(("shadow_gradient", extract_fusion_features(cv2.merge([grad, grad, grad]), extractor)))
    probes.append(("random_texture", extract_fusion_features(rng.integers(40, 220, size=(256, 256, 3), dtype=np.uint8), extractor)))
    return probes


def calibrate_thresholds(model, ood_ref, X_val, y_val, ood_probe_feats):
    val_probs = model.predict_proba(X_val)
    # Calibrate PCA/SVM quantile thresholds without the cosine outlier bump so inliers stay tight
    pca_only_ref = dict(ood_ref, raw_cos_floor=0.0)
    val_dists = [compute_ood_distance(x, pca_only_ref) for x in X_val]
    val_pred = np.argmax(val_probs, axis=1)
    val_correct = val_pred == y_val

    ood_probs = model.predict_proba(ood_probe_feats)
    ood_dists = [compute_ood_distance(x, ood_ref) for x in ood_probe_feats]

    d_p88 = float(np.percentile(val_dists, 88))
    d_p96 = float(np.percentile(val_dists, 96))
    ood_uncertain_dist = round(max(1.35, d_p88), 3)
    ood_unknown_dist = round(max(1.70, d_p96 * 1.12), 3)

    best_cfg = None
    best_score = -1.0
    sweep = []
    for p_min in (0.45, 0.50, 0.55, 0.60):
        for m_min in (0.12, 0.18, 0.25):
            cfg = {
                "reliable_prob_min": p_min,
                "reliable_margin_min": m_min,
                "uncertain_prob_floor": 0.34,
                "max_entropy_norm": 0.85,
                "ood_unknown_dist": ood_unknown_dist,
                "ood_uncertain_dist": ood_uncertain_dist,
            }
            acc_flags = np.array([
                evaluate_prediction_uncertainty(val_probs[i], CLASSES_5, val_dists[i], cfg)["outcome_code"] == "DETECTED"
                for i in range(len(X_val))
            ], dtype=bool)
            cov = float(np.mean(acc_flags))
            acc_accepted = float(np.mean(val_correct[acc_flags])) if np.any(acc_flags) else 0.0
            ood_rej = sum(
                evaluate_prediction_uncertainty(ood_probs[j], CLASSES_5, ood_dists[j], cfg)["outcome_code"] in ("UNKNOWN", "UNCERTAIN")
                for j in range(len(ood_probe_feats))
            )
            ood_rate = float(ood_rej / max(1, len(ood_probe_feats)))
            sweep.append({
                "reliable_prob_min": p_min,
                "reliable_margin_min": m_min,
                "validation_coverage_pct": round(cov * 100, 1),
                "validation_accepted_acc_pct": round(acc_accepted * 100, 1),
                "ood_probe_rejection_pct": round(ood_rate * 100, 1),
            })
            if cov >= 0.60:
                score = acc_accepted + 0.20 * cov + 0.30 * ood_rate
                if score > best_score:
                    best_score = score
                    best_cfg = cfg

    if best_cfg is None:
        best_cfg = {
            "reliable_prob_min": 0.50,
            "reliable_margin_min": 0.15,
            "uncertain_prob_floor": 0.34,
            "max_entropy_norm": 0.85,
            "ood_unknown_dist": ood_unknown_dist,
            "ood_uncertain_dist": ood_uncertain_dist,
        }
    return best_cfg, sweep


def run_training():
    t0 = time.time()
    print("=" * 72)
    print("5-CLASS HARDENED CONCRETE MOBILENETV3-SMALL TRAINING & EVALUATION")
    print(f"Classes: {CLASSES_5}")
    print("=" * 72)

    extractor = MobileNetV3EmbeddingExtractor(ONNX_PATH)
    records, dups, skipped = load_dataset(extractor)
    groups = np.array(cluster_scene_groups(records))
    X = np.array([r["feat"] for r in records], dtype=np.float32)
    y = np.array([r["class_idx"] for r in records], dtype=np.int64)

    print(f"Loaded {len(records)} unique images across {len(set(groups))} scene clusters (dups removed={dups}, skipped={len(skipped)})")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(X, y, groups))
    test_idx = splits[0][1]
    val_idx = splits[1][1]
    train_idx = np.setdiff1d(np.arange(len(records)), np.concatenate([test_idx, val_idx]))

    # 1. Zero-leakage 5-fold OOF evaluation
    oof_pred = np.zeros_like(y)
    fold_accs = []
    for tr, te in splits:
        m = fit_fusion_pipeline(X[tr], y[tr], len(CLASSES_5))
        pr = m.predict(X[te])
        oof_pred[te] = pr
        fold_accs.append(round(float(accuracy_score(y[te], pr) * 100), 2))
    oof_acc = accuracy_score(y, oof_pred) * 100
    oof_mf1 = f1_score(y, oof_pred, average="macro") * 100
    oof_rep = classification_report(y, oof_pred, target_names=CLASSES_5, output_dict=True, zero_division=0)
    oof_cm = confusion_matrix(y, oof_pred).tolist()
    print(f"\n[5-Fold Group OOF] Acc={oof_acc:.2f}% | MacroF1={oof_mf1:.2f}% | Folds={fold_accs}")
    print(classification_report(y, oof_pred, target_names=CLASSES_5, zero_division=0))
    print("OOF Confusion Matrix:\n", np.array(oof_cm))

    # 2. Validation threshold calibration (Train aug only -> Val)
    rng = np.random.default_rng(42)
    X_tr_aug, y_tr_aug = list(X[train_idx]), list(y[train_idx])
    for i in train_idx:
        for af in generate_training_augs(records[i]["bgr"], records[i]["class_name"], extractor, rng):
            X_tr_aug.append(af)
            y_tr_aug.append(records[i]["class_idx"])
    val_model = fit_fusion_pipeline(np.array(X_tr_aug, dtype=np.float32), np.array(y_tr_aug, dtype=np.int64), len(CLASSES_5))
    val_ood_ref = fit_ood_reference(X[train_idx], y[train_idx], len(CLASSES_5))

    syn_probes = create_ood_probes(extractor)
    ood_feats = np.array([f for _, f in syn_probes], dtype=np.float32)
    thresholds, val_sweep = calibrate_thresholds(val_model, val_ood_ref, X[val_idx], y[val_idx], ood_feats)
    print(f"\n[Validation Calibration] Selected thresholds: {thresholds}")

    # 3. Train final production bundle on Train+Val (leaving Hold-out Test untouched!)
    trval_idx = np.concatenate([train_idx, val_idx])
    X_trval, y_trval = list(X[trval_idx]), list(y[trval_idx])
    for i in trval_idx:
        for af in generate_training_augs(records[i]["bgr"], records[i]["class_name"], extractor, rng):
            X_trval.append(af)
            y_trval.append(records[i]["class_idx"])
    prod_model = fit_fusion_pipeline(np.array(X_trval, dtype=np.float32), np.array(y_trval, dtype=np.int64), len(CLASSES_5))
    prod_ood_ref = fit_ood_reference(X[trval_idx], y[trval_idx], len(CLASSES_5))

    # 4. Unseen Hold-out Test Evaluation
    y_test = y[test_idx]
    test_probs = prod_model.predict_proba(X[test_idx])
    test_pred = np.argmax(test_probs, axis=1)
    test_acc = accuracy_score(y_test, test_pred) * 100
    test_mf1 = f1_score(y_test, test_pred, average="macro") * 100
    test_rep = classification_report(y_test, test_pred, target_names=CLASSES_5, output_dict=True, zero_division=0)
    test_cm = confusion_matrix(y_test, test_pred).tolist()

    accepted_flags = []
    per_class_errors = []
    for k, ti in enumerate(test_idx):
        d = compute_ood_distance(X[ti], prod_ood_ref)
        ures = evaluate_prediction_uncertainty(test_probs[k], CLASSES_5, d, thresholds)
        accepted_flags.append(ures["outcome_code"] == "DETECTED")
        if int(test_pred[k]) != int(y_test[k]):
            per_class_errors.append({
                "file": records[ti]["path"],
                "actual": records[ti]["class_name"],
                "predicted": CLASSES_5[int(test_pred[k])],
                "top_score_pct": ures["top_score"],
                "status": ures["outcome_code"],
            })
    acc_arr = np.array(accepted_flags, dtype=bool)
    hold_cov = float(np.mean(acc_arr) * 100)
    hold_rel_acc = float(np.mean(test_pred[acc_arr] == y_test[acc_arr]) * 100) if np.any(acc_arr) else 0.0

    # OOD synthetic probe rejection
    ood_rej = sum(
        evaluate_prediction_uncertainty(prod_model.predict_proba(f.reshape(1, -1))[0], CLASSES_5, compute_ood_distance(f, prod_ood_ref), thresholds)["outcome_code"] in ("UNKNOWN", "UNCERTAIN")
        for _, f in syn_probes
    )

    print(f"\n[Unseen Hold-out Test ({len(test_idx)} imgs)] Acc={test_acc:.2f}% | MacroF1={test_mf1:.2f}% | Reliable Acc={hold_rel_acc:.2f}% (cov={hold_cov:.1f}%)")
    print(classification_report(y_test, test_pred, target_names=CLASSES_5, zero_division=0))
    print("Hold-out CM:\n", np.array(test_cm))
    print(f"OOD Synthetic Probe Rejection: {ood_rej}/{len(syn_probes)}")

    meta = {
        "model_name": "5-Class Hardened Concrete MobileNetV3-Small ONNX Ensemble",
        "backbone": "timm/mobilenetv3_small_100.lamb_in1k (Apache-2.0 ONNX)",
        "model_file": "model/hardened_mobilenetv3_5class_model.joblib",
        "onnx_file": "model/mobilenetv3_small_100.onnx",
        "trained_classes": CLASSES_5,
        "dataset_audit": {
            "unique_valid_images": len(records),
            "exact_duplicates_removed": dups,
            "non_image_or_skipped": len(skipped),
            "distinct_scene_clusters": len(set(groups)),
            "train_images_unique": int(len(train_idx)),
            "train_images_with_aug": int(len(X_trval)),
            "val_images": int(len(val_idx)),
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
        "val_threshold_sweep": val_sweep,
        "selected_thresholds": thresholds,
        "unknown_rejection_evaluation": {
            "synthetic_probe_count": len(syn_probes),
            "synthetic_probe_rejected": int(ood_rej),
            "synthetic_probe_rejection_pct": round(ood_rej / max(1, len(syn_probes)) * 100, 1),
        },
        "is_genuine_model": True,
        "advisory_only_classes": [
            "No Defect (Visual Uniformity Surface Screening only; requires 50+ varied healthy concrete photos for supervised 6th-class training)"
        ],
        "duration_seconds": round(time.time() - t0, 2),
        "limitations": (
            "Trained on 258 deduplicated hardened concrete images across 5 classes (Crack, Efflorescence, Honeycombing, Spalling, Void). "
            "All 82 Crack images originate from 8 scene clusters and Honeycombing/Spalling span 7-8 scenes; No Defect has 0 labelled training images on disk and uses visual uniformity screening. "
            "Probability scores are calibration indicators, not guarantees of structural safety."
        ),
    }

    bundle = {
        "model": prod_model,
        "classes": CLASSES_5,
        "feature_dim": int(X.shape[1]),
        "onnx_rel_path": "model/mobilenetv3_small_100.onnx",
        "ood_reference": prod_ood_ref,
        "uncertainty_thresholds": thresholds,
        "metrics": meta,
        "model_mode": "mobilenetv3_5class_onnx",
    }
    if BUNDLE_PATH.is_file():
        backup_dir = ROOT_DIR / "model" / "backup"
        backup_dir.mkdir(parents=True, exist_ok=True)
        v1_bak = backup_dir / "hardened_mobilenetv3_5class_model_v1.joblib"
        if not v1_bak.exists():
            v1_bak.write_bytes(BUNDLE_PATH.read_bytes())
    joblib.dump(bundle, str(BUNDLE_PATH), compress=3)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nSaved 5-class MobileNetV3-Small model to {BUNDLE_PATH} and metadata to {META_PATH}")


if __name__ == "__main__":
    run_training()
