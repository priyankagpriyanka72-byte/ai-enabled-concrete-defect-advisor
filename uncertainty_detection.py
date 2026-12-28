"""
AI-ENABLED CONCRETE DEFECT DETECTION, PREVENTION AND REPAIR ADVISORY APP
Uncertainty & Out-of-Distribution (UNKNOWN) Detection Module (uncertainty_detection.py)

Evaluates:
1. Top predicted class & probability score
2. Second probable class & probability score
3. Top-2 margin (p1 - p2) and normalized Shannon entropy
4. Feature-space OOD distance (standardized PCA distance to nearest training class centroid)
5. Empirical validation-calibrated decision rules producing:
   - DETECTED: "DEFECT DETECTED – REVIEW REQUIRED"
   - UNCERTAIN: "UNCERTAIN PREDICTION – MANUAL INSPECTION REQUIRED"
   - UNKNOWN: "UNKNOWN IMAGE – SUPPORTED DEFECT NOT IDENTIFIED"
   (plus "NO DEFECT DETECTED" only when surface uniformity & sound metrics hold)
"""

import numpy as np


STATUS_DETECTED = "DEFECT DETECTED – REVIEW REQUIRED"
STATUS_UNCERTAIN = "Unable to identify the defect confidently. Please upload a clearer image."
STATUS_UNKNOWN = "Unable to identify the defect confidently. Please upload a clearer image."
LOW_CONFIDENCE_USER_MESSAGE = "Unable to identify the defect confidently. Please upload a clearer image."
STATUS_QUALITY = "Unable to identify the defect confidently. Please upload a clearer image."
STATUS_NO_DEFECT = "No visible concrete defect detected."


def compute_ood_distance(feature_vec, ood_reference):
    """
    Computes standardized PCA-space Euclidean distance to nearest class centroid,
    optional full-space cosine-similarity penalty, and One-Class SVM boundary score.
    """
    if not ood_reference:
        return 0.0

    scaler = ood_reference.get("scaler")
    pca = ood_reference.get("pca")
    centroids = ood_reference.get("centroids")
    stds = ood_reference.get("centroid_stds")

    if scaler is None or pca is None or centroids is None:
        return 0.0

    vec = np.asarray(feature_vec, dtype=np.float32).reshape(1, -1)
    x_s = scaler.transform(vec)
    z = pca.transform(x_s)[0]

    dists = []
    for c_idx in range(len(centroids)):
        diff = (z - centroids[c_idx]) / (stds[c_idx] + 1e-3)
        rms_d = float(np.sqrt(np.mean(diff ** 2)))
        dists.append(rms_d)

    base_dist = float(min(dists))

    # Check One-Class SVM manifold boundary + full-space cosine outlier guard
    ocsvm = ood_reference.get("ocsvm")
    ocsvm_scaler = ood_reference.get("ocsvm_scaler")
    svm_score = None
    if ocsvm is not None and ocsvm_scaler is not None:
        xs_full = ocsvm_scaler.transform(vec)
        svm_score = float(ocsvm.decision_function(xs_full)[0])
        if svm_score < -0.04:
            base_dist += (-svm_score) * 1.4
        if svm_score < -0.35:
            base_dist += (-svm_score - 0.35) * 2.2

    # Full-space cosine distance check for L2-normalized CNN embeddings (when provided)
    raw_centroids = ood_reference.get("raw_centroids")
    raw_cos_floor = float(ood_reference.get("raw_cos_floor", 0.0))
    if raw_centroids is not None and len(raw_centroids) > 0:
        raw_dim = len(raw_centroids[0])
        v_flat = vec[0][:raw_dim]
        v_norm = float(np.linalg.norm(v_flat)) + 1e-6
        cos_sims = [
            float(np.dot(v_flat, rc) / (v_norm * (float(np.linalg.norm(rc)) + 1e-6)))
            for rc in raw_centroids
        ]
        max_cos = max(cos_sims)
        if raw_cos_floor > 0.0 and max_cos < raw_cos_floor:
            if svm_score is None or svm_score < -0.09:
                base_dist += 1.5 + (raw_cos_floor - max_cos) * 8.0
            else:
                base_dist += (raw_cos_floor - max_cos) * 3.0

    return base_dist


def evaluate_prediction_uncertainty(probs, classes, ood_distance=0.0, thresholds=None):
    """
    Applies validation-calibrated uncertainty and OOD rejection criteria.

    Returns:
        dict with top_class, top_score, second_class, second_score, margin,
        entropy_norm, ood_distance, outcome_code, status_message, is_reliable,
        uncertainty_reasons.
    """
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.clip(probs, 1e-9, 1.0)
    probs = probs / np.sum(probs)

    order = np.argsort(probs)[::-1]
    i1, i2 = int(order[0]), int(order[1])
    top_class = classes[i1]
    second_class = classes[i2]
    p1 = float(probs[i1])
    p2 = float(probs[i2])
    margin = p1 - p2

    # Normalized Shannon entropy in [0, 1]
    entropy = float(-np.sum(probs * np.log(probs)))
    max_entropy = float(np.log(len(classes)))
    entropy_norm = entropy / max_entropy if max_entropy > 0 else 0.0

    # Default thresholds (overridden by validation-calibrated values stored in model bundle)
    cfg = {
        "reliable_prob_min": 0.42,
        "reliable_margin_min": 0.12,
        "uncertain_prob_floor": 0.30,
        "max_entropy_norm": 0.85,
        "ood_unknown_dist": 2.35,
        "ood_uncertain_dist": 1.85,
    }
    if thresholds:
        cfg.update(thresholds)

    reasons = []
    # Allow high-consensus predictions to tolerate slight scene novelty without bypassing clear OOD
    strong_consensus = (p1 >= 0.85 and margin >= 0.50 and entropy_norm <= 0.42)
    effective_unknown_dist = cfg["ood_unknown_dist"] * (1.12 if strong_consensus else 1.0)

    # 1. Check Out-Of-Distribution / Unfamiliar Surface (UNKNOWN)
    if ood_distance > effective_unknown_dist or (
        p1 < cfg["uncertain_prob_floor"] and entropy_norm > cfg["max_entropy_norm"]
    ):
        if ood_distance > effective_unknown_dist:
            reasons.append(
                f"Visual morphology lies outside the trained defect distribution (OOD distance {ood_distance:.2f} > {effective_unknown_dist:.2f})."
            )
        if p1 < cfg["uncertain_prob_floor"]:
            reasons.append(
                f"Top class score ({p1 * 100:.1f}%) is below the minimum supported evidence floor ({cfg['uncertain_prob_floor'] * 100:.0f}%)."
            )
        return {
            "top_class": top_class,
            "top_score": round(p1 * 100.0, 2),
            "second_class": second_class,
            "second_score": round(p2 * 100.0, 2),
            "margin": round(margin * 100.0, 2),
            "entropy_norm": round(entropy_norm, 4),
            "ood_distance": round(ood_distance, 3),
            "outcome_code": "UNKNOWN",
            "status_message": STATUS_UNKNOWN,
            "user_message": LOW_CONFIDENCE_USER_MESSAGE,
            "headline": "UNKNOWN / UNCERTAIN – DEFECT NOT RELIABLY IDENTIFIED",
            "is_reliable": False,
            "uncertainty_reasons": reasons,
        }

    # 2. Check Ambiguity / Moderate OOD / Low Margin (UNCERTAIN)
    moderate_ood_uncertain = (ood_distance > cfg["ood_uncertain_dist"] and not strong_consensus)
    if (
        p1 < cfg["reliable_prob_min"]
        or margin < cfg["reliable_margin_min"]
        or entropy_norm > cfg["max_entropy_norm"]
        or moderate_ood_uncertain
    ):
        if p1 < cfg["reliable_prob_min"]:
            reasons.append(
                f"Calibrated top probability ({p1 * 100:.1f}%) is below the validation-selected reliability threshold ({cfg['reliable_prob_min'] * 100:.0f}%)."
            )
        if margin < cfg["reliable_margin_min"]:
            reasons.append(
                f"Close competition between {top_class} ({p1 * 100:.1f}%) and {second_class} ({p2 * 100:.1f}%) — margin is only {margin * 100:.1f}%."
            )
        if entropy_norm > cfg["max_entropy_norm"]:
            reasons.append(f"High multi-class prediction entropy ({entropy_norm:.2f}).")
        if moderate_ood_uncertain:
            reasons.append(
                f"Surface appearance differs moderately from training concrete scenes (OOD distance {ood_distance:.2f})."
            )

        uncertain_msg = STATUS_UNCERTAIN
        return {
            "top_class": top_class,
            "top_score": round(p1 * 100.0, 2),
            "second_class": second_class,
            "second_score": round(p2 * 100.0, 2),
            "margin": round(margin * 100.0, 2),
            "entropy_norm": round(entropy_norm, 4),
            "ood_distance": round(ood_distance, 3),
            "outcome_code": "UNCERTAIN",
            "status_message": uncertain_msg,
            "user_message": uncertain_msg,
            "headline": uncertain_msg,
            "is_reliable": False,
            "uncertainty_reasons": reasons,
        }

    # 3. Reliable Detection
    notes = []
    if ood_distance > cfg["ood_uncertain_dist"]:
        notes.append(
            f"Note: Concrete surface background differs moderately from training photos (OOD distance {ood_distance:.2f}), accepted due to high ensemble consensus ({p1 * 100:.1f}%)."
        )
    return {
        "top_class": top_class,
        "top_score": round(p1 * 100.0, 2),
        "second_class": second_class,
        "second_score": round(p2 * 100.0, 2),
        "margin": round(margin * 100.0, 2),
        "entropy_norm": round(entropy_norm, 4),
        "ood_distance": round(ood_distance, 3),
        "outcome_code": "DETECTED",
        "status_message": STATUS_DETECTED,
        "headline": f"{top_class} – {STATUS_DETECTED}",
        "is_reliable": True,
        "uncertainty_reasons": notes,
    }
