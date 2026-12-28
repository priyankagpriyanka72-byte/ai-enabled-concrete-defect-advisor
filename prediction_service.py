"""
AI-ENABLED CONCRETE DEFECT DETECTION, PREVENTION AND REPAIR ADVISORY APP
Unified Prediction & Diagnostic Service (prediction_service.py)

Orchestrates:
1. Singleton model loading (improved_concrete_defect_model.joblib, preserving original model)
2. Image quality assessment (blur, darkness, glare, resolution)
3. Concrete surface suitability verification (non-concrete object rejection)
4. Sound concrete (No Defect) check
5. Calibrated multi-class classification + Top-2 probability & margin analysis
6. OOD / UNKNOWN & UNCERTAIN detection
7. Patch-Occlusion Spatial Sensitivity visual explanation (only when reliable)
8. Civil engineering advisory retrieval (strictly suppressed for UNKNOWN / UNCERTAIN / insufficient quality)
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import json
import logging
from pathlib import Path
import cv2
import joblib
import numpy as np

logger = logging.getLogger("concrete_app.prediction")

import image_quality as iq
import image_preprocessing as ipp
from uncertainty_detection import (
    LOW_CONFIDENCE_USER_MESSAGE,
    STATUS_DETECTED,
    STATUS_NO_DEFECT,
    STATUS_QUALITY,
    STATUS_UNCERTAIN,
    STATUS_UNKNOWN,
    compute_ood_distance,
    evaluate_prediction_uncertainty,
)
from gradcam import generate_occlusion_sensitivity_map
from defect_advisory import (
    NO_DEFECT_INFO,
    UNABLE_TO_IDENTIFY_INFO,
    VISUAL_SCREENING_DISCLAIMER,
    assess_inspection_priority,
    get_defect_advisory,
)
from train_model import CLASSES_6
from train_mobilenetv3_5class import MobileNetV3EmbeddingExtractor, extract_fusion_features

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "model"
FOUR_CLASS_MNV3_MODEL_PATH = MODEL_DIR / "hardened_mobilenetv3_4class_model.joblib"
FOUR_CLASS_MNV3_META_PATH = MODEL_DIR / "hardened_4class_model_metadata.json"
FIVE_CLASS_MNV3_MODEL_PATH = MODEL_DIR / "hardened_mobilenetv3_5class_model.joblib"
FIVE_CLASS_MNV3_META_PATH = MODEL_DIR / "hardened_5class_model_metadata.json"
ONNX_BACKBONE_PATH = MODEL_DIR / "mobilenetv3_small_100.onnx"
FOUR_CLASS_MODEL_PATH = MODEL_DIR / "improved_concrete_defect_4class_model.joblib"
FOUR_CLASS_META_PATH = MODEL_DIR / "improved_4class_model_metadata.json"
IMPROVED_MODEL_PATH = MODEL_DIR / "improved_concrete_defect_model.joblib"
IMPROVED_META_PATH = MODEL_DIR / "improved_model_metadata.json"
LEGACY_MODEL_PATH = MODEL_DIR / "concrete_defect_classifier_6class.joblib"


class ConcretePredictionService:
    def __init__(self):
        self.is_loaded = False
        self.model = None
        self.ood_reference = None
        self.unsupported_gate = None
        self.thresholds = None
        self.classes = ["Crack", "Honeycombing", "Spalling", "Voids"]
        self.metadata = {}
        self.model_path = None
        self.model_mode = None  # "mobilenetv3_4class_onnx", "mobilenetv3_5class_onnx", "improved_v3_4class", etc.
        self.load_error = None
        self.mnv3_extractor = MobileNetV3EmbeddingExtractor(ONNX_BACKBONE_PATH) if ONNX_BACKBONE_PATH.is_file() else None
        self.load_model()

    def load_model(self):
        """Loads primary 4-class MobileNetV3-Small ONNX Fusion model once at startup; preserves fallback bundles."""
        candidates = []
        if ONNX_BACKBONE_PATH.is_file():
            candidates.append((FOUR_CLASS_MNV3_MODEL_PATH, FOUR_CLASS_MNV3_META_PATH, "mobilenetv3_4class_onnx"))
            candidates.append((FIVE_CLASS_MNV3_MODEL_PATH, FIVE_CLASS_MNV3_META_PATH, "mobilenetv3_5class_onnx"))
        candidates.extend([
            (FOUR_CLASS_MODEL_PATH, FOUR_CLASS_META_PATH, "improved_v3_4class"),
            (IMPROVED_MODEL_PATH, IMPROVED_META_PATH, "improved_v3"),
        ])
        for model_p, meta_p, mode_name in candidates:
            if model_p.is_file():
                try:
                    bundle = joblib.load(str(model_p))
                    self.model = bundle["model"]
                    self.classes = list(bundle.get("classes", self.classes))
                    self.ood_reference = bundle.get("ood_reference")
                    self.unsupported_gate = bundle.get("unsupported_gate")
                    self.thresholds = bundle.get("uncertainty_thresholds")
                    self.model_path = model_p
                    self.model_mode = mode_name
                    self.is_loaded = True
                    self.load_error = None

                    if meta_p.is_file():
                        with open(meta_p, "r", encoding="utf-8") as f:
                            self.metadata = json.load(f)
                    else:
                        self.metadata = bundle.get("metrics", {})
                    print(f"[PredictionService] Loaded {mode_name} model from {model_p}")
                    return
                except Exception as e:
                    self.load_error = f"Failed to load {model_p.name}: {e}"
                    print(f"[PredictionService] Warning: {self.load_error}")

        # Fallback to original preserved model only if upgraded model is unavailable
        if LEGACY_MODEL_PATH.is_file():
            try:
                from model.classifier import classifier as legacy_cls
                if legacy_cls and legacy_cls.is_loaded:
                    self.model = legacy_cls
                    self.classes = list(legacy_cls.classes)
                    self.model_path = LEGACY_MODEL_PATH
                    self.model_mode = "legacy_v1"
                    self.metadata = legacy_cls.metadata
                    self.is_loaded = True
                    print(f"[PredictionService] Fallback loaded original model from {LEGACY_MODEL_PATH}")
                    return
            except Exception as e:
                self.load_error = f"Failed to load fallback model: {e}"

        self.is_loaded = False
        if not self.load_error:
            self.load_error = "No trained concrete defect model found in model/."

    def check_sound_concrete(self, img_bgr):
        """
        Conservative sound-concrete verification.
        Only returns True when concrete surface is geometrically smooth and free of
        crack discontinuities, black-hat cavities, protruding aggregate pockets, and salt/rust blooms.
        """
        canon = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(canon, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(canon, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(canon, cv2.COLOR_BGR2LAB)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        edges = cv2.Canny(gray, 50, 150)
        edge_ratio = float(np.mean(edges > 0))

        bh = cv2.morphologyEx(clahe, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        th = cv2.morphologyEx(clahe, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        bh_p98 = float(np.percentile(bh, 98))
        th_p98 = float(np.percentile(th, 98))

        thresh_dark = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 17, 7
        )
        cavity_ratio = float(np.mean(thresh_dark > 0))

        dL = lab[:, :, 0].astype(np.float32) - np.median(lab[:, :, 0])
        white_ratio = float(np.mean((dL > 28) & (hsv[:, :, 1] < 35)))
        rust_ratio = float(np.mean((hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 24) & (hsv[:, :, 1] > 95) & (hsv[:, :, 2] > 70)))

        quads = [gray[:128, :128], gray[:128, 128:], gray[128:, :128], gray[128:, 128:]]
        quad_std = float(np.std([np.mean(q) for q in quads]))

        is_sound = (
            edge_ratio < 0.030
            and cavity_ratio < 0.050
            and bh_p98 < 55.0
            and th_p98 < 55.0
            and white_ratio < 0.03
            and rust_ratio < 0.005
            and quad_std < 4.0
        )
        metrics = {
            "edge_ratio": round(edge_ratio, 4),
            "cavity_ratio": round(cavity_ratio, 4),
            "bh_p98": round(bh_p98, 2),
            "th_p98": round(th_p98, 2),
            "white_ratio": round(white_ratio, 4),
            "rust_ratio": round(rust_ratio, 4),
            "quadrant_std": round(quad_std, 2),
        }
        return is_sound, metrics

    def _extract_mnv3_or_fusion(self, img_bgr):
        """Extracts 1141-d fusion vector (MobileNetV3 + morphology) or 1000-d vector matching model dim."""
        expected_dim = getattr(self.model, "n_features_in_", None)
        if expected_dim is None and hasattr(self.model, "steps"):
            expected_dim = getattr(self.model.steps[0][1], "n_features_in_", 1000)
        if expected_dim and expected_dim > 1000:
            return extract_fusion_features(img_bgr, self.mnv3_extractor)
        return self.mnv3_extractor.extract(img_bgr)

    def _predict_proba_image(self, img_bgr):
        """Internal probability inference helper for single prediction and occlusion explanation."""
        if not self.is_loaded or self.model is None:
            return None
        if self.model_mode in ("mobilenetv3_4class_onnx", "mobilenetv3_5class_onnx") and self.mnv3_extractor is not None:
            feat = self._extract_mnv3_or_fusion(img_bgr).reshape(1, -1)
            return self.model.predict_proba(feat)[0]
        elif self.model_mode in ("improved_v3_4class", "improved_v3"):
            feat = ipp.extract_concrete_features(img_bgr).reshape(1, -1)
            return self.model.predict_proba(feat)[0]
        else:
            from train_model import extract_features as extract_v1
            feat = extract_v1(img_bgr).reshape(1, -1)
            scaled = self.model.scaler.transform(feat)
            return self.model.model.predict_proba(scaled)[0]

    def analyze_image(self, img_bgr, original_b64=None, include_explanation=True, measurements=None):
        """
        Runs the complete concrete inspection pipeline and returns a structured analysis report
        covering Outcome A (Defect Detected), Outcome B (No Defect Detected), and Outcome C (Unable to Identify).
        """
        if img_bgr is None or img_bgr.size == 0:
            return {
                "status": "error",
                "outcome_code": "ERROR",
                "message": "Could not read image buffer.",
            }

        # 1. Technical Image Quality Assessment (blur, dark, glare, resolution)
        quality_report = iq.assess_image_quality(img_bgr)
        if not quality_report["passed"]:
            return {
                "status": "quality_insufficient",
                "outcome_category": "UNABLE_TO_IDENTIFY",
                "outcome_code": "IMAGE_QUALITY_INSUFFICIENT",
                "validation_passed": False,
                "status_message": STATUS_QUALITY,
                "unable_to_identify_message": UNABLE_TO_IDENTIFY_INFO["message"],
                "unable_to_identify_instructions": UNABLE_TO_IDENTIFY_INFO["instructions"],
                "message": STATUS_QUALITY,
                "technical_reason": "; ".join(quality_report["reasons"]),
                "quality_report": quality_report,
                "inspection_priority": assess_inspection_priority(None, "IMAGE_QUALITY_INSUFFICIENT", measurements),
                "original_image": original_b64,
                "advisory": None,
                "visual_explanation": None,
                "disclaimer": VISUAL_SCREENING_DISCLAIMER,
            }

        # 2. Concrete Surface Suitability Screening (reject unrelated non-concrete photos)
        is_suitable, suit_msg, tech_reason, suit_metrics = ipp.verify_concrete_suitability(img_bgr)
        if not is_suitable:
            return {
                "status": "rejected",
                "outcome_category": "UNABLE_TO_IDENTIFY",
                "outcome_code": "REJECTED",
                "validation_passed": False,
                "status_message": "UNABLE TO VERIFY CONCRETE SURFACE",
                "unable_to_identify_message": UNABLE_TO_IDENTIFY_INFO["message"],
                "unable_to_identify_instructions": UNABLE_TO_IDENTIFY_INFO["instructions"],
                "message": suit_msg,
                "technical_reason": tech_reason,
                "validation_metrics": suit_metrics,
                "quality_report": quality_report,
                "inspection_priority": assess_inspection_priority(None, "REJECTED", measurements),
                "original_image": original_b64,
                "advisory": None,
                "visual_explanation": None,
                "disclaimer": "Non-concrete image screened out before defect classification.",
            }

        # 3. Generate OpenCV Inspection Overlay
        overlay_b64, cv_stats = ipp.generate_inspection_overlay(img_bgr)

        # 4. Check Model Availability
        if not self.is_loaded or self.model is None:
            return {
                "status": "error",
                "outcome_code": "MODEL_UNAVAILABLE",
                "validation_passed": True,
                "message": f"Trained model is not loaded ({self.load_error}).",
                "original_image": original_b64,
                "inspection_overlay": overlay_b64,
                "cv_stats": cv_stats,
                "quality_report": quality_report,
                "advisory": None,
            }

        # 5. Outcome B: Sound Concrete (No Defect) Verification
        is_sound, sound_metrics = self.check_sound_concrete(img_bgr)
        if is_sound:
            advisory = get_defect_advisory("No Defect", outcome_status="NO_DEFECT")
            return {
                "status": "success",
                "outcome_category": "NO_DEFECT_DETECTED",
                "concrete_type": "Hardened Concrete",
                "assessment_method": "Visual Uniformity & Sound Concrete Verification",
                "outcome_code": "NO_DEFECT",
                "validation_passed": True,
                "validation_message": suit_msg,
                "status_message": NO_DEFECT_INFO["headline"],
                "outcome_headline": NO_DEFECT_INFO["headline"],
                "outcome_description": NO_DEFECT_INFO["description"],
                "predicted_defect": "No Defect",
                "is_no_defect": True,
                "confidence_score": None,
                "confidence_display": "Verified Sound",
                "second_probable_class": None,
                "second_score": None,
                "score_margin": None,
                "is_genuine_model": True,
                "class_probabilities": {},
                "uncertainty_details": {
                    "outcome_code": "NO_DEFECT",
                    "status_message": NO_DEFECT_INFO["headline"],
                    "sound_metrics": sound_metrics,
                    "is_reliable": True,
                    "uncertainty_reasons": [],
                },
                "inspection_priority": assess_inspection_priority("No Defect", "NO_DEFECT", measurements),
                "quality_report": quality_report,
                "visual_explanation": {
                    "available": False,
                    "reason": "Normal concrete surface confirmed uniform; no defect localization heatmap required.",
                },
                "advisory": advisory,
                "original_image": original_b64,
                "inspection_overlay": overlay_b64,
                "cv_stats": cv_stats,
                "model_metadata": self._public_metadata(),
                "screening_disclaimer": VISUAL_SCREENING_DISCLAIMER,
            }

        # 6. Model Inference + Unsupported Gate + OOD Distance + Uncertainty Evaluation
        gate_rejected_reason = None
        if self.model_mode in ("mobilenetv3_4class_onnx", "mobilenetv3_5class_onnx") and self.mnv3_extractor is not None:
            feat = self._extract_mnv3_or_fusion(img_bgr)
            probs = self.model.predict_proba(feat.reshape(1, -1))[0]
            ood_dist = compute_ood_distance(feat, self.ood_reference)
            if self.unsupported_gate is not None:
                gate_sc = self.unsupported_gate["scaler"]
                gate_clf = self.unsupported_gate["classifier"]
                gate_thr = float(self.unsupported_gate.get("threshold", 0.40))
                p_supported = float(gate_clf.predict_proba(gate_sc.transform(feat.reshape(1, -1)))[0, 1])
                if p_supported < gate_thr:
                    gate_rejected_reason = (
                        f"Surface appearance resembles an unsupported concrete condition outside the 4 trained classes "
                        f"(e.g., efflorescence or segregation; in-scope support={p_supported * 100:.1f}% < {gate_thr * 100:.0f}%)."
                    )
        elif self.model_mode in ("improved_v3_4class", "improved_v3"):
            feat = ipp.extract_concrete_features(img_bgr)
            probs = self.model.predict_proba(feat.reshape(1, -1))[0]
            ood_dist = compute_ood_distance(feat, self.ood_reference)
        else:
            probs = self._predict_proba_image(img_bgr)
            ood_dist = 0.0

        uncertainty = evaluate_prediction_uncertainty(
            probs, self.classes, ood_distance=ood_dist, thresholds=self.thresholds
        )
        if gate_rejected_reason:
            uncertainty["outcome_code"] = "UNKNOWN"
            uncertainty["status_message"] = LOW_CONFIDENCE_USER_MESSAGE
            uncertainty["user_message"] = LOW_CONFIDENCE_USER_MESSAGE
            uncertainty["is_reliable"] = False
            uncertainty["uncertainty_reasons"] = [gate_rejected_reason] + list(uncertainty.get("uncertainty_reasons", []))
        class_prob_dict = {
            self.classes[i]: round(float(probs[i] * 100.0), 2)
            for i in range(len(self.classes))
        }

        outcome_code = uncertainty["outcome_code"]
        top_class = uncertainty["top_class"]
        top_score = uncertainty["top_score"]

        # 7. Outcome C: Handle UNKNOWN / UNCERTAIN safely (NEVER classify as No Defect, NEVER attach repair steps!)
        if outcome_code == "UNKNOWN":
            return {
                "status": "unknown",
                "outcome_category": "UNABLE_TO_IDENTIFY",
                "concrete_type": "Hardened Concrete",
                "assessment_method": "Calibrated Computer Vision Ensemble + OOD Screening",
                "outcome_code": "UNKNOWN",
                "validation_passed": True,
                "validation_message": suit_msg,
                "status_message": LOW_CONFIDENCE_USER_MESSAGE,
                "unable_to_identify_message": LOW_CONFIDENCE_USER_MESSAGE,
                "unable_to_identify_instructions": UNABLE_TO_IDENTIFY_INFO["instructions"],
                "message": LOW_CONFIDENCE_USER_MESSAGE,
                "predicted_defect": LOW_CONFIDENCE_USER_MESSAGE,
                "is_no_defect": False,
                "confidence_score": top_score,
                "confidence_display": f"{top_score:.1f}% (Low / Unsupported)",
                "second_probable_class": uncertainty["second_class"],
                "second_score": uncertainty["second_score"],
                "score_margin": uncertainty["margin"],
                "is_genuine_model": True,
                "class_probabilities": class_prob_dict,
                "uncertainty_details": uncertainty,
                "inspection_priority": assess_inspection_priority(None, "UNKNOWN", measurements),
                "quality_report": quality_report,
                "visual_explanation": {
                    "available": False,
                    "reason": "Visual explanation suppressed because the image was rejected as unsupported / Out-Of-Distribution.",
                },
                "advisory": None,
                "original_image": original_b64,
                "inspection_overlay": overlay_b64,
                "cv_stats": cv_stats,
                "model_metadata": self._public_metadata(),
                "screening_disclaimer": VISUAL_SCREENING_DISCLAIMER,
            }

        if outcome_code == "UNCERTAIN":
            uncertain_msg = LOW_CONFIDENCE_USER_MESSAGE
            return {
                "status": "uncertain",
                "outcome_category": "UNABLE_TO_IDENTIFY",
                "concrete_type": "Hardened Concrete",
                "assessment_method": "Calibrated Computer Vision Ensemble + Uncertainty Check",
                "outcome_code": "UNCERTAIN",
                "validation_passed": True,
                "validation_message": suit_msg,
                "status_message": uncertain_msg,
                "unable_to_identify_message": uncertain_msg,
                "unable_to_identify_instructions": UNABLE_TO_IDENTIFY_INFO["instructions"],
                "message": uncertain_msg,
                "predicted_defect": uncertain_msg,
                "candidate_top_class": top_class,
                "is_no_defect": False,
                "confidence_score": top_score,
                "confidence_display": f"{top_score:.1f}% (Uncertain)",
                "second_probable_class": uncertainty["second_class"],
                "second_score": uncertainty["second_score"],
                "score_margin": uncertainty["margin"],
                "is_genuine_model": True,
                "class_probabilities": class_prob_dict,
                "uncertainty_details": uncertainty,
                "inspection_priority": assess_inspection_priority(None, "UNCERTAIN", measurements),
                "quality_report": quality_report,
                "visual_explanation": {
                    "available": False,
                    "reason": "Prediction confidence or top-2 margin is ambiguous; manual site inspection required instead of automated localization.",
                },
                "advisory": None,
                "original_image": original_b64,
                "inspection_overlay": overlay_b64,
                "cv_stats": cv_stats,
                "model_metadata": self._public_metadata(),
                "screening_disclaimer": VISUAL_SCREENING_DISCLAIMER,
            }

        # 8. Outcome A: Reliable Defect Detected -> Fetch Advisory + Inspection Priority + Visual Explanation
        advisory = get_defect_advisory(top_class, outcome_status="DETECTED")
        if not top_class or top_score is None or advisory is None:
            logger.error("Incomplete prediction state prevented DETECTED response: top=%s score=%s", top_class, top_score)
            return {
                "status": "error",
                "outcome_code": "ERROR",
                "message": "Model returned an incomplete classification payload. Check server logs.",
            }
        priority = assess_inspection_priority(top_class, "DETECTED", measurements)
        visual_expl = None
        if include_explanation:
            try:
                target_idx = self.classes.index(top_class)
                visual_expl = generate_occlusion_sensitivity_map(
                    img_bgr, self._predict_proba_image, target_idx, grid_size=4
                )
            except Exception as exc:
                logger.warning("Visual explanation skipped due to error: %s", exc)
                visual_expl = {"available": False, "reason": "Visual explanation could not be generated for this image."}

        logger.info("Hardened inference DETECTED class=%s confidence=%.2f%% 2nd=%s", top_class, top_score, uncertainty["second_class"])

        return {
            "status": "success",
            "outcome_category": "DEFECT_DETECTED",
            "concrete_type": "Hardened Concrete",
            "assessment_method": "Calibrated Computer Vision Ensemble (Hardened Concrete)",
            "outcome_code": "DETECTED",
            "validation_passed": True,
            "validation_message": suit_msg,
            "status_message": STATUS_DETECTED,
            "predicted_defect": top_class,
            "is_no_defect": False,
            "confidence_score": top_score,
            "confidence_display": f"{top_score:.1f}%",
            "second_probable_class": uncertainty["second_class"],
            "second_score": uncertainty["second_score"],
            "score_margin": uncertainty["margin"],
            "is_genuine_model": True,
            "class_probabilities": class_prob_dict,
            "uncertainty_details": uncertainty,
            "inspection_priority": priority,
            "quality_report": quality_report,
            "visual_explanation": visual_expl,
            "advisory": advisory,
            "original_image": original_b64,
            "inspection_overlay": overlay_b64,
            "cv_stats": cv_stats,
            "model_metadata": self._public_metadata(),
            "screening_disclaimer": VISUAL_SCREENING_DISCLAIMER,
        }

    def _public_metadata(self):
        return {
            "model_name": self.metadata.get("model_name", "5-Class Concrete Defect MobileNetV3-Small Ensemble"),
            "model_mode": self.model_mode,
            "test_accuracy": self.metadata.get("holdout_test_acc_pct") or self.metadata.get("test_accuracy_pct"),
            "oof_group_accuracy": self.metadata.get("oof_5fold_group_acc_pct"),
            "reliable_test_accuracy": self.metadata.get("holdout_reliable_acc_pct"),
            "total_training_images": self.metadata.get("dataset_audit", {}).get("unique_valid_images", 258),
            "trained_classes": self.classes,
            "advisory_only_classes": self.metadata.get("advisory_only_classes", []),
        }


prediction_service = ConcretePredictionService()
