"""
13-Condition Comprehensive Verification Script (Requirement 12)
Tests the 4-class hardened concrete prediction_service across:
- Trained samples (Crack, Honeycombing, Spalling, Void)
- Unseen Hold-out test images per class (from model/improved_4class_model_metadata.json)
- Normal / Sound concrete
- Untrained Efflorescence photos (must NEVER predict Efflorescence)
- Blurred photo
- Low-light photo
- Synthetic shadow & stain image
- Non-concrete unrelated object
"""

import os
import json
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import cv2
import numpy as np

from prediction_service import prediction_service

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = BASE_DIR / "static" / "images" / "samples"
META_4 = BASE_DIR / "model" / "improved_4class_model_metadata.json"


def _run_case(actual_cat, img, expected_set=None):
    res = prediction_service.analyze_image(img, include_explanation=False)
    pred = res.get("predicted_defect") or "N/A"
    top_p = res.get("confidence_display") or "N/A"
    second = res.get("second_probable_class") or "N/A"
    status = res.get("outcome_code") or res.get("status")
    if expected_set is not None:
        ok_str = "YES" if (status in expected_set or pred in expected_set) else "NO"
    else:
        ok_str = "CHECK"
    print(f"{actual_cat:<26} | {pred:<30} | {str(top_p):<18} | {second:<14} | {status:<22} | {ok_str}")
    return res


def main():
    print(f"Model Loaded: {prediction_service.is_loaded} | Mode: {prediction_service.model_mode} | Classes: {prediction_service.classes}")
    print("-" * 125)
    print(f"{'Actual Condition':<26} | {'Predicted':<30} | {'Score':<18} | {'2nd Class':<14} | {'Final Status':<22} | {'Match'}")
    print("-" * 125)

    # 1-4. Dataset sample checks (Void, Honeycombing, Crack, Spalling)
    for cls in ["Crack", "Honeycombing", "Spalling", "Void"]:
        fname = f"{cls.lower()}_sample.jpg"
        img = cv2.imread(str(SAMPLES_DIR / fname))
        if img is not None:
            _run_case(f"Sample: {cls}", img, {cls, "DETECTED"})

    # 5-8. Unseen Hold-out test image per class (from metadata test_indices_paths if available)
    if (BASE_DIR / "model" / "improved_concrete_defect_4class_model.joblib").is_file():
        import joblib
        b = joblib.load(str(BASE_DIR / "model" / "improved_concrete_defect_4class_model.joblib"))
        test_paths = b.get("test_indices_paths", [])
        seen_cls = set()
        for rel in test_paths:
            prefix = rel.split("\\")[0].split("/")[0].title()
            if prefix not in seen_cls:
                seen_cls.add(prefix)
                im = cv2.imread(str(BASE_DIR / rel))
                if im is not None:
                    _run_case(f"Holdout: {prefix}", im, {prefix})

    # 9. Normal / Sound concrete
    nd = cv2.imread(str(SAMPLES_DIR / "nodefect_sample.jpg"))
    if nd is not None:
        _run_case("Normal Concrete", nd, {"NO_DEFECT", "No Defect"})

    # 10. Untrained Efflorescence (must NOT output Efflorescence!)
    eff_samp = cv2.imread(str(SAMPLES_DIR / "efflorescence_sample.jpg"))
    if eff_samp is not None:
        r_es = _run_case("Sample: Efflorescence", eff_samp, {"UNKNOWN", "UNCERTAIN"})
        assert r_es.get("predicted_defect") != "Efflorescence", "Must NEVER predict Efflorescence in 4-class mode!"
    eff_dir = BASE_DIR / "EFFLORESCENCE"
    eff_files = sorted([p for p in eff_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")]) if eff_dir.is_dir() else []
    if eff_files:
        eff_im = cv2.imread(str(eff_files[-1]))
        if eff_im is not None:
            r_eff = _run_case("Unseen Efflorescence", eff_im, {"UNKNOWN", "UNCERTAIN"})
            assert r_eff.get("predicted_defect") != "Efflorescence", "Must NEVER predict Efflorescence in 4-class mode!"

    # 11. Blurred Void
    v_im = cv2.imread(str(SAMPLES_DIR / "void_sample.jpg"))
    if v_im is not None:
        _run_case("Blurred Photo", cv2.GaussianBlur(v_im, (41, 41), 15), {"IMAGE_QUALITY_INSUFFICIENT"})
        # 12. Low-Light Photo
        _run_case("Low-Light Photo", (v_im * 0.05).astype(np.uint8), {"IMAGE_QUALITY_INSUFFICIENT"})

    # 13. Shadow & Stain Synthetic Concrete Surface
    if nd is not None:
        h, w = nd.shape[:2]
        ys, xs = np.mgrid[0:h, 0:w]
        shadow_mask = np.where(xs + ys > (h + w) * 0.45, 0.52, 1.0)[..., None]
        stain = nd.astype(np.float32) * shadow_mask
        _run_case("Shadow / Surface Stain", np.clip(stain, 0, 255).astype(np.uint8), {"NO_DEFECT", "UNKNOWN", "UNCERTAIN"})

    # Extra: Non-Concrete Object
    inv = cv2.imread(str(SAMPLES_DIR / "invalid_sample.jpg"))
    if inv is not None:
        _run_case("Non-Concrete Object", inv, {"REJECTED"})


if __name__ == "__main__":
    main()
