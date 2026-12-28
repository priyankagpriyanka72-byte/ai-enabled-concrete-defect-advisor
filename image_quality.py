"""
AI-ENABLED CONCRETE DEFECT DETECTION, PREVENTION AND REPAIR ADVISORY APP
Image Quality Assessment Module (image_quality.py)

Evaluates technical usability of an uploaded concrete photograph prior to inference:
- Minimum spatial resolution
- Motion / defocus blur (Laplacian variance + Tenengrad Sobel energy)
- Underexposure / extreme darkness
- Overexposure / glare clipping
- Blank or near-zero dynamic range screenshots
"""

import cv2
import numpy as np


def assess_image_quality(img_bgr):
    """
    Assesses technical image quality on a consistent canonical scale.
    Returns:
        dict: {
            "passed": bool,
            "status_code": str,  # "OK" or "IMAGE_QUALITY_INSUFFICIENT"
            "status_message": str,
            "reasons": list[str],
            "metrics": dict
        }
    """
    if img_bgr is None or not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0:
        return {
            "passed": False,
            "status_code": "IMAGE_QUALITY_INSUFFICIENT",
            "status_message": "IMAGE QUALITY INSUFFICIENT – UPLOAD A CLEARER IMAGE",
            "reasons": ["Empty or unreadable image buffer."],
            "metrics": {}
        }

    h, w = img_bgr.shape[:2]
    if h < 80 or w < 80:
        return {
            "passed": False,
            "status_code": "IMAGE_QUALITY_INSUFFICIENT",
            "status_message": "IMAGE QUALITY INSUFFICIENT – UPLOAD A CLEARER IMAGE",
            "reasons": [f"Image resolution ({w}x{h}) is too small for reliable surface inspection (minimum 80x80)."],
            "metrics": {"dimensions": f"{w}x{h}"}
        }

    # Evaluate sharpness and exposure on canonical 256x256 resolution so 12MP vs 300px images are comparable
    canon = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(canon, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(canon, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(np.sqrt(sx ** 2 + sy ** 2)))

    mean_l = float(np.mean(L))
    p5_l = float(np.percentile(L, 5))
    p95_l = float(np.percentile(L, 95))
    std_gray = float(np.std(gray))
    dynamic_range = float(np.percentile(gray, 98) - np.percentile(gray, 2))

    metrics = {
        "dimensions": f"{w}x{h}",
        "canon_laplacian_var": round(lap_var, 2),
        "tenengrad_energy": round(tenengrad, 2),
        "mean_luminance": round(mean_l, 2),
        "contrast_std": round(std_gray, 2),
        "dynamic_range": round(dynamic_range, 1),
    }

    reasons = []

    # 1. Darkness / Underexposure
    if mean_l < 24.0 or p95_l < 42.0:
        reasons.append(f"Image is severely underexposed / too dark (mean luminance {mean_l:.1f}/255).")

    # 2. Extreme Overexposure / Glare washout
    if mean_l > 240.0 or p5_l > 228.0:
        reasons.append(f"Image is severely overexposed / washed out (mean luminance {mean_l:.1f}/255).")

    # 3. Blank or near-uniform screenshot frame (allow fine sound-concrete textures with sharp grain)
    if std_gray < 2.5 or dynamic_range < 10.0:
        reasons.append(f"Image lacks structural contrast (contrast std {std_gray:.1f}, dynamic range {dynamic_range:.1f}).")

    # 4. Defocus / Motion blur check
    if lap_var < 6.0 or (lap_var < 18.0 and tenengrad < 6.5):
        reasons.append(
            f"Image appears heavily blurred or out of focus (sharpness {lap_var:.1f}, gradient {tenengrad:.1f})."
        )

    passed = len(reasons) == 0
    return {
        "passed": passed,
        "status_code": "OK" if passed else "IMAGE_QUALITY_INSUFFICIENT",
        "status_message": "Image quality acceptable for inspection." if passed else "IMAGE QUALITY INSUFFICIENT – UPLOAD A CLEARER IMAGE",
        "reasons": reasons,
        "metrics": metrics,
    }
