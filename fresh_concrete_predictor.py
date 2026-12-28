"""
AI-ENABLED CONCRETE DEFECT DETECTION AND REPAIR ADVISORY APP
Fresh Concrete AI Risk Image Feature & Experimental Model Interface (fresh_concrete_predictor.py)

Strictly separate from the Hardened Concrete classifier:
- Never reuses model/improved_concrete_defect_4class_model.joblib or any hardened model.
- Checks explicitly for a validated fresh concrete model (model/fresh_concrete_risk_model.keras/.joblib).
- When no labelled fresh concrete dataset/model is present, clearly marks all image analysis outputs
  as Experimental Computer-Vision Risk Screening (never generates random predictions or fake scores).
- Extracts 11 measurable OpenCV surface characteristics on actual uploaded/captured pixels:
  1. Aggregate distribution        7. Surface cracking
  2. Cement paste uniformity       8. Moisture appearance
  3. Water accumulation            9. Mix consistency
  4. Aggregate separation         10. Visible segregation
  5. Surface texture              11. Surface irregularities
  6. Visible air pockets
"""

import base64
import logging
from pathlib import Path
import cv2
import numpy as np

logger = logging.getLogger("concrete_app.fresh_predictor")

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "model"

FRESH_FUTURE_DEFECTS = [
    "Crack",
    "Honeycombing",
    "Segregation",
    "Voids",
    "Spalling",
    "Efflorescence",
]

# Retained alias for compatibility with training/dataset scripts
FRESH_CLASSES = [
    "Segregation",
    "Bleeding",
    "Plastic Shrinkage Cracking",
    "Plastic Settlement Cracking",
    "Slump Loss",
    "Premature Setting",
    "Normal Fresh Concrete",
]


class FreshConcretePredictor:
    def __init__(self):
        self.model = None
        self.model_available = False
        self.is_experimental = True
        self.model_path = None
        self.classes = list(FRESH_FUTURE_DEFECTS)
        self.status_message = (
            "Experimental Fresh Concrete Vision Risk Screening (No dedicated labelled fresh concrete dataset loaded)"
        )
        self.load_model()

    def load_model(self):
        """Loads a validated fresh concrete model ONLY if explicitly trained and saved."""
        candidates = [
            MODEL_DIR / "fresh_concrete_risk_model.keras",
            MODEL_DIR / "fresh_concrete_risk_model.joblib",
            MODEL_DIR / "fresh_concrete_model.keras",
            MODEL_DIR / "fresh_concrete_model.joblib",
        ]
        for cand in candidates:
            if not cand.is_file():
                continue
            try:
                if cand.suffix == ".keras":
                    import tensorflow as tf
                    self.model = tf.keras.models.load_model(str(cand))
                    self.model_available = True
                    self.is_experimental = False
                    self.model_path = cand
                    self.status_message = "Validated Fresh Concrete AI Model Active"
                    logger.info("Loaded fresh concrete Keras model from %s", cand)
                    return
                elif cand.suffix == ".joblib":
                    import joblib
                    bundle = joblib.load(str(cand))
                    self.model = bundle.get("model")
                    self.classes = bundle.get("classes", FRESH_FUTURE_DEFECTS)
                    if self.model is not None:
                        self.model_available = True
                        self.is_experimental = False
                        self.model_path = cand
                        self.status_message = "Validated Fresh Concrete AI Model Active"
                        logger.info("Loaded fresh concrete joblib model from %s", cand)
                        return
            except Exception as exc:
                logger.warning("Failed loading fresh model %s: %s", cand, exc)

        self.model = None
        self.model_available = False
        self.is_experimental = True
        self.status_message = (
            "Experimental Vision Risk Screening (No validated fresh concrete dataset trained yet)"
        )

    def extract_visual_cues(self, img_bgr):
        """
        Measures the 11 surface characteristics directly from pixels using OpenCV.
        All numbers are deterministic measurements — never randomized.
        """
        if img_bgr is None or not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0:
            return {}

        canon = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(canon, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(canon, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(canon, cv2.COLOR_BGR2LAB)

        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
        lap = np.abs(cv2.Laplacian(clahe, cv2.CV_32F))

        # 1 & 2. Paste uniformity & Aggregate distribution across 4x4 grid cells
        cell_laps, cell_l_means, cell_rough_fracs = [], [], []
        L_chan = lab[:, :, 0].astype(np.float32)
        S_chan = hsv[:, :, 1].astype(np.float32)
        for r in range(4):
            for c in range(4):
                y0, y1 = r * 64, (r + 1) * 64
                x0, x1 = c * 64, (c + 1) * 64
                cell_laps.append(float(np.mean(lap[y0:y1, x0:x1])))
                cell_l_means.append(float(np.mean(L_chan[y0:y1, x0:x1])))
                cell_rough_fracs.append(float(np.mean(lap[y0:y1, x0:x1] > 28.0)))

        paste_luminance_std = float(np.std(cell_l_means))
        aggregate_dist_std = float(np.std(cell_laps))
        rough_zone_span = float(max(cell_rough_fracs) - min(cell_rough_fracs))

        # 3 & 8. Water accumulation / bleeding gloss & dark-wet contrast
        gloss_mask = (L_chan > 200.0) & (S_chan < 32.0)
        water_accumulation_ratio = float(np.mean(gloss_mask))
        # Connected bright pooling regions
        n_pools, _, pool_stats, _ = cv2.connectedComponentsWithStats(gloss_mask.astype(np.uint8))
        large_pool_ratio = 0.0
        if n_pools > 1:
            areas = pool_stats[1:, cv2.CC_STAT_AREA]
            large_pool_ratio = float(np.sum(areas[areas >= 45]) / (256 * 256))

        wet_sheen_contrast = float(np.percentile(L_chan, 95) - np.percentile(L_chan, 25))

        # 4 & 10. Aggregate separation & Visible segregation (top-hat gravel bumps + black-hat gaps)
        ker_coarse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        th_coarse = cv2.morphologyEx(clahe, cv2.MORPH_TOPHAT, ker_coarse)
        bh_coarse = cv2.morphologyEx(clahe, cv2.MORPH_BLACKHAT, ker_coarse)
        stony_protrusion_ratio = float(np.mean(th_coarse > 32))
        inter_stone_gap_ratio = float(np.mean(bh_coarse > 32))

        # 6. Visible air pockets (small discrete dark round cavities, black-hat 9x9 + adaptive threshold)
        ker_pore = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        bh_pore = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, ker_pore)
        pore_mask = (bh_pore > 26).astype(np.uint8)
        n_pores, _, pore_stats, _ = cv2.connectedComponentsWithStats(pore_mask)
        visible_air_pockets = 0
        pore_area_ratio = 0.0
        if n_pores > 1:
            for idx in range(1, n_pores):
                area = int(pore_stats[idx, cv2.CC_STAT_AREA])
                pw = int(pore_stats[idx, cv2.CC_STAT_WIDTH])
                ph = int(pore_stats[idx, cv2.CC_STAT_HEIGHT])
                aspect = max(pw, ph) / max(1, min(pw, ph))
                if 8 <= area <= 650 and aspect <= 3.2:
                    visible_air_pockets += 1
                    pore_area_ratio += area
        pore_area_ratio = float(pore_area_ratio / (256 * 256))

        # 7. Surface cracking (Smoothed Canny + directional Gabor anisotropy + black-hat-over-top-hat ratio)
        # Smoothing micro-gravel prevents coarse aggregate boundaries from mimicking cracks.
        smooth_gray = cv2.GaussianBlur(gray, (5, 5), 1.2)
        edges_clean = cv2.Canny(smooth_gray, 45, 130)
        smooth_edge_density = float(np.mean(edges_clean > 0))
        lines = cv2.HoughLinesP(edges_clean, 1, np.pi / 180, threshold=35, minLineLength=32, maxLineGap=6)
        lines_arr = np.empty((0, 4), dtype=np.float32) if lines is None else np.asarray(lines, dtype=np.float32).reshape(-1, 4)
        line_lens = [float(np.hypot(x2 - x1, y2 - y1)) for x1, y1, x2, y2 in lines_arr]
        crack_line_count = int(sum(1 for ln in line_lens if ln >= 45.0))
        total_crack_line_len = float(sum(ln for ln in line_lens if ln >= 45.0))
        max_crack_line_len = float(max(line_lens) if line_lens else 0.0)

        bh9 = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(np.float32)
        th17 = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(np.float32)
        bh9_p99 = float(np.percentile(bh9, 99))
        th17_p95 = float(np.percentile(th17, 95))
        crack_over_stone_ratio = float(bh9_p99 / (th17_p95 + 1.0))

        g_float = gray.astype(np.float32)
        g_norm = (g_float - np.mean(g_float)) / (np.std(g_float) + 1e-5)
        orients = []
        for k_ang in range(6):
            gk = cv2.getGaborKernel((15, 15), 3.0, k_ang * np.pi / 6.0, 8.0, 0.5, 0, ktype=cv2.CV_32F)
            gk -= gk.mean()
            resp = np.abs(cv2.filter2D(g_norm, cv2.CV_32F, gk))
            orients.append(float(np.percentile(resp, 95)))
        gabor_anisotropy = float((max(orients) - min(orients)) / (max(orients) + min(orients) + 1e-5))

        # 5, 9, 11. Overall Surface Texture, Irregularity, Brightness
        surface_texture_lap = float(np.var(cv2.Laplacian(gray, cv2.CV_32F)))
        surface_irregularity = round(
            float(min(100.0, stony_protrusion_ratio * 95.0 + smooth_edge_density * 140.0 + rough_zone_span * 45.0)),
            1,
        )

        # Compatibility aliases
        return {
            "mean_brightness": round(float(np.mean(gray)), 1),
            "surface_sheen_ratio": round(water_accumulation_ratio, 4),
            "water_accumulation_ratio": round(water_accumulation_ratio, 4),
            "large_water_pool_ratio": round(large_pool_ratio, 4),
            "wet_sheen_contrast": round(wet_sheen_contrast, 1),
            "paste_luminance_std": round(paste_luminance_std, 2),
            "aggregate_distribution_std": round(aggregate_dist_std, 2),
            "spatial_texture_heterogeneity": round(aggregate_dist_std, 2),
            "rough_zone_span": round(rough_zone_span, 3),
            "stony_protrusion_ratio": round(stony_protrusion_ratio, 4),
            "inter_stone_gap_ratio": round(inter_stone_gap_ratio, 4),
            "th17_p95": round(th17_p95, 2),
            "bh9_p99": round(bh9_p99, 2),
            "crack_over_stone_ratio": round(crack_over_stone_ratio, 3),
            "gabor_anisotropy": round(gabor_anisotropy, 3),
            "visible_air_pockets": int(visible_air_pockets),
            "pore_area_ratio": round(pore_area_ratio, 4),
            "surface_edge_density": round(smooth_edge_density, 4),
            "crack_line_count": int(crack_line_count),
            "total_crack_line_len": round(total_crack_line_len, 1),
            "max_crack_line_len": round(max_crack_line_len, 1),
            "surface_texture_lap": round(surface_texture_lap, 1),
            "surface_irregularity_index": surface_irregularity,
        }

    def generate_fresh_cue_overlay(self, img_bgr):
        """
        Generates a visual inspection overlay highlighting water sheen (cyan),
        smoothed linear discontinuities (amber), and coarse air pockets (red).
        """
        h, w = img_bgr.shape[:2]
        scale = min(800.0 / max(h, w), 1.0)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)

        overlay = resized.copy()
        # Gloss / surface water in cyan
        sheen_mask = (lab[:, :, 0] > 200) & (hsv[:, :, 1] < 32)
        overlay[sheen_mask] = (
            overlay[sheen_mask].astype(np.float32) * 0.55 + np.array([248, 189, 56], dtype=np.float32) * 0.45
        ).astype(np.uint8)

        # Smoothed linear discontinuities in amber (suppresses tiny stone speckles)
        smooth_gray = cv2.GaussianBlur(gray, (5, 5), 1.2)
        edges = cv2.Canny(smooth_gray, 45, 130)
        overlay[edges > 0] = [11, 158, 245]

        # Dark pockets via black-hat in red
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        pores = bh > 28
        overlay[pores] = [40, 40, 235]

        _, buf = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return f"data:image/jpeg;base64,{base64.b64encode(buf).decode('utf-8')}"

    def predict_frame(self, img_bgr):
        cues = self.extract_visual_cues(img_bgr)
        return {
            "model_available": self.model_available,
            "is_experimental": self.is_experimental,
            "status_message": self.status_message,
            "visual_cues": cues,
        }

    def predict_video_frames(self, frames_bgr):
        frame_cues = [self.extract_visual_cues(f) for f in frames_bgr if f is not None]
        return {
            "model_available": self.model_available,
            "is_experimental": self.is_experimental,
            "status_message": self.status_message,
            "frames_analyzed": len(frame_cues),
            "frame_cues": frame_cues,
        }


fresh_predictor = FreshConcretePredictor()
