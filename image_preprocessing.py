"""
AI-ENABLED CONCRETE DEFECT DETECTION, PREVENTION AND REPAIR ADVISORY APP
Image Preprocessing, Suitability Screening & Domain Feature Extraction (image_preprocessing.py)

Addresses root causes of training/inference mismatch and real-world misclassifications:
1. Unified EXIF-corrected RGB -> BGR decoding and canonical resizing for both training and inference.
2. Fixed non-concrete suitability screening (eliminates false rejections of warm/sunlit concrete
   and shadowed structural photos while still screening out people, vivid objects, and studio shots).
3. Illumination- & resolution-invariant V3 concrete morphology features (multi-scale black-hat/top-hat,
   Gabor anisotropy, Hough lines, cavity vs background roughness, LBP, 4x4 grid heterogeneity,
   chromaticity ratios, and relative LAB anomalies).
"""

import base64
import io
import cv2
import numpy as np
from PIL import Image, ImageOps

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}


def allowed_file(filename):
    """Verifies that filename has an approved image extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def pil_to_bgr(pil_img, max_dim=1200):
    """Converts a PIL Image (with EXIF orientation correction) to OpenCV BGR reliably."""
    pil_img = ImageOps.exif_transpose(pil_img)
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    w, h = pil_img.size
    if max_dim and max(w, h) > max_dim:
        scale = float(max_dim) / max(w, h)
        pil_img = pil_img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    rgb = np.asarray(pil_img, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), pil_img


def validate_image_file(file_storage):
    """
    Validates file format, decodes image with EXIF orientation correction,
    and returns OpenCV BGR + RGB PIL image.
    """
    if not file_storage or getattr(file_storage, "filename", "") == "":
        return False, None, None, "No image file was selected."

    if not allowed_file(file_storage.filename):
        return False, None, None, "Invalid file format. Only JPG, JPEG, and PNG images are accepted."

    try:
        file_bytes = file_storage.read()
        file_storage.seek(0)

        pil_verify = Image.open(io.BytesIO(file_bytes))
        pil_verify.verify()

        pil_img = Image.open(io.BytesIO(file_bytes))
        cv_img, pil_rgb = pil_to_bgr(pil_img, max_dim=1200)
        if cv_img is None or cv_img.size == 0:
            return False, None, None, "Unable to decode image data. The file may be corrupted."
        return True, cv_img, pil_rgb, ""
    except Exception as e:
        return False, None, None, f"File validation error: Non-image or corrupted file ({str(e)})."


def decode_base64_image(data_uri):
    """Decodes a base64 image payload consistently with file uploads."""
    if "," in data_uri:
        _, encoded = data_uri.split(",", 1)
    else:
        encoded = data_uri
    file_bytes = base64.b64decode(encoded)
    pil_img = Image.open(io.BytesIO(file_bytes))
    return pil_to_bgr(pil_img, max_dim=1200)


def load_image_from_path(filepath, max_dim=1200):
    """Loads an image from disk using the exact same preprocessing path as live inference."""
    pil_img = Image.open(filepath)
    if max(pil_img.size) > 1024:
        try:
            pil_img.draft("RGB", (max_dim, max_dim))
        except Exception:
            pass
    return pil_to_bgr(pil_img, max_dim=max_dim)


def verify_concrete_suitability(img_bgr):
    """
    Checks whether the uploaded image is suitable for concrete surface inspection.
    Rejects obvious non-concrete images (vivid plants/vehicles/food/graphics,
    human skin portraits, isolated objects on solid studio backgrounds) while
    preserving valid warm/sunlit, shadowed, or painted concrete site photos.
    """
    h, w = img_bgr.shape[:2]
    if h < 60 or w < 60:
        return (
            False,
            "Unable to verify concrete surface. Please upload a clear concrete surface image.",
            "Image dimensions are too small (<60px) for reliable structural defect assessment.",
            {"height": h, "width": w},
        )

    canon = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(canon, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(canon, cv2.COLOR_BGR2HSV)
    h_chan, s_chan, v_chan = cv2.split(hsv)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    edges = cv2.Canny(gray, 50, 150)
    edge_ratio = float(np.mean(edges > 0))
    mean_sat = float(np.mean(s_chan))
    vivid_sat_ratio = float(np.mean(s_chan > 135))

    metrics = {
        "dimensions": f"{w}x{h}",
        "laplacian_variance": round(lap_var, 2),
        "edge_ratio": round(edge_ratio, 4),
        "mean_saturation": round(mean_sat, 2),
        "vivid_saturation_ratio": round(vivid_sat_ratio, 4),
    }

    # 1. Studio / isolated product shot / cartoon graphic detection
    # Uniform border (near-zero border std & smoothness) or clipped studio white/black border
    border_mask = np.zeros_like(gray, dtype=bool)
    border_mask[:20, :] = True
    border_mask[-20:, :] = True
    border_mask[:, :20] = True
    border_mask[:, -20:] = True
    border_std = float(np.std(gray[border_mask]))
    border_lap = float(np.var(cv2.Laplacian(gray, cv2.CV_32F)[border_mask]))
    pure_studio = (s_chan < 15) & ((gray >= 235) | (gray <= 12))
    border_studio_ratio = float(np.mean(pure_studio[border_mask]))
    metrics["border_studio_ratio"] = round(border_studio_ratio, 4)
    metrics["border_std"] = round(border_std, 2)
    if (border_studio_ratio > 0.65 and border_std < 18.0) or (border_std < 6.5 and border_lap < 15.0):
        return (
            False,
            "Unable to verify concrete surface. Please upload a clear concrete surface image.",
            "Isolated object on uniform studio/graphic background detected rather than in-situ concrete.",
            metrics,
        )

    # 2. Vivid non-concrete colors (foliage greens, sky/vehicle blues, bright red/pink objects, food, graphics)
    # Natural rust/ochre/yellow concrete has lower saturation or limited area; vivid synthetic/fruit/vehicle colors exceed S>165
    non_concrete_hue = ((h_chan >= 36) & (h_chan <= 165)) & (s_chan > 75) & (v_chan > 55)
    non_concrete_hue_ratio = float(np.mean(non_concrete_hue))
    extreme_vivid_ratio = float(np.mean((s_chan > 165) & (v_chan > 85)))
    metrics["non_concrete_hue_ratio"] = round(non_concrete_hue_ratio, 4)
    metrics["extreme_vivid_ratio"] = round(extreme_vivid_ratio, 4)

    is_painted_concrete = (lap_var >= 600.0 and edge_ratio >= 0.10 and non_concrete_hue_ratio <= 0.30)
    if non_concrete_hue_ratio > 0.30 or (extreme_vivid_ratio > 0.12 and not is_painted_concrete) or (mean_sat > 118 and vivid_sat_ratio > 0.42 and not is_painted_concrete):
        return (
            False,
            "Unable to verify concrete surface. Please upload a clear concrete surface image.",
            "Vivid non-concrete colors detected (e.g., foliage, vehicle, clothing, food, or bright graphic).",
            metrics,
        )

    # 3. Human portraits / smooth skin patches (requires smooth low-texture skin region, not textured warm concrete)
    ycrcb = cv2.cvtColor(canon, cv2.COLOR_BGR2YCrCb)
    _, cr, cb = cv2.split(ycrcb)
    skin_cand = (cr >= 137) & (cr <= 172) & (cb >= 85) & (cb <= 123) & (s_chan > 42) & (s_chan < 155)
    skin_ratio = float(np.mean(skin_cand))
    metrics["skin_tone_ratio"] = round(skin_ratio, 4)

    if skin_ratio > 0.40:
        # Check micro-roughness inside skin-colored region: real concrete has high fine aggregate texture
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        skin_lap = float(np.var(cv2.Laplacian(clahe, cv2.CV_32F)[skin_cand])) if np.any(skin_cand) else 0.0
        metrics["skin_region_roughness"] = round(skin_lap, 2)
        if skin_lap < 90.0 and edge_ratio < 0.075:
            return (
                False,
                "Unable to verify concrete surface. Please upload a clear concrete surface image.",
                "Smooth human subject / skin tone detected rather than concrete aggregate texture.",
                metrics,
            )

    # 4. Flat uniform wall/screen lacking texture completely
    if lap_var < 10.0 and edge_ratio < 0.008 and float(np.std(gray)) < 8.0:
        return (
            False,
            "Unable to verify concrete surface. Please upload a clear concrete surface image.",
            "Surface is excessively uniform or blank and lacks concrete aggregate texture.",
            metrics,
        )

    return (
        True,
        "Concrete surface verified for structural defect inspection.",
        "Passed colorimetric, texture variance, and concrete suitability criteria.",
        metrics,
    )


def extract_concrete_features(img_bgr):
    """
    V3 Illumination- & Resolution-Invariant Concrete Morphology Feature Extractor (141 dims).
    """
    h, w = img_bgr.shape[:2]
    if max(h, w) > 512:
        s = 512.0 / max(h, w)
        img_bgr = cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    resized = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    smooth_bgr = cv2.GaussianBlur(resized, (3, 3), 0.5)

    gray = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2LAB)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)
    g_float = gray.astype(np.float32)
    g_norm = (g_float - np.mean(g_float)) / (np.std(g_float) + 1e-5)

    feats = []

    # 1. Multi-scale Black-Hat & Top-Hat
    bh_maps, th_maps = {}, {}
    for k in (5, 13, 25):
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bh = cv2.morphologyEx(gray_eq, cv2.MORPH_BLACKHAT, ker).astype(np.float32)
        th = cv2.morphologyEx(gray_eq, cv2.MORPH_TOPHAT, ker).astype(np.float32)
        bh_maps[k], th_maps[k] = bh, th
        feats.extend([
            float(np.mean(bh)), float(np.std(bh)),
            float(np.percentile(bh, 90)), float(np.percentile(bh, 98)),
            float(np.mean(bh > 25)), float(np.mean(bh > 45)),
            float(np.mean(th)), float(np.std(th)),
            float(np.percentile(th, 90)), float(np.percentile(th, 98)),
            float(np.mean(th > 25)), float(np.mean(th > 45)),
            float(np.mean(th) / (np.mean(bh) + 1e-4)),
        ])

    # 2. Gabor directional filter bank (6 angles x 2 scales)
    for lambd, sigma in [(6.0, 2.5), (12.0, 4.5)]:
        orient_means, orient_p95 = [], []
        orient_max_map = np.zeros((256, 256), dtype=np.float32)
        for idx_t in range(6):
            theta = idx_t * np.pi / 6.0
            gk = cv2.getGaborKernel((15, 15), sigma, theta, lambd, 0.5, 0, ktype=cv2.CV_32F)
            gk -= gk.mean()
            resp = np.abs(cv2.filter2D(g_norm, cv2.CV_32F, gk))
            orient_means.append(float(np.mean(resp)))
            orient_p95.append(float(np.percentile(resp, 95)))
            orient_max_map = np.maximum(orient_max_map, resp)
        o_max, o_min = max(orient_means), min(orient_means)
        anisotropy = (o_max - o_min) / (o_max + o_min + 1e-5)
        p95_aniso = (max(orient_p95) - min(orient_p95)) / (max(orient_p95) + min(orient_p95) + 1e-5)
        feats.extend([
            float(np.mean(orient_max_map)), float(np.std(orient_max_map)),
            float(np.percentile(orient_max_map, 95)),
            float(anisotropy), float(p95_aniso), float(np.std(orient_p95)),
        ])

    # 3. Line segments (Probabilistic Hough) on Canny edges
    edges_h = cv2.Canny(gray_eq, 60, 160)
    lines = cv2.HoughLinesP(edges_h, 1, np.pi / 180, threshold=35, minLineLength=25, maxLineGap=6)
    n_lines = 0 if lines is None else len(lines)
    max_line_len = 0.0
    total_line_len = 0.0
    if lines is not None:
        for l in lines:
            x1, y1, x2, y2 = np.asarray(l).reshape(-1)[:4]
            ln = float(np.hypot(x2 - x1, y2 - y1))
            total_line_len += ln
            if ln > max_line_len:
                max_line_len = ln
    feats.extend([float(n_lines), max_line_len / 256.0, total_line_len / 256.0])

    # 4. Dark Cavity / Crack Connected-Component Geometry
    for bh_k in (7, 17):
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bh_k, bh_k))
        bh = cv2.morphologyEx(gray_eq, cv2.MORPH_BLACKHAT, ker)
        mask = np.where(bh > max(22, int(np.percentile(bh, 82))), 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        circs, aspects, areas, solidities = [], [], [], []
        n_small, n_med, n_large, n_elong, n_round = 0, 0, 0, 0, 0
        for c in contours:
            a = cv2.contourArea(c)
            if a < 12:
                continue
            areas.append(a)
            per = cv2.arcLength(c, True)
            circ = min((4.0 * np.pi * a / (per * per + 1e-5)) if per > 0 else 0.0, 1.0)
            circs.append(circ)
            _, _, bw, bh_box = cv2.boundingRect(c)
            asp = max(bw, bh_box) / (min(bw, bh_box) + 1e-5)
            aspects.append(asp)
            ha = cv2.contourArea(cv2.convexHull(c))
            solidities.append(a / (ha + 1e-5))
            if a < 120:
                n_small += 1
            elif a < 600:
                n_med += 1
            else:
                n_large += 1
            if asp > 3.0 and circ < 0.35:
                n_elong += 1
            if circ > 0.55 and a < 500:
                n_round += 1
        total_c = max(len(areas), 1)
        feats.extend([
            float(n_small), float(n_med), float(n_large), float(n_elong), float(n_round),
            float(n_elong / total_c), float(n_round / total_c),
            float(sum(areas) / (256.0 * 256.0)),
            float(np.mean(circs) if circs else 0.0),
            float(np.percentile(circs, 75) if circs else 0.0),
            float(np.mean(aspects) if aspects else 0.0),
            float(np.percentile(aspects, 90) if aspects else 0.0),
            float(np.mean(solidities) if solidities else 0.0),
        ])

    # 5. Void vs Honeycombing separation (roughness outside dark pockets)
    pocket_mask = (bh_maps[13] > 26).astype(np.uint8)
    dilated_pockets = cv2.dilate(pocket_mask, np.ones((7, 7), np.uint8))
    bg_mask = dilated_pockets == 0
    lap_eq = np.abs(cv2.Laplacian(gray_eq, cv2.CV_32F))
    if np.sum(bg_mask) > 200:
        bg_rough_mean = float(np.mean(lap_eq[bg_mask]))
        bg_rough_med = float(np.median(lap_eq[bg_mask]))
        bg_th_mean = float(np.mean(th_maps[13][bg_mask]))
    else:
        bg_rough_mean, bg_rough_med, bg_th_mean = (
            float(np.mean(lap_eq)),
            float(np.median(lap_eq)),
            float(np.mean(th_maps[13])),
        )
    feats.extend([
        float(np.mean(pocket_mask)), bg_rough_mean, bg_rough_med, bg_th_mean,
        float(np.mean(lap_eq) / (bg_rough_med + 1e-4)),
        float(bg_th_mean / (bg_rough_mean + 1e-4)),
    ])

    # 6. Multi-Scale Gradient & Edge Statistics
    for img_src in [gray_eq, cv2.GaussianBlur(gray_eq, (5, 5), 1.2)]:
        sx = cv2.Sobel(img_src, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(img_src, cv2.CV_32F, 0, 1, ksize=3)
        smag = np.sqrt(sx ** 2 + sy ** 2)
        e1 = cv2.Canny(img_src, 40, 120)
        e2 = cv2.Canny(img_src, 80, 200)
        feats.extend([
            float(np.mean(smag)), float(np.std(smag)), float(np.percentile(smag, 95)),
            float(np.mean(e1 > 0)), float(np.mean(e2 > 0)),
            float(cv2.Laplacian(img_src, cv2.CV_32F).var()),
        ])

    # 7. LBP Texture Histogram (R=2, 16 bins)
    g_pad = np.pad(gray_eq, 2, mode="reflect").astype(np.int16)
    center = g_pad[2:-2, 2:-2]
    offsets = [(-2, 0), (-1, 1), (0, 2), (1, 1), (2, 0), (1, -1), (0, -2), (-1, -1)]
    lbp = np.zeros_like(center, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(offsets):
        nb = g_pad[2 + dy : 2 + dy + 256, 2 + dx : 2 + dx + 256]
        lbp |= ((nb >= center).astype(np.uint8) << bit)
    hist, _ = np.histogram(lbp, bins=16, range=(0, 256), density=True)
    feats.extend([float(x) for x in hist])

    # 8. 4x4 Spatial Grid Heterogeneity
    grid_means, grid_stds, grid_laps, grid_bhs, grid_ths = [], [], [], [], []
    for r in range(4):
        for c in range(4):
            y0, y1, x0, x1 = r * 64, (r + 1) * 64, c * 64, (c + 1) * 64
            grid_means.append(float(np.mean(gray[y0:y1, x0:x1])))
            grid_stds.append(float(np.std(gray[y0:y1, x0:x1])))
            grid_laps.append(float(np.mean(lap_eq[y0:y1, x0:x1])))
            grid_bhs.append(float(np.mean(bh_maps[13][y0:y1, x0:x1])))
            grid_ths.append(float(np.mean(th_maps[13][y0:y1, x0:x1])))
    feats.extend([
        float(np.std(grid_means)), float(np.max(grid_means) - np.min(grid_means)),
        float(np.std(grid_stds)), float(np.std(grid_laps)),
        float(np.std(grid_bhs)), float(np.max(grid_bhs) - np.min(grid_bhs)),
        float(np.std(grid_ths)), float(np.max(grid_ths) - np.min(grid_ths)),
    ])

    # 9. Illumination-Normalized Chromaticity & Relative Color Anomaly
    bgr_f = smooth_bgr.astype(np.float32) + 1.0
    rgb_sum = np.sum(bgr_f, axis=2, keepdims=True)
    chrom = bgr_f / rgb_sum
    for ch in range(3):
        feats.extend([float(np.mean(chrom[:, :, ch])), float(np.std(chrom[:, :, ch]))])

    L = lab[:, :, 0].astype(np.float32)
    A = lab[:, :, 1].astype(np.float32)
    B = lab[:, :, 2].astype(np.float32)
    S = hsv[:, :, 1].astype(np.float32)
    H = hsv[:, :, 0].astype(np.float32)
    dL = L - np.median(L)
    dA = A - np.median(A)
    dB = B - np.median(B)
    chalk_rel_1 = np.mean((dL > 20) & (S < 50))
    chalk_rel_2 = np.mean((dL > 32) & (S < 35))
    white_abs_low_s = np.mean((L > 185) & (S < 40))
    rust_rel = np.mean((dA > 8) & (dB > 6) & (S > 60))
    rust_hue = np.mean((H >= 4) & (H <= 24) & (S > 75))
    feats.extend([
        float(chalk_rel_1), float(chalk_rel_2), float(white_abs_low_s),
        float(np.percentile(dL, 95)), float(np.percentile(dL, 5)),
        float(rust_rel), float(rust_hue),
        float(np.mean(A)), float(np.std(A)),
        float(np.mean(B)), float(np.std(B)),
        float(np.mean(S)), float(np.std(S)),
    ])

    return np.array(feats, dtype=np.float32)


def generate_inspection_overlay(img_bgr):
    """Generates OpenCV edge + dark cavity overlay image and summary telemetry."""
    h, w = img_bgr.shape[:2]
    scale = min(560.0 / max(h, w), 1.0)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 130)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 6
    )
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    overlay = resized.copy()
    edge_bgr = np.zeros_like(resized)
    edge_bgr[edges > 0] = [245, 158, 11]
    overlay = cv2.addWeighted(overlay, 0.75, edge_bgr, 0.65, 0)

    void_count = 0
    total_void_area = 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if 15 < area < 4000:
            void_count += 1
            total_void_area += area
            cv2.drawContours(overlay, [c], -1, (30, 30, 230), 1)

    _, buffer = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
    overlay_b64 = base64.b64encode(buffer).decode("utf-8")

    cv_stats = {
        "edge_pixel_ratio": round(float(np.mean(edges > 0)), 4),
        "detected_cavities": void_count,
        "cavity_area_ratio": round(float(total_void_area / (new_w * new_h)), 4),
        "mean_surface_brightness": round(float(np.mean(gray)), 2),
    }
    return f"data:image/jpeg;base64,{overlay_b64}", cv_stats
