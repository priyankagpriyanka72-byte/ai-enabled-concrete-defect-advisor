"""
AI-ENABLED CONCRETE DEFECT DETECTION, PREVENTION AND REPAIR ADVISORY APP
Visual Explanation Module (gradcam.py)

Provides:
1. True Grad-CAM when a TensorFlow/Keras CNN model is loaded (if available).
2. Model-Agnostic Spatial Patch-Occlusion Sensitivity Map for the calibrated
   computer-vision ensemble classifier, showing which image regions most strongly
   support the predicted class probability.

Honesty & Reliability Policy (Section 9):
- Presented explicitly as a visual explanation aid, never proof of correctness.
- Suppressed when prediction is UNKNOWN, REJECTED, or IMAGE QUALITY INSUFFICIENT,
  or when regional perturbation produces negligible probability signal.
"""

import base64
import cv2
import numpy as np


def generate_occlusion_sensitivity_map(img_bgr, predict_proba_fn, target_class_idx, grid_size=6):
    """
    Computes a genuine Patch-Occlusion Sensitivity Map on a grid (default 6x6 = 36 forward passes)
    using the live trained ensemble classifier.

    Regions whose occlusion causes the largest drop in the target class probability
    are highlighted most strongly.
    """
    if img_bgr is None or predict_proba_fn is None or target_class_idx is None:
        return None

    # Resize display canvas consistently
    h, w = img_bgr.shape[:2]
    disp_scale = min(480.0 / max(h, w), 1.0)
    disp_w, disp_h = max(128, int(w * disp_scale)), max(128, int(h * disp_scale))
    canvas = cv2.resize(img_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

    # Working copy for occlusion probes (256x256 matches feature extractor resolution)
    work = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    base_probs = predict_proba_fn(work)
    if base_probs is None or len(base_probs) <= target_class_idx:
        return None
    base_score = float(base_probs[target_class_idx])

    # Neutral concrete-mean blur patch for realistic local occlusion
    blurred_work = cv2.GaussianBlur(work, (45, 45), 18)
    mean_color = np.median(work, axis=(0, 1)).astype(np.uint8)
    neutral_patch = np.full_like(work, mean_color)
    occlusion_fill = cv2.addWeighted(blurred_work, 0.5, neutral_patch, 0.5, 0)

    importance = np.zeros((grid_size, grid_size), dtype=np.float32)
    cell_h = 256 // grid_size
    cell_w = 256 // grid_size

    for r in range(grid_size):
        for c in range(grid_size):
            y0 = r * cell_h
            y1 = 256 if r == grid_size - 1 else (r + 1) * cell_h
            x0 = c * cell_w
            x1 = 256 if c == grid_size - 1 else (c + 1) * cell_w

            occluded = work.copy()
            occluded[y0:y1, x0:x1] = occlusion_fill[y0:y1, x0:x1]
            p_occ = predict_proba_fn(occluded)
            if p_occ is not None:
                drop = max(0.0, base_score - float(p_occ[target_class_idx]))
                importance[r, c] = drop

    max_drop = float(np.max(importance))
    if max_drop < 0.015:
        # Negligible sensitivity signal: do not display a misleading heatmap
        return {
            "available": False,
            "method": "Patch-Occlusion Sensitivity",
            "reason": "Regional sensitivity signal was too weak/uniform to highlight a specific defect region reliably.",
            "heatmap_image": None,
            "max_probability_drop": round(max_drop * 100, 2),
        }

    # Smooth upsample to display resolution
    norm_imp = importance / (max_drop + 1e-6)
    heat_small = cv2.resize(norm_imp, (disp_w, disp_h), interpolation=cv2.INTER_CUBIC)
    heat_small = np.clip(heat_small, 0.0, 1.0)
    heat_u8 = np.uint8(255 * heat_small)
    colored_heat = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

    # Emphasize salient regions while keeping concrete surface clearly visible
    alpha_mask = (0.15 + 0.45 * heat_small)[..., np.newaxis]
    overlay = (canvas.astype(np.float32) * (1.0 - alpha_mask) + colored_heat.astype(np.float32) * alpha_mask)
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    ok, buf = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return None
    b64 = base64.b64encode(buf).decode("utf-8")

    return {
        "available": True,
        "method": f"Patch-Occlusion Spatial Sensitivity Map ({grid_size}x{grid_size} Grid)",
        "disclaimer": (
            "Visual explanation highlights image regions whose occlusion most reduced the classifier's score "
            "for the predicted class. It is an interpretability aid, not proof that the prediction is correct."
        ),
        "heatmap_image": f"data:image/jpeg;base64,{b64}",
        "max_probability_drop": round(max_drop * 100, 2),
    }


def generate_keras_gradcam(img_bgr, keras_model, last_conv_layer_name, target_class_idx, preprocess_fn):
    """
    True Grad-CAM generator for TensorFlow/Keras CNN models (used when a .keras model is active).
    """
    try:
        import tensorflow as tf
        resized = cv2.resize(img_bgr, (224, 224), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        inp = preprocess_fn(np.expand_dims(rgb.astype(np.float32), axis=0))

        grad_model = tf.keras.models.Model(
            keras_model.inputs,
            [keras_model.get_layer(last_conv_layer_name).output, keras_model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(inp)
            loss = predictions[:, target_class_idx]

        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        heat_np = heatmap.numpy()

        h, w = img_bgr.shape[:2]
        disp_scale = min(480.0 / max(h, w), 1.0)
        disp_w, disp_h = int(w * disp_scale), int(h * disp_scale)
        canvas = cv2.resize(img_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        heat_resized = cv2.resize(heat_np, (disp_w, disp_h))
        colored = cv2.applyColorMap(np.uint8(255 * heat_resized), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(canvas, 0.58, colored, 0.42, 0)
        ok, buf = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return None
        return {
            "available": True,
            "method": "Grad-CAM (Convolutional Layer Activation)",
            "disclaimer": "Grad-CAM highlights regions influencing the CNN prediction; it is a visual explanation, not proof of correctness.",
            "heatmap_image": f"data:image/jpeg;base64,{base64.b64encode(buf).decode('utf-8')}",
        }
    except Exception:
        return None
