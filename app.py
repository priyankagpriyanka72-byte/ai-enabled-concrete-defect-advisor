"""
AI ENABLED CONCRETE DEFECT DETECTION AND REPAIR ADVISOR APP
Flask Backend Application

Modules:
1. Hardened Concrete Detection (Calibrated V3 Vision Ensemble + Quality Checks + OOD/Uncertainty Rejection)
2. Fresh Concrete Defect Detection (Completely Separate Hybrid Rule-Based + Image/Video Frame Extraction)
3. Civil Engineering Defect Recommendations (Hardened & Fresh separated)
4. Assessment History Persistence
5. PDF Assessment Report Generator
"""

import os

# Limit thread pool allocations to prevent Windows memory exhaustion and paging file errors
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import json
import base64
import io
import logging
import socket
import sqlite3
import subprocess
import threading
import time
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_file, make_response

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("concrete_app.api")
APP_ASSET_VERSION = str(int(time.time()))

import image_preprocessing as ipp
from prediction_service import prediction_service
from defect_advisory import (
    DEFECT_ADVISORY_CATALOG,
    NO_DEFECT_INFO,
    UNABLE_TO_IDENTIFY_INFO,
    VISUAL_SCREENING_DISCLAIMER,
    assess_inspection_priority,
)
from fresh_concrete_service import (
    FRESH_CONCRETE_QUESTIONS,
    FRESH_DEFECT_KNOWLEDGE,
    FRESH_FUTURE_DEFECT_ADVISORY,
    extract_video_frames,
    evaluate_fresh_concrete,
    predict_fresh_concrete_risk,
)
from fresh_concrete_predictor import fresh_predictor

# Lazy import reportlab-free Pillow PDF generator
from report_generator import generate_assessment_pdf

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = STATIC_DIR / "images" / "samples"
FIVE_CLASS_MNV3_META_PATH = BASE_DIR / "model" / "hardened_5class_model_metadata.json"
FOUR_CLASS_MNV3_META_PATH = BASE_DIR / "model" / "hardened_4class_model_metadata.json"
FOUR_CLASS_META_PATH = BASE_DIR / "model" / "improved_4class_model_metadata.json"
IMPROVED_META_PATH = BASE_DIR / "model" / "improved_model_metadata.json"
LEGACY_META_PATH = BASE_DIR / "model" / "model_metadata.json"


def _resolve_persistent_dir():
    """Selects Render persistent disk mount (/var/data or env var) when available, else project root."""
    for env_key in ("PERSISTENT_DATA_DIR", "RENDER_DISK_PATH", "DATA_DIR"):
        raw = (os.environ.get(env_key) or "").strip()
        if raw:
            try:
                cand = Path(raw)
                cand.mkdir(parents=True, exist_ok=True)
                return cand
            except Exception as exc:
                logger.warning("Could not initialize %s=%s: %s", env_key, raw, exc)
    render_disk = Path("/var/data")
    if render_disk.is_dir() and os.access(render_disk, os.W_OK):
        return render_disk
    return BASE_DIR


PERSISTENT_DIR = _resolve_persistent_dir()
HISTORY_PATH = PERSISTENT_DIR / "assessment_history.json"
HISTORY_DB_PATH = Path(os.environ.get("HISTORY_DB_PATH") or (PERSISTENT_DIR / "assessment_history.db"))
_HISTORY_LOCK = threading.Lock()

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(STATIC_DIR),
)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB max upload (supports site video clips)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0


@app.after_request
def add_no_cache_headers(response):
    """Prevent stale JS/CSS/HTML caching across reloads in local and mobile browsers."""
    if response.mimetype in ("text/html", "application/javascript", "text/javascript", "text/css"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


def load_app_metadata():
    for path in (FOUR_CLASS_MNV3_META_PATH, FIVE_CLASS_MNV3_META_PATH, FOUR_CLASS_META_PATH, IMPROVED_META_PATH, LEGACY_META_PATH):
        if path.is_file():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if "oof_5fold_group_acc_pct" in data and "test_accuracy_pct" not in data:
                    data["test_accuracy_pct"] = data["oof_5fold_group_acc_pct"]
                elif "holdout_test_acc_pct" in data and "test_accuracy_pct" not in data:
                    data["test_accuracy_pct"] = data["holdout_test_acc_pct"]
                if "oof_5fold_group_acc_pct" in data and "val_accuracy_pct" not in data:
                    data["val_accuracy_pct"] = data["oof_5fold_group_acc_pct"]
                return data
            except Exception:
                pass
    return {
        "model_name": "Concrete Defect 4-Class Classifier",
        "classes": prediction_service.classes,
        "total_images": 182,
        "test_accuracy_pct": 0.0,
        "val_accuracy_pct": 0.0,
        "is_genuine_model": prediction_service.is_loaded,
    }


from contextlib import contextmanager


@contextmanager
def _get_history_conn():
    HISTORY_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(HISTORY_DB_PATH), timeout=10)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                inspection_id TEXT UNIQUE NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _migrate_json_history_if_needed():
    try:
        with _HISTORY_LOCK:
            with _get_history_conn() as conn:
                count = conn.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
                if count == 0 and HISTORY_PATH.is_file():
                    with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if isinstance(data, list):
                        for item in reversed(data[:60]):
                            if isinstance(item, dict):
                                iid = str(item.get("inspection_id") or item.get("id") or f"MIG-{int(time.time() * 1000)}")
                                conn.execute(
                                    "INSERT OR REPLACE INTO inspections (inspection_id, payload_json) VALUES (?, ?)",
                                    (iid, json.dumps(item)),
                                )
                        conn.commit()
    except Exception as exc:
        logger.warning("SQLite history init/migration warning: %s", exc)


_migrate_json_history_if_needed()


def _load_history():
    try:
        with _HISTORY_LOCK:
            with _get_history_conn() as conn:
                rows = conn.execute(
                    "SELECT payload_json FROM inspections ORDER BY seq DESC LIMIT 60"
                ).fetchall()
                return [json.loads(r[0]) for r in rows]
    except Exception as exc:
        logger.warning("Falling back to JSON history load: %s", exc)
    if HISTORY_PATH.is_file():
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
        except Exception:
            pass
    return []


def _save_history_entry(entry):
    iid = str(entry.get("inspection_id") or entry.get("id") or f"INSP-{int(time.time() * 1000)}")
    with _HISTORY_LOCK:
        try:
            with _get_history_conn() as conn:
                conn.execute("DELETE FROM inspections WHERE inspection_id = ?", (iid,))
                conn.execute(
                    "INSERT INTO inspections (inspection_id, payload_json) VALUES (?, ?)",
                    (iid, json.dumps(entry)),
                )
                conn.execute(
                    "DELETE FROM inspections WHERE seq NOT IN (SELECT seq FROM inspections ORDER BY seq DESC LIMIT 60)"
                )
                conn.commit()
        except Exception as exc:
            logger.warning("SQLite history save warning: %s", exc)
        try:
            rows = _load_history_unlocked()
            with open(HISTORY_PATH, "w", encoding="utf-8") as f:
                json.dump(rows[:60], f, indent=2)
        except Exception:
            pass


def _load_history_unlocked():
    try:
        with _get_history_conn() as conn:
            rows = conn.execute("SELECT payload_json FROM inspections ORDER BY seq DESC LIMIT 60").fetchall()
            return [json.loads(r[0]) for r in rows]
    except Exception:
        return []


@app.route("/healthz")
def healthz():
    """Render health check endpoint."""
    return jsonify({
        "status": "ok",
        "model_loaded": bool(prediction_service.is_loaded),
        "classes": prediction_service.classes,
        "storage_dir": str(PERSISTENT_DIR),
    }), 200


@app.route("/sw.js")
def service_worker():
    """Serves root-scoped Service Worker so Android/iOS PWA installs control '/' directly."""
    resp = make_response((STATIC_DIR / "sw.js").read_text(encoding="utf-8"))
    resp.mimetype = "application/javascript"
    resp.headers["Service-Worker-Allowed"] = "/"
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/manifest.json")
def pwa_manifest():
    """Serves root-aliased Web App Manifest for Android & iOS Home Screen installation."""
    resp = make_response((STATIC_DIR / "manifest.json").read_text(encoding="utf-8"))
    resp.mimetype = "application/manifest+json"
    return resp


@app.route("/")
def index():
    """Renders the primary 6-tab engineering application dashboard."""
    metadata = load_app_metadata()
    return render_template(
        "index.html",
        metadata=metadata,
        classes=prediction_service.classes,
        fresh_questions=FRESH_CONCRETE_QUESTIONS,
        fresh_defects=FRESH_DEFECT_KNOWLEDGE,
        fresh_ai_status=fresh_predictor.status_message,
        disclaimer=VISUAL_SCREENING_DISCLAIMER,
        asset_version=APP_ASSET_VERSION,
    )


def _encode_preview_b64(pil_img, max_dim=600, quality=78):
    """Encodes a compact JPEG data-URI preview for response JSON, history, and PDF reports."""
    disp = pil_img.copy()
    disp.thumbnail((max_dim, max_dim))
    buffered = io.BytesIO()
    disp.save(buffered, format="JPEG", quality=quality)
    return f"data:image/jpeg;base64,{base64.b64encode(buffered.getvalue()).decode('utf-8')}"


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Hardened Concrete image inspection & classification endpoint.
    Supports file upload, camera capture base64, sample images, and optional site measurements.
    """
    img_bgr = None
    original_b64 = None
    measurements = None

    if request.is_json:
        measurements = (request.json or {}).get("measurements")
    elif request.form.get("measurements"):
        try:
            measurements = json.loads(request.form.get("measurements"))
        except Exception:
            measurements = None

    if "image" in request.files:
        file = request.files["image"]
        is_valid, cv_img, pil_img, err_msg = ipp.validate_image_file(file)
        if not is_valid:
            return jsonify({
                "status": "error",
                "message": err_msg,
                "error_type": "file_validation_error",
            }), 400
        img_bgr = cv_img
        original_b64 = _encode_preview_b64(pil_img)

    elif request.is_json and "image_base64" in request.json:
        data_uri = request.json["image_base64"]
        try:
            img_bgr, pil_img = ipp.decode_base64_image(data_uri)
            original_b64 = _encode_preview_b64(pil_img)
        except Exception as e:
            return jsonify({
                "status": "error",
                "message": f"Failed to parse base64 image data: {str(e)}",
                "error_type": "decoding_error",
            }), 400

    elif "sample_name" in request.form or (request.is_json and "sample_name" in request.json):
        sample_name = request.form.get("sample_name") or request.json.get("sample_name")
        sample_path = SAMPLES_DIR / os.path.basename(sample_name)
        if not sample_path.is_file():
            return jsonify({
                "status": "error",
                "message": f"Sample image '{sample_name}' not found.",
                "error_type": "sample_not_found",
            }), 404
        img_bgr, pil_img = ipp.load_image_from_path(str(sample_path), max_dim=1200)
        original_b64 = _encode_preview_b64(pil_img)

    else:
        return jsonify({
            "status": "error",
            "message": "No image was provided in the request.",
            "error_type": "missing_payload",
        }), 400

    if img_bgr is None:
        return jsonify({
            "status": "error",
            "message": "Could not read image buffer.",
            "error_type": "read_error",
        }), 400

    try:
        result = prediction_service.analyze_image(
            img_bgr, original_b64=original_b64, include_explanation=True, measurements=measurements
        )
        if not result or result.get("status") == "error":
            err_msg = (result or {}).get("message", "Empty prediction result returned.")
            logger.error("Prediction pipeline returned error: %s", err_msg)
            return jsonify(result or {"status": "error", "message": err_msg}), 500
        return jsonify(result)
    except Exception as e:
        logger.exception("Unhandled /api/predict exception")
        return jsonify({
            "status": "error",
            "message": f"Internal prediction pipeline error: {str(e)}",
            "error_type": "inference_error",
        }), 500


@app.route("/api/inspection-priority", methods=["POST"])
def compute_inspection_priority():
    """Recalculates inspection priority dynamically from field measurements without re-running inference."""
    payload = request.json or {}
    defect_name = payload.get("defect_name")
    outcome_code = payload.get("outcome_code") or "DETECTED"
    measurements = payload.get("measurements") or {}
    priority = assess_inspection_priority(defect_name, outcome_code, measurements)
    return jsonify({"status": "success", "inspection_priority": priority})


@app.route("/api/fresh/predict-risk", methods=["POST"])
def fresh_predict_risk():
    """
    Fresh Concrete Assessment endpoint (Image + Optional Guided Observations).
    Accepts uploaded image file or captured base64 photo; never uses hardened classifier,
    never requires mandatory questionnaires, and handles Slump Loss/Premature Setting/Spalling/Efflorescence honestly.
    """
    img_bgr = None
    original_b64 = None
    observations = {}

    if request.is_json:
        observations = (request.json or {}).get("observations") or {}
    elif request.form.get("observations"):
        try:
            observations = json.loads(request.form.get("observations"))
        except Exception:
            observations = {}

    if "image" in request.files and request.files["image"].filename:
        file = request.files["image"]
        is_valid, cv_img, pil_img, err_msg = ipp.validate_image_file(file)
        if not is_valid:
            return jsonify({"status": "error", "message": err_msg}), 400
        img_bgr = cv_img
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=85)
        original_b64 = f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"
    elif request.is_json and (request.json or {}).get("image_base64"):
        try:
            img_bgr, pil_img = ipp.decode_base64_image(request.json["image_base64"])
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=85)
            original_b64 = f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"
        except Exception as e:
            return jsonify({"status": "error", "message": f"Invalid base64 image data: {e}"}), 400
    else:
        return jsonify({"status": "error", "message": "Please upload or capture a fresh concrete image."}), 400

    try:
        res = predict_fresh_concrete_risk(img_bgr, original_b64=original_b64, observations=observations)
        if res.get("status") == "error":
            return jsonify(res), 400
        logger.info(
            "Fresh risk analysis status=%s overall_risk=%s",
            res.get("status"),
            res.get("overall_risk_level"),
        )
        return jsonify(res)
    except Exception as e:
        logger.exception("Unhandled /api/fresh/predict-risk exception")
        return jsonify({"status": "error", "message": f"Fresh concrete analysis error: {e}"}), 500


@app.route("/api/fresh/questions", methods=["GET"])
def get_fresh_questions():
    """Returns guided site-worker questions and fresh concrete model status."""
    return jsonify({
        "status": "success",
        "ai_status": fresh_predictor.status_message,
        "model_available": fresh_predictor.model_available,
        "question_groups": FRESH_CONCRETE_QUESTIONS,
        "defects": FRESH_DEFECT_KNOWLEDGE,
        "disclaimer": VISUAL_SCREENING_DISCLAIMER,
    })


@app.route("/api/fresh/extract-frames", methods=["POST"])
def extract_fresh_video_frames():
    """Extracts representative frames from an uploaded fresh concrete video (MP4, MOV, AVI)."""
    if "video" not in request.files:
        return jsonify({"status": "error", "message": "No video file uploaded."}), 400
    video_file = request.files["video"]
    if not video_file or not video_file.filename:
        return jsonify({"status": "error", "message": "Empty video file selected."}), 400
    video_bytes = video_file.read()
    result = extract_video_frames(video_bytes, filename=video_file.filename, max_frames=6)
    if result.get("status") == "error":
        return jsonify(result), 400
    return jsonify(result)


@app.route("/api/fresh/assess", methods=["POST"])
def assess_fresh_concrete():
    """
    Hybrid rule-based + visual cue assessment for Fresh Concrete.
    Accepts optional uploaded image, camera base64, or selected video frame base64
    alongside worker observations.
    """
    observations = {}
    img_bgr = None
    image_b64 = None
    selected_frame_cues = None

    if request.is_json:
        payload = request.json or {}
        observations = payload.get("observations", {})
        image_b64 = payload.get("image_base64")
        selected_frame_cues = payload.get("selected_frame_cues")
        if image_b64:
            try:
                img_bgr, _ = ipp.decode_base64_image(image_b64)
            except Exception as e:
                return jsonify({"status": "error", "message": f"Invalid image data: {e}"}), 400
    else:
        obs_raw = request.form.get("observations")
        if obs_raw:
            try:
                observations = json.loads(obs_raw)
            except Exception:
                observations = {}
        if "image" in request.files and request.files["image"].filename:
            is_valid, cv_img, pil_img, err_msg = ipp.validate_image_file(request.files["image"])
            if not is_valid:
                return jsonify({"status": "error", "message": err_msg}), 400
            img_bgr = cv_img
            buffered = io.BytesIO()
            pil_img.save(buffered, format="JPEG", quality=85)
            image_b64 = f"data:image/jpeg;base64,{base64.b64encode(buffered.getvalue()).decode('utf-8')}"

    result = evaluate_fresh_concrete(observations, img_bgr=img_bgr, selected_frame_cues=selected_frame_cues)
    result["image_base64"] = image_b64
    return jsonify(result)


def _write_history(history):
    with _HISTORY_LOCK:
        try:
            with _get_history_conn() as conn:
                conn.execute("DELETE FROM inspections")
                for item in reversed(history[:60]):
                    iid = str(item.get("inspection_id") or item.get("id") or f"INSP-{int(time.time() * 1000)}")
                    conn.execute(
                        "INSERT OR REPLACE INTO inspections (inspection_id, payload_json) VALUES (?, ?)",
                        (iid, json.dumps(item)),
                    )
                conn.commit()
        except Exception as exc:
            logger.warning("SQLite history write warning: %s", exc)
        try:
            with open(HISTORY_PATH, "w", encoding="utf-8") as f:
                json.dump(history[:60], f, indent=2)
        except Exception:
            pass


@app.route("/api/history", methods=["GET", "POST", "DELETE"])
def assessment_history():
    """Manages saved inspection & detection history with search support."""
    if request.method == "GET":
        items = _load_history()
        q = (request.args.get("q") or "").strip().lower()
        if q:
            items = [
                it for it in items
                if q in " ".join([
                    str(it.get("inspection_id", "")),
                    str(it.get("id", "")),
                    str(it.get("project_name", "")),
                    str(it.get("concrete_type", "")),
                    str(it.get("detected_defect", "")),
                    str(it.get("inspection_status", "")),
                    str(it.get("status_message", "")),
                    str(it.get("member_type", "")),
                    str(it.get("timestamp", "")),
                ]).lower()
            ]
        return jsonify({"status": "success", "history": items})

    if request.method == "DELETE":
        with _HISTORY_LOCK:
            try:
                with _get_history_conn() as conn:
                    conn.execute("DELETE FROM inspections")
                    conn.commit()
            except Exception:
                pass
            try:
                if HISTORY_PATH.is_file():
                    HISTORY_PATH.unlink()
            except Exception:
                pass
        return jsonify({"status": "success", "history": []})

    payload = request.json or {}
    now = datetime.now()
    insp_id = payload.get("inspection_id") or payload.get("id") or f"INSP-{now.strftime('%Y%m%d-%H%M%S')}-{now.strftime('%f')[:3]}"
    entry = {
        "id": insp_id,
        "inspection_id": insp_id,
        "timestamp": payload.get("timestamp") or now.strftime("%Y-%m-%d %H:%M"),
        "project_name": payload.get("project_name") or "Concrete Inspection Site",
        "concrete_type": payload.get("concrete_type") or "Hardened Concrete",
        "member_type": payload.get("member_type") or "Not specified",
        "image_ref": payload.get("image_ref") or "Uploaded/Captured Image",
        "image_thumbnail": payload.get("image_thumbnail") or None,
        "detected_defect": payload.get("detected_defect") or "Not Determined",
        "confidence_score": payload.get("confidence_score") or "N/A",
        "inspection_status": payload.get("inspection_status") or payload.get("status_message") or "",
        "assessment_method": payload.get("assessment_method") or "Visual Inspection",
        "status_message": payload.get("status_message") or "",
        "recommendations": payload.get("recommendations") or [],
        "repair_procedure": payload.get("repair_procedure") or [],
        "report_payload": payload.get("report_payload") or {},
    }
    _save_history_entry(entry)
    return jsonify({"status": "success", "entry": entry})


@app.route("/api/history/<entry_id>", methods=["DELETE"])
def delete_history_entry(entry_id):
    """Deletes an individual inspection record by inspection_id / id."""
    history = _load_history()
    new_hist = [h for h in history if str(h.get("id")) != entry_id and str(h.get("inspection_id")) != entry_id]
    _write_history(new_hist)
    return jsonify({"status": "success", "history": new_hist, "deleted": len(history) - len(new_hist)})


@app.route("/api/report/pdf", methods=["POST"])
def download_pdf_report():
    """Generates and returns a downloadable PDF assessment report."""
    payload = request.json or {}
    try:
        pdf_bytes = generate_assessment_pdf(payload)
        safe_proj = "".join(c if c.isalnum() or c in "-_" else "_" for c in (payload.get("project_name") or "concrete_report"))
        filename = f"{safe_proj[:32]}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=filename,
        )
    except Exception as e:
        return jsonify({"status": "error", "message": f"Failed to generate PDF report: {str(e)}"}), 500


@app.route("/api/metadata")
def get_metadata():
    """Returns dataset metrics, training split, and evaluation statistics."""
    return jsonify(load_app_metadata())


@app.route("/api/evaluation")
def get_evaluation():
    """Returns full model evaluation and calibration report."""
    return jsonify(load_app_metadata())


@app.route("/api/knowledge-base")
def get_knowledge_base():
    """Returns hardened and fresh concrete recommendations cleanly separated."""
    payload = dict(DEFECT_ADVISORY_CATALOG)
    payload["fresh_concrete"] = FRESH_DEFECT_KNOWLEDGE
    payload["hardened_concrete"] = DEFECT_ADVISORY_CATALOG
    payload["no_defect_info"] = NO_DEFECT_INFO
    payload["unable_to_identify_info"] = UNABLE_TO_IDENTIFY_INFO
    payload["disclaimer"] = VISUAL_SCREENING_DISCLAIMER
    return jsonify(payload)


@app.route("/api/samples")
def get_samples():
    """Returns pre-configured sample images for one-click hardened 4-class testing."""
    samples = [
        {"name": "crack_sample.jpg", "label": "Crack", "category": "Trained Defect"},
        {"name": "honeycombing_sample.jpg", "label": "Honeycombing", "category": "Trained Defect"},
        {"name": "spalling_sample.jpg", "label": "Spalling", "category": "Trained Defect"},
        {"name": "void_sample.jpg", "label": "Void", "category": "Trained Defect"},
        {"name": "nodefect_sample.jpg", "label": "Sound Concrete (No Defect)", "category": "Normal Sample"},
        {"name": "efflorescence_sample.jpg", "label": "Efflorescence (Untrained Test)", "category": "Unknown/OOD Test"},
        {"name": "invalid_sample.jpg", "label": "Unrelated Non-Concrete", "category": "Rejection Test"},
    ]
    return jsonify(samples)


def _get_local_ip():
    """Returns the best-effort LAN IPv4 address for mobile Wi-Fi access."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except Exception:
        return None
    finally:
        sock.close()


def _is_server_healthy(url="http://127.0.0.1:5000/", timeout=1.5):
    """Returns True if this Concrete Defect app responds cleanly on the target URL."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            snippet = resp.read(16384).upper()
            return b"CONCRETE DEFECT" in snippet
    except Exception:
        return False


def _can_bind_port(port=5000, host="0.0.0.0"):
    """Instant check (<1ms) whether host:port can be bound without network retries."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def _launch_browser(url="http://127.0.0.1:5000"):
    """Opens the user's browser cleanly without holding sockets or blocking Flask."""
    try:
        if os.name == "nt":
            flags = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200
            )
            subprocess.Popen(
                ["cmd", "/c", "start", "", url],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                creationflags=flags,
            )
        else:
            webbrowser.open(url, new=2)
    except Exception as e:
        logger.warning("Could not open browser automatically: %s", e)


def _open_browser_when_ready(url="http://127.0.0.1:5000"):
    """Waits until Flask is accepting HTTP requests, then opens the default browser."""
    time.sleep(0.6)
    deadline = time.time() + 15.0
    while time.time() < deadline:
        if _is_server_healthy(url + "/"):
            _launch_browser(url)
            return
        time.sleep(0.25)


if __name__ == "__main__":
    import sys
    from werkzeug.serving import BaseWSGIServer

    # Allow socket reuse across rapid Windows restarts while TIME_WAIT sockets clear
    BaseWSGIServer.allow_reuse_address = True

    requested_port = int(os.environ.get("PORT", 5000))
    port = requested_port
    local_url = f"http://127.0.0.1:{port}"
    lan_ip = _get_local_ip()
    auto_open_browser = os.environ.get("CONCRETE_NO_BROWSER") != "1"

    if not _can_bind_port(port):
        if _is_server_healthy(local_url + "/"):
            print("=" * 65, flush=True)
            print("AI ENABLED CONCRETE DEFECT DETECTION AND REPAIR ADVISOR APP", flush=True)
            print(f"Server is ALREADY running at {local_url}", flush=True)
            if lan_ip:
                print(f"Mobile Wi-Fi link: http://{lan_ip}:{port}", flush=True)
            print("=" * 65, flush=True)
            if auto_open_browser:
                _launch_browser(local_url)
            sys.exit(0)
        # Port occupied by another process: find next open port in 5001-5020
        fallback_port = None
        for candidate in range(requested_port + 1, requested_port + 21):
            if _can_bind_port(candidate):
                fallback_port = candidate
                break
        if fallback_port is None:
            print("=" * 65, flush=True)
            print(f"[ERROR] Ports {requested_port}-{requested_port + 20} are all occupied.", flush=True)
            print("=" * 65, flush=True)
            sys.exit(1)
        print(f"[INFO] Port {port} was occupied by another service; switching to available port {fallback_port}.", flush=True)
        port = fallback_port
        local_url = f"http://127.0.0.1:{port}"

    print("=" * 65)
    print("AI ENABLED CONCRETE DEFECT DETECTION AND REPAIR ADVISOR APP")
    print(f"Local Browser URL : {local_url}")
    if lan_ip:
        print(f"Mobile Wi-Fi URL  : http://{lan_ip}:{port}")
    print(f"Server listening on all interfaces (http://0.0.0.0:{port})")
    print("=" * 65)

    if auto_open_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(local_url,),
            daemon=True,
        ).start()

    try:
        try:
            from waitress import serve
            print("WSGI Server       : Waitress (HTTP/1.1 production mode)", flush=True)
            serve(app, host="0.0.0.0", port=port, threads=8, channel_timeout=120)
        except ImportError:
            app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False, threaded=True)
    except OSError as exc:
        print(f"\n[ERROR] Failed to start Flask server on port {port}: {exc}")
        sys.exit(1)
