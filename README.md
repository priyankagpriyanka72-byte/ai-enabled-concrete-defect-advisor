# AI ENABLED CONCRETE DEFECT DETECTION AND REPAIR ADVISOR APP

A responsive full-stack civil-engineering decision-support web application built with **Python Flask**, **Waitress / Gunicorn**, **ONNX MobileNetV3-Small**, and **OpenCV**, supporting **Hardened Concrete AI Defect Detection**, **Fresh Concrete Visual & Guided Risk Assessment**, **Defect-Specific Prevention & Repair Advisory**, **Assessment History**, and **Downloadable A4 PDF Inspection Reports**.

## Live Demo Link

- **Temporary Public HTTPS Tunnel:** [https://exceptions-world-classifieds-beast.trycloudflare.com/](https://exceptions-world-classifieds-beast.trycloudflare.com/)
  *(Note: Quick-tunnel URLs remain active only while the host PC and local server process stay powered on. See [Permanent Cloud Deployment](#permanent-cloud-deployment-247) below for always-on hosting.)*

---

## Key Features & Modules

### 1. Hardened Concrete AI Defect Detection
- **Trained Hardened Defect Classes:** `Crack`, `Honeycombing`, `Spalling`, and `Voids` (via `model/hardened_mobilenetv3_4class_model.joblib` + `model/mobilenetv3_small_100.onnx` 7-crop rotation-invariant ensemble + V3 morphology features).
- **Screening & Confidence Calibration:**
  - `image_quality.py`: Rejects blurry, severely under/overexposed, low-contrast, or low-resolution uploads.
  - `image_preprocessing.py`: Validates concrete surface texture (supports textured/painted concrete curbs while screening out non-concrete photos).
  - `uncertainty_detection.py`: Rejects uncertain or out-of-scope conditions (such as `Efflorescence` or `Segregation`) with `"Unable to identify the defect confidently. Please upload a clearer image."` rather than forcing an inaccurate prediction.
  - **Sound Concrete Note:** `No Defect` screening relies on surface uniformity analysis (`check_sound_concrete`) because no labelled healthy-concrete image folder was present in the training dataset.
- **UI & Sequential 1–12 Results Layout:** Collapsible hamburger navigation (`☰`, collapsed by default and auto-closing on selection), pre-detection image preview, gallery upload, live camera capture, auto-scroll, and expandable `<details>` sections rendered strictly below the image for each defect independently.

### 2. Fresh Concrete Assessment (Separate Module)
- Covers `Segregation`, `Bleeding`, `Plastic Shrinkage Cracking`, `Plastic Settlement Cracking`, `Slump Loss`, and `Premature Setting`.
- Supports image upload, live camera capture, and video upload (`MP4`, `MOV`, `AVI`) with OpenCV frame extraction (`/api/fresh/extract-frames`).
- Combines image cues with guided field observations (`"Not sure"` allowed) and never uses the hardened concrete classifier to diagnose fresh concrete.

### 3. Defect-Specific Prevention, Repair Advisory & PDF Reports
- `defect_advisory.py` & `data/defect_database.json`: Isolated defect records providing Causes, Prevention Methods, Corrective Measures, Repair Recommendations, Actionable Repair Advisor options, Materials & Equipment, Step-by-Step Repair Procedures, Safety Precautions, and qualified engineer disclaimers.
- `report_generator.py`: Generates multi-page A4 engineering PDF inspection reports (`/api/report/pdf`).

---

## Model Evaluation Summary (`model/hardened_4class_model_metadata.json`)

Evaluated on **181 unique cleaned dataset images** grouped across **44 scene clusters** (`Crack`, `Honeycombing`, `Spalling`, `Voids`):
- **5-Fold Scene-Cluster Group OOF:** Accuracy `84.53%`, Macro F1 `83.70%`
  - Per-class OOF F1: `Crack 0.89`, `Honeycombing 0.73`, `Spalling 0.76`, `Voids 0.97`
- **Hold-Out Test Split (`37` images):** Accuracy `81.08%`, Macro F1 `75.34%`, Reliable Accuracy `78.12%` (`86.5%` coverage)
  - Per-class Hold-Out F1: `Crack 0.92`, `Honeycombing 0.57`, `Spalling 0.60`, `Voids 0.92`
- **Unsupported Condition Gate (`Efflorescence` / `Segregation`):** `23/23` (`100.0%`) rejected outside supported classes.

---

## Running Locally

```bash
pip install -r requirements.txt
python -u app.py
```

Open `http://127.0.0.1:5000` (or click `START_APP.bat` on Windows).

---

## Permanent Cloud Deployment (24/7)

Deployment configuration files are included (`render.yaml`, `Procfile`, `Dockerfile`, `requirements.txt`):
- **Render Web Service:** Connect this GitHub repository in Render as a **Blueprint** (`render.yaml`) or Web Service with:
  - **Build Command:** `pip install -r requirements.txt`
  - **Start Command:** `gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120 app:app`
- **Docker:** Build and run directly with `Dockerfile` on Railway, Fly.io, or Cloud Run.
