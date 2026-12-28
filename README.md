# AI ENABLED CONCRETE DEFECT DETECTION AND REPAIR ADVISOR APP

A responsive full-stack civil-engineering PWA and web application built with **Python Flask**, **Gunicorn / Waitress**, **ONNX MobileNetV3-Small**, and **OpenCV**, supporting **Hardened Concrete AI Defect Detection**, **Fresh Concrete Visual & Guided Risk Assessment**, **Defect-Specific Prevention & Repair Advisory**, **Persistent Detection History**, and **Downloadable A4 PDF Inspection Reports**.

- **GitHub Repository:** [https://github.com/priyankagpriyanka72-byte/ai-enabled-concrete-defect-advisor](https://github.com/priyankagpriyanka72-byte/ai-enabled-concrete-defect-advisor)

---

## Key Features & Modules

### 1. Hardened Concrete AI Defect Detection
- **Trained Hardened Defect Classes:** `Crack`, `Honeycombing`, `Spalling`, and `Voids` via lightweight `model/hardened_mobilenetv3_4class_model.joblib` + `model/mobilenetv3_small_100.onnx` (7-crop rotation-invariant ensemble + V3 morphology features).
- **Screening & Confidence Calibration:**
  - `image_quality.py`: Rejects blurry, severely under/overexposed, low-contrast, or low-resolution uploads.
  - `image_preprocessing.py`: Validates concrete surface texture (supports textured/painted concrete curbs while screening out non-concrete photos).
  - `uncertainty_detection.py`: Rejects uncertain or out-of-scope conditions (such as `Efflorescence` or `Segregation`) with `"Unable to identify the defect confidently. Please upload a clearer image."` rather than forcing an inaccurate prediction.
  - **Sound Concrete Note:** `No Defect` screening relies on surface uniformity analysis (`check_sound_concrete`) because no labelled healthy-concrete image folder was present in the training dataset.
- **UI & Sequential 1–12 Results Layout:** Collapsible hamburger navigation (`☰`, collapsed by default and auto-closing on selection), pre-detection image preview, gallery upload, live camera capture, auto-scroll, and expandable `<details>` sections rendered strictly below the image.

### 2. Fresh Concrete Assessment (Separate Module)
- Covers `Segregation`, `Bleeding`, `Plastic Shrinkage Cracking`, `Plastic Settlement Cracking`, `Slump Loss`, and `Premature Setting`.
- Supports image upload, live camera capture, and video upload (`MP4`, `MOV`, `AVI`) with OpenCV frame extraction (`/api/fresh/extract-frames`).

### 3. Installable Mobile PWA (Android & iPhone)
- Root-scoped Service Worker served at `/sw.js` with `Service-Worker-Allowed: /`.
- Web App Manifest at `/manifest.json` (`display: standalone`, `192x192` & `512x512` `any` + `maskable` icons).
- iOS Safari Home-Screen standalone meta tags (`apple-mobile-web-app-capable`, `viewport-fit=cover`, `apple-touch-icon`).

### 4. Persistent Inspection History & PDF Reports
- **Server Persistence:** SQLite storage (`assessment_history.db`, auto-detecting Render Persistent Disk mount `/var/data` or `PERSISTENT_DATA_DIR`).
- **Device Persistence:** Client-side `localStorage` backup synchronized with `/api/history`, preserving saved inspections across mobile sessions even on free-tier server restarts.
- **A4 PDF Export:** Downloadable inspection reports via `/api/report/pdf` (`report_generator.py`).

---

## Model Evaluation & Memory Profile (`model/hardened_4class_model_metadata.json`)

- **5-Fold Scene-Cluster Group OOF (`181` images, `44` scene clusters):** Accuracy `84.53%`, Macro F1 `83.70%` (`Crack 0.89`, `Honeycombing 0.73`, `Spalling 0.76`, `Voids 0.97`).
- **Hold-Out Split (`37` images):** Accuracy `81.08%`, Macro F1 `75.34%` (`Crack 0.92`, `Honeycombing 0.57`, `Spalling 0.60`, `Voids 0.92`).
- **Unsupported Condition Gate (`Efflorescence` / `Segregation`):** `23/23` (`100.0%`) rejected outside supported classes.
- **Memory Footprint (Single Worker, ONNX Runtime):** ~`205 MB` RSS loaded, ~`252 MB` steady / `286 MB` peak single-request RSS. Render Blueprint uses `--workers 1 --threads 2 --max-requests 200 --preload` + `MALLOC_ARENA_MAX=2` to fit within 512 MB instances.

---

## Render Cloud Deployment

1. Open [Render Blueprint Deploy](https://render.com/deploy?repo=https://github.com/priyankagpriyanka72-byte/ai-enabled-concrete-defect-advisor) (or create a **Web Service** on Render connected to `priyankagpriyanka72-byte/ai-enabled-concrete-defect-advisor`).
2. `render.yaml` pre-configures:
   - **Build Command:** `pip install --upgrade pip && pip install -r requirements.txt`
   - **Start Command:** `gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 2 --max-requests 200 --max-requests-jitter 20 --timeout 120 --preload app:app`
   - **Health Check:** `/healthz`
   - **Default Plan:** `free` (`$0/mo`, 512 MB RAM, sleeps after 15 min idle, ephemeral server disk — client `localStorage` retains device history).
3. **Optional Paid Upgrades (only if approved):**
   - For always-on uptime + server-side Persistent Disk (`/var/data`), select **Starter (`$7/mo`, 512 MB RAM)** + Persistent Disk (`$0.25/GB/mo`) or **Standard (`$25/mo`, 2 GB RAM)**.

---

## Running Locally

```bash
pip install -r requirements.txt
python -u app.py
```

Open `http://127.0.0.1:5000` (or run `START_APP.bat` on Windows). Streamlit UI dependencies are optional via `pip install -r requirements-streamlit.txt`.
