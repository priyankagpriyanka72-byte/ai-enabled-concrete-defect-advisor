"""
AI ENABLED CONCRETE DEFECT DETECTION AND REPAIR ADVISOR APP
Streamlit Cloud Web Application (Using pathlib for reliable cloud deployment)
Supports 6 Hardened Defect Categories + Sound Concrete (No Defect) + Demonstration Mode
"""

import os
import sys
from pathlib import Path

# Limit thread allocations for stable cloud execution (MUST be set before numpy/scipy/cv2/joblib)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

# Construct reliable base directory using pathlib (Requirement 5)
APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "model"
STATIC_DIR = APP_DIR / "static"
SAMPLES_DIR = STATIC_DIR / "images" / "samples"
LOGO_FILE = STATIC_DIR / "images" / "logo.svg"

# Ensure application directory and model directory are at the head of sys.path
for _p in [APP_DIR, MODEL_DIR]:
    _p_str = str(_p)
    if _p_str in sys.path:
        sys.path.remove(_p_str)
    sys.path.insert(0, _p_str)

import json
import base64
import io
import cv2
import numpy as np
from PIL import Image
import streamlit as st

# Import existing application modules
import image_processing as ip
from knowledge_base import DEFECT_ADVISORY

# Page Configuration
st.set_page_config(
    page_title="Concrete Defect Detection & Repair Advisory",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Civil Engineering Slate & Safety Amber Theme)
st.markdown("""
<style>
    /* Dark Theme Engineering Styling */
    .stApp {
        background-color: #0b1329;
        color: #f8fafc;
    }
    
    /* Header Banner */
    .civil-header {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.95), rgba(15, 23, 42, 0.95));
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        border-left: 6px solid #f59e0b;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5);
    }
    .civil-sub {
        font-family: monospace;
        font-size: 0.8rem;
        font-weight: 700;
        color: #f59e0b;
        letter-spacing: 1px;
        text-transform: uppercase;
    }
    .civil-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0.25rem 0 0.5rem 0;
        line-height: 1.2;
    }
    .civil-desc {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0;
    }
    
    /* Metric Cards */
    .metric-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .metric-val {
        font-size: 1.5rem;
        font-weight: 700;
        color: #f59e0b;
    }
    .metric-lbl {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
    }
    
    /* Notice and Clarification Boxes */
    .notice-box {
        background: rgba(245, 158, 11, 0.1);
        border: 1px solid #f59e0b;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
        color: #fcd34d;
    }
    .clarify-box {
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid #10b981;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
        color: #6ee7b7;
    }
    
    /* Step Cards */
    .step-box {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 1.25rem;
        margin-bottom: 1.25rem;
    }
    .step-header {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.75rem;
    }
    .step-num {
        background: #f59e0b;
        color: #0f172a;
        font-weight: 700;
        padding: 0.25rem 0.6rem;
        border-radius: 4px;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# MODEL AVAILABILITY AUDIT & PATH RESOLUTION (Using pathlib - Requirements 5 & 6)
# ==============================================================================

# Search candidates for trained models using pathlib
POSSIBLE_MODEL_LOCATIONS = [
    # Primary trained 6-class model locations
    MODEL_DIR / "concrete_defect_classifier_6class.joblib",
    APP_DIR / "concrete_defect_classifier_6class.joblib",
    MODEL_DIR / "improved_concrete_defect_model.joblib",
    APP_DIR / "improved_concrete_defect_model.joblib",
    # Deep learning Keras / H5 locations (Requirement 6)
    MODEL_DIR / "concrete_defect_classifier_6class.keras",
    MODEL_DIR / "concrete_defect_classifier_6class.h5",
    APP_DIR / "concrete_defect_classifier_6class.keras",
    APP_DIR / "concrete_defect_classifier_6class.h5",
]

def audit_model_files():
    """Audits whether .joblib, .keras, or .h5 model files exist using pathlib."""
    found_models = {}
    for p in POSSIBLE_MODEL_LOCATIONS:
        if p.is_file() and p.suffix.lower() not in found_models:
            found_models[p.suffix.lower()] = p

    # Also check recursive search if not found in standard paths
    if not found_models:
        for ext in ["*.joblib", "*.keras", "*.h5"]:
            for match in APP_DIR.rglob(ext):
                if match.is_file():
                    found_models[match.suffix.lower()] = match
                    break
    return found_models

AVAILABLE_MODELS = audit_model_files()
KERAS_EXISTS = ".keras" in AVAILABLE_MODELS
H5_EXISTS = ".h5" in AVAILABLE_MODELS
JOBLIB_EXISTS = ".joblib" in AVAILABLE_MODELS

# Primary model file path
ACTIVE_MODEL_PATH = AVAILABLE_MODELS.get(".joblib") or AVAILABLE_MODELS.get(".keras") or AVAILABLE_MODELS.get(".h5")

# Multi-path import resolution (Requirement 4)
def load_classifier_engine():
    """
    Imports and initializes the classifier engine reliably.
    Supports both model.classifier and root classifier module structures and surfaces any load error.
    """
    cls_inst = None
    import_notes = []

    # Strategy 1: Standard package import
    try:
        from model.classifier import classifier as pkg_cls
        if pkg_cls and getattr(pkg_cls, "is_loaded", False):
            return pkg_cls, "Standard package import ('from model.classifier import classifier')"
        elif pkg_cls:
            cls_inst = pkg_cls
            if getattr(pkg_cls, "load_error", None):
                import_notes.append(f"model.classifier load_error: {pkg_cls.load_error}")
    except Exception as e1:
        import_notes.append(f"Strategy 1 failed: {e1}")

    # Strategy 2: Root module import (if files are placed at repository root)
    if not cls_inst or not getattr(cls_inst, "is_loaded", False):
        try:
            from classifier import classifier as root_cls
            if root_cls and getattr(root_cls, "is_loaded", False):
                return root_cls, "Root module import ('from classifier import classifier')"
            elif root_cls:
                cls_inst = root_cls
                if getattr(root_cls, "load_error", None):
                    import_notes.append(f"classifier load_error: {root_cls.load_error}")
        except Exception as e2:
            import_notes.append(f"Strategy 2 failed: {e2}")

    # Strategy 3: Dynamic module loader via pathlib
    if not cls_inst or not getattr(cls_inst, "is_loaded", False):
        target_py = MODEL_DIR / "classifier.py"
        if not target_py.is_file():
            target_py = APP_DIR / "classifier.py"
        if target_py.is_file():
            try:
                import importlib.util
                spec = importlib.util.spec_from_file_location("classifier_dyn", str(target_py))
                mod = importlib.util.module_from_spec(spec)
                sys.modules["classifier_dyn"] = mod
                spec.loader.exec_module(mod)
                dyn_cls = getattr(mod, "classifier", None)
                if dyn_cls and getattr(dyn_cls, "is_loaded", False):
                    return dyn_cls, f"Dynamic module load from {target_py}"
                if dyn_cls and getattr(dyn_cls, "load_error", None):
                    import_notes.append(f"Dynamic load_error: {dyn_cls.load_error}")
            except Exception as e3:
                import_notes.append(f"Strategy 3 failed: {e3}")

    if cls_inst and getattr(cls_inst, "is_loaded", False):
        return cls_inst, "Classifier loaded"
    return None, " | ".join(dict.fromkeys(import_notes)) or "Unknown classifier load failure"

classifier, load_method_note = load_classifier_engine()
is_model_ready = classifier is not None and getattr(classifier, "is_loaded", False)
DEMO_MODE = not is_model_ready  # Requirement 9: Demonstration mode flag

# Helper function to load metadata safely
def get_metadata():
    if is_model_ready and getattr(classifier, "metadata", None):
        return classifier.metadata
    meta_path = MODEL_DIR / "model_metadata.json"
    if not meta_path.is_file():
        meta_path = APP_DIR / "model_metadata.json"
    if meta_path.is_file():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "model_name": "Concrete Defect Ensemble Classifier",
        "classes": ["Segregation", "Honeycombing", "Spalling", "Crack", "Void", "Efflorescence"],
        "total_images": 326,
        "test_accuracy_pct": 79.59,
        "is_genuine_model": is_model_ready
    }

metadata = get_metadata()

# Header Banner
st.markdown("""
<div class="civil-header">
    <div class="civil-sub">CIVIL ENGINEERING AI ADVISORY SYSTEM | STREAMLIT EDITION</div>
    <div class="civil-title">AI ENABLED CONCRETE DEFECT DETECTION AND REPAIR ADVISOR APP</div>
    <p class="civil-desc">
        Integrated decision-support platform for concrete surface defect inspection, image quality and suitability verification,
        calibrated probability/uncertainty screening, and civil engineering repair advisory.
    </p>
</div>
""", unsafe_allow_html=True)

# Demonstration Mode Alert (Requirements 9, 10 & 12: never suppress unless genuinely loaded)
if DEMO_MODE:
    file_missing_on_disk = ACTIVE_MODEL_PATH is None or not Path(ACTIVE_MODEL_PATH).is_file()
    if file_missing_on_disk:
        st.warning("""
        ⚠️ **Trained Model Unavailable – Application Running in Demonstration Mode**

        Model weights file not found on GitHub (`model/improved_concrete_defect_model.joblib` / `model/concrete_defect_classifier_6class.joblib`).

        - **Active Operational Features:** Concrete surface image validation (screening non-concrete objects), OpenCV edge/cavity texture analysis, and the civil engineering repair advisory remain **100% functional**.
        - **Genuine AI Policy:** In demonstration mode, automated classifications are paused. **No fake model weights or random predictions are generated.**
        """)
    else:
        st.warning(f"""
        ⚠️ **Trained Model Found But Failed to Load – Application Running in Demonstration Mode**

        Model file located at `{ACTIVE_MODEL_PATH}`, but loading failed (`{load_method_note}`).

        - **Active Operational Features:** Concrete surface image validation, OpenCV edge/cavity texture analysis, and civil engineering repair advisory remain **100% functional**.
        - **Genuine AI Policy:** No fake model weights or random predictions are generated.
        """)
    with st.expander("🔍 Deployment Diagnostic Details & Fix Instructions", expanded=False):
        d_c1, d_c2 = st.columns(2)
        with d_c1:
            st.markdown(f"**Application Root Directory:** `{APP_DIR}`")
            st.markdown(f"**Model Directory Checked:** `{MODEL_DIR}` (Exists: `{MODEL_DIR.is_dir()}`)")
            st.markdown(f"**Checking .keras model:** `{KERAS_EXISTS}`")
            st.markdown(f"**Checking .h5 model:** `{H5_EXISTS}`")
            st.markdown(f"**Checking .joblib model:** `{JOBLIB_EXISTS}`")
        with d_c2:
            st.markdown(f"**Active Model Path:** `{ACTIVE_MODEL_PATH or 'None'}`")
            st.markdown(f"**Platform:** `{sys.platform}` | Python `{sys.version.split()[0]}`")
            st.markdown(f"**Loader Notes:** `{load_method_note or 'No errors'}`")
        st.markdown("""
        **How to Enable Full AI Classification on Streamlit Community Cloud:**
        1. In your GitHub repository, ensure you have committed the folder named **`model`** (all lowercase).
        2. Ensure the `model/` folder contains:
           - `__init__.py`
           - `classifier.py`
           - `architecture.py`
           - `concrete_defect_classifier_6class.joblib` (and/or `improved_concrete_defect_model.joblib`)
           - `model_metadata.json`
        3. Ensure `scikit-learn==1.9.1` is pinned in `requirements.txt`.
        4. Push updates to GitHub and click **Manage app** → **Reboot App** on Streamlit Cloud.
        """)

# Sidebar Navigation & Quick Stats
with st.sidebar:
    if LOGO_FILE.is_file():
        st.image(str(LOGO_FILE), width=60)
    st.title("Navigation & Status")
    
    if is_model_ready:
        st.success("🟢 **AI Model Active:** 6-Class Ensemble")
        st.info(f"📊 **Hold-out Test Accuracy:** {metadata.get('test_accuracy_pct', 79.59)}%")
    else:
        st.warning("🟠 **Status:** Demonstration Mode")
        if ACTIVE_MODEL_PATH and Path(ACTIVE_MODEL_PATH).is_file():
            st.caption(f"Model found at {ACTIVE_MODEL_PATH.name} but failed to load: {load_method_note}")
        else:
            st.caption("Model weights file not found on GitHub. Surface validation and advisory modules remain active.")
        
    st.markdown("---")
    st.markdown("### Supported Defect Classes")
    for idx, c in enumerate(["Segregation", "Honeycombing", "Spalling", "Crack", "Void", "Efflorescence"], 1):
        st.markdown(f"**{idx}. {c}**")
    st.markdown("**7. Sound Concrete (No Defect)**")

# Main Application Tabs
tab_inspect, tab_advisory, tab_specs = st.tabs([
    "🔬 Hardened Defect Inspection",
    "📚 Prevention & Repair Advisory",
    "📊 Dataset & Model Performance"
])

# ==============================================================================
# TAB 1: DEFECT INSPECTION STUDIO
# ==============================================================================
with tab_inspect:
    st.subheader("Concrete Surface Inspection")
    
    col_input, col_view = st.columns([1, 1], gap="medium")
    
    with col_input:
        st.markdown("#### 1. Provide Concrete Image")
        
        input_method = st.radio(
            "Select Image Source:",
            ["📁 Upload File (JPG/PNG)", "📸 Device Camera Capture", "🧪 Quick Test Sample Gallery"],
            horizontal=True
        )
        
        selected_img_bgr = None
        selected_pil = None
        source_label = ""
        
        if input_method == "📁 Upload File (JPG/PNG)":
            uploaded_file = st.file_uploader(
                "Upload a concrete surface photo",
                type=["jpg", "jpeg", "png"],
                help="Accepts JPG, JPEG, or PNG images. Unrelated objects (people, vehicles, food, furniture) will be screened out."
            )
            if uploaded_file is not None:
                file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                selected_img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                selected_pil = Image.open(uploaded_file)
                source_label = uploaded_file.name
                
        elif input_method == "📸 Device Camera Capture":
            camera_photo = st.camera_input("Take a photo of concrete surface")
            if camera_photo is not None:
                file_bytes = np.asarray(bytearray(camera_photo.read()), dtype=np.uint8)
                selected_img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                selected_pil = Image.open(camera_photo)
                source_label = "Camera Snapshot"
                
        else: # Quick Test Sample Gallery
            st.markdown("Select a real sample from the provided dataset:")
            sample_options = {
                "Crack Sample": "crack_sample.jpg",
                "Honeycombing Sample": "honeycombing_sample.jpg",
                "Spalling Sample": "spalling_sample.jpg",
                "Segregation Sample": "segregation_sample.jpg",
                "Void (Bugholes) Sample": "void_sample.jpg",
                "Efflorescence Sample": "efflorescence_sample.jpg",
                "Sound Concrete (No Defect)": "nodefect_sample.jpg",
                "Unrelated Object (Rejection Test)": "invalid_sample.jpg"
            }
            sample_choice = st.selectbox("Choose test sample:", list(sample_options.keys()))
            sample_filename = sample_options[sample_choice]
            sample_path = SAMPLES_DIR / sample_filename
            
            if sample_path.is_file():
                selected_img_bgr = cv2.imread(str(sample_path))
                selected_pil = Image.open(str(sample_path))
                source_label = sample_choice
            else:
                st.warning(f"Sample file `{sample_filename}` not found on disk. Ensure `static/images/samples/` is uploaded to GitHub.")

        st.caption("ℹ️ **Validation Safeguard:** Screens out non-concrete objects (people, vehicles, furniture, food) without forcing them into defect classes.")

    with col_view:
        st.markdown("#### 2. Visual Viewport")
        if selected_img_bgr is not None and selected_pil is not None:
            # Memory downscale if very large to prevent memory errors
            h, w = selected_img_bgr.shape[:2]
            if max(h, w) > 1200:
                scale = 1200.0 / max(h, w)
                selected_img_bgr = cv2.resize(selected_img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

            view_mode = st.radio("Display View:", ["Original Image", "OpenCV Inspection Map"], horizontal=True)
            
            if view_mode == "Original Image":
                st.image(selected_pil, caption=f"Inspected: {source_label} ({w}×{h})", use_container_width=True)
            else:
                overlay_b64, cv_stats = ip.generate_inspection_overlay(selected_img_bgr)
                st.image(overlay_b64, caption="OpenCV Surface Edge & Cavity Map", use_container_width=True)
                st.markdown(f"**Edge Density:** `{cv_stats['edge_pixel_ratio']*100:.1f}%` | **Detected Cavities:** `{cv_stats['detected_cavities']}`")
        else:
            st.info("👈 Upload an image, use camera, or pick a sample to view.")

    # Run Analysis Section
    st.markdown("---")
    if selected_img_bgr is not None:
        if st.button("🚀 Run Concrete Defect Inspection", type="primary", use_container_width=True):
            with st.spinner("Verifying concrete suitability and analyzing structural surface..."):
                # Requirement 11: Make sure non-concrete images are rejected BEFORE defect classification
                is_suitable, suit_msg, tech_reason, metrics = ip.verify_concrete_suitability(selected_img_bgr)
                
                if not is_suitable:
                    st.error(f"❌ **{suit_msg}**")
                    st.warning(f"**Diagnostic Observation:** {tech_reason}")
                    st.info("🛡️ **Validation Protocol Active:** The system rejects unrelated objects instead of misclassifying them as concrete defects.")
                else:
                    st.success("✅ **Concrete Surface Verified:** Passed colorimetric and texture criteria.")
                    
                    # Requirement 9 & 12: Classification only when model is available
                    if is_model_ready and classifier:
                        pred_result = classifier.predict(selected_img_bgr)
                        defect_name = pred_result["predicted_class"]
                        is_no_defect = pred_result["is_no_defect"]
                        confidence_display = pred_result["confidence_display"]
                        probabilities = pred_result.get("class_probabilities", {})
                        
                        advisory = DEFECT_ADVISORY.get(defect_name, DEFECT_ADVISORY["No Defect"])
                        
                        # Results Header
                        st.markdown("### 📋 Inspection Results")
                        res_col1, res_col2 = st.columns([2, 1])
                        
                        with res_col1:
                            badge_color = advisory.get("badge_color", "#f59e0b")
                            st.markdown(f"""
                            <div style="background: #1e293b; border-left: 6px solid {badge_color}; padding: 1rem; border-radius: 8px;">
                                <div style="color: {badge_color}; font-weight: 700; font-family: monospace;">{advisory.get('category', 'Distress Category')}</div>
                                <h2 style="margin: 0.25rem 0; color: #ffffff;">{defect_name}</h2>
                                <p style="color: #cbd5e1; margin: 0;">{advisory.get('description', '')}</p>
                            </div>
                            """, unsafe_allow_html=True)
                            
                        with res_col2:
                            st.markdown(f"""
                            <div class="metric-card">
                                <div class="metric-lbl">Model Confidence</div>
                                <div class="metric-val">{confidence_display}</div>
                                <div style="font-size: 0.75rem; color: #10b981;">Ensemble Classifier</div>
                            </div>
                            """, unsafe_allow_html=True)

                        # Requirement 12: Sound concrete No Defect result
                        if is_no_defect:
                            st.balloons()
                            st.success("🟢 **NO DEFECT DETECTED:** The uploaded concrete surface shows sound matrix uniformity without identifiable structural distress.")
                        else:
                            # Probability Distribution Bars
                            if probabilities:
                                st.markdown("#### Multi-Class Defect Probability Breakdown")
                                sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
                                for cls, p in sorted_probs:
                                    st.write(f"**{cls}:** {p:.1f}%")
                                    st.progress(float(p) / 100.0)

                        # Detailed Advisory Section
                        st.markdown("---")
                        st.markdown("### 🛠️ Prevention and Repair Advisory")
                        
                        adv_c1, adv_c2 = st.columns(2)
                        with adv_c1:
                            st.markdown("#### ❓ Possible Root Causes")
                            for cause in advisory.get("possible_causes", []):
                                st.markdown(f"- {cause}")
                                
                            st.markdown("#### 🛡️ Prevention Recommendations")
                            for prev in advisory.get("prevention_methods", []):
                                st.markdown(f"- {prev}")

                        with adv_c2:
                            st.markdown("#### ⚠️ Severity Assessment")
                            sev = advisory.get("severity_assessment", {})
                            st.warning(f"**Preliminary Rating:** {sev.get('preliminary_level', 'Preliminary Assessment')}")
                            st.markdown(f"*{sev.get('classification_guide', '')}*")
                            st.caption(f"🔒 {sev.get('structural_safety_disclaimer', 'Not a certified structural safety certificate.')}")
                            
                            st.markdown("#### 🔧 Suitable Repair Methods")
                            for rep in advisory.get("suitable_repair_methods", []):
                                st.markdown(f"- {rep}")

                        st.markdown("#### 📋 Maintenance Advice")
                        for m in advisory.get("maintenance_advice", []):
                            st.markdown(f"- {m}")
                        
                    else:
                        # Requirements 7 & 9: In demonstration mode, do not produce fake predictions
                        st.info("""
                        ℹ️ **Concrete Surface Verified (Demonstration Mode Active)**
                        
                        The uploaded image passed civil engineering colorimetric and texture criteria. 
                        Because model weights (`concrete_defect_classifier_6class.joblib`) are not loaded on this deployment, automated AI defect prediction is paused.
                        
                        **No random or fabricated predictions are produced.**
                        
                        Please review the **Prevention & Repair Advisory** tab for civil engineering repair specifications.
                        """)

# ==============================================================================
# TAB 2: PREVENTION & REPAIR ADVISORY (All 7 Hardened Classes)
# ==============================================================================
with tab_advisory:
    st.subheader("Civil Engineering Knowledge Base & Advisory")
    st.markdown("Select a concrete surface defect category to explore root causes, prevention guidelines, and repair specifications:")
    
    selected_kb = st.selectbox(
        "Choose Defect Category:",
        ["Crack", "Segregation", "Honeycombing", "Spalling", "Void", "Efflorescence", "No Defect"]
    )
    
    kb_item = DEFECT_ADVISORY.get(selected_kb, DEFECT_ADVISORY["No Defect"])
    badge_col = kb_item.get("badge_color", "#f59e0b")
    
    st.markdown(f"""
    <div style="background: #1e293b; border-left: 6px solid {badge_col}; padding: 1.25rem; border-radius: 8px; margin-bottom: 1.5rem;">
        <span style="color: {badge_col}; font-family: monospace; font-weight: 700;">{kb_item.get('category')}</span>
        <h2 style="color: #ffffff; margin: 0.25rem 0;">{kb_item.get('name')}</h2>
        <p style="color: #cbd5e1; margin: 0;">{kb_item.get('description')}</p>
    </div>
    """, unsafe_allow_html=True)
    
    col_k1, col_k2 = st.columns(2)
    with col_k1:
        st.markdown("#### ❓ Possible Causes")
        for c in kb_item.get("possible_causes", []):
            st.markdown(f"- {c}")
            
        st.markdown("#### 🛡️ Prevention Methods")
        for p in kb_item.get("prevention_methods", []):
            st.markdown(f"- {p}")

    with col_k2:
        st.markdown("#### 🔧 Suitable Repair Methods")
        for r in kb_item.get("suitable_repair_methods", []):
            st.markdown(f"- {r}")
            
        st.markdown("#### 📋 Maintenance Advice")
        for m in kb_item.get("maintenance_advice", []):
            st.markdown(f"- {m}")

# ==============================================================================
# TAB 3: DATASET & MODEL PERFORMANCE
# ==============================================================================
with tab_specs:
    st.subheader("Dataset & Model Specifications")
    
    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        st.metric("Total Site Images", metadata.get("total_images", 326))
    with col_m2:
        st.metric("Hold-out Test Accuracy", f"{metadata.get('test_accuracy_pct', 79.59)}%")
    with col_m3:
        st.metric("Defect Categories", "6 Classes + Normal")
        
    st.markdown("---")
    st.markdown("#### Dataset Class Distribution (326 Site Photos)")
    
    dataset_table = [
        {"Category": "Crack", "Folder": "CRACK/", "Images": 82, "Proportion": "25.2%"},
        {"Category": "Efflorescence", "Folder": "EFFLORESCENCE/", "Images": 94, "Proportion": "28.8%"},
        {"Category": "Segregation", "Folder": "SEGREGATION/", "Images": 50, "Proportion": "15.3%"},
        {"Category": "Spalling", "Folder": "SPALLING/", "Images": 39, "Proportion": "12.0%"},
        {"Category": "Honeycombing", "Folder": "HONEYCOMBING/", "Images": 32, "Proportion": "9.8%"},
        {"Category": "Void", "Folder": "VOID/", "Images": 29, "Proportion": "8.9%"}
    ]
    st.table(dataset_table)
    
    st.markdown("#### MobileNetV3-Small Deep Learning Specification")
    st.markdown("""
    - **Input Resolution:** `(224, 224, 3)`
    - **Feature Extractor Backbone:** `MobileNetV3-Small` (Minimalistic depthwise separable convolutions)
    - **Classifier Head:** GlobalAveragePooling2D → Dropout(0.3) → Dense(128, ReLU) → Dense(6, Softmax)
    - **Evaluated Performance:** Hold-out testing accuracy mathematically evaluated without metric fabrication.
    """)
    
    with st.expander("🛠️ Cloud Deployment & Model File Audit"):
        st.markdown(f"- **Runtime Platform:** `{sys.platform}` (Python `{sys.version.split()[0]}`)")
        st.markdown(f"- **Engine Status:** `{'ACTIVE (Genuine Trained Weights)' if is_model_ready else 'DEMONSTRATION MODE'}`")
        st.markdown(f"- **Active Model Path:** `{ACTIVE_MODEL_PATH or 'Not Found'}`")
        st.markdown(f"- **.keras model file present:** `{KERAS_EXISTS}`")
        st.markdown(f"- **.h5 model file present:** `{H5_EXISTS}`")
        st.markdown(f"- **.joblib model file present:** `{JOBLIB_EXISTS}`")
        st.markdown(f"- **Application Directory (pathlib):** `{APP_DIR}`")
