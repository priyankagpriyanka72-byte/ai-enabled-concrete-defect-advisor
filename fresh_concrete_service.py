"""
AI-ENABLED CONCRETE DEFECT DETECTION, PREVENTION AND REPAIR ADVISORY APP
Fresh Concrete Defect Assessment & Video Frame Extraction Service (fresh_concrete_service.py)

Completely separate from Hardened Concrete Detection.
Supports 6 Fresh Concrete Defects:
1. Segregation
2. Bleeding
3. Plastic Shrinkage Cracking
4. Plastic Settlement Cracking
5. Slump Loss
6. Premature Setting

Provides:
- Video validation (MP4, MOV, AVI) and representative frame extraction via OpenCV
- Site-worker-friendly guided questionnaire with "Yes" / "No" / "Not sure" + field inputs
- Engineering rule-based assessment separating confirmed observations from possible causes
- Stage-appropriate fresh concrete corrective measures (NO hardened repairs, NO unauthorized water/chemical addition)
"""

import base64
import io
import os
import tempfile
import cv2
import numpy as np
from PIL import Image

from fresh_concrete_predictor import fresh_predictor, FRESH_FUTURE_DEFECTS
import image_quality as iq
import image_preprocessing as ipp

ALLOWED_VIDEO_EXTENSIONS = {"mp4", "mov", "avi"}
MAX_VIDEO_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB

DISCLAIMER_TEXT = (
    "This application provides preliminary assessment and recommendations. "
    "Final acceptance and repair decisions must be made by a qualified civil engineer."
)

# Worker-friendly guided assessment questions organized by defect
FRESH_CONCRETE_QUESTIONS = [
    {
        "group": "Segregation",
        "title": "1. Mix Uniformity & Segregation Checks",
        "questions": [
            {"id": "seg_coarse_sep", "label": "Are coarse aggregates (stones) visibly separating from the paste?", "type": "choice", "options": ["Not sure", "Yes", "No"]},
            {"id": "seg_mortar_sep", "label": "Is cement mortar/slurry separating or flowing away from stones?", "type": "choice", "options": ["Not sure", "Yes", "No"]},
            {"id": "seg_excess_water", "label": "Does the fresh concrete look overly watery or runny?", "type": "choice", "options": ["Not sure", "Yes", "No"]},
            {"id": "seg_excess_vibration", "label": "Was the mix vibrated excessively or dragged sideways with a vibrator?", "type": "choice", "options": ["Not sure", "Yes", "No"]},
            {"id": "seg_improper_handling", "label": "Was concrete dropped from a high height (>1.5 m) or mishandled during discharge?", "type": "choice", "options": ["Not sure", "Yes", "No"]},
            {"id": "wc_ratio", "label": "Water-cement (w/c) ratio, if known (e.g., 0.50)", "type": "text", "placeholder": "e.g., 0.45 or Not sure"},
        ],
    },
    {
        "group": "Bleeding",
        "title": "2. Surface Water & Bleeding Checks",
        "questions": [
            {"id": "bleed_water_surface", "label": "Is water appearing on the top surface of the fresh concrete?", "type": "choice", "options": ["Not sure", "Yes", "No"]},
            {"id": "bleed_water_pooling", "label": "Is water accumulating or puddling on the surface?", "type": "choice", "options": ["Not sure", "Yes", "No"]},
            {"id": "bleed_excess_water", "label": "Was excess water used in the mix or added at site?", "type": "choice", "options": ["Not sure", "Yes", "No"]},
            {"id": "time_since_placement_min", "label": "Time since concrete placement (minutes)", "type": "number", "placeholder": "e.g., 30"},
        ],
    },
    {
        "group": "Plastic Shrinkage Cracking",
        "title": "3. Weather & Plastic Shrinkage Cracking Checks",
        "questions": [
            {"id": "pshrink_surface_cracks", "label": "Are shallow surface cracks appearing before concrete has hardened?", "type": "choice", "options": ["Not sure", "Yes", "No"]},
            {"id": "pshrink_high_temp", "label": "Is the weather or concrete temperature hot?", "type": "choice", "options": ["Not sure", "Yes", "No"]},
            {"id": "pshrink_strong_wind", "label": "Is strong wind or dry air blowing across the fresh concrete surface?", "type": "choice", "options": ["Not sure", "Yes", "No"]},
            {"id": "pshrink_rapid_evap", "label": "Is surface moisture evaporating rapidly (surface turning dull/dry quickly)?", "type": "choice", "options": ["Not sure", "Yes", "No"]},
        ],
    },
    {
        "group": "Plastic Settlement Cracking",
        "title": "4. Rebar & Plastic Settlement Cracking Checks",
        "questions": [
            {"id": "psett_cracks_above_rebar", "label": "Are cracks forming directly above steel reinforcement bars?", "type": "choice", "options": ["Not sure", "Yes", "No"]},
            {"id": "psett_settlement", "label": "Has the fresh concrete visibly settled/sunk around rebar or formwork?", "type": "choice", "options": ["Not sure", "Yes", "No"]},
            {"id": "psett_crack_pattern", "label": "Observed crack location / pattern", "type": "choice", "options": ["Not sure", "Aligned directly over rebar", "At slab/beam depth change", "Random / map-like pattern", "No cracks observed"]},
        ],
    },
    {
        "group": "Slump Loss",
        "title": "5. Workability & Slump Loss Checks",
        "questions": [
            {"id": "initial_slump_mm", "label": "Initial slump at batching/delivery (mm), if measured", "type": "number", "placeholder": "e.g., 120"},
            {"id": "current_slump_mm", "label": "Current slump at placement (mm), if measured", "type": "number", "placeholder": "e.g., 55"},
            {"id": "time_elapsed_min", "label": "Time elapsed since batching/mixing (minutes)", "type": "number", "placeholder": "e.g., 75"},
            {"id": "ambient_temp_c", "label": "Concrete / ambient temperature (°C), if known", "type": "number", "placeholder": "e.g., 34"},
            {"id": "slump_stiffening_fast", "label": "Has workability dropped noticeably during waiting or placement?", "type": "choice", "options": ["Not sure", "Yes", "No"]},
        ],
    },
    {
        "group": "Premature Setting",
        "title": "6. Stiffening & Premature Setting Checks",
        "questions": [
            {"id": "mixing_time_min", "label": "Mixing duration (minutes), if known", "type": "number", "placeholder": "e.g., 5"},
            {"id": "premature_rapid_stiffening", "label": "Did the mix stiffen abruptly/rapidly (false or flash set) with heat or lumpiness?", "type": "choice", "options": ["Not sure", "Yes", "No"]},
            {"id": "premature_unplaceable", "label": "Is the mix refusing to consolidate even under vibration?", "type": "choice", "options": ["Not sure", "Yes", "No"]},
            {"id": "admixture_details", "label": "Admixture details (type/dosage), if known", "type": "text", "placeholder": "e.g., Retarder / Superplasticizer / Not sure"},
        ],
    },
]

FRESH_DEFECT_KNOWLEDGE = {
    "Segregation": {
        "defect_name": "Segregation (Fresh Concrete)",
        "defect_description": (
            "Separation of coarse aggregate particles from cement-sand mortar paste in fresh concrete, "
            "resulting in stony pockets in one area and watery slurry elsewhere."
        ),
        "possible_causes": [
            "Dropping concrete from excessive free-fall heights without tremie pipes or chutes",
            "Over-vibration or using a poker vibrator to push concrete horizontally",
            "Excessive mix water or poorly graded aggregates lacking cohesive fines",
            "Rough haulage or improper discharge from transit mixer/bucket",
        ],
        "typical_symptoms": [
            "Coarse stones clustered separately from mortar paste",
            "Watery cement slurry running out at edges or formwork corners",
        ],
        "prevention_methods": [
            "Limit concrete free-fall height to safe drop limits using tremie pipes/down-chutes",
            "Never drag concrete laterally with internal vibrators; place near final position",
            "Verify cohesive mix gradation and approved superplasticizer dosage at batching plant",
        ],
        "corrective_measures": [
            "Halt further placement of visibly segregated concrete immediately",
            "If segregation occurred only locally during discharge and concrete is still fresh/workable, gently remix within approved placement window if permitted by site engineer",
            "Reject severely segregated or water-washed batches that cannot be restored to uniform cohesion",
            "DO NOT add extra cement, water, or chemicals arbitrarily without an approved mix design and civil engineer approval",
        ],
        "safety_precautions": [
            "Wear PPE (gloves, safety boots, eye protection) when handling wet alkaline cement paste",
            "Ensure stable footing and secure scaffolding around vibrating equipment",
        ],
        "required_further_inspection": [
            "Inspect formwork tightness and discharge chute height before resuming pour",
            "Check hardened zones later for honeycombing or weak planes after form stripping",
        ],
        "engineering_references": [
            "Standard fresh concrete placement & consolidation practice (ACI 309R / IS 456 general placement principles — verify site specification limits locally)"
        ],
    },
    "Bleeding": {
        "defect_name": "Bleeding (Fresh Concrete)",
        "defect_description": (
            "Upward migration of clear/cloudy mixing water to the fresh concrete surface as solid "
            "cement and aggregate particles settle downward prior to initial set."
        ),
        "possible_causes": [
            "Excess water content in the mix or unauthorized water addition at site",
            "Insufficient fine sand/cementitious fines to hold mixing water in suspension",
            "Over-vibration bringing excessive paste and bleed water to the top surface",
            "Slow initial setting in cool weather allowing prolonged particle settlement",
        ],
        "typical_symptoms": [
            "Shiny film or standing puddles of bleed water on top of freshly placed slab",
            "Laitance scum and vertical sand streaking along formwork faces",
        ],
        "prevention_methods": [
            "Control mix water-cement ratio strictly via batching plant and water-reducing admixtures",
            "Use well-graded fine aggregate and supplementary cementitious fines (fly ash/slag) where specified",
            "Avoid over-vibration during compaction",
        ],
        "corrective_measures": [
            "DELAY all floating and steel troweling until surface bleed water evaporates completely",
            "Never sprinkle dry cement onto standing bleed water to absorb it (causes weak dusty scaling)",
            "Carefully draw off excessive standing water using a rubber squeegee or vacuum mat only if approved by the site engineer",
            "DO NOT alter batch mix water or chemical admixtures on site without engineer and mix-design approval",
        ],
        "safety_precautions": [
            "Wet bleed-water concrete surfaces are slippery; keep walkways and access planks clear",
            "Use waterproof gloves and eye protection against caustic bleed water",
        ],
        "required_further_inspection": [
            "Monitor surface for plastic settlement cracking above rebar as bleeding subsides",
            "Check hardened top surface hardness before applying screeds or floor coatings",
        ],
        "engineering_references": [
            "Standard concrete finishing & hot/cold placement guidelines (ACI 302.1R finishing principles — follow project specification)"
        ],
    },
    "Plastic Shrinkage Cracking": {
        "defect_name": "Plastic Shrinkage Cracking",
        "defect_description": (
            "Shallow, short, random or parallel surface cracks forming in fresh horizontal slabs "
            "when surface moisture evaporates faster than internal bleed water can replace it."
        ),
        "possible_causes": [
            "High ambient or concrete temperature combined with low humidity",
            "Strong wind blowing directly over exposed fresh concrete",
            "Rapid moisture evaporation soon after placing and screeding",
            "Delayed initiation of moisture protection/fogging",
        ],
        "typical_symptoms": [
            "Short, shallow, non-uniform surface cracks appearing within 30 min to 6 hours after placement",
            "Dull matte patches appearing prematurely on fresh slab surface",
        ],
        "prevention_methods": [
            "Erect temporary windbreaks and sunshades over fresh slab pours",
            "Apply fine water fogging (mist spray, NOT water flooding) or approved evaporation retarder immediately after screeding",
            "Dampen subgrade and formwork before placing concrete without leaving standing puddles",
        ],
        "corrective_measures": [
            "If concrete is still fully plastic before initial set, immediately re-vibrate or re-float/re-trowel carefully to close shallow surface tears",
            "Protect the surface immediately using fog misting, wet burlap/hessian, or polythene sheeting",
            "DO NOT flood the surface with liquid water or re-temper mix with water without engineer approval",
        ],
        "safety_precautions": [
            "Use knee-boards or bridge planks when re-floating plastic slabs rather than stepping directly into fresh concrete",
            "Keep electrical finishing tools isolated from water fogging mist",
        ],
        "required_further_inspection": [
            "Inspect crack width and depth after concrete hardens to verify cracks did not propagate full depth",
            "Record ambient temperature, wind speed, and evaporation conditions in site pour log",
        ],
        "engineering_references": [
            "Hot-weather concreting and evaporation control practices (ACI 305R principles — verify site weather limits)"
        ],
    },
    "Plastic Settlement Cracking": {
        "defect_name": "Plastic Settlement Cracking",
        "defect_description": (
            "Cracks forming in fresh concrete during bleeding/consolidation when downward settlement "
            "of the mix is restrained by fixed top reinforcing bars, form ties, or formwork depth changes."
        ),
        "possible_causes": [
            "High bleeding and vertical settlement of fresh mix after placement",
            "Obstruction of downward concrete settlement by closely spaced or shallow-cover top rebar",
            "Abrupt section transitions (deep beam meeting thin slab) poured continuously without settlement pause",
        ],
        "typical_symptoms": [
            "Linear cracks aligned directly along reinforcing bar grid or over depth transitions",
            "Surface depressions or gaps beside top steel bars",
        ],
        "prevention_methods": [
            "Reduce bleeding using cohesive mix designs and lower water content",
            "Ensure adequate cover depth and stable rebar chairs/spacers",
            "Pause briefly after deep beam pours before screeding monolithic slab top when specified by engineer",
        ],
        "corrective_measures": [
            "Re-vibrate concrete carefully BEFORE initial set (only while concrete still responds plastically to vibration) to close cracks and eliminate pockets under rebar",
            "Re-trowel surface smoothly after re-consolidation",
            "DO NOT apply hardened crack epoxy or add extra water to the fresh mix",
        ],
        "safety_precautions": [
            "Verify whether concrete is still plastic before re-vibrating; vibrating partially set concrete damages rebar bond",
        ],
        "required_further_inspection": [
            "Inspect hardened crack line over reinforcement for depth and potential moisture ingress path",
            "Confirm top rebar cover meets structural drawings",
        ],
        "engineering_references": [
            "Fresh concrete consolidation & re-vibration guidance (ACI 309R general principles)"
        ],
    },
    "Slump Loss": {
        "defect_name": "Slump Loss",
        "defect_description": (
            "Rapid reduction in fresh concrete workability/consistency between batching and placement, "
            "making compaction and finishing difficult."
        ),
        "possible_causes": [
            "Prolonged haulage or waiting time at site before discharge",
            "Elevated concrete/ambient temperature accelerating cement hydration",
            "Incompatible or depleted superplasticizer retention window",
            "Absorptive dry aggregates drawing mix water after batching",
        ],
        "typical_symptoms": [
            "Measured slump significantly lower than initial batching slump",
            "Mix appears stiff, sticky, or difficult to discharge and compact cleanly",
        ],
        "prevention_methods": [
            "Coordinate batching dispatch and crane/pump readiness to minimize waiting time",
            "Use cooled mixing water/shaded aggregates and appropriate hydration-stabilizing or slump-retaining admixtures per approved mix design",
            "Check slump immediately upon truck arrival",
        ],
        "corrective_measures": [
            "Verify elapsed time and concrete temperature against project specification limits",
            "DO NOT add extra water or re-dose chemical admixtures on site without an approved mix-design procedure and civil engineer sign-off",
            "If approved superplasticizer re-dosing is explicitly covered in the project method statement, follow exact measured dosage and full drum mixing verification; otherwise reject the delayed load",
        ],
        "safety_precautions": [
            "Do not force stiff, unworkable concrete into congested formwork (causes severe honeycombing)",
        ],
        "required_further_inspection": [
            "Perform slump test, record batch-to-place time and temperature, and cast control cylinders/cubes if placed under engineer approval",
        ],
        "engineering_references": [
            "Ready-mixed concrete delivery time & re-tempering controls (ASTM C94 / IS 4926 principles — adhere to project spec)"
        ],
    },
    "Premature Setting": {
        "defect_name": "Premature Setting (False / Flash Set Risk)",
        "defect_description": (
            "Abnormal rapid stiffening of fresh concrete shortly after mixing, either temporarily without heat "
            "(false set) or irreversibly with heat evolution (flash set)."
        ),
        "possible_causes": [
            "Cement-admixture incompatibility or improper admixture timing/overdose",
            "High mix temperature or prolonged high-speed drum mixing",
            "Reactive cement chemistry (gypsum dehydration / C3A reactivity issues)",
        ],
        "typical_symptoms": [
            "Abrupt loss of plasticity shortly after mixing; mix refuses to consolidate",
            "Abnormal heat rise in fresh mix (flash set) or temporary stiffening (false set)",
        ],
        "prevention_methods": [
            "Pre-test cement and admixture compatibility using trial batches prior to major pours",
            "Control mixing duration, sequence of admixture addition, and concrete temperature",
        ],
        "corrective_measures": [
            "STOP placement of the affected batch immediately and notify the site/materials engineer",
            "DO NOT add water or extra chemicals to re-temper rapidly stiffening concrete without engineer approval",
            "Discard flash-set concrete that generates heat or cannot be consolidated cleanly; evaluate false-set batches only under direct materials engineer supervision",
        ],
        "safety_precautions": [
            "Prevent partially set concrete from forming weak cold joints inside structural columns or beams",
            "Clear mixer chutes/pumps promptly before concrete hardens inside equipment",
        ],
        "required_further_inspection": [
            "Perform batch-level cement/admixture compatibility check before continuing pour",
            "Inspect any concrete already placed from the suspect load for cold joints or incomplete compaction",
        ],
        "engineering_references": [
            "Concrete setting behavior & admixture compatibility troubleshooting (verify against project QA/QC lab testing)"
        ],
    },
}


def extract_video_frames(video_bytes, filename="upload.mp4", max_frames=6):
    """
    Validates video format/size and extracts evenly spaced representative frames using OpenCV.
    """
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        return {
            "status": "error",
            "message": f"Unsupported video format '.{ext}'. Allowed formats: MP4, MOV, AVI.",
        }
    if len(video_bytes) > MAX_VIDEO_SIZE_BYTES:
        return {
            "status": "error",
            "message": "Video file exceeds the 50 MB size limit. Please upload a shorter clip.",
        }

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return {"status": "error", "message": "Unable to decode video file. Please try MP4 (H.264), MOV, or AVI."}

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0:
            fps = 25.0

        # Determine frame indices to sample
        if total_frames > 0:
            count = min(max_frames, total_frames)
            indices = sorted(set(int(x) for x in np.linspace(0, max(0, total_frames - 1), count)))
        else:
            indices = list(range(0, max_frames * 15, 15))

        extracted = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            if max(h, w) > 960:
                s = 960.0 / max(h, w)
                frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

            cues = fresh_predictor.extract_visual_cues(frame)
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok_enc:
                continue
            b64 = f"data:image/jpeg;base64,{base64.b64encode(buf).decode('utf-8')}"
            extracted.append({
                "frame_index": idx,
                "timestamp_sec": round(idx / fps, 2),
                "image_base64": b64,
                "visual_cues": cues,
            })

        cap.release()
        if not extracted:
            return {"status": "error", "message": "No readable video frames could be extracted from this file."}

        return {
            "status": "success",
            "filename": filename,
            "total_frames": total_frames,
            "fps": round(fps, 2),
            "extracted_frames": extracted,
            "ai_status": fresh_predictor.status_message,
            "model_available": fresh_predictor.model_available,
        }
    except Exception as e:
        return {"status": "error", "message": f"Video processing error: {str(e)}"}
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


def _to_float(val):
    try:
        if val is None or str(val).strip() == "":
            return None
        return float(str(val).strip())
    except Exception:
        return None


def evaluate_fresh_concrete(observations, img_bgr=None, selected_frame_cues=None):
    """
    Hybrid Fresh Concrete Rule-Based Assessment Engine.
    Combines user-selected worker observations, optional field measurements,
    and OpenCV visual cues (WITHOUT inventing AI model predictions).
    """
    obs = observations or {}
    visual_cues = {}
    if img_bgr is not None:
        visual_cues = fresh_predictor.extract_visual_cues(img_bgr)
    elif selected_frame_cues:
        visual_cues = selected_frame_cues

    confirmed_observations = []
    not_sure_items = []
    evidence = {k: {"score": 0, "reasons": []} for k in FRESH_DEFECT_KNOWLEDGE.keys()}

    def check_yes(key, defect, points, msg):
        val = str(obs.get(key, "Not sure")).strip()
        if val.lower() == "yes":
            evidence[defect]["score"] += points
            evidence[defect]["reasons"].append(msg)
            confirmed_observations.append(msg)
        elif val.lower() == "not sure":
            not_sure_items.append(key)

    # 1. Segregation rules
    check_yes("seg_coarse_sep", "Segregation", 3, "Coarse aggregates visibly separating from paste/mortar.")
    check_yes("seg_mortar_sep", "Segregation", 3, "Cement mortar/slurry separating from coarse aggregate.")
    check_yes("seg_excess_water", "Segregation", 2, "Fresh concrete appears overly watery.")
    check_yes("seg_excess_vibration", "Segregation", 2, "Excessive or lateral vibration reported.")
    check_yes("seg_improper_handling", "Segregation", 2, "High drop height or rough discharge reported.")
    wc_val = _to_float(obs.get("wc_ratio"))
    if wc_val is not None:
        confirmed_observations.append(f"Reported water-cement ratio: {wc_val:.2f}")
        if wc_val > 0.55:
            evidence["Segregation"]["score"] += 1
            evidence["Bleeding"]["score"] += 1
            evidence["Segregation"]["reasons"].append(f"Elevated reported w/c ratio ({wc_val:.2f}).")

    # 2. Bleeding rules
    check_yes("bleed_water_surface", "Bleeding", 4, "Water observed rising/appearing on fresh surface.")
    check_yes("bleed_water_pooling", "Bleeding", 3, "Water pooling or puddling on fresh concrete.")
    check_yes("bleed_excess_water", "Bleeding", 2, "Excess water in mix or added on site reported.")
    t_place = _to_float(obs.get("time_since_placement_min"))
    if t_place is not None:
        confirmed_observations.append(f"Reported time since placement: {t_place:.0f} min")

    # 3. Plastic Shrinkage Cracking rules
    check_yes("pshrink_surface_cracks", "Plastic Shrinkage Cracking", 3, "Shallow surface cracks observed before hardening.")
    check_yes("pshrink_high_temp", "Plastic Shrinkage Cracking", 2, "Hot ambient/concrete temperature reported.")
    check_yes("pshrink_strong_wind", "Plastic Shrinkage Cracking", 2, "Strong wind/air movement across fresh surface.")
    check_yes("pshrink_rapid_evap", "Plastic Shrinkage Cracking", 3, "Rapid surface moisture evaporation observed.")

    # 4. Plastic Settlement Cracking rules
    check_yes("psett_cracks_above_rebar", "Plastic Settlement Cracking", 4, "Cracks observed directly above reinforcement bars.")
    check_yes("psett_settlement", "Plastic Settlement Cracking", 3, "Fresh concrete settlement around rebar/forms reported.")
    pattern = str(obs.get("psett_crack_pattern", "Not sure")).strip()
    if pattern == "Aligned directly over rebar":
        evidence["Plastic Settlement Cracking"]["score"] += 3
        evidence["Plastic Settlement Cracking"]["reasons"].append("Crack pattern aligned directly over reinforcement.")
        confirmed_observations.append("Crack pattern aligned directly over rebar.")
    elif pattern == "At slab/beam depth change":
        evidence["Plastic Settlement Cracking"]["score"] += 2
        evidence["Plastic Settlement Cracking"]["reasons"].append("Cracks concentrated at slab/beam depth transition.")
        confirmed_observations.append("Cracks observed at slab/beam depth change.")
    elif pattern == "Random / map-like pattern":
        evidence["Plastic Shrinkage Cracking"]["score"] += 2
        evidence["Plastic Shrinkage Cracking"]["reasons"].append("Random / map-like plastic surface crack pattern.")
        confirmed_observations.append("Random / map-like surface crack pattern observed.")

    # 5. Slump Loss rules
    s_init = _to_float(obs.get("initial_slump_mm"))
    s_curr = _to_float(obs.get("current_slump_mm"))
    t_elap = _to_float(obs.get("time_elapsed_min"))
    temp_c = _to_float(obs.get("ambient_temp_c"))
    if s_init is not None and s_curr is not None:
        slump_drop = s_init - s_curr
        confirmed_observations.append(f"Slump changed from {s_init:.0f} mm to {s_curr:.0f} mm (loss: {slump_drop:.0f} mm).")
        if slump_drop >= 40:
            evidence["Slump Loss"]["score"] += 4
            evidence["Slump Loss"]["reasons"].append(f"Substantial measured slump drop of {slump_drop:.0f} mm.")
        elif slump_drop >= 20:
            evidence["Slump Loss"]["score"] += 2
            evidence["Slump Loss"]["reasons"].append(f"Moderate slump drop of {slump_drop:.0f} mm.")
    if t_elap is not None:
        confirmed_observations.append(f"Time elapsed since mixing: {t_elap:.0f} min.")
        if t_elap >= 90:
            evidence["Slump Loss"]["score"] += 2
            evidence["Slump Loss"]["reasons"].append(f"Long elapsed time since batching ({t_elap:.0f} min).")
    if temp_c is not None:
        confirmed_observations.append(f"Reported concrete/ambient temperature: {temp_c:.1f} °C.")
        if temp_c >= 32:
            evidence["Slump Loss"]["score"] += 1
            evidence["Plastic Shrinkage Cracking"]["score"] += 1
            evidence["Premature Setting"]["score"] += 1
    check_yes("slump_stiffening_fast", "Slump Loss", 3, "Noticeable loss of workability reported during placement.")

    # 6. Premature Setting rules
    mix_t = _to_float(obs.get("mixing_time_min"))
    if mix_t is not None:
        confirmed_observations.append(f"Reported mixing duration: {mix_t:.0f} min.")
    admix = str(obs.get("admixture_details", "")).strip()
    if admix and admix.lower() != "not sure":
        confirmed_observations.append(f"Admixture details noted: {admix}")
    check_yes("premature_rapid_stiffening", "Premature Setting", 4, "Abrupt/rapid stiffening with heat or lumpiness reported.")
    check_yes("premature_unplaceable", "Premature Setting", 3, "Mix refuses consolidation under vibration.")

    # Add descriptive visual cues as context ONLY (never overriding or inventing AI scores)
    visual_cue_notes = []
    if visual_cues:
        if visual_cues.get("surface_sheen_ratio", 0) > 0.08:
            visual_cue_notes.append(
                f"Visual cue: High bright sheen area ({visual_cues['surface_sheen_ratio']*100:.1f}%) — could indicate surface bleed water or lighting glare (verify on site)."
            )
        if visual_cues.get("surface_edge_density", 0) > 0.04:
            visual_cue_notes.append(
                f"Visual cue: Linear surface discontinuities detected (edge density {visual_cues['surface_edge_density']*100:.1f}%)."
            )
        if visual_cues.get("spatial_texture_heterogeneity", 0) > 4.5:
            visual_cue_notes.append(
                f"Visual cue: Non-uniform surface texture across image quadrants (heterogeneity {visual_cues['spatial_texture_heterogeneity']:.1f})."
            )

    # Rank suspected fresh concrete defects based strictly on rule evidence
    suspected = []
    for defect_name, data in evidence.items():
        sc = data["score"]
        if sc >= 3:
            if sc >= 6:
                severity = "Moderate to High (Preliminary rule-based indication based on multiple confirmed symptoms)"
                likelihood = "Strong Observation Match"
            else:
                severity = "Possible / Moderate (Requires physical site verification)"
                likelihood = "Moderate Observation Match"

            kb = FRESH_DEFECT_KNOWLEDGE[defect_name]
            suspected.append({
                "defect_name": defect_name,
                "evidence_score": sc,
                "likelihood_label": likelihood,
                "possible_severity": severity,
                "observed_symptoms": data["reasons"],
                "defect_description": kb["defect_description"],
                "possible_causes": kb["possible_causes"],
                "prevention_methods": kb["prevention_methods"],
                "corrective_measures": kb["corrective_measures"],
                "safety_precautions": kb["safety_precautions"],
                "required_further_inspection": kb["required_further_inspection"],
                "engineering_references": kb["engineering_references"],
            })

    suspected.sort(key=lambda x: x["evidence_score"], reverse=True)

    if not suspected:
        status = "insufficient_evidence"
        headline = "Visual assessment mode – user input required."
        summary = (
            "Insufficient confirmed worker observations to indicate a specific fresh concrete defect. "
            "Select 'Yes' for observed symptoms or provide slump/time measurements to generate a rule-based assessment. "
            "No random or fake predictions are generated."
        )
    else:
        status = "assessed"
        names = ", ".join(s["defect_name"] for s in suspected[:2])
        headline = f"Possible Fresh Concrete Condition(s): {names} (Rule-Based Preliminary Assessment)"
        summary = (
            "Assessment derived strictly from confirmed site observations and rule-based engineering logic "
            "(no trained fresh concrete AI model is active)."
        )

    return {
        "status": status,
        "concrete_type": "Fresh Concrete",
        "assessment_method": "Hybrid Rule-Based Guided Assessment (No Trained Fresh Concrete AI Model)",
        "ai_model_status": fresh_predictor.status_message,
        "model_available": fresh_predictor.model_available,
        "headline": headline,
        "summary": summary,
        "suspected_defects": suspected,
        "confirmed_observations": confirmed_observations,
        "visual_cues": visual_cues,
        "visual_cue_notes": visual_cue_notes,
        "unanswered_or_unsure_count": len(not_sure_items),
        "limitations": (
            "No labelled fresh concrete image/video dataset is currently available. Visual features cannot "
            "reliably measure Slump Loss or Premature Setting alone. All outputs are possible conditions requiring site verification."
        ),
        "disclaimer": DISCLAIMER_TEXT,
    }


# ==============================================================================
# FRESH CONCRETE AI FUTURE-DEFECT RISK PREDICTION (IMAGE-ONLY WORKFLOW)
# ==============================================================================

FRESH_FUTURE_DEFECT_ADVISORY = {
    "Crack": {
        "possible_causes": [
            "Rapid moisture evaporation from fresh surface due to wind, heat, or dry sunlight",
            "Excessive surface bleed water followed by premature drying or finishing",
            "Restrained plastic settlement over reinforcement bars or depth changes",
        ],
        "immediate_preventive_actions": [
            "Apply fine water fogging mist or an approved evaporation retarder immediately after screeding",
            "Erect temporary windbreaks and sunshades over the fresh concrete pour",
            "If shallow plastic tears appear while concrete is still plastic, carefully re-float or re-vibrate before initial set",
        ],
        "prevention_recommendations": [
            "Control water loss.",
            "Provide suitable curing.",
            "Avoid excessive evaporation.",
            "Protect concrete from strong wind and sunlight.",
            "Inspect cracks and assess their cause before repair.",
        ],
        "actionable_corrective_recommendations": [
            "Do not flood fresh concrete with bulk water; initiate wet hessian/curing protection as soon as surface sheen disappears",
            "After hardening, inspect any remaining crack width, depth, and cause before selecting a repair system",
        ],
        "recommended_engineering_tests": [
            "Ambient evaporation rate check (wind, temperature, humidity) during pour",
            "Post-hardening crack comparator width check and ultrasonic pulse velocity (UPV) depth check if structural",
        ],
    },
    "Honeycombing": {
        "possible_causes": [
            "Incomplete vibration/compaction leaving interconnected pockets between coarse aggregate",
            "Dry/stiff mix consistency or mortar leakage through unsealed formwork joints",
            "Poor aggregate grading or congested reinforcement blocking mortar flow",
        ],
        "immediate_preventive_actions": [
            "Ensure complete poker vibration at planned grid spacing before concrete begins stiffening",
            "Inspect formwork joints for paste leakage and tighten seals immediately",
            "Verify concrete workability/slump and rebar spacing before further lifts are poured",
        ],
        "prevention_recommendations": [
            "Ensure proper compaction.",
            "Maintain suitable workability.",
            "Check formwork tightness.",
            "Ensure appropriate aggregate grading.",
            "Inspect hardened concrete before selecting repairs.",
        ],
        "actionable_corrective_recommendations": [
            "Consolidate accessible stony zones immediately while concrete remains plastic and workable",
            "Flag the pour location for immediate inspection upon formwork removal; inspect hardened concrete before selecting any mortar or micro-concrete repair",
        ],
        "recommended_engineering_tests": [
            "Slump / flow test on incoming batches and formwork joint inspection",
            "Ultrasonic Pulse Velocity (UPV) and Rebound Hammer check on stripped hardened element",
        ],
    },
    "Segregation": {
        "possible_causes": [
            "High free-fall discharge height or lateral dragging of concrete with internal vibrators",
            "Excessive mix water or harsh aggregate gradation lacking fine mortar cohesion",
            "Prolonged over-vibration forcing coarse stones to settle away from cement slurry",
        ],
        "immediate_preventive_actions": [
            "Stop high-drop discharge immediately; deploy tremie pipes or down-chutes",
            "Stop lateral dragging with vibrators; keep poker vibrators strictly vertical",
            "Hold visibly segregated concrete batches for site engineer review before further placement",
        ],
        "prevention_recommendations": [
            "Maintain approved mix proportions.",
            "Avoid excessive water addition.",
            "Avoid excessive vibration.",
            "Follow proper transportation and placement procedures.",
            "Hold affected concrete for engineer assessment.",
        ],
        "actionable_corrective_recommendations": [
            "Isolate and hold affected fresh concrete for qualified engineer assessment; reject uncohesive or water-washed loads",
            "Do NOT add extra water, cement, or admixtures on site without mix-design verification and engineer approval",
        ],
        "recommended_engineering_tests": [
            "Slump flow / V-funnel or sieve segregation resistance test",
            "Fresh density uniformity check and hardened core/UPV testing in flagged zones",
        ],
    },
    "Voids": {
        "possible_causes": [
            "Entrapped air pockets from rapid pouring or insufficient vibration release time",
            "Form-release oil excess or air pockets trapped along inclined formwork faces",
            "Dense reinforcement obstructing air escape during consolidation",
        ],
        "immediate_preventive_actions": [
            "Vibrate concrete in controlled lift thicknesses (insert vertically, withdraw slowly to let air escape)",
            "Avoid dumping oversized loads rapidly into congested rebar pockets",
            "Verify release agent uniformity and formwork venting where specified",
        ],
        "prevention_recommendations": [
            "Ensure proper placement and compaction.",
            "Avoid trapped air.",
            "Check reinforcement congestion.",
            "Inspect affected areas after hardening.",
        ],
        "actionable_corrective_recommendations": [
            "Re-consolidate surface lift carefully with controlled vibration while still plastic",
            "Inspect affected concrete areas after formwork stripping; patch verified surface bugholes or investigate internal cavities before repair",
        ],
        "recommended_engineering_tests": [
            "Fresh concrete air content test (pressure/volumetric meter)",
            "Post-hardening cavity depth probing and UPV check if deep internal voids are suspected",
        ],
    },
    "Spalling": {
        "possible_causes": [
            "Long-term reinforcement corrosion, inadequate cover depth, chloride/carbonation ingress, or impact/thermal distress (not directly observable from a single fresh pour photo)",
        ],
        "immediate_preventive_actions": [
            "Verify reinforcing steel cover blocks/spacers before pour closure and enforce proper compaction + curing",
        ],
        "prevention_recommendations": [
            "Provide adequate concrete cover.",
            "Ensure proper curing and compaction.",
            "Reduce exposure-related deterioration.",
            "Assess hardened concrete before repair.",
        ],
        "actionable_corrective_recommendations": [
            "Spalling cannot be reliably predicted from a single fresh concrete image alone; maintain cover checks and curing now, and assess hardened concrete before selecting any future repair",
        ],
        "recommended_engineering_tests": [
            "Pre-pour / post-hardening electromagnetic covermeter survey and permeability/durability testing",
        ],
    },
    "Efflorescence": {
        "possible_causes": [
            "Leaching of water-soluble alkali/calcium salts through hardened concrete pores during moisture evaporation (cannot be measured from a single fresh photograph alone)",
        ],
        "immediate_preventive_actions": [
            "Verify mixing water quality, washed aggregates, curing water cleanliness, and site drainage details",
        ],
        "prevention_recommendations": [
            "Use suitable materials and clean water.",
            "Control moisture penetration.",
            "Provide proper drainage and curing.",
            "Investigate moisture and soluble salt sources.",
        ],
        "actionable_corrective_recommendations": [
            "Efflorescence cannot be reliably predicted from a single fresh concrete image alone; use approved clean materials, control moisture paths, and investigate soluble salt sources if white deposits develop after hardening",
        ],
        "recommended_engineering_tests": [
            "Chemical testing of mixing water/aggregates for soluble sulfates/chlorides and post-hardening moisture inspection",
        ],
    },
}

_RISK_RANK = {
    "High apparent risk": 3,
    "Moderate apparent risk": 2,
    "Low apparent risk": 1,
    "Insufficient visual evidence": 0,
}

FRESH_IS_CODE_REFS = [
    "IS 456:2000 — Plain and Reinforced Concrete (Workability, placing, compacting & curing)",
    "IS 10262:2019 — Concrete Mix Proportioning Guidelines",
    "IS 1199 — Methods of Sampling and Analysis of Concrete (Slump & fresh concrete checks)",
]

FRESH_FUTURE_DEFECT_ADVISORY["Bleeding"] = {
    "possible_causes": [
        "Excessive water-cement ratio or insufficient fine sand / cementitious fines holding mix water",
        "Over-vibration driving lighter mixing water toward the top fresh surface",
    ],
    "immediate_preventive_actions": [
        "Do NOT sprinkle dry cement over bleed water; allow bleed water to evaporate or carefully draw off surface water only if approved",
        "Delay final troweling until surface bleed sheen disappears",
    ],
    "prevention_recommendations": [
        "Control water-cement ratio strictly per approved mix proportions (IS 10262:2019).",
        "Avoid over-vibration and verify fine aggregate grading.",
    ],
    "actionable_corrective_recommendations": [
        "Review water batching accuracy and aggregate moisture adjustment on subsequent loads before pouring.",
        "Hold affected batch adjustments until verified by the site materials engineer.",
    ],
    "recommended_engineering_tests": [
        "IS 1199 slump consistency check and concrete bleeding test if persistent.",
    ],
}

FRESH_FUTURE_DEFECT_ADVISORY["Slump Loss"] = {
    "possible_causes": [
        "High ambient/concrete temperature, long transit haul time, or cement-admixture incompatibility",
    ],
    "immediate_preventive_actions": [
        "Record batch time, ambient temperature, and site slump; do NOT add unapproved extra water at site",
    ],
    "prevention_recommendations": [
        "Schedule pours to minimize haul/waiting delays and monitor mix temperature.",
        "Use approved retarding/superplasticizing admixtures only under mix-design supervision.",
    ],
    "actionable_corrective_recommendations": [
        "Reject excessively stiff concrete that cannot be compacted cleanly without segregation or unapproved water addition.",
    ],
    "recommended_engineering_tests": [
        "IS 1199 slump cone measurement at batch plant vs point of placement.",
    ],
}

FRESH_FUTURE_DEFECT_ADVISORY["Premature Setting"] = {
    "possible_causes": [
        "High concrete temperature, false/flash cement set, or adverse chemical admixture reaction",
    ],
    "immediate_preventive_actions": [
        "Halt placement of stiffening batches immediately and avoid forcing stiffened concrete around congested rebar",
    ],
    "prevention_recommendations": [
        "Check cement temperature, admixture compatibility trials, and transit duration before placement.",
    ],
    "actionable_corrective_recommendations": [
        "Isolate stiffened batch for qualified engineer review and inspect previously poured lift for cold joints.",
    ],
    "recommended_engineering_tests": [
        "Penetration resistance setting-time check and temperature logging on fresh concrete.",
    ],
}


def _to_float_opt(v):
    try:
        if v is None or str(v).strip() == "":
            return None
        return float(str(v).strip())
    except Exception:
        return None


def predict_fresh_concrete_risk(img_bgr, original_b64=None, observations=None):
    """
    Image + Optional Guided Site-Condition Fresh Concrete Assessment.
    Completely independent of the Hardened Concrete classifier.
    Calibrated so coarse-aggregate Segregation textures trigger Segregation rather than Crack.
    Never invents random predictions or fake confidence percentages, and never
    declares fresh concrete safe or approved.
    """
    if img_bgr is None or img_bgr.size == 0:
        return {"status": "error", "message": "Could not read uploaded fresh concrete image."}

    obs = observations or {}

    # 1. Image quality verification
    quality = iq.assess_image_quality(img_bgr)
    if not quality["passed"]:
        return {
            "status": "rejected",
            "outcome_code": "IMAGE_QUALITY_INSUFFICIENT",
            "validation_passed": False,
            "message": "Image quality is insufficient for fresh concrete risk analysis. Please upload a clearer, well-lit photograph.",
            "technical_reason": "; ".join(quality["reasons"]),
            "quality_report": quality,
            "original_image": original_b64,
        }

    # 2. Concrete surface suitability verification (reject obvious non-concrete images)
    is_suitable, suit_msg, tech_reason, suit_metrics = ipp.verify_concrete_suitability(img_bgr)
    if not is_suitable:
        return {
            "status": "rejected",
            "outcome_code": "NON_CONCRETE_IMAGE",
            "validation_passed": False,
            "message": "Unable to verify a fresh concrete surface. Please upload a real fresh concrete image.",
            "technical_reason": tech_reason,
            "validation_metrics": suit_metrics,
            "original_image": original_b64,
        }

    # 3. Extract genuine OpenCV pixel characteristics
    cues = fresh_predictor.extract_visual_cues(img_bgr)
    cue_overlay_b64 = fresh_predictor.generate_fresh_cue_overlay(img_bgr)

    water_ratio = cues["water_accumulation_ratio"]
    large_pool = cues["large_water_pool_ratio"]
    wet_contrast = cues["wet_sheen_contrast"]
    paste_std = cues["paste_luminance_std"]
    agg_std = cues["aggregate_distribution_std"]
    rough_span = cues["rough_zone_span"]
    stony_ratio = cues["stony_protrusion_ratio"]
    gap_ratio = cues["inter_stone_gap_ratio"]
    th17_p95 = cues.get("th17_p95", 60.0)
    crack_over_stone = cues.get("crack_over_stone_ratio", 1.0)
    gabor_aniso = cues.get("gabor_anisotropy", 0.15)
    air_pockets = cues["visible_air_pockets"]
    pore_area = cues["pore_area_ratio"]
    edge_dens = cues["surface_edge_density"]
    crack_lines = cues["crack_line_count"]
    crack_len = cues["total_crack_line_len"]
    irreg = cues["surface_irregularity_index"]

    currently_visible = []

    # --- A. SEGREGATION (coarse stone clusters + paste/water separation + spatial heterogeneity) ---
    # Must be checked cleanly so coarse aggregate separation is NOT misclassified as linear Cracking.
    seg_score = 0.0
    seg_ev = []
    if th17_p95 >= 82.0 or stony_ratio >= 0.52:
        seg_score += 1.4
    if agg_std >= 8.5 or rough_span >= 0.30:
        seg_score += 1.2
    if water_ratio >= 0.045 or large_pool >= 0.025:
        seg_score += 1.1
    if crack_over_stone < 1.13 and edge_dens >= 0.085:
        seg_score += 0.8
    if obs.get("coarse_separation") == "Yes" or obs.get("excess_vibration") == "Yes":
        seg_score += 1.5

    if seg_score >= 2.3 or rough_span >= 0.44 or (agg_std >= 11.0 and water_ratio >= 0.04) or (edge_dens >= 0.105 and crack_over_stone < 1.12 and th17_p95 >= 85.0):
        seg_risk = "High apparent risk"
        seg_ev.append(
            f"Coarse aggregate/paste separation cues detected (top-hat stone contrast {th17_p95:.1f}, aggregate std {agg_std:.1f}, water gloss {water_ratio*100:.1f}%, roughness span {rough_span:.2f})."
        )
        currently_visible.append(
            f"Visible coarse aggregate / mortar separation pattern (aggregate std {agg_std:.1f}, roughness span {rough_span:.2f})."
        )
    elif seg_score >= 1.2 or agg_std >= 6.5 or water_ratio >= 0.045:
        seg_risk = "Moderate apparent risk"
        seg_ev.append(
            f"Moderate paste-to-aggregate consistency variation (aggregate std {agg_std:.1f}, stone contrast {th17_p95:.1f}, water gloss {water_ratio*100:.1f}%)."
        )
    else:
        seg_risk = "Low apparent risk"
        seg_ev.append(
            f"Relatively uniform quadrant paste luminance (std {paste_std:.1f}) and aggregate distribution (std {agg_std:.1f})."
        )

    # --- B. PLASTIC / SURFACE CRACKING (requires sparse elongated directional groove, NOT dense stone grain) ---
    crack_ev = []
    crack_visible = False
    is_stony_seg_dominant = (th17_p95 >= 85.0 and crack_over_stone < 1.12 and edge_dens >= 0.09)
    true_crack_signal = (
        (not is_stony_seg_dominant and crack_over_stone >= 1.12 and crack_lines >= 2 and gabor_aniso >= 0.16)
        or (not is_stony_seg_dominant and edge_dens <= 0.095 and crack_lines >= 4 and crack_len >= 180.0 and crack_over_stone >= 1.08)
        or (crack_over_stone >= 1.32 and crack_lines >= 2 and gabor_aniso >= 0.22)
        or obs.get("surface_cracks") == "Yes"
        or obs.get("cracks_over_rebar") == "Yes"
    )
    if true_crack_signal:
        crack_risk = "High apparent risk"
        crack_visible = True
        crack_ev.append(
            f"Directional elongated surface fracture cues detected ({crack_lines} long linear traces, groove-to-stone ratio {crack_over_stone:.2f}, anisotropy {gabor_aniso:.2f})."
        )
        currently_visible.append(
            f"Visible linear plastic crack/tear traces ({crack_lines} long directional segments, anisotropy {gabor_aniso:.2f})."
        )
    elif (not is_stony_seg_dominant and (crack_over_stone >= 1.10 or (gabor_aniso >= 0.21 and crack_lines >= 2))) or obs.get("high_evaporation") == "Yes":
        crack_risk = "Moderate apparent risk"
        crack_ev.append(
            f"Moderate directional line cues (anisotropy {gabor_aniso:.2f}, groove ratio {crack_over_stone:.2f}) or rapid evaporation conditions indicate potential plastic shrinkage/settlement cracking."
        )
    else:
        crack_risk = "Low apparent risk"
        crack_ev.append(
            f"No dominant continuous linear crack groove isolated (groove-to-stone ratio {crack_over_stone:.2f}, smoothed edge density {edge_dens*100:.1f}%); standard curing & wind protection still required."
        )

    # --- C. BLEEDING (surface water sheen & pooling + optional observation) ---
    bleed_ev = []
    if large_pool >= 0.055 or water_ratio >= 0.095 or obs.get("bleeding_water") == "Yes":
        bleed_risk = "High apparent risk"
        bleed_ev.append(
            f"Marked bright surface water sheen/pooling detected ({water_ratio*100:.1f}% gloss area, {large_pool*100:.1f}% connected pooling)."
        )
        currently_visible.append(
            f"Visible excess surface moisture / bleed water sheen ({water_ratio*100:.1f}% gloss area)."
        )
    elif water_ratio >= 0.035 or large_pool >= 0.020 or wet_contrast >= 80.0:
        bleed_risk = "Moderate apparent risk"
        bleed_ev.append(
            f"Moderate surface water gloss ({water_ratio*100:.1f}%) and lightness sheen contrast ({wet_contrast:.1f}); monitor before finishing."
        )
    else:
        bleed_risk = "Low apparent risk"
        bleed_ev.append(
            f"Low specular water pooling ({water_ratio*100:.1f}%) in this frame; verify mix water control on site."
        )

    # --- D. HONEYCOMBING (interconnected coarse aggregate cavities) ---
    hc_ev = []
    if (stony_ratio >= 0.72 and gap_ratio >= 0.65 and crack_over_stone < 1.10) or (irreg >= 75.0 and gap_ratio >= 0.58 and agg_std < 9.5):
        hc_risk = "High apparent risk"
        hc_ev.append(
            f"Dense stony protrusions ({stony_ratio*100:.1f}%) with deep inter-stone shadow voids ({gap_ratio*100:.1f}%) and low paste filling suggest high honeycombing risk."
        )
    elif stony_ratio >= 0.55 and gap_ratio >= 0.45:
        hc_risk = "Moderate apparent risk"
        hc_ev.append(
            f"Moderate coarse-aggregate surface texture ({stony_ratio*100:.1f}% top-hat protrusions, {gap_ratio*100:.1f}% gap pockets); ensure full poker vibration."
        )
    else:
        hc_risk = "Low apparent risk"
        hc_ev.append(
            f"Low bare honeycomb void clustering (protrusions {stony_ratio*100:.1f}%, gaps {gap_ratio*100:.1f}%)."
        )

    # --- E. VOIDS (discrete trapped air pockets on relatively smooth matrix) ---
    void_ev = []
    if (air_pockets >= 140 and agg_std <= 7.5) or pore_area >= 0.09:
        void_risk = "High apparent risk"
        void_ev.append(
            f"High density of discrete surface air pockets ({air_pockets} pockets, area {pore_area*100:.2f}%) on low-heterogeneity paste."
        )
        currently_visible.append(
            f"Visible discrete trapped air pockets ({air_pockets} cavities detected)."
        )
    elif air_pockets >= 65 or pore_area >= 0.035:
        void_risk = "Moderate apparent risk"
        void_ev.append(
            f"Moderate trapped air pocket cues ({air_pockets} pockets, {pore_area*100:.2f}% area) that can form bugholes if under-vibrated."
        )
    else:
        void_risk = "Low apparent risk"
        void_ev.append(
            f"Minimal isolated trapped air-pocket density ({air_pockets} pockets, {pore_area*100:.2f}% area)."
        )

    # --- F. SLUMP LOSS & PREMATURE SETTING (Guided measurements when provided; otherwise Insufficient visual evidence) ---
    s_init = _to_float_opt(obs.get("slump_initial_mm"))
    s_curr = _to_float_opt(obs.get("slump_current_mm"))
    elapsed_m = _to_float_opt(obs.get("time_elapsed_min"))
    conc_temp = _to_float_opt(obs.get("concrete_temp_c"))

    if s_init is not None and s_curr is not None:
        s_drop = s_init - s_curr
        if s_drop >= 45 or (elapsed_m is not None and elapsed_m >= 75 and s_drop >= 30):
            slump_risk = "High apparent risk"
            slump_status = "Guided Slump Measurement Assessment"
            slump_ev = [f"Measured slump dropped by {s_drop:.0f} mm (from {s_init:.0f} mm to {s_curr:.0f} mm), indicating marked workability loss."]
        elif s_drop >= 20:
            slump_risk = "Moderate apparent risk"
            slump_status = "Guided Slump Measurement Assessment"
            slump_ev = [f"Moderate slump loss of {s_drop:.0f} mm recorded between initial ({s_init:.0f} mm) and placement ({s_curr:.0f} mm) checks."]
        else:
            slump_risk = "Low apparent risk"
            slump_status = "Guided Slump Measurement Assessment"
            slump_ev = [f"Minimal slump change ({s_drop:.0f} mm) recorded between batch and placement checks."]
    else:
        slump_risk = "Insufficient visual evidence"
        slump_status = "Cannot Be Confirmed From Image Alone (Enter Slump Inputs if Suspected)"
        slump_ev = ["Slump loss cannot be reliably measured from a photograph alone; enter initial & current slump (mm) in Optional Site Conditions to evaluate."]

    if obs.get("stiffening_observed") == "Yes" or (conc_temp is not None and conc_temp >= 35.0 and elapsed_m is not None and elapsed_m >= 60):
        set_risk = "High apparent risk"
        set_status = "Guided Site Condition Assessment"
        set_ev = ["Rapid stiffening / hot weather delay reported; high risk of premature setting or cold joints."]
    elif obs.get("stiffening_observed") == "No":
        set_risk = "Low apparent risk"
        set_status = "Guided Site Condition Assessment"
        set_ev = ["Normal workability/setting window reported on site."]
    else:
        set_risk = "Insufficient visual evidence"
        set_status = "Cannot Be Confirmed From Image Alone (Enter Site Stiffening Input if Suspected)"
        set_ev = ["Premature setting cannot be confirmed from a single image alone; use Optional Site Conditions if rapid stiffening occurs."]

    if not currently_visible:
        currently_visible.append(
            "No severe coarse aggregate separation, continuous linear plastic cracks, or heavy bleed pooling visibly isolated in this frame (ongoing site curing & slump checks still required)."
        )

    crack_lbl = "Plastic Settlement / Shrinkage Cracking" if obs.get("cracks_over_rebar") == "Yes" else "Crack"
    assessed_map = [
        ("Segregation", seg_risk, "Currently Visible & Potential Future Risk" if seg_risk == "High apparent risk" else "Potential Future Defect", seg_ev, FRESH_FUTURE_DEFECT_ADVISORY["Segregation"]),
        ("Crack", crack_risk, ("Currently Visible & Potential Future Risk" if crack_visible else "Potential Future Defect") + (f" ({crack_lbl})" if obs.get("cracks_over_rebar") == "Yes" else ""), crack_ev, FRESH_FUTURE_DEFECT_ADVISORY["Crack"]),
        ("Bleeding", bleed_risk, "Currently Visible & Potential Future Risk" if bleed_risk == "High apparent risk" else "Potential Fresh Condition", bleed_ev, FRESH_FUTURE_DEFECT_ADVISORY["Bleeding"]),
        ("Honeycombing", hc_risk, "Potential Future Defect", hc_ev, FRESH_FUTURE_DEFECT_ADVISORY["Honeycombing"]),
        ("Voids", void_risk, "Currently Visible & Potential Future Risk" if void_risk == "High apparent risk" else "Potential Future Defect", void_ev, FRESH_FUTURE_DEFECT_ADVISORY["Voids"]),
        ("Slump Loss", slump_risk, slump_status, slump_ev, FRESH_FUTURE_DEFECT_ADVISORY["Slump Loss"]),
        ("Premature Setting", set_risk, set_status, set_ev, FRESH_FUTURE_DEFECT_ADVISORY["Premature Setting"]),
        (
            "Spalling",
            "Insufficient visual evidence",
            "Cannot Be Assessed From Fresh Concrete Image Alone",
            ["Spalling develops after hardening from inadequate concrete cover, rebar corrosion, chloride/carbonation attack, or impact/thermal damage—none of which can be reliably measured from a single fresh-pour photograph."],
            FRESH_FUTURE_DEFECT_ADVISORY["Spalling"],
        ),
        (
            "Efflorescence",
            "Insufficient visual evidence",
            "Cannot Be Assessed From Fresh Concrete Image Alone",
            ["Efflorescence depends on water-soluble alkali/calcium salts and long-term moisture migration through hardened pores—which cannot be chemically detected from a fresh concrete image alone."],
            FRESH_FUTURE_DEFECT_ADVISORY["Efflorescence"],
        ),
    ]

    risk_cards = []
    for defect_name, r_level, status_lbl, ev_list, adv in assessed_map:
        risk_cards.append({
            "defect_name": defect_name,
            "risk_level": r_level,
            "assessment_status": status_lbl,
            "visible_supporting_evidence": ev_list,
            "possible_causes": adv["possible_causes"],
            "immediate_preventive_actions": adv["immediate_preventive_actions"],
            "prevention_recommendations": adv["prevention_recommendations"],
            "actionable_corrective_recommendations": adv["actionable_corrective_recommendations"],
            "recommended_engineering_tests": adv["recommended_engineering_tests"],
            "is_code_references": FRESH_IS_CODE_REFS,
        })

    # Rank cards so highest apparent risks appear first (keeping Spalling/Efflorescence at end)
    priority_score = {
        "Segregation": _RISK_RANK[seg_risk] * 10 + seg_score,
        "Crack": _RISK_RANK[crack_risk] * 10 + (crack_over_stone * 2.0 if not is_stony_seg_dominant else 0.0),
        "Bleeding": _RISK_RANK[bleed_risk] * 10 + water_ratio * 20.0,
        "Honeycombing": _RISK_RANK[hc_risk] * 10 + stony_ratio * 3.0,
        "Voids": _RISK_RANK[void_risk] * 10 + pore_area * 20.0,
        "Slump Loss": _RISK_RANK[slump_risk] * 10,
        "Premature Setting": _RISK_RANK[set_risk] * 10,
        "Spalling": -1.0,
        "Efflorescence": -2.0,
    }
    risk_cards.sort(key=lambda c: priority_score.get(c["defect_name"], 0.0), reverse=True)

    # Determine overall risk indicator from assessable defects (never claim "safe" or "approved")
    assessable_cards = [c for c in risk_cards if c["defect_name"] not in ("Spalling", "Efflorescence")]
    assessable_ranks = [_RISK_RANK[c["risk_level"]] for c in assessable_cards]
    max_rank = max(assessable_ranks) if assessable_ranks else 0
    if max_rank == 3:
        overall_risk = "High apparent risk"
    elif max_rank == 2:
        overall_risk = "Moderate apparent risk"
    else:
        overall_risk = "Low apparent risk"

    elevated = [c for c in assessable_cards if c["risk_level"] in ("High apparent risk", "Moderate apparent risk")]
    if not elevated:
        elevated = assessable_cards[:3]

    all_evidence, all_causes, all_immediate, all_prevention, all_corrective, all_tests = [], [], [], [], [], []
    seen = set()

    def _extend_unique(target_list, source_items, prefix=None):
        for item in source_items:
            txt = f"{prefix}: {item}" if prefix else item
            if txt not in seen:
                seen.add(txt)
                target_list.append(txt)

    for c in risk_cards:
        for ev in c["visible_supporting_evidence"]:
            all_evidence.append(f"[{c['defect_name']} — {c['risk_level']}] {ev}")
    for c in elevated:
        _extend_unique(all_causes, c["possible_causes"], prefix=c["defect_name"])
        _extend_unique(all_immediate, c["immediate_preventive_actions"], prefix=c["defect_name"])
        _extend_unique(all_prevention, c["prevention_recommendations"], prefix=c["defect_name"])
        _extend_unique(all_corrective, c["actionable_corrective_recommendations"], prefix=c["defect_name"])
        _extend_unique(all_tests, c["recommended_engineering_tests"], prefix=c["defect_name"])

    for extra_name in ("Spalling", "Efflorescence"):
        extra_card = next(c for c in risk_cards if c["defect_name"] == extra_name)
        _extend_unique(all_prevention, extra_card["prevention_recommendations"], prefix=extra_name)
        _extend_unique(all_tests, extra_card["recommended_engineering_tests"], prefix=extra_name)

    image_summary = (
        f"Experimental Computer-Vision Surface Analysis of Fresh Concrete ({quality['metrics'].get('dimensions', 'image')}): "
        f"Water/gloss accumulation {water_ratio*100:.1f}%, aggregate uniformity std {agg_std:.1f}, "
        f"stone contrast {th17_p95:.1f}, groove-to-stone ratio {crack_over_stone:.2f}, "
        f"smoothed edge density {edge_dens*100:.1f}%, trapped air pockets {air_pockets}."
    )

    limitations = (
        "EXPERIMENTAL STATUS: Bleeding, Plastic Shrinkage/Settlement Cracking, Slump Loss, and Premature Setting do not have a validated multi-class fresh concrete training dataset yet. "
        "Visual risk tiers combine smoothed OpenCV surface cues with optional site observations (slump, time, stiffening, rebar lines). "
        "Spalling and Efflorescence cannot be reliably predicted from a single fresh concrete image alone (shown as Insufficient visual evidence). "
        "Low apparent risk in a single photograph does NOT certify concrete mix compliance or approve structural placement."
    )

    return {
        "status": "success",
        "outcome_code": "FRESH_RISK_ASSESSED",
        "concrete_type": "Fresh Concrete",
        "validation_passed": True,
        "is_experimental": fresh_predictor.is_experimental,
        "model_available": fresh_predictor.model_available,
        "ai_model_status": fresh_predictor.status_message,
        "assessment_method": (
            "Experimental Fresh Concrete Computer-Vision + Guided Observation Screening (No Hardened Classifier Used)"
            if fresh_predictor.is_experimental
            else "Validated Fresh Concrete AI Model + Vision Risk Analysis"
        ),
        "experimental_banner": (
            "Experimental Vision Screening Active — Combines calibrated OpenCV aggregate/sheen/fracture cues with optional site conditions (never declares concrete safe or approved automatically)."
        ),
        "image_analysis_summary": image_summary,
        "visual_cues": cues,
        "currently_visible_defects": currently_visible,
        "potential_future_defects": risk_cards,
        "overall_risk_level": overall_risk,
        "visible_supporting_evidence": all_evidence,
        "possible_causes": all_causes,
        "immediate_preventive_actions": all_immediate,
        "prevention_recommendations": all_prevention,
        "actionable_corrective_recommendations": all_corrective,
        "recommended_engineering_tests": all_tests,
        "is_code_references": FRESH_IS_CODE_REFS,
        "limitations_of_image_assessment": limitations,
        "original_image": original_b64,
        "cue_overlay_image": cue_overlay_b64,
        "quality_report": quality,
        "disclaimer": DISCLAIMER_TEXT,
    }

