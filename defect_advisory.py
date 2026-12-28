"""
AI-ENABLED CONCRETE DEFECT DETECTION, PREVENTION AND REPAIR ADVISORY APP
Civil Engineering Defect Advisory & Inspection Priority Engine (defect_advisory.py)

Loads the structured defect knowledge database from data/defect_database.json
and merges it cleanly with legacy advisory keys while providing:
- Defect-specific prevention, recommendations, and 10-point ACTIONABLE REPAIR RECOMMENDATIONS
- Separate Inspection Priority Engine (never derives structural severity from AI confidence alone)
- Strict safety rules: never returns repair procedures for UNKNOWN/UNCERTAIN/No Defect
"""

import json
from pathlib import Path
from knowledge_base import (
    DEFECT_ADVISORY as BASE_DEFECT_ADVISORY,
    PRELIMINARY_ASSESSMENT_DISCLAIMER,
)

ROOT_DIR = Path(__file__).resolve().parent
DATABASE_PATH = ROOT_DIR / "data" / "defect_database.json"


def _load_defect_database():
    if DATABASE_PATH.is_file():
        try:
            with open(DATABASE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[DefectAdvisory] Warning loading defect_database.json: {e}")
    return {}


DEFECT_DATABASE = _load_defect_database()
VISUAL_SCREENING_DISCLAIMER = DEFECT_DATABASE.get("disclaimer", PRELIMINARY_ASSESSMENT_DISCLAIMER)
UNABLE_TO_IDENTIFY_INFO = DEFECT_DATABASE.get("unable_to_identify", {
    "message": "Unable to identify the defect. Manual inspection required.",
    "instructions": [
        "Capture a clearer image.",
        "Maintain sufficient lighting.",
        "Move closer to the affected area.",
        "Keep the concrete surface visible.",
        "Upload another image.",
        "Request manual inspection if uncertainty continues.",
    ],
})
NO_DEFECT_INFO = DEFECT_DATABASE.get("no_defect", {
    "defect_name": "No Defect",
    "headline": "NO VISIBLE CONCRETE DEFECT DETECTED",
    "description": "No visible concrete defect was identified in the submitted image.",
    "recommendations": [
        "Continue routine inspection.",
        "Maintain proper concrete curing.",
        "Monitor the concrete surface periodically.",
        "Maintain suitable protective measures.",
        "Reinspect if cracks or deterioration appear.",
    ],
    "safety_note": "A single surface photograph does not confirm internal concrete quality or guarantee whole-structure safety.",
})


def _build_catalog():
    """Combines structured JSON database entries with base knowledge_base entries."""
    catalog = {}
    json_defects = DEFECT_DATABASE.get("defects", {})

    # 1. Primary JSON-backed defects (Crack, Honeycombing, Spalling, Void)
    for key, jdata in json_defects.items():
        base = dict(BASE_DEFECT_ADVISORY.get(key, {}))
        merged = {**base, **jdata}
        merged["identified_defect"] = jdata.get("defect_name", key)
        merged["name"] = jdata.get("defect_name", key)
        merged["suitable_prevention_measures"] = jdata.get("prevention_methods", [])
        merged["recommended_site_inspection"] = jdata.get("required_inspection", [])
        merged["inspection_checklist"] = jdata.get("required_inspection", [])
        merged["suitable_repair_methods"] = jdata.get("actionable_repair_procedure", [])
        merged["possible_repair_approaches"] = jdata.get("actionable_repair_procedure", [])
        merged["required_materials_and_equipment"] = jdata.get("repair_materials", [])
        merged["actionable_repair_advisor"] = {
            "immediate_action": jdata.get("immediate_action", ""),
            "required_inspection": jdata.get("required_inspection", []),
            "recommended_repair_method": jdata.get("recommended_repair_method", ""),
            "suitable_repair_materials": jdata.get("repair_materials", []),
            "required_tools": jdata.get("required_tools", []),
            "step_by_step_repair_procedure": jdata.get("actionable_repair_procedure", []),
            "safety_precautions": jdata.get("safety_precautions", []),
            "curing_requirements": jdata.get("curing_requirements", ""),
            "quality_verification": jdata.get("quality_verification", []),
            "future_monitoring": jdata.get("future_monitoring", []),
        }
        merged["when_structural_engineer_required"] = [
            "Structural engineer inspection and approval required before repair when reinforcement is exposed, cracks exceed project limits or actively widen, leakage persists, or primary load-bearing elements are affected."
        ]
        merged["is_code_references"] = jdata.get("is_code_references", [
            "IS 456:2000 — Plain and Reinforced Concrete (Code of Practice)",
            "IS 13311 (Part 1 & Part 2) — Non-Destructive Testing of Concrete",
        ])
        merged["engineering_references"] = list(merged["is_code_references"]) + [
            "ACI 546R Concrete Repair Guide & site-approved project specifications (verify local structural codes)."
        ]
        merged["screening_disclaimer"] = VISUAL_SCREENING_DISCLAIMER
        catalog[key] = merged

    # Alias "Void" / "Voids" interchangeably so backend & frontend always match
    if "Void" in catalog:
        catalog["Voids"] = catalog["Void"]
    if "Voids" in catalog and "Void" not in catalog:
        catalog["Void"] = catalog["Voids"]

    # 2. Additional guide reference classes (Segregation, Efflorescence) from knowledge_base
    for extra_key in ("Segregation", "Efflorescence"):
        if extra_key in BASE_DEFECT_ADVISORY and extra_key not in catalog:
            item = dict(BASE_DEFECT_ADVISORY[extra_key])
            item.pop("slab_strengthening_relevance", None)
            item["defect_name"] = item.get("name", extra_key)
            item["recommendations"] = item.get("recommended_site_inspection") or item.get("suitable_repair_methods", [])[:3]
            item["repair_materials"] = item.get("required_materials_and_equipment") or [
                "Select approved cementitious mortar or surface treatment after field inspection."
            ]
            item["actionable_repair_procedure"] = item.get("suitable_repair_methods", [])
            item["future_monitoring"] = item.get("maintenance_advice", [])
            item["safety_precautions"] = item.get("safety_precautions") or [
                "Use eye, hand, and dust PPE during concrete surface cleaning and repair."
            ]
            item["screening_disclaimer"] = VISUAL_SCREENING_DISCLAIMER
            catalog[extra_key] = item

    # 3. Healthy concrete entry (No repair procedures!)
    catalog["No Defect"] = {
        "defect_name": "No Defect",
        "identified_defect": NO_DEFECT_INFO.get("headline", "NO VISIBLE CONCRETE DEFECT DETECTED"),
        "name": NO_DEFECT_INFO.get("headline", "NO VISIBLE CONCRETE DEFECT DETECTED"),
        "category": "Healthy Surface Screening",
        "badge_color": "#10b981",
        "description": NO_DEFECT_INFO.get("description", "No visible concrete defect was identified in the submitted image."),
        "possible_causes": [],
        "prevention_methods": NO_DEFECT_INFO.get("recommendations", []),
        "recommendations": NO_DEFECT_INFO.get("recommendations", []),
        "suitable_repair_methods": [],
        "repair_materials": [],
        "actionable_repair_procedure": [],
        "safety_precautions": [NO_DEFECT_INFO.get("safety_note", "")],
        "future_monitoring": NO_DEFECT_INFO.get("recommendations", []),
        "actionable_repair_advisor": None,
        "screening_disclaimer": VISUAL_SCREENING_DISCLAIMER,
    }
    return catalog


DEFECT_ADVISORY_CATALOG = _build_catalog()


def _to_float(val):
    try:
        if val is None or str(val).strip() == "":
            return None
        return float(str(val).strip())
    except Exception:
        return None


def assess_inspection_priority(defect_name, outcome_code, measurements=None):
    """
    Separate Inspection Priority Engine (Section 12).
    Never determines structural severity from AI confidence alone!
    Uses optional field measurements & site observations:
        - crack_width_mm, defect_depth_mm, defect_length_mm,
        - defect_location, reinforcement_exposure, water_leakage,
        - is_increasing, member_type
    """
    m = measurements or {}

    if outcome_code == "NO_DEFECT":
        return {
            "priority_category": "Low inspection priority",
            "color_key": "green",
            "summary": "No visible concrete defect was identified in the submitted image. Continue routine periodic inspection.",
            "serious_defect_warning": None,
            "requires_engineer_approval": False,
            "observations_recorded": [],
            "structural_disclaimer": "This visual check does not confirm that the entire structure is free of internal or unseen defects.",
        }

    if outcome_code in ("UNKNOWN", "UNCERTAIN", "IMAGE_QUALITY_INSUFFICIENT", "REJECTED"):
        return {
            "priority_category": "Further inspection required",
            "color_key": "grey",
            "summary": "Unable to identify the concrete defect confidently. Physical on-site inspection or a clearer image is required.",
            "serious_defect_warning": None,
            "requires_engineer_approval": True,
            "observations_recorded": [],
            "structural_disclaimer": VISUAL_SCREENING_DISCLAIMER,
        }

    width_mm = _to_float(m.get("crack_width_mm"))
    depth_mm = _to_float(m.get("defect_depth_mm"))
    length_mm = _to_float(m.get("defect_length_mm"))
    location = str(m.get("defect_location", "")).strip()
    rebar_exp = str(m.get("reinforcement_exposure", "Not sure")).strip().lower()
    leakage = str(m.get("water_leakage", "Not sure")).strip().lower()
    increasing = str(m.get("is_increasing", "Not sure")).strip().lower()
    member_type = str(m.get("member_type", "")).strip()

    recorded = []
    if member_type:
        recorded.append(f"Structural member: {member_type}")
    if location:
        recorded.append(f"Location: {location}")
    if width_mm is not None:
        recorded.append(f"Crack / opening width: {width_mm:.2f} mm")
    if depth_mm is not None:
        recorded.append(f"Defect depth: {depth_mm:.1f} mm")
    if length_mm is not None:
        recorded.append(f"Defect length: {length_mm:.1f} mm")
    if rebar_exp in ("yes", "no"):
        recorded.append(f"Reinforcement exposed: {rebar_exp.title()}")
    if leakage in ("yes", "no"):
        recorded.append(f"Water leakage observed: {leakage.title()}")
    if increasing in ("yes", "no"):
        recorded.append(f"Defect increasing/active: {increasing.title()}")

    has_any_measurement = any([
        width_mm is not None,
        depth_mm is not None,
        length_mm is not None,
        rebar_exp in ("yes", "no"),
        leakage in ("yes", "no"),
        increasing in ("yes", "no"),
    ])

    if not has_any_measurement:
        return {
            "priority_category": "Further inspection required",
            "color_key": "orange",
            "summary": "Severity requires further inspection. Enter crack width, depth, reinforcement exposure, or leakage findings for refined prioritization.",
            "serious_defect_warning": (
                "Structural engineer inspection and approval required before repair."
                if defect_name in ("Spalling", "Honeycombing")
                else None
            ),
            "requires_engineer_approval": defect_name in ("Spalling", "Honeycombing"),
            "observations_recorded": recorded,
            "structural_disclaimer": "Actual structural severity is never determined from AI confidence score alone.",
        }

    # Check high-priority structural hazard triggers
    primary_member = member_type.lower() in ("beam", "column", "foundation", "slab", "pier", "retaining wall")
    high_triggers = []
    if rebar_exp == "yes":
        high_triggers.append("Exposed reinforcement bars reported")
    if leakage == "yes":
        high_triggers.append("Active water leakage reported")
    if increasing == "yes":
        high_triggers.append("Progressive / actively increasing deterioration reported")
    if width_mm is not None and width_mm > 0.30:
        high_triggers.append(f"Width ({width_mm:.2f} mm) exceeds 0.30 mm engineering review cue")
    if depth_mm is not None and depth_mm >= 15.0:
        high_triggers.append(f"Depth ({depth_mm:.1f} mm) indicates cover/deep deterioration")
    if primary_member and defect_name in ("Spalling", "Honeycombing") and (depth_mm is None or depth_mm >= 10.0):
        high_triggers.append(f"{defect_name} on primary load-bearing member ({member_type})")

    if high_triggers:
        return {
            "priority_category": "High inspection priority",
            "color_key": "red",
            "summary": "High inspection priority based on site indicators: " + "; ".join(high_triggers) + ".",
            "serious_defect_warning": "Structural engineer inspection and approval required before repair.",
            "requires_engineer_approval": True,
            "observations_recorded": recorded,
            "structural_disclaimer": "Actual structural severity requires physical engineering evaluation.",
        }

    # Moderate triggers
    mod_triggers = []
    if width_mm is not None and 0.15 <= width_mm <= 0.30:
        mod_triggers.append(f"Crack width ({width_mm:.2f} mm) requires dormant/active monitoring")
    if depth_mm is not None and 5.0 <= depth_mm < 15.0:
        mod_triggers.append(f"Shallow-to-moderate cover depth ({depth_mm:.1f} mm)")
    if defect_name in ("Honeycombing", "Spalling", "Void", "Voids"):
        mod_triggers.append(f"{defect_name} requires physical perimeter sounding")

    if mod_triggers:
        return {
            "priority_category": "Moderate inspection priority",
            "color_key": "orange",
            "summary": "Moderate inspection priority: " + "; ".join(mod_triggers) + ".",
            "serious_defect_warning": None,
            "requires_engineer_approval": False,
            "observations_recorded": recorded,
            "structural_disclaimer": "Verify depth and cover conditions on site before selecting repair materials.",
        }

    return {
        "priority_category": "Low inspection priority",
        "color_key": "orange",
        "summary": "Minor superficial geometry reported with no rebar exposure, leakage, or growth. Verify and seal/monitor as preventive maintenance.",
        "serious_defect_warning": None,
        "requires_engineer_approval": False,
        "observations_recorded": recorded,
        "structural_disclaimer": "Confirm stability periodically and re-inspect if dimensions increase.",
    }


def get_defect_advisory(defect_name, outcome_status=None):
    """
    Returns structured defect engineering information ONLY for detected defects or healthy concrete.
    Strictly returns None for UNKNOWN / UNCERTAIN / IMAGE_QUALITY_INSUFFICIENT / REJECTED.
    """
    blocked_statuses = {
        "UNKNOWN",
        "UNCERTAIN",
        "IMAGE_QUALITY_INSUFFICIENT",
        "REJECTED",
    }
    if outcome_status in blocked_statuses or defect_name in (None, "", "Unknown", "UNKNOWN", "Uncertain", "Unavailable"):
        return None

    return DEFECT_ADVISORY_CATALOG.get(defect_name)
