"""
AI-ENABLED CONCRETE DEFECT DETECTION, PREVENTION AND REPAIR ADVISORY APP
PDF Inspection Report Generator (report_generator.py)

Generates multi-page A4 engineering PDF inspection reports using Pillow,
covering Project Title, Inspection ID, Date, Member Type, Image/Frame,
Detected Defect, Confidence Score, Causes, Prevention, Recommendations,
Actionable Repair Procedure, Repair Materials, Safety Precautions,
Limitations, Future Monitoring, and mandatory qualified engineer disclaimer.
"""

import os
import base64
import io
import textwrap
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont


DISCLAIMER = (
    "This AI-assisted assessment is based on visible surface conditions. "
    "Final acceptance, structural safety assessment and repair approval must be carried out by a qualified engineer."
)

PAGE_W, PAGE_H = 1240, 1754  # A4 at ~150 DPI
MARGIN = 70


def _get_fonts():
    """Loads clean TrueType fonts on Windows/Linux with reliable fallback."""
    candidates_bold = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    candidates_reg = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    bold_path = next((p for p in candidates_bold if os.path.exists(p)), None)
    reg_path = next((p for p in candidates_reg if os.path.exists(p)), None)

    if bold_path and reg_path:
        return {
            "h1": ImageFont.truetype(bold_path, 28),
            "h2": ImageFont.truetype(bold_path, 22),
            "h3": ImageFont.truetype(bold_path, 17),
            "body": ImageFont.truetype(reg_path, 16),
            "bold": ImageFont.truetype(bold_path, 16),
            "small": ImageFont.truetype(reg_path, 13),
        }
    default = ImageFont.load_default()
    return {k: default for k in ("h1", "h2", "h3", "body", "bold", "small")}


def _decode_image(b64_uri):
    if not b64_uri:
        return None
    try:
        raw = b64_uri.split(",", 1)[1] if "," in b64_uri else b64_uri
        im = Image.open(io.BytesIO(base64.b64decode(raw)))
        if im.mode != "RGB":
            im = im.convert("RGB")
        return im
    except Exception:
        return None


def generate_assessment_pdf(report_data):
    """Builds a complete multi-page A4 engineering PDF report buffer."""
    fonts = _get_fonts()
    pages = []

    def new_page():
        im = Image.new("RGB", (PAGE_W, PAGE_H), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        pages.append((im, dr))
        return im, dr

    img, draw = new_page()
    y = 48

    # Header bar
    draw.rectangle([0, 0, PAGE_W, 132], fill=(15, 23, 42))
    draw.rectangle([0, 125, PAGE_W, 132], fill=(245, 158, 11))
    draw.text((MARGIN, 24), "AI ENABLED CONCRETE DEFECT DETECTION AND REPAIR ADVISOR APP", fill=(245, 158, 11), font=fonts["small"])
    draw.text((MARGIN, 52), "CONCRETE STRUCTURAL INSPECTION REPORT", fill=(255, 255, 255), font=fonts["h1"])
    y = 152

    def ensure_space(needed_h):
        nonlocal img, draw, y
        if y + needed_h > PAGE_H - 95:
            draw.line([MARGIN, PAGE_H - 65, PAGE_W - MARGIN, PAGE_H - 65], fill=(203, 213, 225), width=1)
            draw.text((MARGIN, PAGE_H - 50), f"Page {len(pages)} | {DISCLAIMER[:92]}", fill=(100, 116, 139), font=fonts["small"])
            img, draw = new_page()
            y = 65

    def write_wrapped(text, font, color=(30, 41, 59), x_offset=0, line_h=23, width_chars=94):
        nonlocal y
        for raw_line in str(text).splitlines():
            wrapped = textwrap.wrap(raw_line, width=width_chars) or [""]
            for line in wrapped:
                ensure_space(line_h + 6)
                draw.text((MARGIN + x_offset, y), line, fill=color, font=font)
                y += line_h

    def section_heading(title):
        nonlocal y
        ensure_space(46)
        y += 8
        draw.rectangle([MARGIN, y, PAGE_W - MARGIN, y + 32], fill=(241, 245, 249))
        draw.rectangle([MARGIN, y, MARGIN + 6, y + 32], fill=(245, 158, 11))
        draw.text((MARGIN + 18, y + 6), title, fill=(15, 23, 42), font=fonts["h3"])
        y += 42

    def bullet_list(items, empty_msg="None recorded / Not applicable for current outcome."):
        if not items:
            write_wrapped(empty_msg, fonts["body"], (100, 116, 139), x_offset=12)
            return
        for item in items:
            write_wrapped(f"• {item}", fonts["body"], (30, 41, 59), x_offset=12, width_chars=90)

    # 1. Project & Inspection Metadata Box
    now = datetime.now()
    project_name = report_data.get("project_name") or "Site Concrete Inspection"
    assessment_date = report_data.get("assessment_date") or now.strftime("%Y-%m-%d %H:%M")
    inspection_id = report_data.get("inspection_id") or f"INSP-{now.strftime('%Y%m%d-%H%M')}"
    member_type = report_data.get("member_type") or "Not specified"
    concrete_type = report_data.get("concrete_type") or "Hardened Concrete"
    assessment_method = report_data.get("assessment_method") or "Visual Inspection"
    detected_defect = report_data.get("detected_defect") or "Not Determined"
    confidence_display = report_data.get("confidence_display") or "N/A (Preliminary / Non-AI)"
    status_message = report_data.get("status_message") or ""
    inspection_priority = report_data.get("inspection_priority") or "Further inspection required"

    meta_rows = [
        ("Project Title:", project_name),
        ("Inspection ID:", inspection_id),
        ("Inspection Date:", assessment_date),
        ("Concrete Stage / Type:", concrete_type),
        ("Structural Member Type:", member_type),
        ("Assessment Method:", assessment_method),
        ("Detected Defect:", detected_defect),
        ("Model Confidence:", confidence_display),
        ("Inspection Priority:", inspection_priority),
        ("Detection Status:", status_message),
    ]
    box_h = len(meta_rows) * 25 + 22
    ensure_space(box_h + 15)
    draw.rectangle([MARGIN, y, PAGE_W - MARGIN, y + box_h], outline=(203, 213, 225), width=2)
    my = y + 12
    for lbl, val in meta_rows:
        draw.text((MARGIN + 16, my), lbl, fill=(71, 85, 105), font=fonts["bold"])
        draw.text((MARGIN + 275, my), str(val)[:72], fill=(15, 23, 42), font=fonts["body"])
        my += 25
    y += box_h + 16

    # 2. Uploaded Photograph / Selected Video Frame
    pil_photo = _decode_image(report_data.get("image_base64"))
    if pil_photo is not None:
        section_heading("UPLOADED CONCRETE IMAGE / SELECTED VIDEO FRAME")
        max_w, max_h = 500, 300
        pw, ph = pil_photo.size
        scale = min(max_w / pw, max_h / ph)
        nw, nh = max(1, int(pw * scale)), max(1, int(ph * scale))
        ensure_space(nh + 24)
        resized_photo = pil_photo.resize((nw, nh), Image.Resampling.LANCZOS)
        img.paste(resized_photo, (MARGIN, y))
        draw.rectangle([MARGIN, y, MARGIN + nw, y + nh], outline=(148, 163, 184), width=1)
        y += nh + 18

    # 3. Defect Description & User Observations
    if report_data.get("defect_description"):
        section_heading("DEFECT DESCRIPTION")
        write_wrapped(report_data["defect_description"], fonts["body"], (30, 41, 59), x_offset=10)

    section_heading("SITE OBSERVATIONS & INSPECTION EVIDENCE")
    bullet_list(report_data.get("user_observations", []))

    # 4. Possible Causes
    section_heading("POSSIBLE CAUSES")
    bullet_list(report_data.get("possible_causes", []))

    # 5. Prevention Methods
    section_heading("PREVENTION METHODS")
    bullet_list(report_data.get("prevention_methods", []))

    # 6. General Recommendations
    if report_data.get("recommendations"):
        section_heading("ENGINEERING RECOMMENDATIONS")
        bullet_list(report_data.get("recommendations", []))

    # 7. Actionable Repair Procedure
    section_heading("ACTIONABLE REPAIR PROCEDURE")
    bullet_list(
        report_data.get("corrective_recommendations", []),
        empty_msg="No repair procedure prescribed (normal concrete or uncertain prediction requiring manual verification).",
    )

    # 8. Suitable Repair Materials
    if report_data.get("repair_materials"):
        section_heading("SUITABLE REPAIR MATERIALS")
        bullet_list(report_data.get("repair_materials", []))

    # 9. Safety Precautions, IS Codes & Future Monitoring
    if report_data.get("safety_precautions"):
        section_heading("SAFETY PRECAUTIONS")
        bullet_list(report_data.get("safety_precautions", []))

    if report_data.get("is_code_references"):
        section_heading("RELEVANT IS CODE REFERENCES (VERIFIED GUIDELINES)")
        bullet_list(report_data.get("is_code_references", []))

    if report_data.get("future_monitoring"):
        section_heading("FUTURE MONITORING")
        bullet_list(report_data.get("future_monitoring", []))

    # 10. Inspection Limitations & Engineer Disclaimer
    section_heading("INSPECTION LIMITATIONS & QUALIFIED ENGINEER DISCLAIMER")
    limitations = report_data.get("limitations") or (
        "Visual surface inspection cannot measure internal concrete strength, subsurface cracking, or reinforcement cross-section loss without site testing."
    )
    write_wrapped(limitations, fonts["body"], (51, 65, 85), x_offset=10)
    y += 10
    ensure_space(82)
    draw.rectangle([MARGIN, y, PAGE_W - MARGIN, y + 72], fill=(254, 243, 199), outline=(245, 158, 11), width=2)
    write_wrapped(f"MANDATORY DISCLAIMER: {DISCLAIMER}", fonts["bold"], (146, 64, 14), x_offset=16, line_h=21, width_chars=86)

    draw.line([MARGIN, PAGE_H - 65, PAGE_W - MARGIN, PAGE_H - 65], fill=(203, 213, 225), width=1)
    draw.text((MARGIN, PAGE_H - 50), f"Page {len(pages)} | ID: {inspection_id} | {assessment_date}", fill=(100, 116, 139), font=fonts["small"])

    out = io.BytesIO()
    pages_imgs = [p[0] for p in pages]
    pages_imgs[0].save(out, format="PDF", resolution=150.0, save_all=True, append_images=pages_imgs[1:])
    return out.getvalue()
