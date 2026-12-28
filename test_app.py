"""
Comprehensive Automated Test Suite for:
AI ENABLED CONCRETE DEFECT DETECTION AND REPAIR ADVISOR APP

Covers Requirement 11:
- Hardened concrete image upload (all 6 dataset defect classes + No Defect)
- Camera capture (JSON base64)
- Non-concrete image rejection
- Quality checks (blurry image, dark image) & invalid file format rejection
- Fresh concrete image upload & guided assessment (hybrid mode without fake AI)
- Fresh concrete video upload & OpenCV frame extraction
- Recommendation generation & separated Hardened / Fresh knowledge base
- Assessment history CRUD
- PDF report generation (Hardened & Fresh with embedded image)
- Complete removal of slab strengthening module
- Mobile responsive viewport & CSS media queries
"""

import os
import sys
import io
import json
import base64
import tempfile
import unittest

# Configure low-memory BLAS before importing numpy/cv2/sklearn
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import cv2
import numpy as np

from app import app, BASE_DIR, HISTORY_PATH, HISTORY_DB_PATH


def _encode_png_bytes(img_bgr):
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok, "Failed to encode test image"
    return io.BytesIO(buf.tobytes())


class ConcreteDefectAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        cls.client = app.test_client()
        cls._orig_history = None
        cls._orig_history_db = None
        if HISTORY_PATH.is_file():
            cls._orig_history = HISTORY_PATH.read_text(encoding="utf-8")
        if HISTORY_DB_PATH.is_file():
            cls._orig_history_db = HISTORY_DB_PATH.read_bytes()

    @classmethod
    def tearDownClass(cls):
        if cls._orig_history is not None:
            HISTORY_PATH.write_text(cls._orig_history, encoding="utf-8")
        elif HISTORY_PATH.is_file():
            HISTORY_PATH.unlink()
        if cls._orig_history_db is not None:
            HISTORY_DB_PATH.write_bytes(cls._orig_history_db)
        elif HISTORY_DB_PATH.is_file():
            HISTORY_DB_PATH.unlink()

    def test_01_homepage_and_slab_strengthening_removed(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        html = res.data.decode("utf-8")

        # Six main navigation tabs, required titles, and mobile viewport
        for expected in [
            "AI ENABLED CONCRETE DEFECT DETECTION AND REPAIR ADVISOR APP",
            "Dashboard",
            "Hardened Concrete Detection",
            "Fresh Concrete Assessment",
            "Fresh Concrete AI Risk Prediction",
            "Prevention and Repair Guide",
            "Detection History",
            "Inspection Reports",
            "About Project",
            "nav-hamburger-btn",
            "ACTIONABLE REPAIR RECOMMENDATIONS",
            "1. Uploaded Image Preview",
            "12. Safety Precautions",
            "Detect Defect",
            "Analyse Concrete",
            '<meta name="viewport"',
        ]:
            self.assertIn(expected, html, f"Missing expected UI text: {expected}")

        # Slab strengthening completely removed
        lower_html = html.lower()
        for forbidden in [
            "rcc slab repair and strengthening",
            "installation of ms steel sections",
            "fixing of wire mesh",
            "guniting",
            "/api/rcc-steps",
            "view rcc slab strengthening",
        ]:
            self.assertNotIn(forbidden, lower_html, f"Forbidden slab strengthening reference found: {forbidden}")

        # Dedicated backend route removed
        rcc_res = self.client.get("/api/rcc-steps")
        self.assertEqual(rcc_res.status_code, 404)

        # Render healthcheck and PWA endpoints (root-scoped SW + Android/iPhone manifest/meta)
        self.assertIn('name="apple-mobile-web-app-capable"', html)
        self.assertIn('href="/manifest.json"', html)
        hz = self.client.get("/healthz")
        self.assertEqual(hz.status_code, 200)
        self.assertTrue(hz.get_json().get("model_loaded"))
        sw = self.client.get("/sw.js")
        self.assertEqual(sw.status_code, 200)
        self.assertEqual(sw.headers.get("Service-Worker-Allowed"), "/")
        mf = self.client.get("/manifest.json")
        self.assertEqual(mf.status_code, 200)
        mf_data = json.loads(mf.data.decode("utf-8"))
        self.assertEqual(mf_data.get("display"), "standalone")
        self.assertEqual(mf_data.get("scope"), "/")

    def test_02_mobile_css_responsive_rules(self):
        css_path = os.path.join(BASE_DIR, "static", "css", "style.css")
        with open(css_path, "r", encoding="utf-8") as f:
            css = f.read()
        self.assertIn("@media", css)
        self.assertNotIn("steps-timeline", css)

    def test_03_knowledge_base_separated_hardened_and_fresh(self):
        res = self.client.get("/api/knowledge-base")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("hardened_concrete", data)
        self.assertIn("fresh_concrete", data)
        self.assertIn("disclaimer", data)
        for cls in ["Crack", "Honeycombing", "Spalling", "Void", "Segregation", "Efflorescence", "No Defect"]:
            self.assertIn(cls, data["hardened_concrete"])
            self.assertNotIn("slab_strengthening_relevance", data["hardened_concrete"][cls])
        for fcls in [
            "Segregation",
            "Bleeding",
            "Plastic Shrinkage Cracking",
            "Plastic Settlement Cracking",
            "Slump Loss",
            "Premature Setting",
        ]:
            self.assertIn(fcls, data["fresh_concrete"])

    def test_04_hardened_upload_and_camera_capture(self):
        samples_dir = os.path.join(BASE_DIR, "static", "images", "samples")
        # Upload Crack sample
        crack_path = os.path.join(samples_dir, "crack_sample.jpg")
        with open(crack_path, "rb") as f:
            res = self.client.post("/api/predict", data={"image": (f, "crack_sample.jpg")}, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["validation_passed"])
        self.assertIn(data["outcome_code"], ("DETECTED", "UNCERTAIN", "NO_DEFECT"))
        self.assertIn("advisory", data)
        self.assertIn("screening_disclaimer", data)

        # Camera base64 capture with Void sample
        void_path = os.path.join(samples_dir, "void_sample.jpg")
        with open(void_path, "rb") as f:
            b64 = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode("utf-8")
        res_cam = self.client.post("/api/predict", json={"image_base64": b64})
        self.assertEqual(res_cam.status_code, 200)
        cam_data = res_cam.get_json()
        self.assertTrue(cam_data["validation_passed"])
        # Verify 4-class MobileNetV3 model active, Voids/Crack/Spalling/Honeycombing supported, and Actionable Repair Advisor + IS Codes exist
        self.assertEqual(cam_data["model_metadata"]["trained_classes"], ["Crack", "Honeycombing", "Spalling", "Voids"])
        self.assertEqual(cam_data["predicted_defect"], "Voids", f"Expected Voids on void_sample.jpg, got {cam_data.get('predicted_defect')}")
        self.assertIn("actionable_repair_advisor", cam_data["advisory"])
        self.assertIn("is_code_references", cam_data["advisory"])
        self.assertEqual(len(cam_data["advisory"]["actionable_repair_advisor"]["step_by_step_repair_procedure"]), 10)
        self.assertEqual(cam_data["inspection_priority"]["priority_category"], "Further inspection required")

        # Verify Spalling & Honeycombing samples return defect-specific advisories (never Crack repair steps!)
        for sample_file, expected_cls in [("spalling_sample.jpg", "Spalling"), ("honeycombing_sample.jpg", "Honeycombing")]:
            sp_path = os.path.join(samples_dir, sample_file)
            with open(sp_path, "rb") as f:
                res_sp = self.client.post("/api/predict", data={"image": (f, sample_file)}, content_type="multipart/form-data")
            self.assertEqual(res_sp.status_code, 200)
            sp_data = res_sp.get_json()
            self.assertEqual(sp_data.get("predicted_defect"), expected_cls)
            self.assertIn("is_code_references", sp_data["advisory"])
            self.assertNotIn("crack", " ".join(sp_data["advisory"]["actionable_repair_procedure"]).lower()[:150])

        # Verify dynamic inspection priority escalation with serious field observations
        prio_res = self.client.post(
            "/api/inspection-priority",
            json={
                "defect_name": "Spalling",
                "outcome_code": "DETECTED",
                "measurements": {
                    "member_type": "Beam",
                    "reinforcement_exposure": "Yes",
                    "water_leakage": "Yes",
                    "defect_depth_mm": "22",
                },
            },
        )
        self.assertEqual(prio_res.status_code, 200)
        prio = prio_res.get_json()["inspection_priority"]
        self.assertEqual(prio["priority_category"], "High inspection priority")
        self.assertEqual(prio["serious_defect_warning"], "Structural engineer inspection and approval required before repair.")

        # Verify unsupported Efflorescence sample is NOT falsely predicted as Efflorescence or Spalling
        eff_path = os.path.join(samples_dir, "efflorescence_sample.jpg")
        with open(eff_path, "rb") as f:
            res_eff = self.client.post("/api/predict", data={"image": (f, "efflorescence_sample.jpg")}, content_type="multipart/form-data")
        self.assertEqual(res_eff.status_code, 200)
        eff_data = res_eff.get_json()
        self.assertIn(eff_data.get("outcome_code"), ("UNKNOWN", "UNCERTAIN"))
        self.assertEqual(
            eff_data.get("message"),
            "Unable to identify the defect confidently. Please upload a clearer image.",
        )

    def test_05_non_concrete_and_invalid_file_rejection(self):
        # Non-concrete sample
        inv_path = os.path.join(BASE_DIR, "static", "images", "samples", "invalid_sample.jpg")
        with open(inv_path, "rb") as f:
            res = self.client.post("/api/predict", data={"image": (f, "invalid_sample.jpg")}, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "rejected")
        self.assertFalse(data["validation_passed"])
        self.assertIn("Unable to verify concrete surface", data["message"])

        # Invalid text file
        res_txt = self.client.post(
            "/api/predict",
            data={"image": (io.BytesIO(b"not an image"), "fake.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res_txt.status_code, 400)
        self.assertEqual(res_txt.get_json()["status"], "error")

    def test_06_image_quality_blur_and_dark_rejection(self):
        sample_path = os.path.join(BASE_DIR, "static", "images", "samples", "crack_sample.jpg")
        img = cv2.imread(sample_path)
        self.assertIsNotNone(img)

        # Severe blur
        blurred = cv2.GaussianBlur(img, (41, 41), 15)
        res_blur = self.client.post(
            "/api/predict",
            data={"image": (_encode_png_bytes(blurred), "blurry.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res_blur.status_code, 200)
        blur_data = res_blur.get_json()
        self.assertEqual(blur_data["status"], "quality_insufficient")
        self.assertEqual(blur_data["outcome_code"], "IMAGE_QUALITY_INSUFFICIENT")

        # Extremely dark
        dark = (img * 0.05).astype(np.uint8)
        res_dark = self.client.post(
            "/api/predict",
            data={"image": (_encode_png_bytes(dark), "dark.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res_dark.status_code, 200)
        dark_data = res_dark.get_json()
        self.assertEqual(dark_data["status"], "quality_insufficient")
        self.assertEqual(dark_data["outcome_code"], "IMAGE_QUALITY_INSUFFICIENT")

    def test_07_low_confidence_unknown_concrete_handling(self):
        # Deterministic gray geometric checkerboard (concrete-toned non-defect OOD pattern)
        chk = ((np.indices((256, 256)).sum(axis=0) // 32) % 2) * 80 + 90
        synth = cv2.cvtColor(chk.astype(np.uint8), cv2.COLOR_GRAY2BGR)

        res = self.client.post(
            "/api/predict",
            data={"image": (_encode_png_bytes(synth), "synthetic_ood.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn(
            data["outcome_code"],
            ("UNKNOWN", "UNCERTAIN"),
            f"Expected UNKNOWN/UNCERTAIN for OOD pattern, got: {data.get('outcome_code')}",
        )
        self.assertEqual(
            data["message"],
            "Unable to identify the defect confidently. Please upload a clearer image.",
        )

        # High-consensus Crack (e.g. 93.1% Crack vs 4.0% Spalling at moderate OOD 3.16) must be accepted as DETECTED
        from uncertainty_detection import evaluate_prediction_uncertainty
        th = {"reliable_prob_min": 0.65, "reliable_margin_min": 0.14, "uncertain_prob_floor": 0.38, "max_entropy_norm": 0.82, "ood_unknown_dist": 3.289, "ood_uncertain_dist": 2.474}
        u_real = evaluate_prediction_uncertainty([0.931, 0.004, 0.040, 0.025], ["Crack", "Honeycombing", "Spalling", "Voids"], ood_distance=3.16, thresholds=th)
        self.assertEqual(u_real["outcome_code"], "DETECTED")
        u_ambig = evaluate_prediction_uncertainty([0.608, 0.250, 0.100, 0.042], ["Crack", "Honeycombing", "Spalling", "Voids"], ood_distance=3.16, thresholds=th)
        self.assertEqual(u_ambig["outcome_code"], "UNCERTAIN")
        self.assertEqual(
            u_ambig["user_message"],
            "Unable to identify the defect confidently. Please upload a clearer image.",
        )

    def test_08_fresh_concrete_image_risk_prediction(self):
        # Build synthetic fresh concrete photo (grey mix with bleed sheen patch + linear plastic tear)
        rng = np.random.default_rng(7)
        fresh_img = rng.normal(125, 16, (256, 256, 3)).clip(45, 220).astype(np.uint8)
        # Keep gray tone natural, add a wet sheen region and surface crack line
        gray = cv2.cvtColor(fresh_img, cv2.COLOR_BGR2GRAY)
        gray[20:90, 20:110] = np.clip(gray[20:90, 20:110].astype(np.int32) + 85, 0, 245).astype(np.uint8)
        cv2.line(gray, (40, 140), (220, 205), 35, 2)
        fresh_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        ok, buf = cv2.imencode(".jpg", fresh_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.assertTrue(ok)
        img_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("utf-8")

        # Image-only prediction (no questionnaire required)
        res = self.client.post("/api/fresh/predict-risk", json={"image_base64": img_b64})
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["outcome_code"], "FRESH_RISK_ASSESSED")
        self.assertTrue(data["is_experimental"])
        self.assertIn(data["overall_risk_level"], ("Low apparent risk", "Moderate apparent risk", "High apparent risk"))

        # Check all 11 dashboard fields & 6 defect cards
        for key in (
            "image_analysis_summary",
            "currently_visible_defects",
            "potential_future_defects",
            "overall_risk_level",
            "visible_supporting_evidence",
            "possible_causes",
            "immediate_preventive_actions",
            "prevention_recommendations",
            "actionable_corrective_recommendations",
            "recommended_engineering_tests",
            "limitations_of_image_assessment",
        ):
            self.assertIn(key, data)

        cards = {c["defect_name"]: c for c in data["potential_future_defects"]}
        self.assertEqual(
            set(cards.keys()),
            {"Segregation", "Crack", "Bleeding", "Honeycombing", "Voids", "Slump Loss", "Premature Setting", "Spalling", "Efflorescence"},
        )
        # Spalling, Efflorescence, Slump Loss (without slump data), Premature Setting (without input) report Insufficient visual evidence
        self.assertEqual(cards["Spalling"]["risk_level"], "Insufficient visual evidence")
        self.assertEqual(cards["Efflorescence"]["risk_level"], "Insufficient visual evidence")
        self.assertEqual(cards["Slump Loss"]["risk_level"], "Insufficient visual evidence")
        self.assertEqual(cards["Premature Setting"]["risk_level"], "Insufficient visual evidence")
        self.assertIn("is_code_references", data)

        # Optional guided slump measurements activate Slump Loss assessment without mandatory questionnaire
        guided_res = self.client.post(
            "/api/fresh/predict-risk",
            json={
                "image_base64": img_b64,
                "observations": {"slump_initial_mm": "125", "slump_current_mm": "60", "stiffening_observed": "Yes"},
            },
        )
        self.assertEqual(guided_res.status_code, 200)
        g_cards = {c["defect_name"]: c for c in guided_res.get_json()["potential_future_defects"]}
        self.assertEqual(g_cards["Slump Loss"]["risk_level"], "High apparent risk")
        self.assertEqual(g_cards["Premature Setting"]["risk_level"], "High apparent risk")

        # Verify actual segregation_sample.jpg ranks Segregation #1, NOT Crack!
        seg_path = os.path.join(BASE_DIR, "static", "images", "samples", "segregation_sample.jpg")
        with open(seg_path, "rb") as sf:
            seg_res = self.client.post("/api/fresh/predict-risk", data={"image": (sf, "segregation_sample.jpg")}, content_type="multipart/form-data")
        self.assertEqual(seg_res.status_code, 200)
        seg_json = seg_res.get_json()
        self.assertEqual(seg_json["potential_future_defects"][0]["defect_name"], "Segregation")

        # Non-concrete image rejection check
        inv_path = os.path.join(BASE_DIR, "static", "images", "samples", "invalid_sample.jpg")
        with open(inv_path, "rb") as f:
            rej_res = self.client.post("/api/fresh/predict-risk", data={"image": (f, "invalid.jpg")}, content_type="multipart/form-data")
        self.assertEqual(rej_res.status_code, 200)
        self.assertEqual(rej_res.get_json()["status"], "rejected")

        # Blurry fresh image rejection check
        blur_res = self.client.post(
            "/api/fresh/predict-risk",
            data={"image": (_encode_png_bytes(cv2.GaussianBlur(fresh_bgr, (41, 41), 15)), "blur.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(blur_res.status_code, 200)
        self.assertEqual(blur_res.get_json()["outcome_code"], "IMAGE_QUALITY_INSUFFICIENT")

        # Invalid file format rejection
        bad_res = self.client.post(
            "/api/fresh/predict-risk",
            data={"image": (io.BytesIO(b"bad"), "notes.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_res.status_code, 400)

    def test_09_fresh_concrete_video_frame_extraction(self):
        # Verify backward-compatible video extraction endpoint & updated status
        fd, tmp_video = tempfile.mkstemp(suffix=".avi")
        os.close(fd)
        try:
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(tmp_video, fourcc, 6.0, (160, 120))
            self.assertTrue(writer.isOpened(), "VideoWriter failed to open MJPG AVI")
            rng = np.random.default_rng(42)
            for i in range(12):
                frame = rng.normal(120 + i * 2, 18, (120, 160, 3)).clip(20, 235).astype(np.uint8)
                writer.write(frame)
            writer.release()

            with open(tmp_video, "rb") as vf:
                res = self.client.post(
                    "/api/fresh/extract-frames",
                    data={"video": (vf, "fresh_pour_test.avi")},
                    content_type="multipart/form-data",
                )
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertEqual(data["status"], "success")
            self.assertGreaterEqual(len(data["extracted_frames"]), 2)
            self.assertTrue(data["extracted_frames"][0]["image_base64"].startswith("data:image/jpeg;base64,"))
            self.assertIn("Experimental", data["ai_status"])

            # Invalid video format check
            bad_res = self.client.post(
                "/api/fresh/extract-frames",
                data={"video": (io.BytesIO(b"bad"), "clip.txt")},
                content_type="multipart/form-data",
            )
            self.assertEqual(bad_res.status_code, 400)
        finally:
            if os.path.exists(tmp_video):
                os.remove(tmp_video)

    def test_10_history_search_delete_and_pdf_report_generation(self):
        # History POST -> GET (search) -> Individual DELETE
        post_res = self.client.post(
            "/api/history",
            json={
                "inspection_id": "INSP-UNIT-001",
                "project_name": "Unit Test Bridge Pier",
                "concrete_type": "Hardened Concrete",
                "member_type": "Pier",
                "detected_defect": "Void",
                "confidence_score": "69.3%",
                "inspection_status": "DEFECT DETECTED – REVIEW REQUIRED",
                "assessment_method": "Visual AI + Uncertainty Screening",
                "status_message": "DEFECT DETECTED – REVIEW REQUIRED",
                "report_payload": {"project_name": "Unit Test Bridge Pier", "inspection_id": "INSP-UNIT-001"},
            },
        )
        self.assertEqual(post_res.status_code, 200)
        search_res = self.client.get("/api/history?q=Bridge")
        self.assertEqual(search_res.status_code, 200)
        history = search_res.get_json()["history"]
        self.assertTrue(any(h.get("inspection_id") == "INSP-UNIT-001" for h in history))

        # Individual DELETE
        del_res = self.client.delete("/api/history/INSP-UNIT-001")
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(del_res.get_json()["deleted"], 1)
        after_hist = self.client.get("/api/history").get_json()["history"]
        self.assertFalse(any(h.get("inspection_id") == "INSP-UNIT-001" for h in after_hist))

        # PDF report with embedded image and full Section 15 fields
        sample_path = os.path.join(BASE_DIR, "static", "images", "samples", "void_sample.jpg")
        with open(sample_path, "rb") as f:
            b64 = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode("utf-8")

        pdf_res = self.client.post(
            "/api/report/pdf",
            json={
                "project_name": "Unit Test Bridge Pier",
                "inspection_id": "INSP-UNIT-001",
                "assessment_date": "2026-12-27 12:45",
                "concrete_type": "Hardened Concrete",
                "member_type": "Bridge Pier Column",
                "detected_defect": "Voids",
                "confidence_display": "69.3%",
                "inspection_priority": "Moderate inspection priority",
                "assessment_method": "Visual AI Screening",
                "status_message": "DEFECT DETECTED – REVIEW REQUIRED",
                "defect_description": "Voids are unintended cavities or empty spaces within or on the surface of concrete.",
                "image_base64": b64,
                "user_observations": ["Surface bugholes detected on column face"],
                "possible_causes": ["Entrapped air along formwork"],
                "prevention_methods": ["Adequate internal vibration"],
                "recommendations": ["Inspect the visible cavity"],
                "corrective_recommendations": ["Clean and fill using suitable repair material"],
                "repair_materials": ["Cementitious repair mortar"],
                "safety_precautions": ["Wear protective eyewear and gloves"],
                "future_monitoring": ["Inspect patched cavities during routine walks"],
                "limitations": "Preliminary visual inspection only.",
            },
        )
        self.assertEqual(pdf_res.status_code, 200)
        self.assertEqual(pdf_res.content_type, "application/pdf")
        self.assertTrue(pdf_res.data.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_res.data), 5000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
