/**
 * AI ENABLED CONCRETE DEFECT DETECTION AND REPAIR ADVISOR APP
 * Frontend Controller for:
 * - Dashboard & 6-tab Navigation
 * - Hardened Concrete Detection (Upload, Capture, Live Camera, Field Measurements, Actionable Repair Advisor)
 * - Fresh Concrete Assessment (Image, Camera, Video Frame Extraction, Guided Observations)
 * - Prevention and Repair Guide
 * - Detection History (Search, Individual Delete, Direct PDF Download)
 * - Inspection Reports (PDF Export)
 */

let currentSelectedFile = null;
let currentBase64Data = null;
let currentSampleName = null;
let currentImageLabel = "Uploaded/Captured Photo";
let lastHardenedResult = null;

let freshImageFile = null;
let freshImageBase64 = null;
let freshSelectedFrameCues = null;
let lastFreshResult = null;

let reportImageBase64 = null;
let cameraTarget = "hardened";
let cameraStream = null;
let knowledgeBaseData = {};
let deferredInstallPrompt = null;
const LOCAL_HISTORY_KEY = "concrete_advisor_history_v1";

const CLASS_COLORS = {
    "Segregation": "#f59e0b",
    "Honeycombing": "#ea580c",
    "Spalling": "#dc2626",
    "Crack": "#f97316",
    "Void": "#7c3aed",
    "Voids": "#7c3aed",
    "Efflorescence": "#0284c7",
    "Bleeding": "#0ea5e9",
    "No Defect": "#10b981",
};

document.addEventListener("DOMContentLoaded", () => {
    initNavigation();
    initHardenedInputs();
    initFreshInputs();
    loadKnowledgeBase();
    loadAssessmentHistory();
    resetReportMeta();
    initPwaInstallSupport();
});

function initPwaInstallSupport() {
    if ("serviceWorker" in navigator) {
        navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(() => {});
    }
    const installBtn = document.getElementById("pwa-install-btn");
    const iosHint = document.getElementById("ios-pwa-hint");
    const isIos = /iphone|ipad|ipod/i.test(navigator.userAgent || "");
    const isStandalone = window.matchMedia("(display-mode: standalone)").matches || window.navigator.standalone === true;
    if (iosHint && isIos && !isStandalone) {
        iosHint.style.display = "block";
    }
    window.addEventListener("beforeinstallprompt", e => {
        e.preventDefault();
        deferredInstallPrompt = e;
        if (installBtn && !isStandalone) {
            installBtn.style.display = "inline-flex";
        }
    });
    window.addEventListener("appinstalled", () => {
        deferredInstallPrompt = null;
        if (installBtn) installBtn.style.display = "none";
    });
}

async function installPwaApp() {
    if (!deferredInstallPrompt) {
        alert("To install on iPhone/iPad: tap Share in Safari and choose 'Add to Home Screen'. On Android Chrome: use browser menu -> 'Install app'.");
        return;
    }
    deferredInstallPrompt.prompt();
    try { await deferredInstallPrompt.userChoice; } catch (_) {}
    deferredInstallPrompt = null;
    const btn = document.getElementById("pwa-install-btn");
    if (btn) btn.style.display = "none";
}

function resetReportMeta() {
    const repDate = document.getElementById("rep_date");
    const repId = document.getElementById("rep_id");
    const now = new Date();
    if (repDate && !repDate.value) repDate.value = now.toISOString().slice(0, 16).replace("T", " ");
    if (repId && !repId.value) repId.value = generateInspectionId();
}

function generateInspectionId() {
    const d = new Date();
    const ymd = d.toISOString().slice(0, 10).replace(/-/g, "");
    const hm = d.toTimeString().slice(0, 8).replace(/:/g, "");
    return `INSP-${ymd}-${hm}`;
}

function toggleNavMenu() {
    const drawer = document.getElementById("nav-drawer");
    const backdrop = document.getElementById("nav-drawer-backdrop");
    const btn = document.getElementById("nav-hamburger-btn");
    if (!drawer) return;
    const isOpen = drawer.classList.toggle("open");
    if (backdrop) backdrop.classList.toggle("open", isOpen);
    if (btn) btn.setAttribute("aria-expanded", isOpen ? "true" : "false");
}

function closeNavMenu() {
    const drawer = document.getElementById("nav-drawer");
    const backdrop = document.getElementById("nav-drawer-backdrop");
    const btn = document.getElementById("nav-hamburger-btn");
    if (drawer) drawer.classList.remove("open");
    if (backdrop) backdrop.classList.remove("open");
    if (btn) btn.setAttribute("aria-expanded", "false");
}

function initNavigation() {
    document.querySelectorAll(".nav-tab").forEach(tab => {
        tab.addEventListener("click", () => switchTab(tab.getAttribute("data-target")));
    });
    document.addEventListener("keydown", e => {
        if (e.key === "Escape") closeNavMenu();
    });
}

function switchTab(targetId) {
    closeNavMenu();
    document.querySelectorAll(".nav-tab").forEach(t => {
        t.classList.toggle("active", t.getAttribute("data-target") === targetId);
    });
    document.querySelectorAll(".tab-content").forEach(content => {
        content.classList.toggle("active", content.id === targetId);
    });
    window.scrollTo({ top: 0, behavior: "smooth" });
}

// ============================================================================
// 1. HARDENED CONCRETE DETECTION
// ============================================================================

function initHardenedInputs() {
    const dropZone = document.getElementById("drop-zone");
    const fileInput = document.getElementById("file-input");
    const mobileCam = document.getElementById("mobile-camera-input");

    if (dropZone) {
        ["dragenter", "dragover"].forEach(ev => {
            dropZone.addEventListener(ev, e => {
                e.preventDefault(); e.stopPropagation();
                dropZone.classList.add("dragover");
            });
        });
        ["dragleave", "drop"].forEach(ev => {
            dropZone.addEventListener(ev, e => {
                e.preventDefault(); e.stopPropagation();
                dropZone.classList.remove("dragover");
            });
        });
        dropZone.addEventListener("drop", e => {
            if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                handleSelectedFile(e.dataTransfer.files[0]);
            }
        });
        dropZone.addEventListener("click", e => {
            if (e.target.tagName !== "BUTTON") fileInput.click();
        });
    }

    if (fileInput) {
        fileInput.addEventListener("change", e => {
            if (e.target.files && e.target.files.length > 0) handleSelectedFile(e.target.files[0]);
        });
    }
    if (mobileCam) {
        mobileCam.addEventListener("change", e => {
            if (e.target.files && e.target.files.length > 0) handleSelectedFile(e.target.files[0]);
        });
    }
}

function handleSelectedFile(file) {
    const validTypes = ["image/jpeg", "image/png", "image/jpg"];
    if (!validTypes.includes(file.type) && !file.name.match(/\.(jpe?g|png)$/i)) {
        alert("Unsupported file format. Please upload a JPG, JPEG, or PNG image.");
        return;
    }
    currentSelectedFile = file;
    currentBase64Data = null;
    currentSampleName = null;
    currentImageLabel = file.name || "Gallery Upload";

    const reader = new FileReader();
    reader.onload = ev => {
        displayPreview(ev.target.result);
        document.getElementById("analyse-btn").disabled = false;
        resetResults();
    };
    reader.readAsDataURL(file);
}

function testSample(sampleName) {
    currentSelectedFile = null;
    currentBase64Data = null;
    currentSampleName = sampleName;
    currentImageLabel = sampleName;
    displayPreview(`/static/images/samples/${sampleName}`);
    document.getElementById("analyse-btn").disabled = false;
    resetResults();
    runAnalysis();
}

function displayPreview(src) {
    const preWrap = document.getElementById("input-preview-wrap");
    const preThumb = document.getElementById("input-preview-thumb");
    const preName = document.getElementById("selected-image-name");
    if (preThumb) preThumb.src = src;
    if (preName) preName.innerText = currentImageLabel || "Ready";
    if (preWrap) preWrap.style.display = "block";

    const ph = document.getElementById("placeholder-viewport");
    const over = document.getElementById("overlay-image");
    const expl = document.getElementById("expl-image");
    if (ph) ph.style.display = "none";
    if (over) over.style.display = "none";
    if (expl) expl.style.display = "none";

    const img = document.getElementById("preview-image");
    if (img) {
        img.src = src;
        img.style.display = "block";
    }
    const vt = document.getElementById("view-toggles");
    const cvb = document.getElementById("cv-metrics-bar");
    if (vt) vt.style.display = "none";
    if (cvb) cvb.style.display = "none";
}

function toggleImageView(mode) {
    const orig = document.getElementById("preview-image");
    const over = document.getElementById("overlay-image");
    const expl = document.getElementById("expl-image");
    [orig, over, expl].forEach(el => { if (el) el.style.display = "none"; });
    ["btn-show-original", "btn-show-overlay", "btn-show-expl"].forEach(id => {
        const b = document.getElementById(id);
        if (b) b.classList.remove("active");
    });

    if (mode === "overlay" && over && over.src) {
        over.style.display = "block";
        document.getElementById("btn-show-overlay").classList.add("active");
    } else if (mode === "expl" && expl && expl.src) {
        expl.style.display = "block";
        document.getElementById("btn-show-expl").classList.add("active");
    } else {
        if (orig) orig.style.display = "block";
        document.getElementById("btn-show-original").classList.add("active");
    }
}

function clearInspection() {
    currentSelectedFile = null;
    currentBase64Data = null;
    currentSampleName = null;
    lastHardenedResult = null;
    const fi = document.getElementById("file-input");
    const mc = document.getElementById("mobile-camera-input");
    if (fi) fi.value = "";
    if (mc) mc.value = "";

    const preWrap = document.getElementById("input-preview-wrap");
    const preThumb = document.getElementById("input-preview-thumb");
    if (preWrap) preWrap.style.display = "none";
    if (preThumb) preThumb.src = "";

    ["preview-image", "overlay-image", "expl-image"].forEach(id => {
        const el = document.getElementById(id);
        if (el) { el.style.display = "none"; el.src = ""; }
    });
    const ph = document.getElementById("placeholder-viewport");
    const vt = document.getElementById("view-toggles");
    const cvb = document.getElementById("cv-metrics-bar");
    if (ph) ph.style.display = "flex";
    if (vt) vt.style.display = "none";
    if (cvb) cvb.style.display = "none";
    document.getElementById("analyse-btn").disabled = true;
    resetResults();
}

function resetResults() {
    document.getElementById("rejection-banner").style.display = "none";
    document.getElementById("results-dashboard").style.display = "none";
}

function collectHardenedMeasurements() {
    return {
        member_type: document.getElementById("m_member_type")?.value || "",
        defect_location: document.getElementById("m_location")?.value || "",
        crack_width_mm: document.getElementById("m_width")?.value || "",
        defect_depth_mm: document.getElementById("m_depth")?.value || "",
        defect_length_mm: document.getElementById("m_length")?.value || "",
        reinforcement_exposure: document.getElementById("m_rebar")?.value || "Not sure",
        water_leakage: document.getElementById("m_leakage")?.value || "Not sure",
        is_increasing: document.getElementById("m_increasing")?.value || "Not sure",
    };
}

function runAnalysis() {
    if (!currentSelectedFile && !currentBase64Data && !currentSampleName) return;

    document.getElementById("loading-overlay").style.display = "flex";
    document.getElementById("analyse-btn").disabled = true;
    resetResults();

    const measurements = collectHardenedMeasurements();
    let fetchPromise;
    if (currentSelectedFile) {
        const fd = new FormData();
        fd.append("image", currentSelectedFile);
        fd.append("measurements", JSON.stringify(measurements));
        fetchPromise = fetch("/api/predict", { method: "POST", body: fd });
    } else if (currentBase64Data) {
        fetchPromise = fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image_base64: currentBase64Data, measurements }),
        });
    } else {
        fetchPromise = fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ sample_name: currentSampleName, measurements }),
        });
    }

    fetchPromise
        .then(async r => {
            const payload = await r.json().catch(() => null);
            if (!r.ok || !payload) {
                const msg = (payload && payload.message) ? payload.message : `Server error (HTTP ${r.status})`;
                throw new Error(msg);
            }
            return payload;
        })
        .then(data => {
            document.getElementById("loading-overlay").style.display = "none";
            document.getElementById("analyse-btn").disabled = false;
            lastHardenedResult = data;
            renderHardenedResult(data);
        })
        .catch(err => {
            console.error("Hardened prediction API error:", err);
            document.getElementById("loading-overlay").style.display = "none";
            document.getElementById("analyse-btn").disabled = false;
            resetResults();
            alert("Prediction request failed: " + err.message);
        });
}

function refreshInspectionPriority() {
    if (!lastHardenedResult) return;
    const measurements = collectHardenedMeasurements();
    fetch("/api/inspection-priority", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            defect_name: lastHardenedResult.predicted_defect,
            outcome_code: lastHardenedResult.outcome_code,
            measurements,
        }),
    })
        .then(r => r.json())
        .then(res => {
            if (res.status === "success" && res.inspection_priority) {
                lastHardenedResult.inspection_priority = res.inspection_priority;
                renderPriorityCard(res.inspection_priority, lastHardenedResult.outcome_code);
            }
        });
}

function renderPriorityCard(prio, outcomeCode) {
    const card = document.getElementById("inspection-priority-card");
    if (!prio) { card.style.display = "none"; return; }
    card.style.display = "block";

    const box = document.getElementById("priority-banner-box");
    const badge = document.getElementById("priority-category-badge");
    const urgentFlag = document.getElementById("priority-urgent-flag");

    const colKey = prio.color_key || "orange";
    box.className = `priority-box priority-${colKey}`;
    badge.className = `priority-pill pill-${colKey}`;
    badge.innerText = prio.priority_category || "Further inspection required";

    if (prio.serious_defect_warning) {
        urgentFlag.style.display = "inline-flex";
    } else {
        urgentFlag.style.display = "none";
    }

    document.getElementById("priority-summary-text").innerText = prio.summary || "";
    fillList("priority-observations-list", prio.observations_recorded || []);
    document.getElementById("priority-disclaimer-text").innerText = prio.structural_disclaimer || "";

    const advSerious = document.getElementById("serious-engineer-banner");
    if (advSerious) {
        advSerious.style.display = (prio.requires_engineer_approval && outcomeCode === "DETECTED") ? "flex" : "none";
    }
}

function renderHardenedResult(data) {
    if (!data || typeof data !== "object") {
        resetResults();
        alert("Empty prediction response received from server.");
        return;
    }
    if (data.status === "error") {
        resetResults();
        alert(data.message || "Error inspecting image.");
        return;
    }
    if (data.outcome_code === "DETECTED" && (!data.predicted_defect || !data.confidence_display || !data.advisory)) {
        console.error("Incomplete DETECTED payload:", data);
        resetResults();
        alert("Prediction payload incomplete — defect name or confidence score missing. Never displaying an empty detection.");
        return;
    }

    try {

    // Quality insufficient or non-concrete surface -> Outcome C card
    if (!data.validation_passed) {
        const rejBanner = document.getElementById("rejection-banner");
        document.getElementById("rejection-title").innerText =
            data.unable_to_identify_message || "Unable to identify the defect confidently. Please upload a clearer image.";
        document.getElementById("rejection-reason").innerText =
            (data.status_message || data.message || "") + (data.technical_reason ? ` — ${data.technical_reason}` : "");
        fillList("rejection-instructions", data.unable_to_identify_instructions || [
            "Capture a clearer image.",
            "Maintain sufficient lighting.",
            "Move closer to the affected area.",
            "Keep the concrete surface visible.",
            "Upload another image.",
            "Request manual inspection if uncertainty continues.",
        ]);
        document.getElementById("rejection-badge").innerText = data.status_message || "Outcome C: Unable to Identify";
        rejBanner.style.display = "flex";
        rejBanner.scrollIntoView({ behavior: "smooth", block: "start" });
        return;
    }

    document.getElementById("rejection-banner").style.display = "none";
    const dashEl = document.getElementById("results-dashboard");
    dashEl.style.display = "flex";
    if (data.original_image) {
        const pImg = document.getElementById("preview-image");
        if (pImg) { pImg.src = data.original_image; pImg.style.display = "block"; }
    }

    if (data.inspection_overlay) {
        document.getElementById("overlay-image").src = data.inspection_overlay;
        document.getElementById("view-toggles").style.display = "flex";
    }

    const explBtn = document.getElementById("btn-show-expl");
    const explNoteBox = document.getElementById("visual-expl-note-box");
    if (data.visual_explanation && data.visual_explanation.available && data.visual_explanation.heatmap_image) {
        document.getElementById("expl-image").src = data.visual_explanation.heatmap_image;
        explBtn.style.display = "inline-block";
        explNoteBox.style.display = "block";
        document.getElementById("visual-expl-method").innerText = data.visual_explanation.method;
        document.getElementById("visual-expl-disclaimer").innerText = data.visual_explanation.disclaimer || "";
    } else {
        explBtn.style.display = "none";
        explNoteBox.style.display = "none";
    }

    if (data.cv_stats) {
        document.getElementById("val-edge-density").innerText = (data.cv_stats.edge_pixel_ratio * 100).toFixed(1) + "%";
        document.getElementById("val-cavities").innerText = data.cv_stats.detected_cavities;
        document.getElementById("val-brightness").innerText = data.cv_stats.mean_surface_brightness + "/255";
        const qMetrics = (data.quality_report && data.quality_report.metrics) || {};
        document.getElementById("val-sharpness").innerText = qMetrics.canon_laplacian_var !== undefined ? qMetrics.canon_laplacian_var : "OK";
        document.getElementById("cv-metrics-bar").style.display = "flex";
    }

    const code = data.outcome_code || "DETECTED";
    const prio = data.inspection_priority || {};
    const statusBanner = document.getElementById("analysis-status-banner");
    const statusText = document.getElementById("analysis-status-text");
    const statusSub = document.getElementById("analysis-status-sub");
    const statusIcon = document.getElementById("analysis-status-icon");
    statusBanner.className = "status-banner";

    const unableBox = document.getElementById("unable-instructions-box");

    if (code === "UNKNOWN" || code === "UNCERTAIN") {
        // Grey for uncertain/unsupported predictions
        statusBanner.classList.add("status-grey-uncertain");
        statusIcon.innerHTML = '<i class="fa-solid fa-circle-question"></i>';
        const fallbackMsg = "Unable to confidently identify the defect. Please upload a clearer image or request manual inspection.";
        statusText.innerText = data.unable_to_identify_message || data.message || fallbackMsg;
        const reasons = (data.uncertainty_details && data.uncertainty_details.uncertainty_reasons || []).join(" ");
        const topPair = (data.uncertainty_details && data.uncertainty_details.top_class && data.second_probable_class)
            ? `Closest candidates: ${data.uncertainty_details.top_class} (${Number(data.confidence_score || 0).toFixed(1)}%) vs ${data.second_probable_class} (${Number(data.second_score || 0).toFixed(1)}%). `
            : "";
        statusSub.innerText = topPair + (reasons || "Prediction lacks sufficient evidence. Do not classify as No Defect.");
        unableBox.style.display = "block";
        fillList("unable-instructions-list", data.unable_to_identify_instructions || []);
    } else if (code === "NO_DEFECT") {
        // Green for healthy concrete
        statusBanner.classList.add("status-green-healthy");
        statusIcon.innerHTML = '<i class="fa-solid fa-circle-check"></i>';
        statusText.innerText = data.outcome_headline || "NO VISIBLE CONCRETE DEFECT DETECTED";
        statusSub.innerText = data.outcome_description || "No visible concrete defect was identified in the submitted image.";
        unableBox.style.display = "none";
    } else {
        // Orange for standard defect, Red if High inspection priority
        if (prio.color_key === "red") {
            statusBanner.classList.add("status-red-urgent");
            statusIcon.innerHTML = '<i class="fa-solid fa-triangle-exclamation"></i>';
        } else {
            statusBanner.classList.add("status-orange-inspect");
            statusIcon.innerHTML = '<i class="fa-solid fa-clipboard-check"></i>';
        }
        statusText.innerText = data.status_message || "DEFECT DETECTED – REVIEW REQUIRED";
        statusSub.innerText = "Outcome A: Concrete defect classified. Review causes, prevention, and actionable repair procedure below.";
        unableBox.style.display = "none";
    }

    const defectName = data.predicted_defect || "Unknown";
    const advisory = data.advisory;
    const unableFallback = "Unable to confidently identify the defect. Please upload a clearer image or request manual inspection.";
    document.getElementById("result-defect-name").innerText =
        data.is_no_defect ? "No visible concrete defect detected."
        : ((code === "UNCERTAIN" || code === "UNKNOWN") ? unableFallback : defectName);
    document.getElementById("result-defect-desc").innerText =
        data.is_no_defect ? (data.outcome_description || "No visible concrete defect was identified in the submitted image.")
        : (advisory ? (advisory.description || "") : "Insufficient certainty or unsupported condition; manual concrete inspection is required.");

    const badgeCat = document.getElementById("result-badge-category");
    badgeCat.innerText = advisory ? (advisory.category || "Hardened Concrete") : code;

    const secondPill = document.getElementById("second-class-pill");
    if (data.second_probable_class) {
        secondPill.style.display = "inline-flex";
        document.getElementById("second-class-text").innerText =
            `2nd Probable: ${data.second_probable_class} (${Number(data.second_score || 0).toFixed(1)}%) | Margin: ${Number(data.score_margin || 0).toFixed(1)}%`;
    } else {
        secondPill.style.display = "none";
    }

    if (data.confidence_display) {
        document.getElementById("result-conf-score").innerText = data.confidence_display;
        document.getElementById("confidence-box").style.display = "block";
    } else {
        document.getElementById("confidence-box").style.display = "none";
    }

    // Healthy banner & probability distribution
    const probBox = document.getElementById("probability-breakdown-box");
    const soundBanner = document.getElementById("sound-concrete-banner");
    if (data.is_no_defect) {
        soundBanner.style.display = "block";
        document.getElementById("sound-concrete-desc").innerText = data.outcome_description || "No visible concrete defect was identified in the submitted image.";
        fillList("sound-recommendations-list", (advisory && advisory.recommendations) || []);
        probBox.style.display = "none";
    } else {
        soundBanner.style.display = "none";
        if (data.class_probabilities && Object.keys(data.class_probabilities).length > 0) {
            probBox.style.display = "block";
            renderProbabilityBars(data.class_probabilities, code === "DETECTED" ? defectName : "");
        } else {
            probBox.style.display = "none";
        }
    }

    // Card 11: Inspection Priority
    renderPriorityCard(prio, code);

    // Cards 6-14: Outcome A Defect Advisory & ACTIONABLE REPAIR RECOMMENDATIONS
    const advWrapper = document.getElementById("hardened-advisory-wrapper");
    if (!advisory || code !== "DETECTED") {
        advWrapper.style.display = "none";
    } else {
        advWrapper.style.display = "block";
        fillList("causes-list", advisory.possible_causes);
        fillList("prevention-list", advisory.prevention_methods || advisory.suitable_prevention_measures);
        fillList("corrective-measures-list", advisory.corrective_measures || advisory.recommendations || []);
        fillList("recommendations-list", advisory.recommendations || advisory.recommended_site_inspection);
        fillList("materials-list", advisory.repair_materials || []);
        fillList("equipment-list", (advisory.actionable_repair_advisor && advisory.actionable_repair_advisor.required_tools) || advisory.required_materials_and_equipment || []);
        fillList("engineer-req-list", advisory.when_structural_engineer_required || []);
        fillList("safety-list", advisory.safety_precautions);
        fillList("monitoring-list", advisory.future_monitoring || advisory.maintenance_advice);
        fillList("is-code-list", advisory.is_code_references || advisory.engineering_references || []);

        const ar = advisory.actionable_repair_advisor || {};
        document.getElementById("ar-immediate").innerText = ar.immediate_action || "";
        fillList("ar-inspection", ar.required_inspection || advisory.recommendations || []);
        document.getElementById("ar-method").innerText = ar.recommended_repair_method || "";
        fillList("ar-tools", ar.required_tools || []);
        fillList("ar-steps", ar.step_by_step_repair_procedure || advisory.actionable_repair_procedure || []);
        document.getElementById("ar-curing").innerText = ar.curing_requirements || "";
        fillList("ar-verification", ar.quality_verification || []);
    }
    dashEl.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (renderErr) {
        console.error("Result rendering error:", renderErr);
        resetResults();
        alert("Display error while rendering prediction result: " + renderErr.message);
    }
}

function fillList(elId, items) {
    const ul = document.getElementById(elId);
    if (!ul) return;
    ul.innerHTML = "";
    (items || []).forEach(txt => {
        const li = document.createElement("li");
        li.textContent = txt;
        ul.appendChild(li);
    });
}

function renderProbabilityBars(probDict, selectedClass) {
    const container = document.getElementById("prob-bars-container");
    container.innerHTML = "";
    Object.entries(probDict)
        .sort((a, b) => b[1] - a[1])
        .forEach(([cls, prob]) => {
            const isTop = cls === selectedClass;
            const color = CLASS_COLORS[cls] || "#f59e0b";
            const item = document.createElement("div");
            item.className = "prob-item";
            item.innerHTML = `
                <div class="prob-label-row">
                    <span style="color: ${isTop ? color : "#cbd5e1"}; font-weight: ${isTop ? "700" : "500"};">
                        ${cls} ${isTop ? '<i class="fa-solid fa-check"></i>' : ""}
                    </span>
                    <span style="font-family: var(--font-mono); color: ${color};">${Number(prob).toFixed(1)}%</span>
                </div>
                <div class="prob-track"><div class="prob-fill" style="width: ${prob}%; background: ${color};"></div></div>
            `;
            container.appendChild(item);
        });
}

// ============================================================================
// Shared Live Camera Modal (Hardened + Fresh)
// ============================================================================

function openCameraModal(target = "hardened") {
    cameraTarget = target;
    const modal = document.getElementById("camera-modal");
    const video = document.getElementById("camera-video");
    modal.style.display = "flex";

    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
        navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 } } })
            .then(stream => {
                cameraStream = stream;
                video.srcObject = stream;
            })
            .catch(err => {
                alert("Could not access live camera: " + err.message + ". Use Capture Image instead.");
                closeCameraModal();
            });
    } else {
        alert("Live camera stream not supported in this browser. Use Capture Image instead.");
        closeCameraModal();
    }
}

function closeCameraModal() {
    const modal = document.getElementById("camera-modal");
    const video = document.getElementById("camera-video");
    if (cameraStream) {
        cameraStream.getTracks().forEach(t => t.stop());
        cameraStream = null;
    }
    video.srcObject = null;
    modal.style.display = "none";
}

function captureCameraSnapshot() {
    const video = document.getElementById("camera-video");
    const canvas = document.getElementById("camera-canvas");
    if (!video.videoWidth) return;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    const b64 = canvas.toDataURL("image/jpeg", 0.9);
    closeCameraModal();

    if (cameraTarget === "fresh") {
        freshImageFile = null;
        freshImageBase64 = b64;
        freshSelectedFrameCues = null;
        showFreshImagePreview(b64);
    } else {
        currentSelectedFile = null;
        currentBase64Data = b64;
        currentSampleName = null;
        currentImageLabel = "Camera Snapshot";
        displayPreview(b64);
        document.getElementById("analyse-btn").disabled = false;
        resetResults();
        runAnalysis();
    }
}

// ============================================================================
// 2. FRESH CONCRETE AI RISK PREDICTION (IMAGE-ONLY, SEPARATE MODULE)
// ============================================================================

function initFreshInputs() {
    const imgIn = document.getElementById("fresh-image-input");
    const camIn = document.getElementById("fresh-mobile-cam");
    const vidIn = document.getElementById("fresh-video-input");
    const dropZone = document.getElementById("fresh-drop-zone");

    if (dropZone) {
        ["dragenter", "dragover"].forEach(ev => {
            dropZone.addEventListener(ev, e => {
                e.preventDefault(); e.stopPropagation();
                dropZone.classList.add("dragover");
            });
        });
        ["dragleave", "drop"].forEach(ev => {
            dropZone.addEventListener(ev, e => {
                e.preventDefault(); e.stopPropagation();
                dropZone.classList.remove("dragover");
            });
        });
        dropZone.addEventListener("drop", e => {
            if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                handleFreshFileSelected(e.dataTransfer.files[0]);
            }
        });
    }

    [imgIn, camIn].forEach(el => {
        if (!el) return;
        el.addEventListener("change", e => {
            if (e.target.files && e.target.files.length > 0) {
                handleFreshFileSelected(e.target.files[0]);
            }
        });
    });

    if (vidIn) {
        vidIn.addEventListener("change", e => {
            if (e.target.files && e.target.files.length > 0) {
                handleFreshVideoSelected(e.target.files[0]);
            }
        });
    }
}

function handleFreshVideoSelected(file) {
    const wrap = document.getElementById("fresh-video-frames-wrap");
    const grid = document.getElementById("fresh-video-frames-grid");
    const loader = document.getElementById("fresh-loading-overlay");
    if (!file.name.match(/\.(mp4|mov|avi|webm)$/i)) {
        alert("Unsupported video format. Please upload an MP4, MOV, or AVI site clip.");
        return;
    }
    if (loader) loader.style.display = "flex";
    const fd = new FormData();
    fd.append("video", file);
    fetch("/api/fresh/extract-frames", { method: "POST", body: fd })
        .then(async r => {
            const payload = await r.json().catch(() => null);
            if (!r.ok || !payload || payload.status === "error") {
                throw new Error((payload && payload.message) || `Video extraction error (HTTP ${r.status})`);
            }
            return payload;
        })
        .then(data => {
            if (loader) loader.style.display = "none";
            if (!grid || !wrap) return;
            grid.innerHTML = "";
            wrap.style.display = "block";
            const frames = data.frames || [];
            frames.forEach((fr, idx) => {
                const card = document.createElement("button");
                card.type = "button";
                card.className = "btn btn-sm btn-outline";
                card.style.cssText = "display:flex; flex-direction:column; align-items:center; gap:0.25rem; padding:0.35rem;";
                card.innerHTML = `<img src="${fr.image_base64}" style="width:72px; height:52px; object-fit:cover; border-radius:4px;"><span style="font-size:0.7rem;">Frame #${idx + 1} (${fr.timestamp_sec || 0}s)</span>`;
                card.onclick = () => {
                    freshImageFile = null;
                    freshImageBase64 = fr.image_base64;
                    freshSelectedFrameCues = fr.visual_cues || null;
                    showFreshImagePreview(fr.image_base64);
                };
                grid.appendChild(card);
            });
            if (frames.length > 0) {
                freshImageFile = null;
                freshImageBase64 = frames[0].image_base64;
                freshSelectedFrameCues = frames[0].visual_cues || null;
                showFreshImagePreview(frames[0].image_base64);
            }
        })
        .catch(err => {
            if (loader) loader.style.display = "none";
            alert("Video frame extraction failed: " + err.message);
        });
}

function collectFreshObservations() {
    return {
        coarse_separation: document.getElementById("f_coarse_sep")?.value || "Not sure",
        bleeding_water: document.getElementById("f_bleeding")?.value || "Not sure",
        cracks_over_rebar: document.getElementById("f_rebar_cracks")?.value || "Not sure",
        stiffening_observed: document.getElementById("f_stiffening")?.value || "Not sure",
        slump_initial_mm: document.getElementById("f_slump_init")?.value || "",
        slump_current_mm: document.getElementById("f_slump_curr")?.value || "",
        time_elapsed_min: document.getElementById("f_elapsed_min")?.value || "",
        concrete_temp_c: document.getElementById("f_temp_c")?.value || "",
    };
}

function handleFreshFileSelected(file) {
    if (!file.name.match(/\.(jpe?g|png)$/i) && !file.type.startsWith("image/")) {
        alert("Unsupported file format. Please upload a valid JPG, JPEG, or PNG fresh concrete image.");
        return;
    }
    freshImageFile = file;
    freshSelectedFrameCues = null;
    const reader = new FileReader();
    reader.onload = ev => {
        freshImageBase64 = ev.target.result;
        showFreshImagePreview(freshImageBase64);
    };
    reader.readAsDataURL(file);
}

function showFreshImagePreview(src) {
    const placeholder = document.getElementById("fresh-placeholder");
    const preview = document.getElementById("fresh-selected-preview");
    const overlay = document.getElementById("fresh-cue-overlay");
    if (placeholder) placeholder.style.display = "none";
    if (overlay) { overlay.style.display = "none"; overlay.src = ""; }
    if (preview) { preview.src = src; preview.style.display = "block"; }
    const btn = document.getElementById("fresh-analyse-btn");
    if (btn) btn.disabled = false;
    const toggles = document.getElementById("fresh-view-toggles");
    if (toggles) toggles.style.display = "none";
    const cvBar = document.getElementById("fresh-cv-bar");
    if (cvBar) cvBar.style.display = "none";
    const rej = document.getElementById("fresh-rejection-banner");
    if (rej) rej.style.display = "none";
    const panel = document.getElementById("fresh-results-panel");
    if (panel) panel.style.display = "none";
}

function toggleFreshView(mode) {
    const orig = document.getElementById("fresh-selected-preview");
    const over = document.getElementById("fresh-cue-overlay");
    const b1 = document.getElementById("fresh-btn-orig");
    const b2 = document.getElementById("fresh-btn-overlay");
    if (b1) b1.classList.toggle("active", mode === "original");
    if (b2) b2.classList.toggle("active", mode === "overlay");
    if (mode === "overlay" && over && over.src) {
        if (orig) orig.style.display = "none";
        over.style.display = "block";
    } else {
        if (over) over.style.display = "none";
        if (orig) orig.style.display = "block";
    }
}

function resetFreshForm() {
    freshImageFile = null;
    freshImageBase64 = null;
    freshSelectedFrameCues = null;
    lastFreshResult = null;
    const imgIn = document.getElementById("fresh-image-input");
    const camIn = document.getElementById("fresh-mobile-cam");
    const vidIn = document.getElementById("fresh-video-input");
    if (imgIn) imgIn.value = "";
    if (camIn) camIn.value = "";
    if (vidIn) vidIn.value = "";
    const vidWrap = document.getElementById("fresh-video-frames-wrap");
    if (vidWrap) vidWrap.style.display = "none";
    const preview = document.getElementById("fresh-selected-preview");
    const overlay = document.getElementById("fresh-cue-overlay");
    if (preview) { preview.style.display = "none"; preview.src = ""; }
    if (overlay) { overlay.style.display = "none"; overlay.src = ""; }
    const placeholder = document.getElementById("fresh-placeholder");
    if (placeholder) placeholder.style.display = "flex";
    const toggles = document.getElementById("fresh-view-toggles");
    if (toggles) toggles.style.display = "none";
    const cvBar = document.getElementById("fresh-cv-bar");
    if (cvBar) cvBar.style.display = "none";
    const rej = document.getElementById("fresh-rejection-banner");
    if (rej) rej.style.display = "none";
    const panel = document.getElementById("fresh-results-panel");
    if (panel) panel.style.display = "none";
    const btn = document.getElementById("fresh-analyse-btn");
    if (btn) btn.disabled = true;
}

function runFreshRiskAnalysis() {
    if (!freshImageFile && !freshImageBase64) {
        alert("Please upload or capture a fresh concrete photo first.");
        return;
    }

    const loader = document.getElementById("fresh-loading-overlay");
    const btn = document.getElementById("fresh-analyse-btn");
    if (loader) loader.style.display = "flex";
    if (btn) btn.disabled = true;
    document.getElementById("fresh-rejection-banner").style.display = "none";
    document.getElementById("fresh-results-panel").style.display = "none";

    const observations = collectFreshObservations();
    let reqPromise;
    if (freshImageFile) {
        const fd = new FormData();
        fd.append("image", freshImageFile);
        fd.append("observations", JSON.stringify(observations));
        reqPromise = fetch("/api/fresh/predict-risk", { method: "POST", body: fd });
    } else {
        reqPromise = fetch("/api/fresh/predict-risk", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image_base64: freshImageBase64, observations }),
        });
    }

    reqPromise
        .then(async r => {
            const payload = await r.json().catch(() => null);
            if (!r.ok || !payload) {
                throw new Error((payload && payload.message) || `Server error (HTTP ${r.status})`);
            }
            return payload;
        })
        .then(data => {
            if (loader) loader.style.display = "none";
            if (btn) btn.disabled = false;
            lastFreshResult = data;
            renderFreshResults(data);
        })
        .catch(err => {
            if (loader) loader.style.display = "none";
            if (btn) btn.disabled = false;
            console.error("Fresh concrete AI risk error:", err);
            alert("Fresh concrete analysis failed: " + err.message);
        });
}

function _riskBadgeStyle(riskLevel) {
    if (riskLevel === "High apparent risk") return { cls: "pill-red", banner: "status-red-urgent", icon: "fa-triangle-exclamation" };
    if (riskLevel === "Moderate apparent risk") return { cls: "pill-orange", banner: "status-orange-inspect", icon: "fa-exclamation-circle" };
    if (riskLevel === "Low apparent risk") return { cls: "pill-cyan", banner: "status-orange-inspect", icon: "fa-eye" };
    return { cls: "pill-grey", banner: "status-grey-uncertain", icon: "fa-circle-question" };
}

function renderFreshResults(data) {
    if (!data.validation_passed) {
        const rej = document.getElementById("fresh-rejection-banner");
        document.getElementById("fresh-rej-title").innerText = data.message || "Unable to verify fresh concrete surface.";
        document.getElementById("fresh-rej-reason").innerText = data.technical_reason || "Upload a clearer, well-lit fresh concrete photo.";
        rej.style.display = "flex";
        return;
    }

    if (data.cue_overlay_image) {
        document.getElementById("fresh-cue-overlay").src = data.cue_overlay_image;
        document.getElementById("fresh-view-toggles").style.display = "flex";
    }
    if (data.visual_cues) {
        const vc = data.visual_cues;
        document.getElementById("fval-water").innerText = (vc.water_accumulation_ratio * 100).toFixed(1) + "%";
        document.getElementById("fval-paste").innerText = vc.paste_luminance_std;
        document.getElementById("fval-pores").innerText = vc.visible_air_pockets;
        document.getElementById("fval-edges").innerText = (vc.surface_edge_density * 100).toFixed(1) + "%";
        document.getElementById("fresh-cv-bar").style.display = "flex";
    }

    const panel = document.getElementById("fresh-results-panel");
    const body = document.getElementById("fresh-results-body");
    panel.style.display = "block";

    const st = _riskBadgeStyle(data.overall_risk_level);
    const esc = s => String(s || "").replace(/[&<>"']/g, m => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
    const liList = arr => (arr || []).map(x => `<li>${esc(x)}</li>`).join("");

    let defectCardsHtml = (data.potential_future_defects || []).map(d => {
        const rs = _riskBadgeStyle(d.risk_level);
        return `
            <div class="advisory-card" style="border-left: 4px solid var(--border-subtle);">
                <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:0.5rem; flex-wrap:wrap; margin-bottom:0.5rem;">
                    <h4 style="margin:0;">${esc(d.defect_name)}</h4>
                    <span class="priority-pill ${rs.cls}">${esc(d.risk_level)}</span>
                </div>
                <p style="font-size:0.78rem; color:var(--text-muted); margin-bottom:0.45rem;"><strong>Status:</strong> ${esc(d.assessment_status)}</p>
                <p style="font-size:0.83rem; color:var(--text-sub); margin-bottom:0.5rem;">${esc((d.visible_supporting_evidence || [])[0] || "")}</p>
                <strong style="font-size:0.8rem; color:var(--civil-cyan);">Prevention Advice:</strong>
                <ul class="advisory-list" style="margin-top:0.25rem;">${liList(d.prevention_recommendations)}</ul>
            </div>
        `;
    }).join("");

    body.innerHTML = `
        <div class="status-banner ${st.banner}" style="margin-bottom:1rem;">
            <div style="font-size:1.45rem;"><i class="fa-solid ${st.icon}"></i></div>
            <div>
                <h4 style="font-family:var(--font-heading);">4. Overall Risk Level: ${esc(data.overall_risk_level)}</h4>
                <p style="font-size:0.84rem; margin-top:0.2rem;">${esc(data.experimental_banner)}</p>
            </div>
        </div>

        <div class="advisory-cards-grid" style="margin-bottom:1.1rem;">
            <div class="advisory-card">
                <h4><i class="fa-solid fa-magnifying-glass-chart" style="color:var(--civil-cyan);"></i> 1. Image Analysis Summary</h4>
                <p style="font-size:0.86rem; color:var(--text-sub);">${esc(data.image_analysis_summary)}</p>
            </div>
            <div class="advisory-card">
                <h4><i class="fa-solid fa-eye" style="color:#f59e0b;"></i> 2. Currently Visible Defect(s)</h4>
                <ul class="advisory-list">${liList(data.currently_visible_defects)}</ul>
            </div>
        </div>

        <h4 style="color:var(--civil-cyan); margin:0.75rem 0; font-family:var(--font-heading);">3. Fresh &amp; Potential Future Defect Risk Cards</h4>
        <div class="advisory-cards-grid" style="margin-bottom:1.2rem;">
            ${defectCardsHtml}
        </div>

        <div class="advisory-cards-grid">
            <div class="advisory-card">
                <h4><i class="fa-solid fa-clipboard-list" style="color:#38bdf8;"></i> 5. Visible Supporting Evidence</h4>
                <ul class="advisory-list">${liList(data.visible_supporting_evidence)}</ul>
            </div>
            <div class="advisory-card">
                <h4><i class="fa-solid fa-circle-question" style="color:#f59e0b;"></i> 6. Possible Causes</h4>
                <ul class="advisory-list">${liList(data.possible_causes)}</ul>
            </div>
            <div class="advisory-card">
                <h4><i class="fa-solid fa-bolt" style="color:#ef4444;"></i> 7. Immediate Preventive Actions</h4>
                <ul class="advisory-list">${liList(data.immediate_preventive_actions)}</ul>
            </div>
            <div class="advisory-card">
                <h4><i class="fa-solid fa-shield-heart" style="color:#10b981;"></i> 8. Prevention Recommendations</h4>
                <ul class="advisory-list">${liList(data.prevention_recommendations)}</ul>
            </div>
            <div class="advisory-card">
                <h4><i class="fa-solid fa-wrench" style="color:#a855f7;"></i> 9. Actionable Corrective Recommendations</h4>
                <ul class="advisory-list">${liList(data.actionable_corrective_recommendations)}</ul>
            </div>
            <div class="advisory-card">
                <h4><i class="fa-solid fa-vial" style="color:#0ea5e9;"></i> 10. Recommended Engineering Tests</h4>
                <ul class="advisory-list">${liList(data.recommended_engineering_tests)}</ul>
            </div>
            <div class="advisory-card" style="grid-column:1 / -1;">
                <h4><i class="fa-solid fa-book" style="color:var(--civil-cyan);"></i> Relevant IS Code References</h4>
                <ul class="advisory-list">${liList(data.is_code_references)}</ul>
            </div>
        </div>

        <div class="note-box" style="margin-top:1rem;">
            <i class="fa-solid fa-triangle-exclamation"></i>
            <div><strong>11. Limitations of Image Assessment:</strong> ${esc(data.limitations_of_image_assessment)}</div>
        </div>
    `;

    panel.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ============================================================================
// 3. PREVENTION AND REPAIR GUIDE
// ============================================================================

function loadKnowledgeBase() {
    fetch("/api/knowledge-base")
        .then(r => r.json())
        .then(data => {
            knowledgeBaseData = data;
            renderKnowledgeBase("hardened");
        })
        .catch(err => console.warn("KB load error:", err));
}

function filterKnowledgeBase(mode, btnEl) {
    if (btnEl) {
        document.querySelectorAll(".kb-tab-btn").forEach(b => b.classList.remove("active"));
        btnEl.classList.add("active");
    }
    renderKnowledgeBase(mode);
}

function renderKnowledgeBase(mode) {
    const container = document.getElementById("kb-cards-container");
    if (!container || !knowledgeBaseData) return;
    container.innerHTML = "";

    const hardenedDict = knowledgeBaseData.hardened_concrete || {};
    const freshDict = knowledgeBaseData.fresh_concrete || {};

    if (mode === "hardened" || mode === "all") {
        const hdr = document.createElement("h3");
        hdr.style.cssText = "color: var(--safety-amber); margin: 0.5rem 0 1rem 0; font-family: var(--font-heading);";
        hdr.innerText = "HARDENED CONCRETE PREVENTION & REPAIR GUIDE";
        container.appendChild(hdr);

        Object.entries(hardenedDict).forEach(([key, item]) => {
            if (key === "Voids") return; // Avoid duplicate card since Voids aliases Void
            const color = item.badge_color || "#f59e0b";
            const block = document.createElement("div");
            block.className = "kb-defect-block";
            block.innerHTML = `
                <div class="kb-defect-header">
                    <div>
                        <span class="class-chip" style="background:${color}26; color:${color};">${item.category || "Hardened Concrete"}</span>
                        <h3>${item.defect_name || item.name || key}</h3>
                    </div>
                </div>
                <p style="color:var(--text-sub); margin-bottom:1.1rem;">${item.description || ""}</p>
                <div class="advisory-cards-grid">
                    <div class="advisory-card"><h4>Possible Causes</h4><ul class="advisory-list">${(item.possible_causes || []).map(x => `<li>${x}</li>`).join("")}</ul></div>
                    <div class="advisory-card"><h4>Prevention Methods</h4><ul class="advisory-list">${(item.prevention_methods || []).map(x => `<li>${x}</li>`).join("")}</ul></div>
                    <div class="advisory-card"><h4>Recommendations</h4><ul class="advisory-list">${(item.recommendations || item.recommended_site_inspection || []).map(x => `<li>${x}</li>`).join("")}</ul></div>
                    <div class="advisory-card"><h4>Repair Materials</h4><ul class="advisory-list">${(item.repair_materials || item.required_materials_and_equipment || []).map(x => `<li>${x}</li>`).join("")}</ul></div>
                    <div class="advisory-card" style="grid-column:1 / -1;"><h4>Actionable Repair Procedure</h4><ul class="advisory-list">${(item.actionable_repair_procedure || item.suitable_repair_methods || []).map(x => `<li>${x}</li>`).join("")}</ul></div>
                    <div class="advisory-card"><h4>Safety Precautions</h4><ul class="advisory-list">${(item.safety_precautions || []).map(x => `<li>${x}</li>`).join("")}</ul></div>
                    <div class="advisory-card"><h4>Future Monitoring</h4><ul class="advisory-list">${(item.future_monitoring || item.maintenance_advice || []).map(x => `<li>${x}</li>`).join("")}</ul></div>
                </div>
            `;
            container.appendChild(block);
        });
    }

    if (mode === "fresh" || mode === "all") {
        const hdr = document.createElement("h3");
        hdr.style.cssText = "color: var(--civil-cyan); margin: 1.5rem 0 1rem 0; font-family: var(--font-heading);";
        hdr.innerText = "FRESH CONCRETE PREVENTION & CORRECTIVE GUIDE (PLACEMENT STAGE)";
        container.appendChild(hdr);

        Object.entries(freshDict).forEach(([key, item]) => {
            const block = document.createElement("div");
            block.className = "kb-defect-block";
            block.style.borderColor = "rgba(56,189,248,0.3)";
            block.innerHTML = `
                <div class="kb-defect-header">
                    <div>
                        <span class="class-chip" style="background:rgba(56,189,248,0.18); color:#38bdf8;">Fresh Concrete</span>
                        <h3>${item.defect_name}</h3>
                    </div>
                </div>
                <p style="color:var(--text-sub); margin-bottom:1.1rem;">${item.defect_description}</p>
                <div class="advisory-cards-grid">
                    <div class="advisory-card"><h4>Possible Causes</h4><ul class="advisory-list">${(item.possible_causes || []).map(x => `<li>${x}</li>`).join("")}</ul></div>
                    <div class="advisory-card"><h4>Prevention Methods</h4><ul class="advisory-list">${(item.prevention_methods || []).map(x => `<li>${x}</li>`).join("")}</ul></div>
                    <div class="advisory-card"><h4>Fresh-Stage Corrective Measures</h4><ul class="advisory-list">${(item.corrective_measures || []).map(x => `<li>${x}</li>`).join("")}</ul></div>
                    <div class="advisory-card"><h4>Safety &amp; Further Inspection</h4><ul class="advisory-list">${(item.safety_precautions || []).concat(item.required_further_inspection || []).map(x => `<li>${x}</li>`).join("")}</ul></div>
                </div>
            `;
            container.appendChild(block);
        });
    }
}

// ============================================================================
// 4. DETECTION HISTORY & 5. INSPECTION REPORTS (PDF)
// ============================================================================

function buildReportPayloadFromHardened(data) {
    const adv = data.advisory || {};
    const prio = data.inspection_priority || {};
    const m = collectHardenedMeasurements();
    const obs = [...(prio.observations_recorded || [])];
    if (data.cv_stats) {
        obs.push(`Edge Density: ${(data.cv_stats.edge_pixel_ratio * 100).toFixed(1)}%, Cavities: ${data.cv_stats.detected_cavities}`);
    }
    if (data.second_probable_class) {
        obs.push(`Model Score: ${data.confidence_display}; 2nd Probable: ${data.second_probable_class} (${data.second_score}%)`);
    }
    const isDetected = data.outcome_code === "DETECTED";
    return {
        project_name: document.getElementById("rep_project")?.value || "Site Concrete Inspection",
        inspection_id: document.getElementById("rep_id")?.value || generateInspectionId(),
        assessment_date: new Date().toISOString().slice(0, 16).replace("T", " "),
        concrete_type: "Hardened Concrete",
        member_type: m.member_type || "Not specified",
        image_ref: currentImageLabel || "Concrete Photo",
        assessment_method: data.assessment_method || "Calibrated Computer Vision Ensemble (Hardened Concrete)",
        detected_defect: data.predicted_defect || "Unable to identify",
        confidence_display: data.confidence_display || "N/A",
        inspection_priority: prio.priority_category || "Further inspection required",
        status_message: data.status_message || "",
        defect_description: data.outcome_description || (adv.description || ""),
        image_base64: data.original_image || null,
        user_observations: obs,
        possible_causes: isDetected ? (adv.possible_causes || []) : [],
        prevention_methods: adv.prevention_methods || [],
        recommendations: adv.recommendations || [],
        corrective_recommendations: isDetected ? (adv.actionable_repair_procedure || adv.suitable_repair_methods || []) : [],
        repair_materials: isDetected ? (adv.repair_materials || []) : [],
        safety_precautions: adv.safety_precautions || [],
        is_code_references: isDetected ? (adv.is_code_references || []) : [],
        future_monitoring: adv.future_monitoring || [],
        limitations: data.screening_disclaimer || "Preliminary visual screening only.",
    };
}

function buildReportPayloadFromFresh(data) {
    const elevated = (data.potential_future_defects || [])
        .filter(c => c.risk_level === "High apparent risk" || c.risk_level === "Moderate apparent risk")
        .map(c => `${c.defect_name} (${c.risk_level})`)
        .join(", ");
    const defectSummary = elevated || `Fresh Concrete Screening (${data.overall_risk_level || "Experimental"})`;
    return {
        project_name: document.getElementById("rep_project")?.value || "Site Concrete Inspection",
        inspection_id: generateInspectionId(),
        assessment_date: new Date().toISOString().slice(0, 16).replace("T", " "),
        concrete_type: "Fresh Concrete",
        member_type: "Fresh Pour / Placement Zone",
        image_ref: "Fresh Concrete Image",
        assessment_method: data.assessment_method || "Experimental Fresh Concrete Computer-Vision Risk Screening",
        detected_defect: defectSummary,
        confidence_display: data.is_experimental ? "Experimental CV Cues (No Validated Fresh Model)" : "Fresh Model",
        inspection_priority: data.overall_risk_level || "Experimental risk check",
        status_message: data.image_analysis_summary || data.ai_model_status,
        defect_description: (data.currently_visible_defects || []).join(" "),
        image_base64: data.original_image || freshImageBase64 || null,
        user_observations: data.visible_supporting_evidence || [],
        possible_causes: data.possible_causes || [],
        prevention_methods: data.prevention_recommendations || [],
        recommendations: data.immediate_preventive_actions || [],
        corrective_recommendations: data.actionable_corrective_recommendations || [],
        repair_materials: [],
        safety_precautions: [
            "Wear alkali-resistant gloves, safety boots, and eye protection around wet fresh concrete.",
            "Do not add extra water or chemicals without an approved mix design and qualified engineer approval."
        ],
        future_monitoring: data.recommended_engineering_tests || [],
        limitations: data.limitations_of_image_assessment || data.limitations,
    };
}

function populateReportForm(payload) {
    document.getElementById("rep_project").value = payload.project_name || "Site Concrete Inspection";
    document.getElementById("rep_id").value = payload.inspection_id || generateInspectionId();
    document.getElementById("rep_date").value = payload.assessment_date || new Date().toISOString().slice(0, 16).replace("T", " ");
    document.getElementById("rep_concrete_type").value = payload.concrete_type || "Hardened Concrete";
    document.getElementById("rep_member_type").value = payload.member_type || "Not specified";
    document.getElementById("rep_method").value = payload.assessment_method || "";
    document.getElementById("rep_defect").value = payload.detected_defect || "";
    document.getElementById("rep_confidence").value = payload.confidence_display || payload.confidence_score || "N/A";
    document.getElementById("rep_priority").value = payload.inspection_priority || "Further inspection required";
    document.getElementById("rep_status").value = payload.status_message || "";
    document.getElementById("rep_desc").value = payload.defect_description || "";

    document.getElementById("rep_observations").value = (payload.user_observations || []).join("\n");
    document.getElementById("rep_causes").value = (payload.possible_causes || []).join("\n");
    document.getElementById("rep_prevention").value = (payload.prevention_methods || []).join("\n");
    document.getElementById("rep_recommendations").value = (payload.recommendations || []).join("\n");
    document.getElementById("rep_corrective").value = (payload.corrective_recommendations || []).join("\n");
    document.getElementById("rep_materials").value = (payload.repair_materials || []).join("\n");
    document.getElementById("rep_safety").value = (payload.safety_precautions || []).join("\n");
    document.getElementById("rep_monitoring").value = (payload.future_monitoring || []).join("\n");
    if (payload.limitations) document.getElementById("rep_limitations").value = payload.limitations;

    reportImageBase64 = payload.image_base64 || null;
    const wrap = document.getElementById("rep-image-preview-wrap");
    if (reportImageBase64) {
        document.getElementById("rep-image-preview").src = reportImageBase64;
        wrap.style.display = "block";
    } else {
        wrap.style.display = "none";
    }
    switchTab("report-section");
}

function sendHardenedToReport() {
    if (!lastHardenedResult) { alert("Run Hardened Concrete Detection first."); return; }
    populateReportForm(buildReportPayloadFromHardened(lastHardenedResult));
}

function sendFreshToReport() {
    if (!lastFreshResult) { alert("Run Fresh Concrete Assessment first."); return; }
    populateReportForm(buildReportPayloadFromFresh(lastFreshResult));
}

function saveCurrentHardenedToHistory() {
    if (!lastHardenedResult) return;
    saveHistoryEntry(buildReportPayloadFromHardened(lastHardenedResult));
}

function saveCurrentFreshToHistory() {
    if (!lastFreshResult) return;
    saveHistoryEntry(buildReportPayloadFromFresh(lastFreshResult));
}

function createSmallThumbnail(b64Src) {
    return new Promise(resolve => {
        if (!b64Src) { resolve(null); return; }
        const img = new Image();
        img.onload = () => {
            const canvas = document.createElement("canvas");
            const scale = Math.min(120 / img.width, 90 / img.height, 1);
            canvas.width = Math.max(1, Math.round(img.width * scale));
            canvas.height = Math.max(1, Math.round(img.height * scale));
            canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
            resolve(canvas.toDataURL("image/jpeg", 0.65));
        };
        img.onerror = () => resolve(null);
        img.src = b64Src;
    });
}

function _readLocalHistory() {
    try {
        const raw = localStorage.getItem(LOCAL_HISTORY_KEY);
        const parsed = raw ? JSON.parse(raw) : [];
        return Array.isArray(parsed) ? parsed : [];
    } catch (_) {
        return [];
    }
}

function _writeLocalHistory(items) {
    try {
        localStorage.setItem(LOCAL_HISTORY_KEY, JSON.stringify((items || []).slice(0, 50)));
    } catch (_) {}
}

function _mergeHistoryLists(serverItems, localItems) {
    const merged = [];
    const seen = new Set();
    [...(serverItems || []), ...(localItems || [])].forEach(it => {
        if (!it || typeof it !== "object") return;
        const key = String(it.inspection_id || it.id || "");
        if (!key || seen.has(key)) return;
        seen.add(key);
        merged.push(it);
    });
    return merged.slice(0, 50);
}

async function saveHistoryEntry(reportPayload) {
    const thumb = await createSmallThumbnail(reportPayload.image_base64);
    const entryPayload = { ...reportPayload, image_base64: thumb };
    const bodyObj = {
        inspection_id: reportPayload.inspection_id,
        timestamp: reportPayload.assessment_date || new Date().toISOString().slice(0, 16).replace("T", " "),
        project_name: reportPayload.project_name,
        concrete_type: reportPayload.concrete_type,
        member_type: reportPayload.member_type,
        image_ref: reportPayload.image_ref,
        image_thumbnail: thumb,
        detected_defect: reportPayload.detected_defect,
        confidence_score: reportPayload.confidence_display,
        inspection_status: reportPayload.status_message,
        assessment_method: reportPayload.assessment_method,
        status_message: reportPayload.status_message,
        recommendations: reportPayload.recommendations,
        repair_procedure: reportPayload.corrective_recommendations,
        report_payload: entryPayload,
    };
    const localNext = _mergeHistoryLists([{ ...bodyObj, id: bodyObj.inspection_id }], _readLocalHistory());
    _writeLocalHistory(localNext);

    fetch("/api/history", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(bodyObj),
    })
        .then(r => r.json())
        .then(res => {
            if (res && res.entry) {
                _writeLocalHistory(_mergeHistoryLists([res.entry], _readLocalHistory()));
            }
            loadAssessmentHistory();
            alert("Saved to Detection History.");
        })
        .catch(() => {
            loadAssessmentHistory();
            alert("Saved locally to device Detection History.");
        });
}

function loadAssessmentHistory() {
    const qRaw = (document.getElementById("history-search-input")?.value || "").trim();
    const q = encodeURIComponent(qRaw);
    const qLower = qRaw.toLowerCase();
    const renderItems = items => {
        const list = document.getElementById("history-list");
        if (!list) return;
        const filtered = qLower
            ? (items || []).filter(it =>
                [
                    it.inspection_id, it.id, it.project_name, it.concrete_type,
                    it.detected_defect, it.inspection_status, it.status_message,
                    it.member_type, it.timestamp
                ].join(" ").toLowerCase().includes(qLower)
            )
            : (items || []);
        if (!filtered.length) {
            list.innerHTML = '<p style="color: var(--text-muted);">No matching inspection records found.</p>';
            return;
        }
        list.innerHTML = "";
        filtered.forEach(item => {
            const div = document.createElement("div");
            div.className = "history-item";

            const leftWrap = document.createElement("div");
            leftWrap.style.cssText = "display:flex; gap:0.85rem; align-items:center;";

            if (item.image_thumbnail) {
                const th = document.createElement("img");
                th.src = item.image_thumbnail;
                th.alt = "Inspection Thumbnail";
                th.style.cssText = "width:64px; height:48px; object-fit:cover; border-radius:6px; border:1px solid var(--border-subtle);";
                leftWrap.appendChild(th);
            }

            const infoDiv = document.createElement("div");
            const isFresh = item.concrete_type === "Fresh Concrete";

            const chip = document.createElement("span");
            chip.className = "class-chip";
            chip.style.background = isFresh ? "rgba(56,189,248,0.18)" : "rgba(245,158,11,0.18)";
            chip.style.color = isFresh ? "#38bdf8" : "#fbbf24";
            chip.textContent = item.concrete_type || "Inspection";

            const titleEl = document.createElement("strong");
            titleEl.style.marginLeft = "0.5rem";
            titleEl.textContent = `${item.detected_defect || "Unknown"} (${item.confidence_score || "N/A"})`;

            const metaEl = document.createElement("div");
            metaEl.style.cssText = "font-size:0.8rem; color:var(--text-muted); margin-top:0.25rem;";
            metaEl.textContent = `ID: ${item.inspection_id || item.id} | Project: ${item.project_name || "Site"} | Member: ${item.member_type || "-"} | ${item.timestamp || ""}`;

            infoDiv.appendChild(chip);
            infoDiv.appendChild(titleEl);
            infoDiv.appendChild(metaEl);
            leftWrap.appendChild(infoDiv);
            div.appendChild(leftWrap);

            const btnGroup = document.createElement("div");
            btnGroup.style.cssText = "display:flex; gap:0.5rem; flex-wrap:wrap;";

            const dlBtn = document.createElement("button");
            dlBtn.className = "btn btn-sm btn-primary";
            dlBtn.innerHTML = '<i class="fa-solid fa-file-arrow-down"></i> PDF';
            dlBtn.onclick = () => triggerPdfDownloadFromPayload(item.report_payload || item);

            const editBtn = document.createElement("button");
            editBtn.className = "btn btn-sm btn-outline";
            editBtn.innerHTML = '<i class="fa-solid fa-pen-to-square"></i> Open';
            editBtn.onclick = () => populateReportForm(item.report_payload || item);

            const delBtn = document.createElement("button");
            delBtn.className = "btn btn-sm btn-danger";
            delBtn.innerHTML = '<i class="fa-solid fa-trash-can"></i> Delete';
            delBtn.onclick = () => deleteHistoryEntry(item.inspection_id || item.id);

            btnGroup.appendChild(dlBtn);
            btnGroup.appendChild(editBtn);
            btnGroup.appendChild(delBtn);
            div.appendChild(btnGroup);
            list.appendChild(div);
        });
    };

    fetch(`/api/history${q ? `?q=${q}` : ""}`)
        .then(r => r.json())
        .then(data => {
            const serverItems = data.history || [];
            if (qRaw) {
                const merged = _mergeHistoryLists(serverItems, _readLocalHistory());
                renderItems(merged);
            } else {
                const merged = _mergeHistoryLists(serverItems, _readLocalHistory());
                _writeLocalHistory(merged);
                renderItems(merged);
            }
        })
        .catch(() => renderItems(_readLocalHistory()));
}

function deleteHistoryEntry(entryId) {
    const filteredLocal = _readLocalHistory().filter(
        h => String(h.id) !== String(entryId) && String(h.inspection_id) !== String(entryId)
    );
    _writeLocalHistory(filteredLocal);
    fetch(`/api/history/${encodeURIComponent(entryId)}`, { method: "DELETE" })
        .then(() => loadAssessmentHistory())
        .catch(() => loadAssessmentHistory());
}

function clearAssessmentHistory() {
    _writeLocalHistory([]);
    fetch("/api/history", { method: "DELETE" })
        .then(() => loadAssessmentHistory())
        .catch(() => loadAssessmentHistory());
}

function triggerPdfDownloadFromPayload(payload) {
    fetch("/api/report/pdf", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
    })
        .then(res => {
            if (!res.ok) throw new Error("Server failed to generate PDF");
            return res.blob();
        })
        .then(blob => {
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = `${(payload.inspection_id || "concrete_inspection_report").replace(/[^a-z0-9_-]/gi, "_")}.pdf`;
            document.body.appendChild(a);
            a.click();
            a.remove();
            window.URL.revokeObjectURL(url);
        })
        .catch(err => alert("PDF generation error: " + err.message));
}

function downloadPdfReport() {
    const lines = id => (document.getElementById(id)?.value || "").split("\n").map(s => s.trim()).filter(Boolean);
    const payload = {
        project_name: document.getElementById("rep_project").value,
        inspection_id: document.getElementById("rep_id").value,
        assessment_date: document.getElementById("rep_date").value,
        concrete_type: document.getElementById("rep_concrete_type").value,
        member_type: document.getElementById("rep_member_type").value,
        detected_defect: document.getElementById("rep_defect").value,
        confidence_display: document.getElementById("rep_confidence").value,
        inspection_priority: document.getElementById("rep_priority").value,
        assessment_method: document.getElementById("rep_method").value,
        status_message: document.getElementById("rep_status").value,
        defect_description: document.getElementById("rep_desc").value,
        image_base64: reportImageBase64,
        user_observations: lines("rep_observations"),
        possible_causes: lines("rep_causes"),
        prevention_methods: lines("rep_prevention"),
        recommendations: lines("rep_recommendations"),
        corrective_recommendations: lines("rep_corrective"),
        repair_materials: lines("rep_materials"),
        safety_precautions: lines("rep_safety"),
        future_monitoring: lines("rep_monitoring"),
        limitations: document.getElementById("rep_limitations").value,
    };
    triggerPdfDownloadFromPayload(payload);
}
