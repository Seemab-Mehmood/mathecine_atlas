"""Clinical AI Auditor Workforce Portal logic for MATHECINE Atlas.

Provides throughput-based compensation modeling, a 10-question Clinical AI Auditing
Qualification Sandbox, CSV application persistence, and strictly aggregate statistics.
Incubated at Mathematical Oncology Lab Pakistan (MoLab).
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any
import uuid

HOURLY_RATE_USD: float = 5.00
BENCHMARK_FILES_PER_HOUR: int = 360
RATE_PER_FILE_USD: float = HOURLY_RATE_USD / BENCHMARK_FILES_PER_HOUR
HONEYPOT_RATE: float = 0.05
HONEYPOT_MIN_ACCURACY_PCT: float = 92.0
SANDBOX_PASS_SCORE_PCT: float = 90.0

DEFAULT_APPLICATIONS_CSV: Path = (
    Path(__file__).resolve().parent.parent / "data" / "auditor_applications.csv"
)

APPLICATION_COLUMNS: list[str] = [
    "submission_id",
    "submitted_at_utc",
    "full_name",
    "email",
    "city",
    "country",
    "role_background",
    "specialty_focus",
    "hours_per_week",
    "sandbox_score_pct",
    "sandbox_passed",
    "device_ready",
    "notes",
]

_REQUIRED_APPLICATION_FIELDS: tuple[str, ...] = (
    "full_name",
    "email",
    "city",
    "country",
    "role_background",
    "specialty_focus",
)

_BASIC_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

QUALIFICATION_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": 1,
        "domain": "PHI & Data Privacy",
        "prompt": (
            "During a hospital batch audit in Lahore, you notice a fundus DICOM overlay "
            "contains a 13-digit Pakistani CNIC (35202-XXXXXXX-X) and patient phone number. "
            "What is the mandatory first action under MATHECINE zero-PHI protocol?"
        ),
        "options": [
            "Proceed with grading and email the screenshot to consortium headquarters.",
            "Quarantine the file, flag a Gate-1 PHI breach, and require local de-identification before auditing.",
            "Crop out the patient's name only, leaving the CNIC for duplicate tracking.",
            "Replace the CNIC with the patient's mobile number as an anonymous identifier.",
        ],
        "correct_index": 1,
        "explanation": (
            "MATHECINE enforces strict zero-PHI governance: any direct identifier (CNIC, "
            "phone, MRN, or name) triggers immediate quarantine and local scrubbing before grading."
        ),
    },
    {
        "id": 2,
        "domain": "Ophthalmology / DR Grading",
        "prompt": (
            "Under the International Clinical Diabetic Retinopathy (ICDR) scale used in "
            "referable DR audits, which minimum finding classifies an eye as 'Referable DR' "
            "(positive ground truth = 1)?"
        ),
        "options": [
            "Microaneurysms only (Mild NPDR) with no macular edema.",
            "Normal optic disc with tessellated myopic fundus.",
            "Moderate NPDR or worse, and/or presence of diabetic macular edema (DME).",
            "Only proliferative DR with active vitreous hemorrhage.",
        ],
        "correct_index": 2,
        "explanation": (
            "Standard screening audits define referable DR as Moderate NPDR or worse "
            "(severe NPDR / PDR) and/or sight-threatening diabetic macular edema."
        ),
    },
    {
        "id": 3,
        "domain": "Image Quality & Rejection",
        "prompt": (
            "A rural mobile screening camp submits a handheld retinal photograph where heavy "
            "media opacity and motion blur obscure >60% of the macula and temporal arcades. "
            "How must an auditor label this file?"
        ),
        "options": [
            "Mark image_quality as 'unreadable'/'corrupted' and exclude from ground-truth disease scoring.",
            "Label ground_truth = 0 (No DR) because no hemorrhages are visible.",
            "Copy the AI model's predicted probability as the reference ground truth.",
            "Interpolate the grade from the patient's age and sex.",
        ],
        "correct_index": 0,
        "explanation": (
            "Ungradable images must be flagged as unusable rather than defaulted to negative, "
            "which would artificially distort false-negative and sensitivity estimates."
        ),
    },
    {
        "id": 4,
        "domain": "Radiology / CXR TB Triage",
        "prompt": (
            "In a Chest X-Ray tuberculosis triage audit at a district hospital, an AI model "
            "trained on high-resolution Western PA radiographs drops from 93% to 77% sensitivity "
            "on portable AP bedside films. What phenomenon does this primarily illustrate?"
        ),
        "options": [
            "Label leakage from training data duplication.",
            "Hardware-induced covariate / dataset shift across scanner tiers.",
            "Simpson's paradox caused solely by sample size.",
            "Over-calibration of the negative predictive value.",
        ],
        "correct_index": 1,
        "explanation": (
            "Portable AP devices differ in projection geometry, noise, and contrast compared to "
            "fixed PA units, causing systematic hardware-driven dataset shift."
        ),
    },
    {
        "id": 5,
        "domain": "Calibration & Thresholding",
        "prompt": (
            "A clinical AI model achieves an AUROC of 0.91 at a Multan clinic, yet its "
            "Expected Calibration Error (ECE) is 0.14 and sensitivity at the default 0.50 "
            "threshold is only 74%. What is the most appropriate local remediation?"
        ),
        "options": [
            "Discard the model completely because AUROC 0.91 indicates random guessing.",
            "Raise the decision threshold to 0.90 to increase sensitivity.",
            "Apply local Platt/isotonic probability recalibration and tune the local operating threshold.",
            "Remove all rural cases from the audit dataset until ECE drops below 0.05.",
        ],
        "correct_index": 2,
        "explanation": (
            "High AUROC with poor ECE means ranking discrimination is preserved, so post-hoc "
            "probability recalibration and local threshold tuning can recover target sensitivity."
        ),
    },
    {
        "id": 6,
        "domain": "QA & Honeypot Integrity",
        "prompt": (
            "MATHECINE embeds 5% expert-verified 'honeypot' control files into every audit "
            "stream. If an auditor completes 400 files/hour but achieves 86% honeypot accuracy "
            "(below the 92% QA floor), what happens?"
        ),
        "options": [
            "Full payout is released automatically because throughput exceeded 360 files/hour.",
            "Honeypot accuracy is ignored whenever the auditor has a medical degree.",
            "Only 5% of earnings are deducted while labels are pushed directly to production.",
            "Payout eligibility is paused and the auditor enters QA coaching/recalibration review.",
        ],
        "correct_index": 3,
        "explanation": (
            "MATHECINE enforces a strict >=92% honeypot accuracy gate to prevent speed-over-quality "
            "gaming and guarantee publication-grade ground truth."
        ),
    },
    {
        "id": 7,
        "domain": "Meta-Analysis & Heterogeneity",
        "prompt": (
            "When pooling sensitivity across 8 Pakistani hospitals using the DerSimonian-Laird "
            "random-effects model, MATHECINE Atlas reports I^2 = 79%. How should clinicians "
            "and regulators interpret this value?"
        ),
        "options": [
            "Considerable between-site heterogeneity: site-level performance differs substantially beyond sampling noise.",
            "79% of audited patients tested positive for disease.",
            "The AI model is 79% accurate at every participating hospital.",
            "Fixed-effect pooling should replace random-effects because sites are identical.",
        ],
        "correct_index": 0,
        "explanation": (
            "I^2 >= 75% denotes considerable heterogeneity, indicating that site-specific factors "
            "(hardware tier, rurality, case mix) drive real variation in AI performance."
        ),
    },
    {
        "id": 8,
        "domain": "Oncology / Pathology QA",
        "prompt": (
            "While auditing breast histopathology whole-slide tiles for invasive carcinoma, "
            "you encounter an ambiguous borderline mitotic figure. What is the correct "
            "consensus protocol?"
        ),
        "options": [
            "Guess rapidly to maintain 360 files/hour throughput.",
            "Escalate the tile to secondary specialist adjudication rather than guessing.",
            "Always assign positive malignancy to avoid missing cancer.",
            "Delete the case_id row from the hospital CSV export.",
        ],
        "correct_index": 1,
        "explanation": (
            "Borderline oncology cases must be routed to blinded senior adjudication to keep "
            "reference labels defensible and avoid systematic bias."
        ),
    },
    {
        "id": 9,
        "domain": "Subgroup Fairness & Data Readiness",
        "prompt": (
            "A hospital submits 240 clean, de-identified cases (100% Urban, 0% Rural) for a "
            "national screening audit. Which readiness gate flags the missing rural subgroup?"
        ),
        "options": [
            "Gate 1 — Privacy Guard.",
            "Gate 2 — Schema Integrity.",
            "Gate 3 — Quality Check.",
            "Gate 4 — Subgroup Power.",
        ],
        "correct_index": 3,
        "explanation": (
            "Gate 4 (Subgroup Power) verifies statistical representation across clinical settings "
            "(Urban/Rural), sex, class balance, and hardware devices."
        ),
    },
    {
        "id": 10,
        "domain": "Federated Governance",
        "prompt": (
            "After a hospital runs MATHECINE Lens locally behind its firewall, what artifact "
            "is transmitted to the central MATHECINE Atlas consortium dashboard?"
        ),
        "options": [
            "A strictly de-identified, <=10 KB aggregate Consortium_Summary.json report with zero patient rows.",
            "The raw hospital EHR database including CNICs and patient images.",
            "Individual patient CSV rows with names removed but MRNs retained.",
            "Only the vendor's global FDA marketing brochure.",
        ],
        "correct_index": 0,
        "explanation": (
            "MATHECINE's federated architecture shares only compact (<=10 KB) zero-PHI aggregate "
            "summaries while raw clinical data stays permanently on hospital premises."
        ),
    },
]


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    cleaned = str(value).replace("\r", " ").replace("\n", " ")
    return " ".join(cleaned.split()).strip()


def calculate_auditor_earnings(
    files_per_hour: int,
    hours_per_week: float,
    honeypot_accuracy_pct: float,
    usd_to_pkr: float = 278.0,
) -> dict[str, Any]:
    """Calculate piece-rate earnings, honeypot workload, and QA payout eligibility."""
    fph = int(files_per_hour)
    hpw = float(hours_per_week)
    acc = float(honeypot_accuracy_pct)
    fx = float(usd_to_pkr)

    if fph < 0:
        raise ValueError("files_per_hour must be >= 0.")
    if hpw < 0.0:
        raise ValueError("hours_per_week must be >= 0.")
    if not (0.0 <= acc <= 100.0):
        raise ValueError("honeypot_accuracy_pct must be between 0.0 and 100.0.")
    if fx <= 0.0:
        raise ValueError("usd_to_pkr must be > 0.")

    exact_hourly_usd = fph * RATE_PER_FILE_USD
    exact_weekly_usd = exact_hourly_usd * hpw
    exact_monthly_usd = exact_weekly_usd * 4.0

    files_per_week = int(round(fph * hpw))
    honeypot_files_per_hour = round(fph * HONEYPOT_RATE, 2)
    honeypot_files_per_week = round(files_per_week * HONEYPOT_RATE, 2)
    benchmark_ratio_pct = round((fph / float(BENCHMARK_FILES_PER_HOUR)) * 100.0, 2)

    qa_eligible = bool(acc >= HONEYPOT_MIN_ACCURACY_PCT)
    if acc >= 96.0:
        qa_status = "Senior QA Tier Eligible (>=96% Honeypot Accuracy)"
    elif qa_eligible:
        qa_status = "Active Paid Tier (>=92% Honeypot Accuracy)"
    elif acc >= 85.0:
        qa_status = "Coaching Review (<92% QA Floor — Payout Paused)"
    else:
        qa_status = "Below QA Floor — Retraining Required"

    return {
        "files_per_hour": fph,
        "hours_per_week": round(hpw, 2),
        "honeypot_accuracy_pct": round(acc, 2),
        "rate_per_file_usd": RATE_PER_FILE_USD,
        "effective_hourly_usd": round(exact_hourly_usd, 4),
        "weekly_usd": round(exact_weekly_usd, 2),
        "monthly_usd": round(exact_monthly_usd, 2),
        "monthly_pkr": round(exact_monthly_usd * fx, 2),
        "files_per_week": files_per_week,
        "honeypot_files_per_hour": honeypot_files_per_hour,
        "honeypot_files_per_week": honeypot_files_per_week,
        "benchmark_ratio_pct": benchmark_ratio_pct,
        "qa_eligible": qa_eligible,
        "qa_status": qa_status,
    }


def grade_qualification_sandbox(answers: dict[int, int]) -> dict[str, Any]:
    """Grade candidate responses to the 10-question Clinical AI Auditing Sandbox."""
    normalized: dict[int, int] = {}
    if answers:
        for raw_qid, raw_choice in answers.items():
            if raw_choice is None:
                continue
            try:
                qid = int(raw_qid)
                choice = int(raw_choice)
            except (TypeError, ValueError):
                continue
            normalized[qid] = choice

    per_question: list[dict[str, Any]] = []
    answered_count = 0
    correct_count = 0

    for question in QUALIFICATION_QUESTIONS:
        qid = int(question["id"])
        correct_idx = int(question["correct_index"])
        selected_idx = normalized.get(qid)
        if selected_idx is not None:
            answered_count += 1
        is_correct = bool(selected_idx is not None and selected_idx == correct_idx)
        if is_correct:
            correct_count += 1

        per_question.append(
            {
                "id": qid,
                "domain": question["domain"],
                "selected_index": selected_idx,
                "correct_index": correct_idx,
                "is_correct": is_correct,
                "explanation": question["explanation"],
            }
        )

    total_questions = len(QUALIFICATION_QUESTIONS)
    score_pct = (
        round((float(correct_count) / float(total_questions)) * 100.0, 2)
        if total_questions > 0
        else 0.0
    )
    passed = bool(score_pct >= SANDBOX_PASS_SCORE_PCT)

    return {
        "total_questions": total_questions,
        "answered_count": answered_count,
        "correct_count": correct_count,
        "score_pct": score_pct,
        "passed": passed,
        "per_question": per_question,
    }


def save_auditor_application(
    application: dict[str, Any],
    csv_path: Path | str = DEFAULT_APPLICATIONS_CSV,
) -> dict[str, Any]:
    """Validate and append an auditor application record to CSV storage."""
    if not isinstance(application, dict):
        raise TypeError("application must be a dict.")

    cleaned_required: dict[str, str] = {}
    missing_fields: list[str] = []
    for field in _REQUIRED_APPLICATION_FIELDS:
        val = _clean_text(application.get(field, ""))
        if not val:
            missing_fields.append(field)
        else:
            cleaned_required[field] = val

    if missing_fields:
        raise ValueError(
            f"Missing required application field(s): {', '.join(missing_fields)}."
        )

    if not _BASIC_EMAIL_RE.match(cleaned_required["email"]):
        raise ValueError("Invalid email address format.")

    hours_per_week = float(application.get("hours_per_week", 0.0) or 0.0)
    if hours_per_week < 0.0:
        raise ValueError("hours_per_week must be >= 0.")

    sandbox_score_pct = float(application.get("sandbox_score_pct", 0.0) or 0.0)
    if not (0.0 <= sandbox_score_pct <= 100.0):
        raise ValueError("sandbox_score_pct must be between 0.0 and 100.0.")

    if "sandbox_passed" in application and application["sandbox_passed"] is not None:
        raw_passed = application["sandbox_passed"]
        if isinstance(raw_passed, str):
            sandbox_passed = raw_passed.strip().lower() in {"true", "1", "yes"}
        else:
            sandbox_passed = bool(raw_passed)
    else:
        sandbox_passed = bool(sandbox_score_pct >= SANDBOX_PASS_SCORE_PCT)

    raw_device_ready = application.get("device_ready", False)
    if isinstance(raw_device_ready, str):
        device_ready = raw_device_ready.strip().lower() in {"true", "1", "yes"}
    else:
        device_ready = bool(raw_device_ready)

    submission_id = _clean_text(application.get("submission_id", "")) or (
        f"AUD-{uuid.uuid4().hex[:10].upper()}"
    )
    submitted_at_utc = _clean_text(application.get("submitted_at_utc", "")) or (
        datetime.now(timezone.utc).isoformat()
    )

    record: dict[str, Any] = {
        "submission_id": submission_id,
        "submitted_at_utc": submitted_at_utc,
        "full_name": cleaned_required["full_name"],
        "email": cleaned_required["email"],
        "city": cleaned_required["city"],
        "country": cleaned_required["country"],
        "role_background": cleaned_required["role_background"],
        "specialty_focus": cleaned_required["specialty_focus"],
        "hours_per_week": round(hours_per_week, 2),
        "sandbox_score_pct": round(sandbox_score_pct, 2),
        "sandbox_passed": sandbox_passed,
        "device_ready": device_ready,
        "notes": _clean_text(application.get("notes", "")),
    }

    target_path = Path(csv_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not target_path.exists()) or (target_path.stat().st_size == 0)

    with target_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=APPLICATION_COLUMNS,
            extrasaction="ignore",
        )
        if write_header:
            writer.writeheader()
        writer.writerow(record)

    return record


def get_aggregate_application_stats(
    csv_path: Path | str = DEFAULT_APPLICATIONS_CSV,
) -> dict[str, Any]:
    """Return strictly aggregate auditor application counts (zero PII)."""
    target_path = Path(csv_path)
    if not target_path.exists() or target_path.stat().st_size == 0:
        return {
            "total_applications": 0,
            "passed_sandbox_count": 0,
            "by_role": {},
            "by_specialty": {},
        }

    total_applications = 0
    passed_sandbox_count = 0
    by_role: dict[str, int] = {}
    by_specialty: dict[str, int] = {}

    with target_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if not row or not any(str(v or "").strip() for v in row.values()):
                continue
            total_applications += 1
            passed_raw = str(row.get("sandbox_passed", "")).strip().lower()
            if passed_raw in {"true", "1", "yes"}:
                passed_sandbox_count += 1

            role = _clean_text(row.get("role_background", "")) or "Unspecified"
            specialty = _clean_text(row.get("specialty_focus", "")) or "Unspecified"
            by_role[role] = by_role.get(role, 0) + 1
            by_specialty[specialty] = by_specialty.get(specialty, 0) + 1

    return {
        "total_applications": total_applications,
        "passed_sandbox_count": passed_sandbox_count,
        "by_role": by_role,
        "by_specialty": by_specialty,
    }
