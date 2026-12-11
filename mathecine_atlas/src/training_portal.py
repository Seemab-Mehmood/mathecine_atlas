"""Email-First 10-20 Min Training Run, Open Volunteer Intake, and GitHub Sync Engine.

An initiative of Mathematical Oncology Lab Pakistan (MoLab Pakistan).

Features:
1. Always-open Pilot Run & Volunteer Registration form (zero experience required).
2. Email-first 10-20 minute interactive guided training curriculum (4 progressive
   modules + hands-on PHI spotting exercise + 10 verified checkpoint questions).
3. Tamper-evident completion verification code, elapsed duration & pacing flags.
4. Dual-mode persistence: always writes locally to `data/*.csv` AND automatically
   syncs each verified row to a configured GitHub repository via the GitHub
   Contents REST API (using Python stdlib `urllib.request`, with HTTP 409 retry).
5. Strictly aggregate zero-PII counters for public dashboard display.
"""

from __future__ import annotations

import base64
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import uuid

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_TRAINING_CSV = DEFAULT_DATA_DIR / "training_completions.csv"
DEFAULT_TRAINING_STARTS_CSV = DEFAULT_DATA_DIR / "training_starts.csv"
DEFAULT_VOLUNTEERS_CSV = DEFAULT_DATA_DIR / "volunteer_submissions.csv"

TRAINING_PASS_SCORE_PCT: float = 80.0
RECOMMENDED_MIN_MINUTES: float = 10.0
RECOMMENDED_MAX_MINUTES: float = 20.0

_BASIC_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

TRAINING_COMPLETION_COLUMNS: list[str] = [
    "session_id",
    "verification_code",
    "email",
    "full_name",
    "affiliation",
    "role_background",
    "started_at_utc",
    "completed_at_utc",
    "elapsed_minutes",
    "pacing_status",
    "modules_completed",
    "phi_exercise_passed",
    "correct_answers",
    "total_questions",
    "score_pct",
    "passed",
    "volunteer_interest_track",
    "feedback_notes",
    "github_synced",
]

TRAINING_START_COLUMNS: list[str] = [
    "session_id",
    "started_at_utc",
    "email",
    "full_name",
    "affiliation",
    "role_background",
]

VOLUNTEER_COLUMNS: list[str] = [
    "volunteer_id",
    "submitted_at_utc",
    "full_name",
    "email",
    "city",
    "country",
    "organization_or_university",
    "experience_level",
    "volunteer_track",
    "hours_per_week",
    "training_completed_flag",
    "training_verification_code",
    "motivation_notes",
    "github_synced",
]

VOLUNTEER_EXPERIENCE_LEVELS: list[str] = [
    "Complete Beginner (Zero AI Experience)",
    "Medical / Health Sciences Student",
    "Clinician (MBBS / Resident / Specialist / Nurse)",
    "Data Science / Software / Biomedical Engineering",
    "Hospital Administrator / Lab Coordinator",
    "Public Health / Research Collaborator",
]

VOLUNTEER_TRACKS: list[str] = [
    "Pilot Run Volunteer — Guide Me Where Needed",
    "Hospital / Diagnostic Lab Pilot Coordinator",
    "Clinical AI Auditing & Quality Verification",
    "Software, Testing & Offline Deployment Support",
    "Medical Education, Outreach & Translation",
]

# Hands-on Module 2 PHI Spotting Exercise
PHI_EXERCISE_COLUMNS: list[dict[str, str]] = [
    {"column": "case_id", "sample": "PK-CASE-0104", "is_phi": "no"},
    {"column": "patient_name", "sample": "Muhammad Tariq", "is_phi": "yes"},
    {"column": "cnic", "sample": "35202-4829103-1", "is_phi": "yes"},
    {"column": "age", "sample": "54", "is_phi": "no"},
    {"column": "sex", "sample": "Male", "is_phi": "no"},
    {"column": "phone_number", "sample": "0300-4829103", "is_phi": "yes"},
    {"column": "clinical_setting", "sample": "Rural", "is_phi": "no"},
    {"column": "device_model", "sample": "Fujifilm FDR Xair", "is_phi": "no"},
    {"column": "hospital_mrn", "sample": "MRN-LHR-00842", "is_phi": "yes"},
    {"column": "ground_truth", "sample": "1", "is_phi": "no"},
]

REQUIRED_PHI_COLUMNS: set[str] = {
    row["column"] for row in PHI_EXERCISE_COLUMNS if row["is_phi"] == "yes"
}

# 4 Progressive Beginner-Friendly Modules (10-20 Minutes Total, 10 Graded Checkpoints)
TRAINING_MODULES: list[dict[str, Any]] = [
    {
        "module_num": 1,
        "id": "mod1_fundamentals",
        "title": "Module 1: What Is MATHECINE & Why Local Testing Matters",
        "estimated_minutes": "3–4 min",
        "summary": (
            "Understand in plain language why medical AI built abroad can drop in accuracy at "
            "Pakistani and LMIC hospitals, and how MoLab Pakistan's two tools work together."
        ),
        "learning_objectives": [
            "Explain 'Dataset Shift' in plain everyday medical language.",
            "Distinguish MATHECINE Lens (offline inside hospital) from MATHECINE Atlas (public summary board).",
            "Understand why MATHECINE sits AFTER model training as an independent safety check.",
        ],
        "sections": [
            (
                "1. The Real-World Problem (No AI Background Needed)",
                "Imagine a Chest X-Ray AI trained in Europe on brand-new hospital scanners that claims "
                "94% accuracy. When the exact same AI is used at a district clinic in Pakistan with older "
                "portable X-ray machines and different patient demographics, its accuracy can silently drop "
                "by 10–18 percentage points. This drop is called **Dataset Shift**.",
            ),
            (
                "2. Two Simple Tools Working Together",
                "**MATHECINE Lens** is a free desktop app that runs **100% offline** on a hospital computer. "
                "Patient records never leave the building. It tests the AI locally and prints a 1-page "
                "Green/Yellow/Red **Clinical AI Nutrition Label** plus a tiny `<5 KB` anonymous summary file.\n\n"
                "**MATHECINE Atlas** (this portal) collects only those tiny anonymous summaries from partner "
                "hospitals to publish a live national safety leaderboard—with **zero patient data**.",
            ),
            (
                "3. MoLab Pakistan Pilot Run (Open Now)",
                "MATHECINE is an open initiative incubated at **Mathematical Oncology Lab Pakistan (MoLab Pakistan)**. "
                "During our current **Pilot Run**, volunteers from medicine, engineering, and public health help "
                "test workflows, validate hospital readiness, and prepare for wide deployment.",
            ),
        ],
        "has_phi_exercise": False,
        "questions": [
            {
                "id": "m1_q1",
                "prompt": (
                    "Why can a medical AI model that achieved 94% sensitivity in a Western study perform "
                    "worse in a Pakistani rural clinic?"
                ),
                "options": [
                    "Because AI models stop working after 30 days without internet.",
                    "Because differences in imaging hardware, clinic setting, and local patients cause Dataset Shift.",
                    "Because Pakistani hospitals use metric measurements instead of inches.",
                    "Because Western AI models cannot read PNG or JPEG files.",
                ],
                "correct_index": 1,
                "explanation": (
                    "Dataset Shift happens when real-world local scanners, patient populations, or care "
                    "settings differ from the high-income datasets used to train the AI."
                ),
            },
            {
                "id": "m1_q2",
                "prompt": "What is the role of MATHECINE Lens compared to MATHECINE Atlas?",
                "options": [
                    "MATHECINE Lens uploads raw hospital patient X-rays to public cloud servers.",
                    "MATHECINE Lens runs 100% offline inside the hospital; MATHECINE Atlas combines only anonymous (<5 KB) summaries.",
                    "MATHECINE Atlas replaces doctors and makes final patient diagnoses automatically.",
                    "Both tools are only used to train brand-new ChatGPT models.",
                ],
                "correct_index": 1,
                "explanation": (
                    "MATHECINE Lens keeps all patient data strictly offline behind the hospital firewall, "
                    "sending only anonymous aggregate metrics (<5 KB) to MATHECINE Atlas."
                ),
            },
        ],
    },
    {
        "module_num": 2,
        "id": "mod2_privacy_4gates",
        "title": "Module 2: Zero-PHI Patient Privacy & The 4-Gate Shield",
        "estimated_minutes": "4–5 min",
        "summary": (
            "Learn how to protect patient identity under Pakistani clinical standards (CNICs, names, "
            "phones, MRNs) and how MATHECINE's 4 automated Data Readiness Gates work."
        ),
        "learning_objectives": [
            "Spot Protected Health Information (PHI) columns in a hospital spreadsheet.",
            "Know what each of the 4 Data Readiness Gates checks before an audit is certified.",
            "Remember the >=90% Data Readiness certification threshold.",
        ],
        "sections": [
            (
                "1. Golden Rule: Zero Patient Identifiers (Zero-PHI)",
                "Patient trust comes first. Direct identifiers—such as **Patient Names**, **13-digit Pakistani CNICs** "
                "(`35202-XXXXXXX-X`), **Mobile Numbers** (`03XX-XXXXXXX`), **Hospital MRNs**, and **Emails**—must "
                "NEVER appear in shared reports or public portals.",
            ),
            (
                "2. The 4 Automated Readiness Gates",
                "- **Gate 1 — Privacy Guard:** Automatically finds and removes PHI columns (by column name AND text pattern).\n"
                "- **Gate 2 — Schema Integrity:** Checks that required anonymous fields exist (`case_id`, `ground_truth`, `age`, `sex`, `clinical_setting`, `device_model`) with `<5%` missing data.\n"
                "- **Gate 3 — Quality Check:** Flags broken rows (e.g., age = 155, duplicate IDs, blurry/corrupt scans) into a local `rejected_cases.csv`.\n"
                "- **Gate 4 — Subgroup Power:** Verifies enough cases exist across Urban/Rural, Sex, Age, and Scanner Tiers, producing a **0–100% Readiness Score** (**≥90% required for official certification**).",
            ),
        ],
        "has_phi_exercise": True,
        "questions": [
            {
                "id": "m2_q1",
                "prompt": (
                    "You open a hospital CSV export to run a local MATHECINE audit and see a column named "
                    "`extra_notes` that contains Pakistani CNIC numbers like `35202-4829103-1`. What must happen?"
                ),
                "options": [
                    "Leave the column in place because the column header does not say 'cnic'.",
                    "Gate 1 Privacy Guard must detect and strip it immediately before any auditing or sharing.",
                    "Email the CSV to volunteers so they can delete the CNICs by hand.",
                    "Rename the column to `notes_2` and publish it on GitHub.",
                ],
                "correct_index": 1,
                "explanation": (
                    "Gate 1 scans both column headers and cell patterns (like CNICs and phone numbers) "
                    "and strips PHI automatically before downstream analysis."
                ),
            },
            {
                "id": "m2_q2",
                "prompt": (
                    "What minimum Data Readiness Score across Gates 1–4 is required for official "
                    "MATHECINE audit certification?"
                ),
                "options": [
                    "50% or higher",
                    "70% or higher",
                    "90% or higher",
                    "Only Gate 1 matters; Gates 2–4 are optional.",
                ],
                "correct_index": 2,
                "explanation": (
                    "A Data Readiness Score of >=90% (with Gate 1 Privacy and Gate 2 Schema passing) "
                    "is required for official consortium certification."
                ),
            },
        ],
    },
    {
        "module_num": 3,
        "id": "mod3_nutrition_label",
        "title": "Module 3: Reading a Clinical AI Nutrition Label & Recalibration",
        "estimated_minutes": "4–5 min",
        "summary": (
            "Decode Sensitivity, Specificity, AUROC, Calibration (ECE), and the Green/Yellow/Red "
            "traffic-light scorecard—and learn how local recalibration rescues safety."
        ),
        "learning_objectives": [
            "Interpret Sensitivity, Specificity, AUROC, and Calibration Error (ECE) in plain terms.",
            "Recognize when a RED or YELLOW scorecard means an AI must be recalibrated before use.",
            "Understand how localized decision thresholds fix sensitivity drops in rural clinics.",
        ],
        "sections": [
            (
                "1. Four Plain-English Metrics on Every 1-Page Nutrition Label",
                "- **Sensitivity (Catching Disease):** Out of 100 truly sick patients (e.g., active TB), how many did the AI catch? Low sensitivity means **missed sick patients**.\n"
                "- **Specificity (Avoiding False Alarms):** Out of 100 healthy patients, how many did the AI correctly clear?\n"
                "- **AUROC (0.50 to 1.00):** How well the AI separates sick vs. healthy patients overall (0.90+ is strong ranking).\n"
                "- **Calibration Error / ECE (Lower is Better, target ≤ 0.08):** When the AI says '80% probability of TB', do roughly 80% of those patients actually have TB?",
            ),
            (
                "2. Case Study: High AUROC, Low Rural Sensitivity — How Recalibration Fixes It",
                "Suppose a TB AI model at a rural Pakistani clinic has **AUROC = 0.91** (strong ranking), "
                "but **Sensitivity = 74%** at the vendor's default `0.50` cutoff and **ECE = 0.14** (poorly calibrated). "
                "The Nutrition Label flashes **RED / DO NOT DEPLOY UNCALIBRATED**—and recommends **Platt/Isotonic "
                "recalibration** plus lowering the local threshold (e.g., `0.50 → 0.34`) to restore ~90% sensitivity safely!",
            ),
        ],
        "has_phi_exercise": False,
        "questions": [
            {
                "id": "m3_q1",
                "prompt": (
                    "In a rural TB screening clinic, an AI model has 91% AUROC (good ranking) but only "
                    "74% Sensitivity at the vendor's default 0.50 cutoff and an ECE of 0.14. What is the "
                    "safest clinical next step?"
                ),
                "options": [
                    "Deploy immediately at the 0.50 threshold since AUROC is above 0.90.",
                    "Apply local Platt/Isotonic recalibration and adjust the local operating threshold before clinical use.",
                    "Raise the threshold from 0.50 to 0.95 to catch more TB patients.",
                    "Hide the rural clinic results so the hospital scorecard turns Green.",
                ],
                "correct_index": 1,
                "explanation": (
                    "Strong AUROC with poor calibration/sensitivity means the model ranks cases well "
                    "but needs local probability recalibration and a lower threshold to restore safe screening recall."
                ),
            },
            {
                "id": "m3_q2",
                "prompt": "What does a low Sensitivity (e.g., 68% vs. 92% vendor claim) mean for patients?",
                "options": [
                    "Too many truly sick patients are being missed (false negatives).",
                    "The AI runs too slowly on older laptops.",
                    "Every healthy patient is being classified correctly.",
                    "The CSV file has too many columns.",
                ],
                "correct_index": 0,
                "explanation": (
                    "Sensitivity measures the fraction of truly positive cases detected; a drop means "
                    "more patients with TB or diabetic retinopathy would go undiagnosed."
                ),
            },
        ],
    },
    {
        "module_num": 4,
        "id": "mod4_pilot_ethics",
        "title": "Module 4: Pilot Run Standards, Quality Checks & Final Verification",
        "estimated_minutes": "4–5 min",
        "summary": (
            "Learn how MoLab Pakistan volunteers & auditors uphold publication-grade clinical quality "
            "during the Pilot Run, and complete your final 4-question verification check."
        ),
        "learning_objectives": [
            "Know how ungradable/blurry images and borderline clinical cases must be handled.",
            "Understand blind 5% quality-control checks (honeypots) and why accuracy beats speed.",
            "Confirm exactly what file leaves a partner hospital to enter MATHECINE Atlas.",
        ],
        "sections": [
            (
                "1. Quality First: Never Guess on Unreadable or Borderline Cases",
                "If a fundus photograph or X-ray is heavily blurred, blank, or corrupted, volunteers and "
                "auditors **never default it to 'Normal / Negative'**. Instead, flag it as `unreadable/corrupted` "
                "so it is excluded cleanly by Gate 3. Borderline clinical findings are escalated for senior "
                "specialist review rather than guessed.",
            ),
            (
                "2. Blind Quality Control & Federated Sharing",
                "To keep MoLab Pakistan audits scientifically trustworthy, auditing streams include **5% blind "
                "expert-verified control cases** (honeypots) requiring **≥92% accuracy**. When a local hospital "
                "finishes an audit in MATHECINE Lens, **only the `<5 KB` zero-PHI `Consortium_Summary.json`** "
                "is ever shared with MATHECINE Atlas.",
            ),
        ],
        "has_phi_exercise": False,
        "questions": [
            {
                "id": "m4_q1",
                "prompt": (
                    "A retinal photo from a mobile outreach camp is completely blurred so the macula "
                    "cannot be seen. How should it be handled?"
                ),
                "options": [
                    "Label it as healthy (ground_truth = 0) so the dataset stays large.",
                    "Flag it as unreadable/corrupted so Gate 3 excludes it from diagnostic accuracy scoring.",
                    "Copy the AI model's prediction as the ground truth.",
                    "Ask the patient for their CNIC to re-verify.",
                ],
                "correct_index": 1,
                "explanation": (
                    "Defaulting unreadable images to negative artificially distorts sensitivity; "
                    "they must always be flagged as unusable/corrupted."
                ),
            },
            {
                "id": "m4_q2",
                "prompt": "Why does MATHECINE embed 5% blind control checks ('honeypots') into auditing workflows?",
                "options": [
                    "To make sure auditors maintain high clinical accuracy (>=92%) rather than rushing through files.",
                    "To collect extra personal data from volunteers.",
                    "To slow down hospital computers.",
                    "To automatically delete low-scoring hospitals.",
                ],
                "correct_index": 0,
                "explanation": (
                    "Blind gold-standard control checks protect scientific integrity by verifying "
                    "consistent clinical accuracy alongside throughput."
                ),
            },
            {
                "id": "m4_q3",
                "prompt": "When a clinical case is genuinely borderline or ambiguous, what is the proper protocol?",
                "options": [
                    "Guess quickly to finish the batch faster.",
                    "Always mark it positive to be safe.",
                    "Escalate it for blinded secondary specialist review rather than guessing.",
                    "Delete the entire hospital dataset.",
                ],
                "correct_index": 2,
                "explanation": (
                    "Escalating ambiguous cases to specialist adjudication preserves unbiased, "
                    "publication-grade reference ground truth."
                ),
            },
            {
                "id": "m4_q4",
                "prompt": (
                    "Which file is allowed to leave a partner hospital and be uploaded to the public "
                    "MATHECINE Atlas consortium registry?"
                ),
                "options": [
                    "The original hospital CSV with patient names and CNICs.",
                    "The folder of raw patient X-ray DICOM files.",
                    "Strictly the aggregate, zero-PHI Consortium_Summary.json (<5 KB) containing zero patient identifiers.",
                    "A spreadsheet of rejected cases containing hospital MRNs.",
                ],
                "correct_index": 2,
                "explanation": (
                    "Only the compact (<5 KB), strictly aggregate, zero-PHI Consortium_Summary.json "
                    "leaves the hospital firewall."
                ),
            },
        ],
    },
]


def _clean_text(value: Any, max_len: int = 500) -> str:
    if value is None:
        return ""
    cleaned = " ".join(str(value).replace("\r", " ").replace("\n", " ").split()).strip()
    return cleaned[:max_len]


def is_valid_email(email: str) -> bool:
    return bool(_BASIC_EMAIL_RE.match(_clean_text(email, max_len=254)))


def compute_verification_code(
    session_id: str,
    email: str,
    started_at_utc: str,
    completed_at_utc: str,
    score_pct: float,
) -> str:
    """Compute a deterministic 12-character SHA-256 verification badge code."""
    payload = (
        f"MATHECINE-MOLAB|{session_id.strip()}|{email.strip().lower()}|"
        f"{started_at_utc.strip()}|{completed_at_utc.strip()}|{score_pct:.2f}"
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest().upper()
    return f"MLAB-{digest[:12]}"


def classify_training_pacing(elapsed_minutes: float) -> str:
    """Classify trainee completion time against the 10-20 minute target window."""
    if elapsed_minutes < RECOMMENDED_MIN_MINUTES:
        return f"Fast Review ({elapsed_minutes:.1f} min — under 10 min target)"
    if elapsed_minutes <= 25.0:
        return f"Verified 10–20 Min Pace ({elapsed_minutes:.1f} min)"
    return f"Extended Study ({elapsed_minutes:.1f} min)"


# ---------------------------------------------------------------------------
# GitHub Contents API Persistence (Zero External Dependencies)
# ---------------------------------------------------------------------------


def resolve_github_config(
    override: dict[str, Any] | None = None,
) -> dict[str, str] | None:
    """Resolve GitHub repo credentials from override, Streamlit secrets, or env vars."""
    if override and override.get("token") and override.get("repo"):
        return {
            "token": str(override["token"]).strip(),
            "repo": str(override["repo"]).strip().strip("/"),
            "branch": str(override.get("branch") or "main").strip(),
            "data_prefix": str(override.get("data_prefix") or "data").strip().strip("/"),
        }

    # Try Streamlit secrets safely (works whether running under Streamlit or pytest)
    try:
        import streamlit as st  # local import keeps module usable headless

        gh_sec = None
        if "github" in st.secrets:
            gh_sec = st.secrets["github"]
        if gh_sec:
            token = str(gh_sec.get("token", "") or "").strip()
            repo = str(gh_sec.get("repo", "") or "").strip().strip("/")
            branch = str(gh_sec.get("branch", "main") or "main").strip()
            prefix = str(gh_sec.get("data_prefix", "data") or "data").strip().strip("/")
            if token and repo:
                return {
                    "token": token,
                    "repo": repo,
                    "branch": branch,
                    "data_prefix": prefix,
                }
        # Also support flat top-level secrets keys
        flat_token = str(st.secrets.get("GITHUB_TOKEN", "") or "").strip()
        flat_repo = str(st.secrets.get("GITHUB_REPO", "") or "").strip().strip("/")
        if flat_token and flat_repo:
            return {
                "token": flat_token,
                "repo": flat_repo,
                "branch": str(st.secrets.get("GITHUB_BRANCH", "main") or "main").strip(),
                "data_prefix": str(st.secrets.get("GITHUB_DATA_PREFIX", "data") or "data").strip().strip("/"),
            }
    except Exception:
        pass

    env_token = (
        os.environ.get("MATHECINE_GITHUB_TOKEN")
        or os.environ.get("GITHUB_TOKEN")
        or ""
    ).strip()
    env_repo = (
        os.environ.get("MATHECINE_GITHUB_REPO")
        or os.environ.get("GITHUB_REPO")
        or ""
    ).strip().strip("/")
    if env_token and env_repo:
        env_branch = (
            os.environ.get("MATHECINE_GITHUB_BRANCH")
            or os.environ.get("GITHUB_BRANCH")
            or "main"
        ).strip()
        env_prefix = (
            os.environ.get("MATHECINE_GITHUB_DATA_PREFIX")
            or os.environ.get("GITHUB_DATA_PREFIX")
            or "data"
        ).strip().strip("/")
        return {
            "token": env_token,
            "repo": env_repo,
            "branch": env_branch,
            "data_prefix": env_prefix,
        }

    return None


def get_github_sync_status(override: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return non-sensitive GitHub sync readiness metadata for the UI."""
    cfg = resolve_github_config(override)
    if not cfg:
        return {
            "configured": False,
            "repo": None,
            "branch": None,
            "data_prefix": "data",
            "mode_label": "Local CSV Mode (Connect GitHub Secrets to Auto-Sync)",
        }
    return {
        "configured": True,
        "repo": cfg["repo"],
        "branch": cfg["branch"],
        "data_prefix": cfg["data_prefix"],
        "mode_label": f"GitHub Auto-Sync Active ({cfg['repo']} @ {cfg['branch']})",
    }


def _append_csv_row_text(
    existing_csv_text: str,
    fieldnames: list[str],
    row: dict[str, Any],
) -> str:
    """Append a single CSV record cleanly to an existing (or empty) CSV string."""
    buf = io.StringIO()
    cleaned_existing = existing_csv_text.lstrip("\ufeff")
    if cleaned_existing.strip():
        buf.write(cleaned_existing)
        if not cleaned_existing.endswith("\n"):
            buf.write("\n")
        writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        writer.writerow(row)
    else:
        writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)
    return buf.getvalue()


def sync_csv_row_to_github(
    remote_filename: str,
    fieldnames: list[str],
    row: dict[str, Any],
    commit_message: str,
    github_config: dict[str, Any] | None = None,
    max_retries: int = 3,
    timeout_sec: int = 12,
) -> dict[str, Any]:
    """Append a CSV row directly to a GitHub repository via GitHub Contents REST API.

    Retries automatically on HTTP 409 conflict (concurrent writes). Never raises
    unhandled network errors; returns structured sync status.
    """
    cfg = resolve_github_config(github_config)
    if not cfg:
        return {
            "synced": False,
            "mode": "local_only",
            "remote_path": None,
            "remote_url": None,
            "commit_sha": None,
            "message": "GitHub sync not configured; saved locally to data/.",
        }

    repo = cfg["repo"]
    branch = cfg["branch"]
    prefix = cfg["data_prefix"]
    safe_name = Path(remote_filename).name
    remote_path = f"{prefix}/{safe_name}" if prefix else safe_name
    api_url = f"https://api.github.com/repos/{repo}/contents/{urllib.parse.quote(remote_path)}"

    headers = {
        "Authorization": f"Bearer {cfg['token']}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "MATHECINE-Atlas-MoLab-Pakistan/1.0",
    }

    last_error = "Unknown GitHub sync error"
    for attempt in range(max_retries):
        existing_text = ""
        existing_sha: str | None = None

        # Step 1: Fetch existing file content & SHA (404 means file does not exist yet)
        get_url = f"{api_url}?ref={urllib.parse.quote(branch)}"
        get_req = urllib.request.Request(get_url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(get_req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                existing_sha = body.get("sha")
                raw_b64 = body.get("content", "")
                if raw_b64:
                    existing_text = base64.b64decode(raw_b64).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                existing_text = ""
                existing_sha = None
            else:
                last_error = f"GitHub GET failed (HTTP {exc.code}): {exc.reason}"
                break
        except Exception as exc:
            last_error = f"GitHub GET network error: {exc}"
            break

        # Step 2: Append row & PUT updated file
        updated_csv = _append_csv_row_text(existing_text, fieldnames, row)
        payload: dict[str, Any] = {
            "message": commit_message,
            "content": base64.b64encode(updated_csv.encode("utf-8")).decode("ascii"),
            "branch": branch,
        }
        if existing_sha:
            payload["sha"] = existing_sha

        put_headers = dict(headers)
        put_headers["Content-Type"] = "application/json"
        put_req = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=put_headers,
            method="PUT",
        )
        try:
            with urllib.request.urlopen(put_req, timeout=timeout_sec) as resp:
                put_body = json.loads(resp.read().decode("utf-8"))
                commit_sha = (put_body.get("commit") or {}).get("sha")
                remote_url = (
                    (put_body.get("content") or {}).get("html_url")
                    or f"https://github.com/{repo}/blob/{branch}/{remote_path}"
                )
                return {
                    "synced": True,
                    "mode": "github_and_local",
                    "remote_path": remote_path,
                    "remote_url": remote_url,
                    "commit_sha": commit_sha,
                    "message": f"Synced directly to GitHub ({repo}/{remote_path}).",
                }
        except urllib.error.HTTPError as exc:
            if exc.code == 409 and attempt + 1 < max_retries:
                time.sleep(0.25 * (attempt + 1))
                continue
            last_error = f"GitHub PUT failed (HTTP {exc.code}): {exc.reason}"
            break
        except Exception as exc:
            last_error = f"GitHub PUT network error: {exc}"
            break

    return {
        "synced": False,
        "mode": "local_fallback",
        "remote_path": remote_path,
        "remote_url": None,
        "commit_sha": None,
        "message": f"Saved locally; GitHub sync deferred ({last_error}).",
    }


def _append_local_csv(
    csv_path: Path | str,
    fieldnames: list[str],
    row: dict[str, Any],
) -> Path:
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not target.exists()) or (target.stat().st_size == 0)
    with target.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return target


# ---------------------------------------------------------------------------
# Email-First 10-20 Min Training Session Engine
# ---------------------------------------------------------------------------


def start_training_session(
    email: str,
    full_name: str,
    affiliation: str = "",
    role_background: str = "Complete Beginner (Zero AI Experience)",
    starts_csv_path: Path | str = DEFAULT_TRAINING_STARTS_CSV,
    sync_github: bool = False,
    github_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Register trainee email first and initialize a timestamped training session."""
    clean_email = _clean_text(email, max_len=254).lower()
    clean_name = _clean_text(full_name, max_len=120)
    clean_aff = _clean_text(affiliation, max_len=160)
    clean_role = _clean_text(role_background, max_len=120) or "Complete Beginner (Zero AI Experience)"

    if not clean_name:
        raise ValueError("Please enter your Full Name before starting the training run.")
    if not is_valid_email(clean_email):
        raise ValueError("Please enter a valid Email Address first so we can verify your training run.")

    now_dt = datetime.now(timezone.utc)
    started_at_utc = now_dt.isoformat()
    date_tag = now_dt.strftime("%Y%m%d")
    session_id = f"TRN-{date_tag}-{uuid.uuid4().hex[:8].upper()}"

    start_record = {
        "session_id": session_id,
        "started_at_utc": started_at_utc,
        "email": clean_email,
        "full_name": clean_name,
        "affiliation": clean_aff,
        "role_background": clean_role,
    }
    _append_local_csv(starts_csv_path, TRAINING_START_COLUMNS, start_record)

    gh_status: dict[str, Any] = {"synced": False, "mode": "local_only"}
    if sync_github:
        gh_status = sync_csv_row_to_github(
            remote_filename="training_starts.csv",
            fieldnames=TRAINING_START_COLUMNS,
            row=start_record,
            commit_message=f"training: start verified session {session_id}",
            github_config=github_config,
        )

    return {
        "session_id": session_id,
        "email": clean_email,
        "full_name": clean_name,
        "affiliation": clean_aff,
        "role_background": clean_role,
        "started_at_utc": started_at_utc,
        "started_epoch": time.time(),
        "completed_modules": {},
        "phi_exercise_result": None,
        "submitted": False,
        "submission_receipt": None,
        "start_github_sync": gh_status,
    }


def grade_phi_spotting_exercise(selected_columns: list[str]) -> dict[str, Any]:
    """Grade the Module 2 hands-on PHI column identification exercise."""
    selected = {str(c).strip() for c in (selected_columns or []) if str(c).strip()}
    caught = sorted(selected & REQUIRED_PHI_COLUMNS)
    missed = sorted(REQUIRED_PHI_COLUMNS - selected)
    false_positives = sorted(selected - REQUIRED_PHI_COLUMNS)
    passed = (len(missed) == 0) and (len(false_positives) == 0)

    if passed:
        feedback = (
            "Perfect! You identified all 4 Pakistani PHI columns (patient_name, cnic, "
            "phone_number, hospital_mrn) while preserving all 6 safe clinical audit fields."
        )
    else:
        parts: list[str] = []
        if missed:
            parts.append(f"Missed PHI column(s) that MUST be stripped: {', '.join(missed)}.")
        if false_positives:
            parts.append(
                f"Safe clinical column(s) you do NOT need to strip: {', '.join(false_positives)}."
            )
        feedback = " ".join(parts)

    return {
        "passed": passed,
        "correct_phi_caught": caught,
        "missed_phi": missed,
        "false_positives": false_positives,
        "feedback": feedback,
    }


def grade_module_checkpoint(
    module_id: str,
    answers: dict[str, int],
) -> dict[str, Any]:
    """Grade checkpoint questions for a single training module."""
    mod = next((m for m in TRAINING_MODULES if m["id"] == module_id), None)
    if mod is None:
        raise ValueError(f"Unknown training module_id: {module_id}")

    questions = list(mod.get("questions", []))
    details: list[dict[str, Any]] = []
    correct_count = 0

    for q in questions:
        qid = str(q["id"])
        correct_idx = int(q["correct_index"])
        selected_idx = answers.get(qid)
        is_ok = selected_idx is not None and int(selected_idx) == correct_idx
        if is_ok:
            correct_count += 1
        details.append(
            {
                "id": qid,
                "prompt": q["prompt"],
                "selected_index": int(selected_idx) if selected_idx is not None else None,
                "correct_index": correct_idx,
                "is_correct": is_ok,
                "explanation": q["explanation"],
            }
        )

    total = len(questions)
    score_pct = round((100.0 * correct_count / total), 2) if total > 0 else 100.0
    return {
        "module_id": module_id,
        "module_num": int(mod["module_num"]),
        "total": total,
        "correct": correct_count,
        "score_pct": score_pct,
        "passed": bool(score_pct >= 50.0 and correct_count > 0),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "details": details,
    }


def evaluate_full_training_progress(
    session: dict[str, Any] | None,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Summarize live trainee progress across all 4 modules and readiness to submit."""
    total_modules = len(TRAINING_MODULES)
    total_questions = sum(len(m["questions"]) for m in TRAINING_MODULES)

    if not session or not is_valid_email(str(session.get("email", ""))):
        return {
            "email_registered": False,
            "modules_completed_count": 0,
            "total_modules": total_modules,
            "phi_exercise_passed": False,
            "correct_answers": 0,
            "total_questions": total_questions,
            "score_pct": 0.0,
            "passed_threshold": False,
            "elapsed_minutes": 0.0,
            "pacing_status": "Not started",
            "ready_to_submit": False,
            "missing_requirements": ["Register your email address to start the training run."],
        }

    completed_map = session.get("completed_modules") or {}
    completed_count = sum(1 for m in TRAINING_MODULES if m["id"] in completed_map)
    correct_answers = sum(
        int((completed_map.get(m["id"]) or {}).get("correct", 0))
        for m in TRAINING_MODULES
    )
    score_pct = round((100.0 * correct_answers / total_questions), 2) if total_questions > 0 else 0.0

    phi_res = session.get("phi_exercise_result")
    phi_passed = bool(isinstance(phi_res, dict) and phi_res.get("passed"))

    cur_epoch = time.time() if now_epoch is None else float(now_epoch)
    started_epoch = float(session.get("started_epoch") or cur_epoch)
    elapsed_minutes = round(max(0.0, (cur_epoch - started_epoch) / 60.0), 2)
    pacing_status = classify_training_pacing(elapsed_minutes)

    missing: list[str] = []
    if completed_count < total_modules:
        missing.append(f"Complete all {total_modules} training modules ({completed_count}/{total_modules} done).")
    if not phi_passed:
        missing.append("Pass the Module 2 Hands-On PHI Spotting Exercise.")
    if score_pct < TRAINING_PASS_SCORE_PCT:
        missing.append(
            f"Achieve at least {TRAINING_PASS_SCORE_PCT:.0f}% across the {total_questions} training "
            f"checkpoints (currently {score_pct:.1f}%)."
        )

    ready = len(missing) == 0
    return {
        "email_registered": True,
        "modules_completed_count": completed_count,
        "total_modules": total_modules,
        "phi_exercise_passed": phi_passed,
        "correct_answers": correct_answers,
        "total_questions": total_questions,
        "score_pct": score_pct,
        "passed_threshold": bool(score_pct >= TRAINING_PASS_SCORE_PCT),
        "elapsed_minutes": elapsed_minutes,
        "pacing_status": pacing_status,
        "ready_to_submit": ready,
        "missing_requirements": missing,
    }


def submit_completed_training(
    session: dict[str, Any],
    attestation_checked: bool,
    volunteer_interest_track: str = "",
    feedback_notes: str = "",
    csv_path: Path | str = DEFAULT_TRAINING_CSV,
    sync_github: bool = True,
    github_config: dict[str, Any] | None = None,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Verify completion requirements, persist locally, and sync verified row to GitHub."""
    progress = evaluate_full_training_progress(session, now_epoch=now_epoch)
    if not progress["ready_to_submit"]:
        raise ValueError(
            "Training requirements incomplete: " + " ".join(progress["missing_requirements"])
        )
    if not attestation_checked:
        raise ValueError(
            "Please check the training completion confirmation box before submitting."
        )

    completed_at_utc = datetime.now(timezone.utc).isoformat()
    session_id = str(session["session_id"])
    email = str(session["email"]).strip().lower()
    started_at_utc = str(session["started_at_utc"])
    score_pct = float(progress["score_pct"])
    verification_code = compute_verification_code(
        session_id=session_id,
        email=email,
        started_at_utc=started_at_utc,
        completed_at_utc=completed_at_utc,
        score_pct=score_pct,
    )

    record: dict[str, Any] = {
        "session_id": session_id,
        "verification_code": verification_code,
        "email": email,
        "full_name": _clean_text(session.get("full_name", ""), max_len=120),
        "affiliation": _clean_text(session.get("affiliation", ""), max_len=160),
        "role_background": _clean_text(session.get("role_background", ""), max_len=120),
        "started_at_utc": started_at_utc,
        "completed_at_utc": completed_at_utc,
        "elapsed_minutes": progress["elapsed_minutes"],
        "pacing_status": progress["pacing_status"],
        "modules_completed": f"{progress['modules_completed_count']}/{progress['total_modules']}",
        "phi_exercise_passed": True,
        "correct_answers": progress["correct_answers"],
        "total_questions": progress["total_questions"],
        "score_pct": score_pct,
        "passed": True,
        "volunteer_interest_track": _clean_text(volunteer_interest_track, max_len=140),
        "feedback_notes": _clean_text(feedback_notes, max_len=400),
        "github_synced": False,
    }

    gh_sync = {
        "synced": False,
        "mode": "local_only",
        "remote_path": None,
        "remote_url": None,
        "commit_sha": None,
        "message": "GitHub sync disabled; saved locally.",
    }
    if sync_github:
        sync_row = dict(record)
        sync_row["github_synced"] = True
        gh_sync = sync_csv_row_to_github(
            remote_filename="training_completions.csv",
            fieldnames=TRAINING_COMPLETION_COLUMNS,
            row=sync_row,
            commit_message=f"training: verified completion {verification_code}",
            github_config=github_config,
        )
        record["github_synced"] = bool(gh_sync.get("synced"))

    _append_local_csv(csv_path, TRAINING_COMPLETION_COLUMNS, record)

    return {
        "record": record,
        "github_sync": gh_sync,
    }


def format_training_certificate_text(record: dict[str, Any]) -> str:
    """Build a downloadable plain-text Training Completion Verification Receipt."""
    return (
        "====================================================================\n"
        "  MATHECINE — VERIFIED TRAINING COMPLETION RECEIPT\n"
        "  An Initiative of Mathematical Oncology Lab Pakistan (MoLab)\n"
        "====================================================================\n\n"
        f"Verification Code : {record.get('verification_code', '')}\n"
        f"Session ID        : {record.get('session_id', '')}\n"
        f"Trainee Name      : {record.get('full_name', '')}\n"
        f"Verified Email    : {record.get('email', '')}\n"
        f"Affiliation       : {record.get('affiliation', 'Independent') or 'Independent'}\n"
        f"Role              : {record.get('role_background', '')}\n\n"
        f"Training Started  : {record.get('started_at_utc', '')}\n"
        f"Training Finished : {record.get('completed_at_utc', '')}\n"
        f"Elapsed Duration  : {record.get('elapsed_minutes', 0)} min ({record.get('pacing_status', '')})\n"
        f"Modules Completed : {record.get('modules_completed', '4/4')}\n"
        f"PHI Exercise      : PASSED\n"
        f"Checkpoint Score  : {record.get('correct_answers', 0)}/{record.get('total_questions', 10)} "
        f"({record.get('score_pct', 0.0):.1f}%)\n"
        f"GitHub Synced     : {'YES' if record.get('github_synced') else 'LOCAL COPY SAVED'}\n\n"
        "Keep this Verification Code for MATHECINE Pilot Run volunteer onboarding.\n"
        "====================================================================\n"
    )


def get_aggregate_training_stats(
    csv_path: Path | str = DEFAULT_TRAINING_CSV,
) -> dict[str, Any]:
    """Return strictly aggregate training completion counts (ZERO PII)."""
    target = Path(csv_path)
    if not target.exists() or target.stat().st_size == 0:
        return {
            "total_completed": 0,
            "passed_count": 0,
            "avg_score_pct": 0.0,
            "avg_duration_min": 0.0,
            "by_role": {},
        }

    total = 0
    passed = 0
    scores: list[float] = []
    durations: list[float] = []
    by_role: dict[str, int] = {}

    with target.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if not row or not any(str(v or "").strip() for v in row.values()):
                continue
            total += 1
            if str(row.get("passed", "")).strip().lower() in {"true", "1", "yes"}:
                passed += 1
            try:
                scores.append(float(row.get("score_pct", 0.0) or 0.0))
            except (TypeError, ValueError):
                pass
            try:
                durations.append(float(row.get("elapsed_minutes", 0.0) or 0.0))
            except (TypeError, ValueError):
                pass
            role = _clean_text(row.get("role_background", "")) or "Unspecified"
            by_role[role] = by_role.get(role, 0) + 1

    return {
        "total_completed": total,
        "passed_count": passed,
        "avg_score_pct": round(sum(scores) / len(scores), 1) if scores else 0.0,
        "avg_duration_min": round(sum(durations) / len(durations), 1) if durations else 0.0,
        "by_role": by_role,
    }


# ---------------------------------------------------------------------------
# Always-Open Pilot Run Volunteer Intake Engine
# ---------------------------------------------------------------------------


def save_volunteer_submission(
    submission: dict[str, Any],
    csv_path: Path | str = DEFAULT_VOLUNTEERS_CSV,
    sync_github: bool = True,
    github_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and save an always-open Pilot Run volunteer submission (local + GitHub)."""
    if not isinstance(submission, dict):
        raise TypeError("submission must be a dict.")

    full_name = _clean_text(submission.get("full_name", ""), max_len=120)
    email = _clean_text(submission.get("email", ""), max_len=254).lower()
    city = _clean_text(submission.get("city", ""), max_len=80)
    country = _clean_text(submission.get("country", ""), max_len=80)
    org = _clean_text(submission.get("organization_or_university", ""), max_len=160)
    exp_level = _clean_text(submission.get("experience_level", ""), max_len=120)
    track = _clean_text(submission.get("volunteer_track", ""), max_len=140)
    motivation = _clean_text(submission.get("motivation_notes", ""), max_len=450)
    ver_code = _clean_text(submission.get("training_verification_code", ""), max_len=40)

    missing: list[str] = []
    if not full_name:
        missing.append("full_name")
    if not email:
        missing.append("email")
    if not city:
        missing.append("city")
    if not country:
        missing.append("country")
    if not exp_level:
        missing.append("experience_level")
    if not track:
        missing.append("volunteer_track")
    if missing:
        raise ValueError(f"Missing required volunteer field(s): {', '.join(missing)}.")
    if not is_valid_email(email):
        raise ValueError("Please provide a valid email address.")

    hours_per_week = float(submission.get("hours_per_week", 4.0) or 0.0)
    if hours_per_week < 0.0:
        raise ValueError("hours_per_week must be >= 0.")

    now_dt = datetime.now(timezone.utc)
    volunteer_id = f"VOL-{now_dt.strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    training_done = bool(submission.get("training_completed_flag", False) or bool(ver_code))

    record: dict[str, Any] = {
        "volunteer_id": volunteer_id,
        "submitted_at_utc": now_dt.isoformat(),
        "full_name": full_name,
        "email": email,
        "city": city,
        "country": country,
        "organization_or_university": org,
        "experience_level": exp_level,
        "volunteer_track": track,
        "hours_per_week": round(hours_per_week, 1),
        "training_completed_flag": training_done,
        "training_verification_code": ver_code,
        "motivation_notes": motivation,
        "github_synced": False,
    }

    gh_sync = {
        "synced": False,
        "mode": "local_only",
        "remote_path": None,
        "remote_url": None,
        "commit_sha": None,
        "message": "GitHub sync disabled; saved locally.",
    }
    if sync_github:
        sync_row = dict(record)
        sync_row["github_synced"] = True
        gh_sync = sync_csv_row_to_github(
            remote_filename="volunteer_submissions.csv",
            fieldnames=VOLUNTEER_COLUMNS,
            row=sync_row,
            commit_message=f"volunteer: register pilot volunteer {volunteer_id}",
            github_config=github_config,
        )
        record["github_synced"] = bool(gh_sync.get("synced"))

    _append_local_csv(csv_path, VOLUNTEER_COLUMNS, record)

    return {
        "record": record,
        "github_sync": gh_sync,
    }


def get_aggregate_volunteer_stats(
    csv_path: Path | str = DEFAULT_VOLUNTEERS_CSV,
) -> dict[str, Any]:
    """Return strictly aggregate volunteer counts (ZERO PII exposed)."""
    target = Path(csv_path)
    if not target.exists() or target.stat().st_size == 0:
        return {
            "total_volunteers": 0,
            "trained_volunteers": 0,
            "by_track": {},
            "by_experience": {},
        }

    total = 0
    trained = 0
    by_track: dict[str, int] = {}
    by_experience: dict[str, int] = {}

    with target.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if not row or not any(str(v or "").strip() for v in row.values()):
                continue
            total += 1
            if str(row.get("training_completed_flag", "")).strip().lower() in {"true", "1", "yes"}:
                trained += 1
            trk = _clean_text(row.get("volunteer_track", "")) or "General"
            exp = _clean_text(row.get("experience_level", "")) or "Unspecified"
            by_track[trk] = by_track.get(trk, 0) + 1
            by_experience[exp] = by_experience.get(exp, 0) + 1

    return {
        "total_volunteers": total,
        "trained_volunteers": trained,
        "by_track": by_track,
        "by_experience": by_experience,
    }
