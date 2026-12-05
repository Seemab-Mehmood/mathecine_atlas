"""Interactive 4-Gate Data Readiness & PHI Validator for MATHECINE Atlas.

Evaluates clinical audit tables strictly in aggregate without exposing raw patient
rows or PHI strings. Incubated at Mathematical Oncology Lab Pakistan (MoLab).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any

import numpy as np
import pandas as pd

MANDATORY_COLUMNS: list[str] = [
    "case_id",
    "ground_truth",
    "age",
    "sex",
    "clinical_setting",
    "device_model",
]

CERTIFICATION_THRESHOLD: float = 90.0

_PHI_EXACT_COLUMN_NAMES: frozenset[str] = frozenset(
    {
        "cnic",
        "nic",
        "national_id",
        "patient_name",
        "full_name",
        "first_name",
        "last_name",
        "surname",
        "father_name",
        "husband_name",
        "guardian_name",
        "name",
        "phone",
        "phone_number",
        "mobile",
        "mobile_number",
        "contact",
        "contact_number",
        "whatsapp",
        "cell",
        "mrn",
        "hospital_mrn",
        "medical_record",
        "medical_record_number",
        "email",
        "email_address",
        "e_mail",
        "address",
        "home_address",
        "street_address",
        "dob",
        "date_of_birth",
        "birth_date",
    }
)

_PHI_SAFE_PATIENT_COLUMNS: frozenset[str] = frozenset(
    {"patient_age", "patient_sex", "patient_gender"}
)

_CNIC_REGEX = re.compile(r"\b\d{5}-\d{7}-\d\b")
_PK_PHONE_REGEX = re.compile(r"(?<!\d)(?:\+92[- ]?|0)3\d{2}[- ]?\d{7}(?!\d)")
_EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_MRN_REGEX = re.compile(r"\bMRN[-_ ]?[A-Z0-9]{2,}[-_ ]?\d{3,}\b", re.IGNORECASE)

_BAD_IMAGE_QUALITY_VALUES: frozenset[str] = frozenset(
    {"corrupted", "unreadable", "blurry", "poor", "failed"}
)

_PAKISTANI_FIRST_NAMES: tuple[str, ...] = (
    "Ayesha",
    "Fatima",
    "Sana",
    "Hina",
    "Zainab",
    "Mariam",
    "Khadija",
    "Nadia",
    "Muhammad",
    "Ahmed",
    "Bilal",
    "Usman",
    "Imran",
    "Tariq",
    "Kamran",
    "Faisal",
)

_PAKISTANI_LAST_NAMES: tuple[str, ...] = (
    "Bibi",
    "Zahra",
    "Khan",
    "Ahmed",
    "Malik",
    "Qureshi",
    "Siddiqui",
    "Chaudhry",
    "Javed",
    "Raza",
    "Sheikh",
    "Butt",
    "Afridi",
    "Shah",
)

_CNIC_PREFIXES: tuple[str, ...] = ("35202", "42101", "61101", "17301", "36302", "54400")
_MOBILE_PREFIXES: tuple[str, ...] = ("0300", "0321", "0333", "0345", "0312")
_DEVICE_MODELS: tuple[str, ...] = (
    "Topcon TRC-NW400",
    "Handheld Fundus-Mini",
    "Portable DR-X1",
)


@dataclass
class GateResult:
    """Result of evaluating a single data-readiness gate (0-25 points)."""

    gate_number: int
    name: str
    score: float
    max_score: float
    status: str
    summary: str
    details: dict[str, Any]
    remediations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReadinessReport:
    """Aggregate 4-Gate Data Readiness & PHI Validation report (zero raw patient rows)."""

    total_score: float
    certification_status: str
    certified: bool
    total_rows: int
    usable_rows: int
    rejected_rows: int
    gates: list[GateResult]
    phi_flagged_columns: list[dict[str, Any]]
    missingness_by_column: dict[str, float]
    rejection_breakdown: dict[str, int]
    subgroup_counts: dict[str, dict[str, int]]
    remediation_checklist: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_score": self.total_score,
            "certification_status": self.certification_status,
            "certified": self.certified,
            "total_rows": self.total_rows,
            "usable_rows": self.usable_rows,
            "rejected_rows": self.rejected_rows,
            "gates": [g.to_dict() for g in self.gates],
            "phi_flagged_columns": list(self.phi_flagged_columns),
            "missingness_by_column": dict(self.missingness_by_column),
            "rejection_breakdown": dict(self.rejection_breakdown),
            "subgroup_counts": {k: dict(v) for k, v in self.subgroup_counts.items()},
            "remediation_checklist": list(self.remediation_checklist),
        }


def _normalize_col(name: Any) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def _is_missing_series(series: pd.Series) -> pd.Series:
    is_na = series.isna()
    if (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    ):
        blank = series.fillna("").astype(str).str.strip().eq("")
        return is_na | blank
    return is_na


def _is_phi_column_name(col_name: str) -> bool:
    norm = _normalize_col(col_name)
    if norm in _PHI_SAFE_PATIENT_COLUMNS:
        return False
    if norm in _PHI_EXACT_COLUMN_NAMES:
        return True
    if norm.startswith("patient_") or norm.endswith("_cnic") or norm.endswith("_mrn"):
        return True
    if norm.endswith("_phone") or norm.endswith("_mobile") or norm.endswith("_email"):
        return True
    if norm.endswith("_address") or norm.endswith("_dob"):
        return True
    return False


def generate_sample_pakistani_cohort(
    seed: int = 42,
    scenario: str = "raw_hospital_export",
    n: int = 250,
) -> pd.DataFrame:
    """Generate a deterministic synthetic Pakistani clinical cohort for readiness testing."""
    if scenario not in {"certified_ready", "raw_hospital_export"}:
        raise ValueError(
            "scenario must be either 'certified_ready' or 'raw_hospital_export'."
        )
    if n < 1:
        raise ValueError("n must be >= 1.")

    rng = np.random.default_rng(seed)

    case_ids = [f"PK-DR-{idx + 1:04d}" for idx in range(n)]
    settings = rng.choice(["Urban", "Rural"], size=n, p=[0.55, 0.45])
    sexes = rng.choice(["Female", "Male"], size=n, p=[0.52, 0.48])
    ages = np.clip(np.round(rng.normal(loc=54.0, scale=11.5, size=n)), 22, 84).astype(int)

    devices: list[str] = []
    for setting in settings:
        if setting == "Urban":
            device = rng.choice(
                _DEVICE_MODELS, p=[0.62, 0.22, 0.16]
            )
        else:
            device = rng.choice(
                _DEVICE_MODELS, p=[0.18, 0.48, 0.34]
            )
        devices.append(str(device))

    # Realistic referable DR prevalence (~32%), slightly higher in rural cohorts
    pos_prob = np.where(settings == "Rural", 0.35, 0.29)
    ground_truth = (rng.random(n) < pos_prob).astype(int)

    # Ensure both classes have strong representation when n >= 40
    if n >= 40:
        if int(ground_truth.sum()) < 20:
            ground_truth[:20] = 1
        if int((ground_truth == 0).sum()) < 20:
            ground_truth[-20:] = 0

    # Synthetic AI probability score with slight handheld/rural shift
    handheld_shift = np.where(np.array(devices) == "Topcon TRC-NW400", 0.0, -0.07)
    base_mean = np.where(ground_truth == 1, 0.80 + handheld_shift, 0.21 - 0.5 * handheld_shift)
    ai_scores = np.round(
        np.clip(rng.normal(loc=base_mean, scale=0.14, size=n), 0.01, 0.99), 4
    )

    df = pd.DataFrame(
        {
            "case_id": case_ids,
            "ground_truth": ground_truth,
            "age": ages,
            "sex": sexes.astype(str),
            "clinical_setting": settings.astype(str),
            "device_model": devices,
            "ai_score": ai_scores,
            "image_quality": ["good"] * n,
        }
    )

    if scenario == "certified_ready":
        return df

    # Inject synthetic PHI columns realistic to raw Pakistani hospital exports
    first_names = rng.choice(_PAKISTANI_FIRST_NAMES, size=n)
    last_names = rng.choice(_PAKISTANI_LAST_NAMES, size=n)
    patient_names = [f"{fn} {ln}" for fn, ln in zip(first_names, last_names)]

    cnic_prefixes = rng.choice(_CNIC_PREFIXES, size=n)
    cnic_mids = rng.integers(1000000, 9999999, size=n)
    cnic_lasts = rng.integers(1, 9, size=n)
    cnics = [
        f"{pref}-{int(mid):07d}-{int(last)}"
        for pref, mid, last in zip(cnic_prefixes, cnic_mids, cnic_lasts)
    ]

    mob_prefixes = rng.choice(_MOBILE_PREFIXES, size=n)
    mob_suffixes = rng.integers(1000000, 9999999, size=n)
    phone_numbers = [
        f"{pref}-{int(suf):07d}" for pref, suf in zip(mob_prefixes, mob_suffixes)
    ]

    mrns = [f"MRN-LHR-{idx + 1001:05d}" for idx in range(n)]

    df.insert(1, "patient_name", patient_names)
    df.insert(2, "cnic", cnics)
    df.insert(3, "phone_number", phone_numbers)
    df.insert(4, "hospital_mrn", mrns)

    # Inject ~7% missingness in device_model (excluding row 0)
    if n >= 10:
        candidate_indices = np.arange(1, n)
        missing_count = max(1, int(round(0.07 * n)))
        corrupted_count = min(6, max(1, n - 1 - missing_count))
        total_affected = min(len(candidate_indices), missing_count + corrupted_count)
        chosen = rng.choice(candidate_indices, size=total_affected, replace=False)

        missing_indices = chosen[:missing_count]
        corrupted_indices = chosen[missing_count : missing_count + corrupted_count]

        df.loc[missing_indices, "device_model"] = np.nan

        if len(corrupted_indices) >= 1:
            df.loc[corrupted_indices[0], "case_id"] = df.loc[0, "case_id"]
        if len(corrupted_indices) >= 2:
            df.loc[corrupted_indices[1], "age"] = 155
        if len(corrupted_indices) >= 3:
            df.loc[corrupted_indices[2], "ground_truth"] = 9
        if len(corrupted_indices) >= 4:
            df.loc[corrupted_indices[3], "image_quality"] = "corrupted"
        if len(corrupted_indices) >= 5:
            df.loc[corrupted_indices[4], "age"] = -4
        if len(corrupted_indices) >= 6:
            df.loc[corrupted_indices[5], "image_quality"] = "unreadable"

    return df


def get_sample_csv_bytes(
    scenario: str = "raw_hospital_export",
    seed: int = 42,
    n: int = 250,
) -> bytes:
    """Return UTF-8 CSV bytes for a synthetic Pakistani clinical cohort scenario."""
    df = generate_sample_pakistani_cohort(seed=seed, scenario=scenario, n=n)
    return df.to_csv(index=False).encode("utf-8")


def _evaluate_gate_1_privacy(df: pd.DataFrame) -> tuple[GateResult, list[dict[str, Any]]]:
    phi_flagged: list[dict[str, Any]] = []
    remediations: list[str] = []

    for col in df.columns:
        col_str = str(col)
        series = df[col]
        non_missing_mask = ~_is_missing_series(series)
        non_missing_count = int(non_missing_mask.sum())

        reasons: list[str] = []
        regex_hits = 0

        if _is_phi_column_name(col_str):
            reasons.append("column_name_heuristic")

        # Scan text representations for PHI patterns (skip mandatory numeric columns)
        norm_col = _normalize_col(col_str)
        should_scan_regex = (
            non_missing_count > 0
            and norm_col not in {"age", "ground_truth", "ai_score"}
            and not pd.api.types.is_bool_dtype(series)
            and not pd.api.types.is_float_dtype(series)
        )
        if should_scan_regex:
            str_vals = series.loc[non_missing_mask].astype(str).tolist()
            cnic_matches = sum(1 for v in str_vals if _CNIC_REGEX.search(v))
            phone_matches = sum(1 for v in str_vals if _PK_PHONE_REGEX.search(v))
            email_matches = sum(1 for v in str_vals if _EMAIL_REGEX.search(v))
            mrn_matches = sum(1 for v in str_vals if _MRN_REGEX.search(v))

            if cnic_matches > 0:
                reasons.append("pakistani_cnic_pattern")
                regex_hits = max(regex_hits, cnic_matches)
            if phone_matches > 0:
                reasons.append("pakistani_phone_pattern")
                regex_hits = max(regex_hits, phone_matches)
            if email_matches > 0:
                reasons.append("email_pattern")
                regex_hits = max(regex_hits, email_matches)
            if mrn_matches > 0:
                reasons.append("hospital_mrn_pattern")
                regex_hits = max(regex_hits, mrn_matches)

        if reasons:
            matching_rows = non_missing_count if "column_name_heuristic" in reasons else regex_hits
            phi_flagged.append(
                {
                    "column": col_str,
                    "reasons": reasons,
                    "matching_rows": int(matching_rows),
                }
            )
            remediations.append(
                f"Remove or irreversibly de-identify PHI column '{col_str}' "
                f"(triggers: {', '.join(reasons)}; {int(matching_rows)} rows affected)."
            )

    flagged_count = len(phi_flagged)
    if flagged_count == 0:
        score = 25.0
        status = "Pass"
        summary = "Zero PHI columns or identifier patterns detected."
    elif flagged_count == 1:
        score = 10.0
        status = "Warning"
        summary = "1 PHI column detected; de-identification required before certification."
    else:
        score = 0.0
        status = "Fail"
        summary = f"{flagged_count} PHI columns detected; dataset blocked until identifiers are stripped."

    gate = GateResult(
        gate_number=1,
        name="Privacy Guard",
        score=score,
        max_score=25.0,
        status=status,
        summary=summary,
        details={
            "flagged_column_count": flagged_count,
            "flagged_column_names": [item["column"] for item in phi_flagged],
        },
        remediations=remediations,
    )
    return gate, phi_flagged


def _evaluate_gate_2_schema(
    df: pd.DataFrame,
) -> tuple[GateResult, dict[str, float]]:
    total_rows = int(len(df))
    missingness_by_column: dict[str, float] = {}

    for col in df.columns:
        if total_rows == 0:
            missingness_by_column[str(col)] = 100.0
        else:
            miss_pct = float(_is_missing_series(df[col]).sum()) / float(total_rows) * 100.0
            missingness_by_column[str(col)] = round(miss_pct, 2)

    present_cols = set(str(c) for c in df.columns)
    missing_mandatory = [col for col in MANDATORY_COLUMNS if col not in present_cols]
    high_missing_mandatory: dict[str, float] = {}
    remediations: list[str] = []

    for col in missing_mandatory:
        remediations.append(
            f"Add mandatory schema column '{col}' required for MATHECINE Lens auditing."
        )

    for col in MANDATORY_COLUMNS:
        if col in present_cols:
            miss_pct = missingness_by_column[col]
            if miss_pct >= 5.0:
                high_missing_mandatory[col] = miss_pct
                remediations.append(
                    f"Reduce missingness in mandatory column '{col}' from {miss_pct:.2f}% to <5.0%."
                )

    if total_rows == 0:
        score = 0.0
        status = "Fail"
        summary = "Uploaded table has 0 rows."
        remediations.append("Provide a non-empty cohort CSV with at least 50 audited cases.")
    else:
        penalty_missing_cols = (25.0 / float(len(MANDATORY_COLUMNS))) * len(missing_mandatory)
        penalty_missingness = sum(
            min(4.0, 2.0 + (pct - 5.0) * 0.2)
            for pct in high_missing_mandatory.values()
        )
        score = round(float(np.clip(25.0 - penalty_missing_cols - penalty_missingness, 0.0, 25.0)), 2)

        if not missing_mandatory and not high_missing_mandatory:
            status = "Pass"
            summary = "All 6 mandatory columns present with <5% missingness."
        elif len(missing_mandatory) >= 2 or score < 12.5:
            status = "Fail"
            summary = (
                f"Schema failure: {len(missing_mandatory)} mandatory columns missing and "
                f"{len(high_missing_mandatory)} exceed 5% missingness."
            )
        else:
            status = "Warning"
            summary = (
                f"Schema warning: {len(missing_mandatory)} mandatory columns missing; "
                f"{len(high_missing_mandatory)} column(s) exceed 5% missingness threshold."
            )

    gate = GateResult(
        gate_number=2,
        name="Schema Integrity",
        score=score,
        max_score=25.0,
        status=status,
        summary=summary,
        details={
            "mandatory_columns_present": len(MANDATORY_COLUMNS) - len(missing_mandatory),
            "mandatory_columns_total": len(MANDATORY_COLUMNS),
            "missing_mandatory_columns": missing_mandatory,
            "columns_above_5pct_missing": high_missing_mandatory,
        },
        remediations=remediations,
    )
    return gate, missingness_by_column


def _evaluate_gate_3_quality(
    df: pd.DataFrame,
) -> tuple[GateResult, pd.Series, dict[str, int]]:
    total_rows = int(len(df))
    index = df.index
    rejected_mask = pd.Series(False, index=index, dtype=bool)
    breakdown: dict[str, int] = {
        "null_mandatory_field": 0,
        "duplicate_case_id": 0,
        "invalid_age": 0,
        "invalid_ground_truth": 0,
        "invalid_ai_score": 0,
        "poor_image_quality": 0,
    }
    remediations: list[str] = []

    if total_rows == 0:
        gate = GateResult(
            gate_number=3,
            name="Quality Check",
            score=0.0,
            max_score=25.0,
            status="Fail",
            summary="No rows available for quality verification.",
            details={"retention_rate_pct": 0.0, "rejected_rows": 0, "usable_rows": 0},
            remediations=["Upload a dataset containing patient-level clinical audit rows."],
        )
        return gate, rejected_mask, breakdown

    # 1. Null mandatory fields
    present_mandatory = [col for col in MANDATORY_COLUMNS if col in df.columns]
    if present_mandatory:
        null_mandatory = pd.Series(False, index=index, dtype=bool)
        for col in present_mandatory:
            null_mandatory = null_mandatory | _is_missing_series(df[col])
        breakdown["null_mandatory_field"] = int(null_mandatory.sum())
        rejected_mask = rejected_mask | null_mandatory

    # 2. Duplicate case_id
    if "case_id" in df.columns:
        non_null_id = ~_is_missing_series(df["case_id"])
        dup_mask = pd.Series(False, index=index, dtype=bool)
        if bool(non_null_id.any()):
            dup_mask.loc[non_null_id] = df.loc[non_null_id, "case_id"].astype(str).str.strip().duplicated(keep="first")
        breakdown["duplicate_case_id"] = int(dup_mask.sum())
        rejected_mask = rejected_mask | dup_mask

    # 3. Age outside [0, 120]
    if "age" in df.columns:
        non_null_age = ~_is_missing_series(df["age"])
        age_num = pd.to_numeric(df["age"], errors="coerce")
        invalid_age = non_null_age & (age_num.isna() | (age_num < 0.0) | (age_num > 120.0))
        breakdown["invalid_age"] = int(invalid_age.sum())
        rejected_mask = rejected_mask | invalid_age

    # 4. ground_truth not in {0, 1}
    if "ground_truth" in df.columns:
        non_null_gt = ~_is_missing_series(df["ground_truth"])
        gt_num = pd.to_numeric(df["ground_truth"], errors="coerce")
        invalid_gt = non_null_gt & (gt_num.isna() | ~gt_num.isin([0.0, 1.0]))
        breakdown["invalid_ground_truth"] = int(invalid_gt.sum())
        rejected_mask = rejected_mask | invalid_gt

    # 5. Optional ai_score outside [0, 1]
    if "ai_score" in df.columns:
        non_null_ai = ~_is_missing_series(df["ai_score"])
        ai_num = pd.to_numeric(df["ai_score"], errors="coerce")
        invalid_ai = non_null_ai & (ai_num.isna() | (ai_num < 0.0) | (ai_num > 1.0))
        breakdown["invalid_ai_score"] = int(invalid_ai.sum())
        rejected_mask = rejected_mask | invalid_ai

    # 6. Optional image_quality flagged as unusable
    if "image_quality" in df.columns:
        non_null_iq = ~_is_missing_series(df["image_quality"])
        iq_clean = df["image_quality"].fillna("").astype(str).str.strip().str.lower()
        poor_iq = non_null_iq & iq_clean.isin(_BAD_IMAGE_QUALITY_VALUES)
        breakdown["poor_image_quality"] = int(poor_iq.sum())
        rejected_mask = rejected_mask | poor_iq

    rejected_rows = int(rejected_mask.sum())
    usable_rows = total_rows - rejected_rows
    retention_rate = float(usable_rows) / float(total_rows)
    score = round(25.0 * retention_rate, 2)

    if retention_rate >= 0.95:
        status = "Pass"
    elif retention_rate >= 0.80:
        status = "Warning"
    else:
        status = "Fail"

    if breakdown["null_mandatory_field"] > 0:
        remediations.append(
            f"Backfill or exclude {breakdown['null_mandatory_field']} row(s) with missing mandatory fields."
        )
    if breakdown["duplicate_case_id"] > 0:
        remediations.append(
            f"Deduplicate {breakdown['duplicate_case_id']} repeated case_id record(s)."
        )
    if breakdown["invalid_age"] > 0:
        remediations.append(
            f"Correct or exclude {breakdown['invalid_age']} row(s) with out-of-range age (must be 0-120)."
        )
    if breakdown["invalid_ground_truth"] > 0:
        remediations.append(
            f"Remap {breakdown['invalid_ground_truth']} row(s) with non-binary ground_truth values (must be 0 or 1)."
        )
    if breakdown["invalid_ai_score"] > 0:
        remediations.append(
            f"Verify {breakdown['invalid_ai_score']} row(s) with ai_score outside [0.0, 1.0]."
        )
    if breakdown["poor_image_quality"] > 0:
        remediations.append(
            f"Quarantine {breakdown['poor_image_quality']} row(s) with corrupted/unreadable image quality."
        )

    summary = (
        f"{usable_rows}/{total_rows} rows passed quality checks "
        f"({retention_rate * 100.0:.1f}% clean retention; {rejected_rows} rejected)."
    )

    gate = GateResult(
        gate_number=3,
        name="Quality Check",
        score=score,
        max_score=25.0,
        status=status,
        summary=summary,
        details={
            "retention_rate_pct": round(retention_rate * 100.0, 2),
            "usable_rows": usable_rows,
            "rejected_rows": rejected_rows,
            "rejection_breakdown": dict(breakdown),
        },
        remediations=remediations,
    )
    return gate, rejected_mask, breakdown


def _safe_value_counts(df: pd.DataFrame, column: str) -> dict[str, int]:
    if column not in df.columns or len(df) == 0:
        return {}
    series = df[column]
    valid = series.loc[~_is_missing_series(series)]
    if len(valid) == 0:
        return {}
    counts = valid.astype(str).str.strip().value_counts()
    return {str(k): int(v) for k, v in counts.items()}


def _evaluate_gate_4_subgroups(
    clean_df: pd.DataFrame,
) -> tuple[GateResult, dict[str, dict[str, int]]]:
    usable_rows = int(len(clean_df))
    remediations: list[str] = []

    gt_counts: dict[str, int] = {}
    pos_count = 0
    neg_count = 0
    if "ground_truth" in clean_df.columns and usable_rows > 0:
        gt_num = pd.to_numeric(clean_df["ground_truth"], errors="coerce")
        pos_count = int((gt_num == 1.0).sum())
        neg_count = int((gt_num == 0.0).sum())
        gt_counts = {"0": neg_count, "1": pos_count}

    setting_counts = _safe_value_counts(clean_df, "clinical_setting")
    sex_counts = _safe_value_counts(clean_df, "sex")
    device_counts = _safe_value_counts(clean_df, "device_model")

    subgroup_counts: dict[str, dict[str, int]] = {
        "ground_truth": gt_counts,
        "clinical_setting": setting_counts,
        "sex": sex_counts,
        "device_model": device_counts,
    }

    # 1. Sample size power (8 pts)
    if usable_rows >= 200:
        size_pts = 8.0
    elif usable_rows >= 50:
        size_pts = 5.0
        remediations.append(
            f"Usable cohort meets LMIC minimum (N={usable_rows} >= 50); expand to N>=200 for narrower subgroup CIs."
        )
    else:
        size_pts = round(5.0 * (float(usable_rows) / 50.0), 2)
        remediations.append(
            f"Increase clean cohort size from N={usable_rows} to at least N=50 (minimum LMIC audit threshold)."
        )

    # 2. Class balance (6 pts)
    if pos_count >= 20 and neg_count >= 20:
        class_pts = 6.0
    elif pos_count >= 10 and neg_count >= 10:
        class_pts = 3.0
        remediations.append(
            f"Increase positive ({pos_count}) and negative ({neg_count}) cases to >=20 each for stable sensitivity/specificity CIs."
        )
    else:
        class_pts = 0.0
        remediations.append(
            f"Insufficient class representation (positives={pos_count}, negatives={neg_count}); collect >=20 cases per class."
        )

    # 3. Clinical setting representation: Urban & Rural (4 pts)
    setting_lower = {k.lower(): v for k, v in setting_counts.items()}
    urban_n = setting_lower.get("urban", 0)
    rural_n = setting_lower.get("rural", 0)
    if urban_n >= 10 and rural_n >= 10:
        setting_pts = 4.0
    elif urban_n >= 1 and rural_n >= 1:
        setting_pts = 2.0
        remediations.append(
            f"Expand Urban ({urban_n}) and Rural ({rural_n}) representation to >=10 cases each."
        )
    else:
        setting_pts = 0.0
        remediations.append(
            "Include both Urban and Rural cohorts in 'clinical_setting' to measure urban-rural dataset shift."
        )

    # 4. Sex representation: Male & Female (4 pts)
    sex_lower = {k.lower(): v for k, v in sex_counts.items()}
    female_n = sex_lower.get("female", 0) + sex_lower.get("f", 0)
    male_n = sex_lower.get("male", 0) + sex_lower.get("m", 0)
    if female_n >= 10 and male_n >= 10:
        sex_pts = 4.0
    elif female_n >= 1 and male_n >= 1:
        sex_pts = 2.0
        remediations.append(
            f"Expand Male ({male_n}) and Female ({female_n}) representation to >=10 cases each."
        )
    else:
        sex_pts = 0.0
        remediations.append(
            "Include both Male and Female cohorts in 'sex' for sex-stratified fairness auditing."
        )

    # 5. Device diversity: >= 2 devices (3 pts)
    distinct_devices = len(device_counts)
    if distinct_devices >= 2:
        device_pts = 3.0
    elif distinct_devices == 1:
        device_pts = 1.0
        remediations.append(
            "Add at least a second imaging/capture device in 'device_model' to evaluate hardware-tier shift."
        )
    else:
        device_pts = 0.0
        remediations.append("Populate 'device_model' with >=2 distinct devices for scanner-tier stratification.")

    score = round(float(np.clip(size_pts + class_pts + setting_pts + sex_pts + device_pts, 0.0, 25.0)), 2)

    if usable_rows >= 50 and score >= 22.0:
        status = "Pass"
    elif usable_rows >= 50 and score >= 15.0:
        status = "Warning"
    else:
        status = "Fail"

    summary = (
        f"Usable N={usable_rows} (pos={pos_count}, neg={neg_count}); "
        f"Urban={urban_n}, Rural={rural_n}; Female={female_n}, Male={male_n}; "
        f"{distinct_devices} device model(s)."
    )

    gate = GateResult(
        gate_number=4,
        name="Subgroup Power",
        score=score,
        max_score=25.0,
        status=status,
        summary=summary,
        details={
            "usable_rows": usable_rows,
            "positive_cases": pos_count,
            "negative_cases": neg_count,
            "urban_cases": urban_n,
            "rural_cases": rural_n,
            "female_cases": female_n,
            "male_cases": male_n,
            "distinct_devices": distinct_devices,
        },
        remediations=remediations,
    )
    return gate, subgroup_counts


def evaluate_readiness(df: pd.DataFrame) -> ReadinessReport:
    """Run the 4-Gate Data Readiness & PHI Validator on a DataFrame.

    Strictly returns aggregate scores, counts, and remediation guidance — never raw
    patient rows or raw PHI strings.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    work_df = df.reset_index(drop=True)
    total_rows = int(len(work_df))
    gate1, phi_flagged = _evaluate_gate_1_privacy(work_df)
    gate2, missingness_by_column = _evaluate_gate_2_schema(work_df)
    gate3, rejected_mask, rejection_breakdown = _evaluate_gate_3_quality(work_df)

    clean_df = work_df.loc[~rejected_mask] if total_rows > 0 else work_df
    gate4, subgroup_counts = _evaluate_gate_4_subgroups(clean_df)

    gates = [gate1, gate2, gate3, gate4]
    total_score = round(sum(g.score for g in gates), 2)
    rejected_rows = int(rejected_mask.sum()) if total_rows > 0 else 0
    usable_rows = total_rows - rejected_rows

    certified = bool(total_score >= CERTIFICATION_THRESHOLD and len(phi_flagged) == 0)

    if certified:
        certification_status = "Certified Audit-Ready"
    elif len(phi_flagged) > 0:
        certification_status = "Blocked — PHI Remediation Required"
    elif total_score >= 70.0:
        certification_status = "Conditional — Minor Remediation Required"
    else:
        certification_status = "Not Ready — Major Remediation Required"

    remediation_checklist: list[str] = []
    for gate in gates:
        remediation_checklist.extend(gate.remediations)
    if not remediation_checklist and certified:
        remediation_checklist.append(
            "All 4 readiness gates passed. Dataset is certified for local MATHECINE Lens auditing."
        )

    return ReadinessReport(
        total_score=total_score,
        certification_status=certification_status,
        certified=certified,
        total_rows=total_rows,
        usable_rows=usable_rows,
        rejected_rows=rejected_rows,
        gates=gates,
        phi_flagged_columns=phi_flagged,
        missingness_by_column=missingness_by_column,
        rejection_breakdown=rejection_breakdown,
        subgroup_counts=subgroup_counts,
        remediation_checklist=remediation_checklist,
    )
