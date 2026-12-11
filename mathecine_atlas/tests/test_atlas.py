"""Comprehensive pytest verification suite for MATHECINE Atlas.

Covers:
1. Seed hospital Consortium_Summary.json v1.0 schema contract, size (<5 KB), and zero-PHI safeguards.
2. Textbook DerSimonian-Laird (1986) random-effects meta-analysis verified against analytical hand math.
3. Auto-polling directory signatures and graceful rejection of malformed / PHI-leaking reports.
4. Consortium filtering, site leaderboard, subgroup dataset-shift matrix, CSV and policy-brief exports.
5. Interactive 4-Gate Data Readiness & PHI Validator (certified vs. raw Pakistani hospital exports).
6. Clinical AI Auditor Workforce Portal economics, 10-question sandbox grading, and aggregate stats.
7. End-to-end Streamlit AppTest smoke test ensuring clean rendering and zero leaked CNIC patterns.

Incubated at Mathematical Oncology Lab Pakistan (MoLab).
"""

from __future__ import annotations

import copy
import csv
import io
import json
import math
from pathlib import Path
import re
import shutil
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.auditor_portal import (  # noqa: E402
    APPLICATION_COLUMNS,
    QUALIFICATION_QUESTIONS,
    calculate_auditor_earnings,
    get_aggregate_application_stats,
    grade_qualification_sandbox,
    save_auditor_application,
)
from src.meta_pooler import (  # noqa: E402
    build_leaderboard_dataframe,
    build_subgroup_shift_matrix,
    contains_phi,
    dersimonian_laird_pool,
    export_leaderboard_csv,
    filter_reports,
    generate_policy_brief_markdown,
    get_reports_signature,
    load_incoming_reports,
    pool_consortium_metrics,
    validate_report_schema,
)
from src.readiness_demo import (  # noqa: E402
    evaluate_readiness,
    generate_sample_pakistani_cohort,
)

INCOMING_REPORTS_DIR = PROJECT_ROOT / "incoming_reports"
DATA_DIR = PROJECT_ROOT / "data"
AUDITOR_CSV_PATH = DATA_DIR / "auditor_applications.csv"
ATLAS_APP_PATH = PROJECT_ROOT / "atlas_app.py"

EXPECTED_SEED_FILENAMES = (
    "islamabad_neuro_oncology_center.json",
    "karachi_diagnostic_lab.json",
    "lahore_tertiary_eye_unit.json",
    "multan_general_opd.json",
    "rawalpindi_district_clinic.json",
)

EXPECTED_SITE_IDS = {
    "LHR-EYE-01",
    "RWP-TB-02",
    "KHI-RAD-03",
    "MUX-OPD-04",
    "ISB-NEURO-05",
}

Z_95 = 1.959963984540054

# Independent QA PHI regexes (separate from src/meta_pooler.py)
CNIC_REGEX = re.compile(r"\b\d{5}-\d{7}-\d\b")
PK_PHONE_REGEX = re.compile(r"(?<!\d)(?:\+92[- ]?|0)3\d{2}[- ]?\d{7}(?!\d)")
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
MRN_REGEX = re.compile(r"\bMRN[-_ ]?[A-Z0-9]{2,}[-_ ]?\d{3,}\b", re.IGNORECASE)
FORBIDDEN_PHI_KEYS = {
    "cnic",
    "nic",
    "national_id",
    "patient_name",
    "full_name",
    "phone",
    "phone_number",
    "mobile",
    "mrn",
    "hospital_mrn",
    "email",
    "address",
    "dob",
    "date_of_birth",
    "raw_patients",
    "patient_rows",
}


def _independent_phi_scan(payload: Any, raw_text: str = "") -> list[str]:
    """Independent recursive QA scanner verifying zero PHI keys or values."""
    hits: list[str] = []

    def _check_string(text: str, location: str) -> None:
        if CNIC_REGEX.search(text):
            hits.append(f"cnic@{location}")
        if PK_PHONE_REGEX.search(text):
            hits.append(f"phone@{location}")
        if EMAIL_REGEX.search(text):
            hits.append(f"email@{location}")
        if MRN_REGEX.search(text):
            hits.append(f"mrn@{location}")

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                norm_key = str(key).strip().lower().replace(" ", "_").replace("-", "_")
                if norm_key in FORBIDDEN_PHI_KEYS:
                    hits.append(f"key:{norm_key}@{path}")
                _walk(value, f"{path}.{key}")
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(node, str):
            _check_string(node, path)

    _walk(payload, "$")
    if raw_text:
        _check_string(raw_text, "raw_text")
    return hits


def _make_valid_sixth_report() -> dict[str, Any]:
    """Construct a valid zero-PHI 6th Pakistani hospital report for polling tests."""
    return {
        "schema_version": "1.0",
        "report_id": "MATHECINE-PEW-TB-06-2026Q4",
        "generated_at": "2026-12-04T10:00:00Z",
        "generator": "MATHECINE Lens v1.0 (MoLab Pakistan)",
        "site_metadata": {
            "site_id": "PEW-TB-06",
            "site_name": "Peshawar Chest Referral Unit",
            "city": "Peshawar",
            "province": "Khyber Pakhtunkhwa",
            "country": "Pakistan",
            "region": "South Asia",
            "specialty": "Pulmonology (Chest X-Ray TB)",
            "task": "Pulmonary Tuberculosis Screening",
            "model_name": "CXR-TB CAD v3.1",
            "clinical_setting": "Rural",
            "scanner_tier": "Tier 2 - Mid-Tier Clinical",
            "device_model": "Philips DigitalDiagnost C50",
        },
        "cohort_summary": {
            "total_cases": 250,
            "positive_cases": 75,
            "negative_cases": 175,
            "prevalence": 0.3,
            "data_readiness_score": 93.1,
            "phi_scrubbed": True,
            "certification_status": "Certified (>=90%)",
        },
        "local_metrics": {
            "sensitivity": {
                "value": 0.8133,
                "ci_low": 0.7251,
                "ci_high": 0.9015,
                "se": 0.045,
            },
            "specificity": {
                "value": 0.8629,
                "ci_low": 0.8119,
                "ci_high": 0.9139,
                "se": 0.026,
            },
            "auroc": {
                "value": 0.889,
                "ci_low": 0.842,
                "ci_high": 0.936,
                "se": 0.024,
            },
            "ece": {
                "value": 0.072,
                "ci_low": 0.0485,
                "ci_high": 0.0955,
                "se": 0.012,
            },
        },
        "global_benchmark": {
            "source": "WHO Pre-Qualification / European & North American TB CXR Benchmark",
            "sensitivity": 0.91,
            "specificity": 0.905,
            "auroc": 0.945,
        },
        "recalibration": {
            "method": "Platt Scaling (Logistic Calibration)",
            "default_threshold": 0.5,
            "recommended_local_threshold": 0.37,
            "post_recalibration_ece": 0.029,
        },
        "subgroups": {
            "clinical_setting": {
                "Urban": {"n": 80, "sensitivity": 0.845, "specificity": 0.885, "auroc": 0.912},
                "Rural": {"n": 170, "sensitivity": 0.798, "specificity": 0.852, "auroc": 0.878},
            },
            "sex": {
                "Female": {"n": 115, "sensitivity": 0.805, "specificity": 0.858, "auroc": 0.884},
                "Male": {"n": 135, "sensitivity": 0.82, "specificity": 0.867, "auroc": 0.893},
            },
            "age_group": {
                "18-44": {"n": 95, "sensitivity": 0.835, "specificity": 0.88, "auroc": 0.905},
                "45-64": {"n": 100, "sensitivity": 0.812, "specificity": 0.861, "auroc": 0.888},
                "65+": {"n": 55, "sensitivity": 0.778, "specificity": 0.836, "auroc": 0.863},
            },
            "scanner_tier": {
                "Tier 2 - Mid-Tier Clinical": {
                    "n": 250,
                    "sensitivity": 0.813,
                    "specificity": 0.863,
                    "auroc": 0.889,
                }
            },
        },
    }


# ---------------------------------------------------------------------------
# 1. Seed Reports & Zero-PHI Contract
# ---------------------------------------------------------------------------


def test_five_expected_seed_reports_exist() -> None:
    assert INCOMING_REPORTS_DIR.exists() and INCOMING_REPORTS_DIR.is_dir()
    found_files = sorted(p.name for p in INCOMING_REPORTS_DIR.glob("*.json"))
    assert found_files == sorted(EXPECTED_SEED_FILENAMES)
    assert len(found_files) == 5


@pytest.mark.parametrize("filename", EXPECTED_SEED_FILENAMES)
def test_seed_report_schema_size_math_and_zero_phi(filename: str) -> None:
    file_path = INCOMING_REPORTS_DIR / filename
    assert file_path.exists(), f"Missing seed report: {file_path}"

    raw_bytes = file_path.read_bytes()
    size_bytes = len(raw_bytes)
    assert size_bytes < 5_120, f"{filename} is {size_bytes} bytes (must be < 5 KB)"
    assert size_bytes < 10_240, f"{filename} exceeds 10 KB federated ceiling"

    raw_text = raw_bytes.decode("utf-8")
    payload = json.loads(raw_text)
    assert isinstance(payload, dict)

    is_valid, errors = validate_report_schema(
        payload, file_size_bytes=size_bytes, raw_text=raw_text
    )
    assert is_valid, f"Schema validation failed for {filename}: {errors}"
    assert errors == []

    # Zero-PHI double check (engine + independent QA regex/key scan)
    assert contains_phi(payload, raw_text=raw_text) == []
    assert _independent_phi_scan(payload, raw_text=raw_text) == []

    # Cohort integrity checks
    cohort = payload["cohort_summary"]
    assert cohort["phi_scrubbed"] is True
    assert cohort["total_cases"] >= 50
    assert cohort["positive_cases"] + cohort["negative_cases"] == cohort["total_cases"]
    expected_prev = cohort["positive_cases"] / cohort["total_cases"]
    assert cohort["prevalence"] == pytest.approx(expected_prev, abs=5e-4)

    # Metric CI and SE consistency checks
    local_metrics = payload["local_metrics"]
    for metric_name in ("sensitivity", "specificity", "auroc", "ece"):
        entry = local_metrics[metric_name]
        assert 0.0 <= entry["ci_low"] < entry["value"] < entry["ci_high"] <= 1.0
        implied_se = (entry["ci_high"] - entry["ci_low"]) / (2.0 * Z_95)
        assert entry["se"] == pytest.approx(implied_se, abs=2e-4)

    # Local recalibration must improve Expected Calibration Error (ECE)
    assert payload["recalibration"]["post_recalibration_ece"] < local_metrics["ece"]["value"]

    # Subgroups completeness and count reconciliation
    subgroups = payload["subgroups"]
    assert set(subgroups["clinical_setting"].keys()) == {"Urban", "Rural"}
    assert set(subgroups["sex"].keys()) == {"Female", "Male"}
    assert set(subgroups["age_group"].keys()) == {"18-44", "45-64", "65+"}
    assert payload["site_metadata"]["scanner_tier"] in subgroups["scanner_tier"]

    for dim_name in ("clinical_setting", "sex", "age_group", "scanner_tier"):
        dim_total = sum(int(entry["n"]) for entry in subgroups[dim_name].values())
        assert dim_total == cohort["total_cases"], (
            f"{filename}: subgroups.{dim_name} counts sum to {dim_total}, "
            f"expected {cohort['total_cases']}"
        )


def test_seed_reports_cover_expected_site_ids() -> None:
    site_ids = set()
    for filename in EXPECTED_SEED_FILENAMES:
        payload = json.loads((INCOMING_REPORTS_DIR / filename).read_text(encoding="utf-8"))
        site_ids.add(payload["site_metadata"]["site_id"])
    assert site_ids == EXPECTED_SITE_IDS


def test_auditor_applications_csv_has_clean_header_only() -> None:
    assert AUDITOR_CSV_PATH.exists()
    with AUDITOR_CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) == 1, "Seed auditor_applications.csv must contain header row only."
    assert rows[0] == APPLICATION_COLUMNS
    raw_text = AUDITOR_CSV_PATH.read_text(encoding="utf-8")
    assert _independent_phi_scan(raw_text, raw_text=raw_text) == []


# ---------------------------------------------------------------------------
# 2. DerSimonian-Laird Meta-Analysis Mathematical Verification
# ---------------------------------------------------------------------------


def test_dl_homogeneous_synthetic_zero_heterogeneity() -> None:
    effects = [0.85, 0.85, 0.85]
    variances = [0.001, 0.002, 0.0015]
    site_names = ["Site A", "Site B", "Site C"]

    res = dersimonian_laird_pool(
        effects=effects,
        variances=variances,
        sample_sizes=[200, 150, 180],
        site_names=site_names,
        metric="sensitivity",
    )

    assert res.k == 3
    assert res.total_n == 530
    assert res.tau2 == pytest.approx(0.0, abs=1e-12)
    assert res.i2 == pytest.approx(0.0, abs=1e-12)
    assert res.q_stat == pytest.approx(0.0, abs=1e-12)
    assert res.q_df == 2
    assert res.pooled == pytest.approx(0.85, abs=1e-12)
    assert res.fixed_effect_pooled == pytest.approx(0.85, abs=1e-12)

    inv_vars = [1.0 / v for v in variances]
    expected_se = math.sqrt(1.0 / sum(inv_vars))
    assert res.se == pytest.approx(expected_se, rel=1e-6)

    expected_weights = [w / sum(inv_vars) * 100.0 for w in inv_vars]
    assert sum(res.site_weights.values()) == pytest.approx(100.0, abs=0.05)
    for name, exp_w in zip(site_names, expected_weights):
        assert res.site_weights[name] == pytest.approx(exp_w, abs=0.02)


def test_dl_heterogeneous_analytical_hand_calculation() -> None:
    effects = [0.72, 0.81, 0.88, 0.92]
    variances = [0.0018, 0.0011, 0.0007, 0.0009]
    site_names = ["Hospital 1", "Hospital 2", "Hospital 3", "Hospital 4"]

    # Independent analytical DerSimonian-Laird (1986) computation
    y = np.asarray(effects, dtype=float)
    v = np.asarray(variances, dtype=float)
    k = len(y)

    w_fe = 1.0 / v
    sum_w_fe = float(np.sum(w_fe))
    theta_fe = float(np.sum(w_fe * y) / sum_w_fe)

    q_expected = float(np.sum(w_fe * ((y - theta_fe) ** 2)))
    df_expected = k - 1
    c_expected = float(sum_w_fe - (float(np.sum(w_fe ** 2)) / sum_w_fe))
    tau2_expected = max(0.0, (q_expected - df_expected) / c_expected)
    i2_expected = max(0.0, (q_expected - df_expected) / q_expected) * 100.0

    w_re = 1.0 / (v + tau2_expected)
    sum_w_re = float(np.sum(w_re))
    theta_dl_expected = float(np.sum(w_re * y) / sum_w_re)
    se_dl_expected = math.sqrt(1.0 / sum_w_re)
    ci_low_expected = max(0.0, theta_dl_expected - Z_95 * se_dl_expected)
    ci_high_expected = min(1.0, theta_dl_expected + Z_95 * se_dl_expected)
    weights_pct_expected = (w_re / sum_w_re) * 100.0

    # Confirm test fixture is genuinely heterogeneous
    assert tau2_expected > 0.0
    assert i2_expected > 50.0

    res = dersimonian_laird_pool(
        effects=effects,
        variances=variances,
        sample_sizes=[220, 310, 480, 390],
        site_names=site_names,
        metric="sensitivity",
    )

    assert res.q_stat == pytest.approx(q_expected, rel=1e-6)
    assert res.q_df == df_expected
    assert res.tau2 == pytest.approx(tau2_expected, rel=1e-6)
    assert res.i2 == pytest.approx(i2_expected, rel=1e-6)
    assert res.fixed_effect_pooled == pytest.approx(theta_fe, rel=1e-6)
    assert res.pooled == pytest.approx(theta_dl_expected, rel=1e-6)
    assert res.se == pytest.approx(se_dl_expected, rel=1e-6)
    assert res.ci_low == pytest.approx(ci_low_expected, rel=1e-6)
    assert res.ci_high == pytest.approx(ci_high_expected, rel=1e-6)

    assert sum(res.site_weights.values()) == pytest.approx(100.0, abs=0.05)
    for name, exp_w in zip(site_names, weights_pct_expected):
        assert res.site_weights[name] == pytest.approx(float(exp_w), abs=0.02)


def test_dl_single_study_edge_case() -> None:
    res = dersimonian_laird_pool(
        effects=[0.84],
        variances=[0.0016],
        sample_sizes=[300],
        site_names=["Solo District Hospital"],
        metric="sensitivity",
    )

    assert res.k == 1
    assert res.total_n == 300
    assert res.tau2 == 0.0
    assert res.i2 == 0.0
    assert res.q_stat == 0.0
    assert res.q_df == 0
    assert res.pooled == pytest.approx(0.84, rel=1e-6)
    assert res.se == pytest.approx(0.04, rel=1e-6)
    assert res.site_weights == {"Solo District Hospital": 100.0}


def test_five_site_consortium_pooling_metrics_and_heterogeneity() -> None:
    loaded = load_incoming_reports(INCOMING_REPORTS_DIR)
    assert len(loaded.reports) == 5
    assert loaded.rejected_files == []

    pooled = pool_consortium_metrics(loaded.reports)
    assert pooled["site_count"] == 5
    assert pooled["total_cases"] == 2150

    for metric in ("sensitivity", "specificity", "auroc"):
        pm = pooled["pooled_metrics"][metric]
        assert 0.0 < pm.ci_low < pm.pooled < pm.ci_high < 1.0
        assert pm.i2 > 40.0, f"Expected substantial South Asian heterogeneity (I^2 > 40%) for {metric}"
        assert pm.tau2 > 0.0
        assert sum(pm.site_weights.values()) == pytest.approx(100.0, abs=0.1)

    sens_shift = pooled["dataset_shift"]["sensitivity"]
    assert sens_shift.pooled_delta < 0.0
    assert sens_shift.mean_site_delta < 0.0
    assert sens_shift.mean_drop_pp > 0.0
    assert pooled["mean_dataset_shift_drop_pp"] > 0.0


# ---------------------------------------------------------------------------
# 3. Auto-Polling & Graceful Error Handling
# ---------------------------------------------------------------------------


def test_auto_polling_signature_detects_sixth_report(tmp_path: Path) -> None:
    for filename in EXPECTED_SEED_FILENAMES:
        shutil.copy2(INCOMING_REPORTS_DIR / filename, tmp_path / filename)

    sig1 = get_reports_signature(tmp_path)
    load1 = load_incoming_reports(tmp_path)
    assert len(load1.reports) == 5
    assert pool_consortium_metrics(load1.reports)["total_cases"] == 2150

    sixth_path = tmp_path / "peshawar_chest_referral_unit.json"
    sixth_path.write_text(json.dumps(_make_valid_sixth_report(), indent=2), encoding="utf-8")

    sig2 = get_reports_signature(tmp_path)
    assert sig2 != sig1

    load2 = load_incoming_reports(tmp_path)
    assert len(load2.reports) == 6
    assert load2.rejected_files == []

    pooled2 = pool_consortium_metrics(load2.reports)
    assert pooled2["site_count"] == 6
    assert pooled2["total_cases"] == 2400


def test_graceful_rejection_of_malformed_and_phi_leaking_reports(tmp_path: Path) -> None:
    for filename in EXPECTED_SEED_FILENAMES:
        shutil.copy2(INCOMING_REPORTS_DIR / filename, tmp_path / filename)

    # 1. Drop malformed JSON
    malformed_path = tmp_path / "corrupted_site.json"
    malformed_path.write_text("{invalid_json: [1, 2, ", encoding="utf-8")

    # 2. Drop PHI-leaking JSON with synthetic CNIC
    valid_base = json.loads(
        (INCOMING_REPORTS_DIR / "lahore_tertiary_eye_unit.json").read_text(encoding="utf-8")
    )
    phi_payload = copy.deepcopy(valid_base)
    phi_payload["report_id"] = "MATHECINE-PHI-LEAK-TEST"
    phi_payload["site_metadata"]["cnic"] = "35202-1234567-1"
    phi_path = tmp_path / "phi_leaking_site.json"
    phi_path.write_text(json.dumps(phi_payload, indent=2), encoding="utf-8")

    result = load_incoming_reports(tmp_path)
    assert len(result.reports) == 5
    assert len(result.rejected_files) == 2

    rejected_names = {entry["filename"] for entry in result.rejected_files}
    assert rejected_names == {"corrupted_site.json", "phi_leaking_site.json"}

    # Ensure rejection reasons never echo raw CNIC values
    serialized_rejections = json.dumps(result.rejected_files)
    assert "35202-1234567-1" not in serialized_rejections
    assert CNIC_REGEX.search(serialized_rejections) is None


# ---------------------------------------------------------------------------
# 4. Filtering, Subgroup Matrix & Exports
# ---------------------------------------------------------------------------


def test_filter_reports_by_specialty_scanner_and_setting() -> None:
    reports = load_incoming_reports(INCOMING_REPORTS_DIR).reports

    dr_reports = filter_reports(
        reports, specialties=["Ophthalmology (Diabetic Retinopathy)"]
    )
    assert {r["site_metadata"]["site_id"] for r in dr_reports} == {"LHR-EYE-01", "MUX-OPD-04"}

    portable_reports = filter_reports(
        reports, scanner_tiers=["Tier 3 - Handheld / Portable"]
    )
    assert {r["site_metadata"]["site_id"] for r in portable_reports} == {
        "RWP-TB-02",
        "MUX-OPD-04",
    }

    rural_reports = filter_reports(reports, clinical_settings=["Rural"])
    assert {r["site_metadata"]["site_id"] for r in rural_reports} == {
        "RWP-TB-02",
        "MUX-OPD-04",
    }

    urban_reports = filter_reports(reports, clinical_settings=["Urban"])
    assert {r["site_metadata"]["site_id"] for r in urban_reports} == {
        "LHR-EYE-01",
        "KHI-RAD-03",
        "ISB-NEURO-05",
    }

    combined = filter_reports(
        reports,
        specialties=["Ophthalmology (Diabetic Retinopathy)"],
        scanner_tiers=["Tier 3 - Handheld / Portable"],
        clinical_settings=["Rural"],
    )
    assert [r["site_metadata"]["site_id"] for r in combined] == ["MUX-OPD-04"]


def test_leaderboard_subgroup_matrix_csv_and_policy_brief() -> None:
    reports = load_incoming_reports(INCOMING_REPORTS_DIR).reports

    leaderboard_df = build_leaderboard_dataframe(reports)
    assert isinstance(leaderboard_df, pd.DataFrame)
    assert len(leaderboard_df) == 5
    assert leaderboard_df["total_cases"].sum() == 2150
    assert leaderboard_df["dl_weight_pct"].sum() == pytest.approx(100.0, abs=0.1)
    assert (leaderboard_df["sensitivity_shift"] < 0.0).all()

    shift_matrix = build_subgroup_shift_matrix(
        reports, dimension="clinical_setting", metric="sensitivity", as_delta_pp=True
    )
    assert isinstance(shift_matrix, pd.DataFrame)
    assert len(shift_matrix) == 5
    assert {"Urban", "Rural"}.issubset(set(shift_matrix.columns))
    # Rural subgroups experience steeper negative sensitivity shift than urban subgroups
    assert float(shift_matrix["Rural"].mean()) < float(shift_matrix["Urban"].mean())

    csv_text = export_leaderboard_csv(reports)
    parsed_rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(parsed_rows) == 5
    assert _independent_phi_scan(csv_text, raw_text=csv_text) == []

    brief_md = generate_policy_brief_markdown(reports)
    assert "MoLab" in brief_md
    assert "Mathematical Oncology Lab Pakistan" in brief_md
    assert re.search(r"DerSimonian[-–]Laird", brief_md) is not None
    assert "2,150" in brief_md or "2150" in brief_md
    assert _independent_phi_scan(brief_md, raw_text=brief_md) == []


# ---------------------------------------------------------------------------
# 5. 4-Gate Data Readiness Validator (src/readiness_demo.py)
# ---------------------------------------------------------------------------


def test_readiness_certified_ready_pakistani_cohort() -> None:
    df_ready = generate_sample_pakistani_cohort(seed=42, scenario="certified_ready", n=250)
    report = evaluate_readiness(df_ready)

    assert report.total_score >= 90.0
    assert report.certified is True
    assert report.phi_flagged_columns == []
    assert len(report.gates) == 4
    assert all(g.score >= 22.0 for g in report.gates)


def test_readiness_raw_hospital_export_flags_phi_without_leaking_values() -> None:
    df_raw = generate_sample_pakistani_cohort(seed=42, scenario="raw_hospital_export", n=250)
    report = evaluate_readiness(df_raw)

    flagged_col_names = {entry["column"] for entry in report.phi_flagged_columns}
    assert {"patient_name", "cnic", "phone_number", "hospital_mrn"}.issubset(
        flagged_col_names
    )
    assert report.total_score < 90.0
    assert report.certified is False

    serialized = json.dumps(report.to_dict())
    assert "35202-" not in serialized
    assert CNIC_REGEX.search(serialized) is None
    assert PK_PHONE_REGEX.search(serialized) is None
    assert MRN_REGEX.search(serialized) is None
    for sample_name in df_raw["patient_name"].head(10).tolist():
        assert str(sample_name) not in serialized


def test_readiness_sample_cohort_determinism() -> None:
    for scenario in ("certified_ready", "raw_hospital_export"):
        df_a = generate_sample_pakistani_cohort(seed=42, scenario=scenario)
        df_b = generate_sample_pakistani_cohort(seed=42, scenario=scenario)
        pd.testing.assert_frame_equal(df_a, df_b)

        rep_a = evaluate_readiness(df_a)
        rep_b = evaluate_readiness(df_b)
        assert rep_a.total_score == rep_b.total_score
        assert rep_a.to_dict() == rep_b.to_dict()


# ---------------------------------------------------------------------------
# 6. Clinical AI Auditor Portal (src/auditor_portal.py)
# ---------------------------------------------------------------------------


def test_auditor_earnings_benchmark_and_strict_honeypot_gate() -> None:
    eligible = calculate_auditor_earnings(360, 20, 95.0)
    assert eligible["effective_hourly_usd"] == pytest.approx(5.00, rel=1e-6)
    assert eligible["weekly_usd"] == pytest.approx(100.0, rel=1e-6)
    assert eligible["honeypot_files_per_hour"] == pytest.approx(18.0, rel=1e-6)
    assert eligible["qa_eligible"] is True

    ineligible = calculate_auditor_earnings(360, 20, 91.9)
    assert ineligible["effective_hourly_usd"] == pytest.approx(5.00, rel=1e-6)
    assert ineligible["qa_eligible"] is False


def test_auditor_qualification_sandbox_grading() -> None:
    assert len(QUALIFICATION_QUESTIONS) == 10

    all_correct = {int(q["id"]): int(q["correct_index"]) for q in QUALIFICATION_QUESTIONS}
    res_pass = grade_qualification_sandbox(all_correct)
    assert res_pass["total_questions"] == 10
    assert res_pass["correct_count"] == 10
    assert res_pass["score_pct"] == pytest.approx(100.0)
    assert res_pass["passed"] is True

    half_correct: dict[int, int] = {}
    for idx, q in enumerate(QUALIFICATION_QUESTIONS):
        qid = int(q["id"])
        correct_idx = int(q["correct_index"])
        half_correct[qid] = correct_idx if idx < 5 else (correct_idx + 1) % len(q["options"])

    res_fail = grade_qualification_sandbox(half_correct)
    assert res_fail["total_questions"] == 10
    assert res_fail["correct_count"] == 5
    assert res_fail["score_pct"] == pytest.approx(50.0)
    assert res_fail["passed"] is False


def test_auditor_application_persistence_and_zero_pii_aggregate_stats(
    tmp_path: Path,
) -> None:
    csv_target = tmp_path / "auditor_applications.csv"

    app_1 = {
        "full_name": "Dr. Ayesha Tariq",
        "email": "ayesha.tariq@example.org",
        "city": "Lahore",
        "country": "Pakistan",
        "role_background": "MBBS House Officer",
        "specialty_focus": "Ophthalmology (Diabetic Retinopathy)",
        "hours_per_week": 20,
        "sandbox_score_pct": 100.0,
        "sandbox_passed": True,
        "device_ready": True,
        "notes": "Available for evening QA shifts.",
    }
    app_2 = {
        "full_name": "Bilal Qureshi",
        "email": "bilal.qureshi@example.org",
        "city": "Karachi",
        "country": "Pakistan",
        "role_background": "Biomedical Engineering Graduate",
        "specialty_focus": "Radiology (Chest X-Ray)",
        "hours_per_week": 15,
        "sandbox_score_pct": 70.0,
        "sandbox_passed": False,
        "device_ready": True,
        "notes": "Retaking sandbox next week.",
    }

    saved_1 = save_auditor_application(app_1, csv_path=csv_target)
    saved_2 = save_auditor_application(app_2, csv_path=csv_target)
    assert csv_target.exists()
    assert saved_1["submission_id"].startswith("AUD-")
    assert saved_2["submission_id"].startswith("AUD-")

    stats = get_aggregate_application_stats(csv_path=csv_target)
    assert stats["total_applications"] == 2
    assert stats["passed_sandbox_count"] == 1
    assert stats["by_role"] == {
        "MBBS House Officer": 1,
        "Biomedical Engineering Graduate": 1,
    }
    assert stats["by_specialty"] == {
        "Ophthalmology (Diabetic Retinopathy)": 1,
        "Radiology (Chest X-Ray)": 1,
    }

    # Verify zero PII keys or values are exposed in aggregate stats
    pii_keys = {"full_name", "email", "notes", "submission_id", "city"}
    assert pii_keys.isdisjoint(set(stats.keys()))
    serialized_stats = json.dumps(stats)
    assert "Ayesha" not in serialized_stats
    assert "Bilal" not in serialized_stats
    assert "example.org" not in serialized_stats


# ---------------------------------------------------------------------------
# 7. Streamlit App End-to-End Smoke Test
# ---------------------------------------------------------------------------


def test_atlas_app_streamlit_smoke_render() -> None:
    from streamlit.testing.v1 import AppTest

    assert ATLAS_APP_PATH.exists(), f"Missing Streamlit entry point: {ATLAS_APP_PATH}"
    at = AppTest.from_file(str(ATLAS_APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception, f"atlas_app.py raised an unhandled exception: {at.exception}"

    rendered_chunks: list[str] = []
    for attr in ("title", "header", "subheader", "markdown", "caption", "info", "success", "warning"):
        elements = getattr(at, attr, [])
        for elem in elements:
            val = getattr(elem, "value", "")
            if val:
                rendered_chunks.append(str(val))

    for metric in getattr(at, "metric", []):
        rendered_chunks.append(f"{getattr(metric, 'label', '')}: {getattr(metric, 'value', '')}")

    combined_text = "\n".join(rendered_chunks)
    assert "MATHECINE" in combined_text.upper()
    assert len(getattr(at, "metric", [])) >= 1 or "Atlas" in combined_text

    # Strict zero-PHI screen check on rendered dashboard output
    assert CNIC_REGEX.search(combined_text) is None
    assert PK_PHONE_REGEX.search(combined_text) is None


# ---------------------------------------------------------------------------
# 8. Email-First 10-20 Min Training Run, Open Volunteer Form & GitHub Sync
# ---------------------------------------------------------------------------


def test_molab_pakistan_logo_asset_present() -> None:
    logo_path = PROJECT_ROOT / "assets" / "molab_pakistan_logo.jpg"
    assert logo_path.exists() and logo_path.stat().st_size > 10_000


def test_email_first_training_lifecycle_and_enforcement(tmp_path: Path) -> None:
    from src.training_portal import (
        TRAINING_MODULES,
        evaluate_full_training_progress,
        format_training_certificate_text,
        get_aggregate_training_stats,
        grade_module_checkpoint,
        grade_phi_spotting_exercise,
        start_training_session,
        submit_completed_training,
    )

    starts_csv = tmp_path / "training_starts.csv"
    completions_csv = tmp_path / "training_completions.csv"

    # Must reject invalid email first
    with pytest.raises(ValueError, match="valid Email"):
        start_training_session("not-an-email", "Fatima Noor", starts_csv_path=starts_csv)

    session = start_training_session(
        email="Fatima.Noor@kemu.edu.pk",
        full_name="Fatima Noor",
        affiliation="KEMU Lahore",
        role_background="Medical / Health Sciences Student",
        starts_csv_path=starts_csv,
        sync_github=False,
    )
    assert session["session_id"].startswith("TRN-")
    assert session["email"] == "fatima.noor@kemu.edu.pk"
    assert starts_csv.exists()

    # Submission blocked before modules & PHI exercise are completed
    with pytest.raises(ValueError, match="incomplete"):
        submit_completed_training(
            session,
            attestation_checked=True,
            csv_path=completions_csv,
            sync_github=False,
        )

    # Module 2 PHI spotting exercise validation
    bad_phi = grade_phi_spotting_exercise(["patient_name", "cnic", "age"])
    assert bad_phi["passed"] is False
    assert "phone_number" in bad_phi["missed_phi"]
    assert "age" in bad_phi["false_positives"]

    good_phi = grade_phi_spotting_exercise(
        ["patient_name", "cnic", "phone_number", "hospital_mrn"]
    )
    assert good_phi["passed"] is True
    session["phi_exercise_result"] = good_phi

    # Complete all 4 modules with correct answers
    for mod in TRAINING_MODULES:
        ans = {q["id"]: int(q["correct_index"]) for q in mod["questions"]}
        res = grade_module_checkpoint(mod["id"], ans)
        assert res["passed"] is True
        session["completed_modules"][mod["id"]] = res

    # Simulate 14.5 minutes elapsed (right inside 10-20 min target window)
    sim_end_epoch = float(session["started_epoch"]) + (14.5 * 60.0)
    progress = evaluate_full_training_progress(session, now_epoch=sim_end_epoch)
    assert progress["ready_to_submit"] is True
    assert progress["score_pct"] == pytest.approx(100.0)
    assert progress["elapsed_minutes"] == pytest.approx(14.5, abs=0.05)
    assert "Verified 10" in progress["pacing_status"]

    # Attestation checkbox must be ticked
    with pytest.raises(ValueError, match="confirmation"):
        submit_completed_training(
            session,
            attestation_checked=False,
            csv_path=completions_csv,
            sync_github=False,
            now_epoch=sim_end_epoch,
        )

    receipt = submit_completed_training(
        session,
        attestation_checked=True,
        volunteer_interest_track="Pilot Run Volunteer — Guide Me Where Needed",
        feedback_notes="Very clear for beginners!",
        csv_path=completions_csv,
        sync_github=False,
        now_epoch=sim_end_epoch,
    )
    rec = receipt["record"]
    assert rec["verification_code"].startswith("MLAB-")
    assert rec["modules_completed"] == "4/4"
    assert rec["score_pct"] == pytest.approx(100.0)
    assert completions_csv.exists()

    cert_txt = format_training_certificate_text(rec)
    assert rec["verification_code"] in cert_txt
    assert "MoLab" in cert_txt

    # Public aggregate training stats must NEVER expose PII
    stats = get_aggregate_training_stats(csv_path=completions_csv)
    assert stats["total_completed"] == 1
    assert stats["passed_count"] == 1
    assert "fatima" not in json.dumps(stats).lower()
    assert "kemu.edu.pk" not in json.dumps(stats).lower()


def test_open_volunteer_submission_and_zero_pii_aggregate(tmp_path: Path) -> None:
    from src.training_portal import (
        get_aggregate_volunteer_stats,
        save_volunteer_submission,
    )

    vol_csv = tmp_path / "volunteer_submissions.csv"
    res = save_volunteer_submission(
        {
            "full_name": "Usman Tariq",
            "email": "usman.tariq@example.pk",
            "city": "Islamabad",
            "country": "Pakistan",
            "organization_or_university": "NUST",
            "experience_level": "Complete Beginner (Zero AI Experience)",
            "volunteer_track": "Pilot Run Volunteer — Guide Me Where Needed",
            "hours_per_week": 6,
            "training_verification_code": "MLAB-1234567890AB",
            "motivation_notes": "Excited to support MoLab Pakistan.",
        },
        csv_path=vol_csv,
        sync_github=False,
    )
    assert res["record"]["volunteer_id"].startswith("VOL-")
    assert res["record"]["training_completed_flag"] is True
    assert vol_csv.exists()

    stats = get_aggregate_volunteer_stats(csv_path=vol_csv)
    assert stats["total_volunteers"] == 1
    assert stats["trained_volunteers"] == 1
    raw_stats = json.dumps(stats).lower()
    assert "usman" not in raw_stats
    assert "example.pk" not in raw_stats


def test_github_csv_sync_create_and_append_with_conflict_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    import base64
    import urllib.error
    import urllib.request
    from src.training_portal import TRAINING_COMPLETION_COLUMNS, sync_csv_row_to_github

    remote_store: dict[str, dict[str, Any]] = {}
    conflict_injected = {"done": False}

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._data = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def _fake_urlopen(req: urllib.request.Request, timeout: int = 12) -> _FakeResp:
        url = req.full_url.split("?")[0]
        method = req.get_method()
        if method == "GET":
            if url not in remote_store:
                raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]
            return _FakeResp(remote_store[url])
        if method == "PUT":
            body = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
            if url in remote_store and not conflict_injected["done"]:
                conflict_injected["done"] = True
                raise urllib.error.HTTPError(url, 409, "Conflict", hdrs=None, fp=None)  # type: ignore[arg-type]
            new_sha = f"sha_{len(remote_store) + 1}_{len(body['content'])}"
            remote_store[url] = {
                "sha": new_sha,
                "content": body["content"],
            }
            return _FakeResp(
                {
                    "commit": {"sha": new_sha},
                    "content": {"html_url": "https://github.com/molab-pakistan/pilot-data/blob/main/data/training_completions.csv"},
                }
            )
        raise AssertionError(f"Unexpected HTTP method: {method}")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    cfg = {
        "token": "github_pat_fake_test_token",
        "repo": "molab-pakistan/pilot-data",
        "branch": "main",
        "data_prefix": "data",
    }

    row1 = {col: "" for col in TRAINING_COMPLETION_COLUMNS}
    row1.update({"session_id": "TRN-1", "verification_code": "MLAB-AAA", "email": "first@molab.pk", "score_pct": 100.0})
    r1 = sync_csv_row_to_github(
        "training_completions.csv",
        TRAINING_COMPLETION_COLUMNS,
        row1,
        "training: add first row",
        github_config=cfg,
    )
    assert r1["synced"] is True
    assert r1["mode"] == "github_and_local"

    # Second write hits simulated HTTP 409 once, retries cleanly, and preserves row1 + row2
    row2 = {col: "" for col in TRAINING_COMPLETION_COLUMNS}
    row2.update({"session_id": "TRN-2", "verification_code": "MLAB-BBB", "email": "second@molab.pk", "score_pct": 90.0})
    r2 = sync_csv_row_to_github(
        "training_completions.csv",
        TRAINING_COMPLETION_COLUMNS,
        row2,
        "training: add second row",
        github_config=cfg,
    )
    assert r2["synced"] is True
    assert conflict_injected["done"] is True

    stored_url = next(iter(remote_store.keys()))
    decoded_csv = base64.b64decode(remote_store[stored_url]["content"]).decode("utf-8")
    assert "first@molab.pk" in decoded_csv
    assert "second@molab.pk" in decoded_csv
    assert decoded_csv.strip().splitlines()[0].startswith("session_id,verification_code,email")
