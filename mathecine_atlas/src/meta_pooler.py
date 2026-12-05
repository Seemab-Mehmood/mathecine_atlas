"""DerSimonian-Laird federated meta-analysis and zero-PHI report pooling for MATHECINE Atlas.

Incubated at Mathematical Oncology Lab Pakistan (MoLab).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_REPORTS_DIR: Path = Path(__file__).resolve().parent.parent / "incoming_reports"
MAX_REPORT_BYTES: int = 10_240
Z_95: float = 1.959963984540054

FORBIDDEN_PHI_KEYS: frozenset[str] = frozenset(
    {
        "cnic",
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
)

_CNIC_REGEX = re.compile(r"\b\d{5}-\d{7}-\d\b")
_PK_MOBILE_REGEX = re.compile(r"(?<!\d)(?:\+92[- ]?|0)3\d{2}[- ]?\d{7}(?!\d)")
_EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

_REQUIRED_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "schema_version",
    "report_id",
    "generated_at",
    "generator",
    "site_metadata",
    "cohort_summary",
    "local_metrics",
    "global_benchmark",
    "recalibration",
)

_REQUIRED_SITE_METADATA_KEYS: tuple[str, ...] = (
    "site_id",
    "site_name",
    "city",
    "province",
    "country",
    "region",
    "specialty",
    "task",
    "model_name",
    "clinical_setting",
    "scanner_tier",
    "device_model",
)

_REQUIRED_COHORT_KEYS: tuple[str, ...] = (
    "total_cases",
    "positive_cases",
    "negative_cases",
    "prevalence",
    "data_readiness_score",
    "phi_scrubbed",
    "certification_status",
)

_REQUIRED_LOCAL_METRICS: tuple[str, ...] = (
    "sensitivity",
    "specificity",
    "auroc",
    "ece",
)

_REQUIRED_GLOBAL_BENCHMARK_KEYS: tuple[str, ...] = (
    "source",
    "sensitivity",
    "specificity",
    "auroc",
)

_REQUIRED_RECALIBRATION_KEYS: tuple[str, ...] = (
    "method",
    "default_threshold",
    "recommended_local_threshold",
    "post_recalibration_ece",
)

LEADERBOARD_COLUMNS: list[str] = [
    "site_id",
    "site_name",
    "city",
    "province",
    "specialty",
    "model_name",
    "clinical_setting",
    "scanner_tier",
    "device_model",
    "total_cases",
    "local_sensitivity",
    "sens_ci_low",
    "sens_ci_high",
    "sens_se",
    "global_sensitivity",
    "sensitivity_shift",
    "sensitivity_shift_pp",
    "local_specificity",
    "spec_ci_low",
    "spec_ci_high",
    "global_specificity",
    "specificity_shift",
    "local_auroc",
    "auroc_ci_low",
    "auroc_ci_high",
    "global_auroc",
    "auroc_shift",
    "local_ece",
    "post_recal_ece",
    "recommended_threshold",
    "data_readiness_score",
    "certification_status",
    "dl_weight_pct",
]


@dataclass
class PooledMetric:
    """DerSimonian-Laird random-effects pooled estimate for a diagnostic metric."""

    metric: str
    k: int
    total_n: int
    pooled: float
    ci_low: float
    ci_high: float
    se: float
    tau2: float
    i2: float
    q_stat: float
    q_df: int
    q_pvalue: float
    fixed_effect_pooled: float
    heterogeneity_label: str
    site_weights: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ShiftSummary:
    """Dataset-shift summary comparing local pooled performance against global benchmarks."""

    metric: str
    local_pooled: float
    global_mean: float
    pooled_delta: float
    mean_site_delta: float
    mean_drop_pp: float
    ci_low_delta: float
    ci_high_delta: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LoadResult:
    """Result of scanning and validating incoming Consortium_Summary.json files."""

    reports: list[dict[str, Any]]
    rejected_files: list[dict[str, Any]]
    signature: str
    loaded_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _classify_heterogeneity(i2: float) -> str:
    if i2 < 25.0:
        return "Low (<25%)"
    if i2 < 50.0:
        return "Moderate (25-50%)"
    if i2 < 75.0:
        return "Substantial (50-75%)"
    return "Considerable (>=75%)"


def _normalize_key(key: Any) -> str:
    return str(key).strip().lower().replace(" ", "_").replace("-", "_")


def _scan_text_for_phi(text: str, findings: list[str], seen: set[str]) -> None:
    if not text:
        return
    if _CNIC_REGEX.search(text) and "phi_pattern:pakistani_cnic" not in seen:
        seen.add("phi_pattern:pakistani_cnic")
        findings.append("phi_pattern:pakistani_cnic")
    if _PK_MOBILE_REGEX.search(text) and "phi_pattern:pakistani_mobile" not in seen:
        seen.add("phi_pattern:pakistani_mobile")
        findings.append("phi_pattern:pakistani_mobile")
    if _EMAIL_REGEX.search(text) and "phi_pattern:email" not in seen:
        seen.add("phi_pattern:email")
        findings.append("phi_pattern:email")


def get_reports_signature(reports_dir: Path | str = DEFAULT_REPORTS_DIR) -> str:
    """Return a deterministic SHA-256 fingerprint across sorted incoming *.json files."""
    dir_path = Path(reports_dir)
    hasher = hashlib.sha256()

    if not dir_path.exists() or not dir_path.is_dir():
        hasher.update(b"MISSING_DIR")
        return hasher.hexdigest()

    json_files = sorted(dir_path.glob("*.json"), key=lambda p: p.name)
    if not json_files:
        hasher.update(b"NO_REPORTS")
        return hasher.hexdigest()

    for file_path in json_files:
        try:
            stat = file_path.stat()
            token = f"{file_path.name}|{stat.st_size}|{stat.st_mtime_ns}\n"
        except OSError:
            token = f"{file_path.name}|STAT_ERROR\n"
        hasher.update(token.encode("utf-8"))

    return hasher.hexdigest()


def contains_phi(payload: Any, raw_text: str = "") -> list[str]:
    """Scan a JSON payload and optional raw text for forbidden PHI keys or patterns.

    Returns abstract indicator labels only — never raw patient strings.
    """
    findings: list[str] = []
    seen: set[str] = set()

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, val in node.items():
                norm_key = _normalize_key(key)
                if norm_key in FORBIDDEN_PHI_KEYS:
                    tag = f"forbidden_key:{norm_key}"
                    if tag not in seen:
                        seen.add(tag)
                        findings.append(tag)
                _walk(val)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)
        elif isinstance(node, str):
            _scan_text_for_phi(node, findings, seen)

    _walk(payload)
    if raw_text:
        _scan_text_for_phi(raw_text, findings, seen)

    return findings


def validate_report_schema(
    payload: dict[str, Any],
    file_size_bytes: int | None = None,
    raw_text: str = "",
) -> tuple[bool, list[str]]:
    """Validate an incoming Consortium_Summary.json payload against Schema v1.0."""
    errors: list[str] = []

    if not isinstance(payload, dict):
        return False, ["Report payload must be a JSON object."]

    effective_size = file_size_bytes
    if effective_size is None and raw_text:
        effective_size = len(raw_text.encode("utf-8"))
    if effective_size is not None and effective_size > MAX_REPORT_BYTES:
        errors.append(
            f"Report size ({effective_size} bytes) exceeds MAX_REPORT_BYTES ({MAX_REPORT_BYTES} bytes)."
        )

    phi_flags = contains_phi(payload, raw_text=raw_text)
    if phi_flags:
        errors.append(f"PHI safeguard triggered ({', '.join(phi_flags)}).")

    for key in _REQUIRED_TOP_LEVEL_KEYS:
        if key not in payload:
            errors.append(f"Missing required top-level key: '{key}'.")

    for str_key in ("schema_version", "report_id", "generated_at", "generator"):
        if str_key in payload and (not isinstance(payload[str_key], str) or not payload[str_key].strip()):
            errors.append(f"Top-level key '{str_key}' must be a non-empty string.")

    # Validate site_metadata
    site_meta = payload.get("site_metadata")
    if site_meta is not None:
        if not isinstance(site_meta, dict):
            errors.append("'site_metadata' must be a JSON object.")
        else:
            for key in _REQUIRED_SITE_METADATA_KEYS:
                val = site_meta.get(key)
                if not isinstance(val, str) or not val.strip():
                    errors.append(f"Missing or invalid site_metadata.{key}.")

    # Validate cohort_summary
    cohort = payload.get("cohort_summary")
    if cohort is not None:
        if not isinstance(cohort, dict):
            errors.append("'cohort_summary' must be a JSON object.")
        else:
            for key in _REQUIRED_COHORT_KEYS:
                if key not in cohort:
                    errors.append(f"Missing cohort_summary.{key}.")

            if cohort.get("phi_scrubbed") is not True:
                errors.append("cohort_summary.phi_scrubbed must be boolean true.")

            total_cases = cohort.get("total_cases")
            if not _is_int(total_cases) or total_cases < 50:
                errors.append("cohort_summary.total_cases must be an integer >= 50.")

            for count_key in ("positive_cases", "negative_cases"):
                val = cohort.get(count_key)
                if not _is_int(val) or val < 0:
                    errors.append(f"cohort_summary.{count_key} must be a non-negative integer.")

            prevalence = cohort.get("prevalence")
            if not _is_number(prevalence) or not (0.0 <= float(prevalence) <= 1.0):
                errors.append("cohort_summary.prevalence must be a number in [0.0, 1.0].")

            readiness = cohort.get("data_readiness_score")
            if not _is_number(readiness) or not (0.0 <= float(readiness) <= 100.0):
                errors.append("cohort_summary.data_readiness_score must be a number in [0.0, 100.0].")

            cert = cohort.get("certification_status")
            if not isinstance(cert, str) or not cert.strip():
                errors.append("cohort_summary.certification_status must be a non-empty string.")

    # Validate local_metrics
    local_metrics = payload.get("local_metrics")
    if local_metrics is not None:
        if not isinstance(local_metrics, dict):
            errors.append("'local_metrics' must be a JSON object.")
        else:
            for metric in _REQUIRED_LOCAL_METRICS:
                entry = local_metrics.get(metric)
                if not isinstance(entry, dict):
                    errors.append(f"local_metrics.{metric} must be a JSON object.")
                    continue
                val = entry.get("value")
                if not _is_number(val) or not (0.0 <= float(val) <= 1.0):
                    errors.append(f"local_metrics.{metric}.value must be in [0.0, 1.0].")

                ci_low = entry.get("ci_low")
                ci_high = entry.get("ci_high")
                if ci_low is not None:
                    if not _is_number(ci_low) or not (0.0 <= float(ci_low) <= 1.0):
                        errors.append(f"local_metrics.{metric}.ci_low must be in [0.0, 1.0].")
                if ci_high is not None:
                    if not _is_number(ci_high) or not (0.0 <= float(ci_high) <= 1.0):
                        errors.append(f"local_metrics.{metric}.ci_high must be in [0.0, 1.0].")
                if (
                    ci_low is not None
                    and ci_high is not None
                    and _is_number(ci_low)
                    and _is_number(ci_high)
                    and float(ci_low) > float(ci_high)
                ):
                    errors.append(f"local_metrics.{metric}.ci_low cannot exceed ci_high.")

                se_val = entry.get("se")
                if se_val is not None:
                    if not _is_number(se_val) or float(se_val) < 0.0:
                        errors.append(f"local_metrics.{metric}.se must be a non-negative finite number.")

    # Validate global_benchmark
    global_bm = payload.get("global_benchmark")
    if global_bm is not None:
        if not isinstance(global_bm, dict):
            errors.append("'global_benchmark' must be a JSON object.")
        else:
            for key in _REQUIRED_GLOBAL_BENCHMARK_KEYS:
                if key not in global_bm:
                    errors.append(f"Missing global_benchmark.{key}.")
            if not isinstance(global_bm.get("source"), str) or not str(global_bm.get("source", "")).strip():
                errors.append("global_benchmark.source must be a non-empty string.")
            for metric in ("sensitivity", "specificity", "auroc"):
                val = global_bm.get(metric)
                if not _is_number(val) or not (0.0 <= float(val) <= 1.0):
                    errors.append(f"global_benchmark.{metric} must be in [0.0, 1.0].")

    # Validate recalibration
    recal = payload.get("recalibration")
    if recal is not None:
        if not isinstance(recal, dict):
            errors.append("'recalibration' must be a JSON object.")
        else:
            for key in _REQUIRED_RECALIBRATION_KEYS:
                if key not in recal:
                    errors.append(f"Missing recalibration.{key}.")
            if not isinstance(recal.get("method"), str) or not str(recal.get("method", "")).strip():
                errors.append("recalibration.method must be a non-empty string.")
            for num_key in ("default_threshold", "recommended_local_threshold", "post_recalibration_ece"):
                val = recal.get(num_key)
                if not _is_number(val) or not (0.0 <= float(val) <= 1.0):
                    errors.append(f"recalibration.{num_key} must be in [0.0, 1.0].")

    # Validate optional subgroups
    subgroups = payload.get("subgroups")
    if subgroups is not None:
        if not isinstance(subgroups, dict):
            errors.append("'subgroups' must be a JSON object when provided.")
        else:
            for dim_name, dim_map in subgroups.items():
                if not isinstance(dim_map, dict):
                    errors.append(f"subgroups.{dim_name} must be a JSON object.")
                    continue
                for sub_label, stats_obj in dim_map.items():
                    if not isinstance(stats_obj, dict):
                        errors.append(f"subgroups.{dim_name}.{sub_label} must be a JSON object.")
                        continue
                    n_val = stats_obj.get("n")
                    if n_val is not None and (not _is_int(n_val) or n_val < 0):
                        errors.append(f"subgroups.{dim_name}.{sub_label}.n must be a non-negative integer.")
                    for metric in ("sensitivity", "specificity", "auroc"):
                        m_val = stats_obj.get(metric)
                        if m_val is not None and (not _is_number(m_val) or not (0.0 <= float(m_val) <= 1.0)):
                            errors.append(
                                f"subgroups.{dim_name}.{sub_label}.{metric} must be in [0.0, 1.0]."
                            )

    return len(errors) == 0, errors


def load_incoming_reports(reports_dir: Path | str = DEFAULT_REPORTS_DIR) -> LoadResult:
    """Scan, validate, and ingest all eligible *.json reports from reports_dir."""
    dir_path = Path(reports_dir)
    signature = get_reports_signature(dir_path)
    loaded_at = datetime.now(timezone.utc).isoformat()
    reports: list[dict[str, Any]] = []
    rejected_files: list[dict[str, Any]] = []

    if not dir_path.exists() or not dir_path.is_dir():
        return LoadResult(
            reports=reports,
            rejected_files=rejected_files,
            signature=signature,
            loaded_at=loaded_at,
        )

    for file_path in sorted(dir_path.glob("*.json"), key=lambda p: p.name):
        try:
            stat_size = file_path.stat().st_size
        except OSError as exc:
            rejected_files.append({"filename": file_path.name, "reason": f"Stat error: {exc}"})
            continue

        if stat_size > MAX_REPORT_BYTES:
            rejected_files.append(
                {
                    "filename": file_path.name,
                    "reason": (
                        f"File size ({stat_size} bytes) exceeds MAX_REPORT_BYTES "
                        f"({MAX_REPORT_BYTES} bytes)."
                    ),
                }
            )
            continue

        try:
            raw_bytes = file_path.read_bytes()
        except OSError as exc:
            rejected_files.append({"filename": file_path.name, "reason": f"Read error: {exc}"})
            continue

        file_size = len(raw_bytes)
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            rejected_files.append(
                {"filename": file_path.name, "reason": "File is not valid UTF-8 text."}
            )
            continue

        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            rejected_files.append(
                {
                    "filename": file_path.name,
                    "reason": f"Malformed JSON: {exc.msg} (line {exc.lineno}, col {exc.colno}).",
                }
            )
            continue

        is_valid, errors = validate_report_schema(
            payload, file_size_bytes=file_size, raw_text=raw_text
        )
        if not is_valid:
            rejected_files.append({"filename": file_path.name, "reason": "; ".join(errors)})
            continue

        annotated = dict(payload)
        annotated["_source_file"] = file_path.name
        annotated["_file_size_bytes"] = file_size
        reports.append(annotated)

    return LoadResult(
        reports=reports,
        rejected_files=rejected_files,
        signature=signature,
        loaded_at=loaded_at,
    )


def filter_reports(
    reports: list[dict[str, Any]],
    specialties: list[str] | None = None,
    scanner_tiers: list[str] | None = None,
    clinical_settings: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Filter loaded reports by specialty, scanner tier, and clinical setting."""
    spec_set = (
        {s.strip().lower() for s in specialties if isinstance(s, str) and s.strip()}
        if specialties
        else None
    )
    tier_set = (
        {s.strip().lower() for s in scanner_tiers if isinstance(s, str) and s.strip()}
        if scanner_tiers
        else None
    )
    setting_set = (
        {s.strip().lower() for s in clinical_settings if isinstance(s, str) and s.strip()}
        if clinical_settings
        else None
    )

    filtered: list[dict[str, Any]] = []
    for report in reports:
        meta = report.get("site_metadata", {})
        if not isinstance(meta, dict):
            continue
        if spec_set and str(meta.get("specialty", "")).strip().lower() not in spec_set:
            continue
        if tier_set and str(meta.get("scanner_tier", "")).strip().lower() not in tier_set:
            continue
        if setting_set and str(meta.get("clinical_setting", "")).strip().lower() not in setting_set:
            continue
        filtered.append(report)

    return filtered


def derive_standard_error(
    metric_entry: dict[str, Any],
    metric_name: str,
    cohort_summary: dict[str, Any],
) -> float:
    """Derive a strictly positive standard error from explicit SE, 95% CI, or cohort counts."""
    se_raw = metric_entry.get("se")
    if se_raw is not None and _is_number(se_raw) and float(se_raw) > 0.0:
        return float(se_raw)

    ci_low = metric_entry.get("ci_low")
    ci_high = metric_entry.get("ci_high")
    if (
        ci_low is not None
        and ci_high is not None
        and _is_number(ci_low)
        and _is_number(ci_high)
        and float(ci_high) > float(ci_low)
    ):
        return float((float(ci_high) - float(ci_low)) / (2.0 * Z_95))

    p = float(np.clip(float(metric_entry.get("value", 0.5)), 0.0, 1.0))
    m_lower = metric_name.strip().lower()
    total_n = int(cohort_summary.get("total_cases") or 0)
    pos_n = int(cohort_summary.get("positive_cases") or 0)
    neg_n = int(cohort_summary.get("negative_cases") or 0)

    if m_lower == "auroc" and pos_n > 0 and neg_n > 0:
        q1 = p / (2.0 - p) if p < 2.0 else 1.0
        q2 = (2.0 * (p ** 2)) / (1.0 + p)
        n_eff = max(total_n, pos_n + neg_n, 1)
        hm_var = (
            p * (1.0 - p)
            + max(pos_n - 1, 0) * max(q1 - p ** 2, 0.0)
            + max(neg_n - 1, 0) * max(q2 - p ** 2, 0.0)
        ) / float(pos_n * neg_n)
        continuity_var = 1.0 / (4.0 * (n_eff ** 2))
        se_val = math.sqrt(max(hm_var + continuity_var, 1e-12))
        return max(se_val, 1e-6)

    if m_lower == "sensitivity":
        n = pos_n if pos_n > 0 else max(total_n, 1)
    elif m_lower == "specificity":
        n = neg_n if neg_n > 0 else max(total_n, 1)
    else:
        n = max(total_n, 1)

    variance = (p * (1.0 - p) + 1.0 / (4.0 * n)) / float(n)
    return max(math.sqrt(max(variance, 1e-12)), 1e-6)


def dersimonian_laird_pool(
    effects: list[float],
    variances: list[float],
    sample_sizes: list[int] | None = None,
    site_names: list[str] | None = None,
    metric: str = "sensitivity",
    clip_bounds: tuple[float, float] | None = (0.0, 1.0),
) -> PooledMetric:
    """Compute textbook DerSimonian-Laird (1986) random-effects meta-analysis."""
    y = np.asarray(effects, dtype=float)
    v_raw = np.asarray(variances, dtype=float)

    if y.ndim != 1 or v_raw.ndim != 1 or len(y) == 0:
        raise ValueError("effects and variances must be non-empty 1-D sequences.")
    if len(y) != len(v_raw):
        raise ValueError("effects and variances must have identical lengths.")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(v_raw))):
        raise ValueError("effects and variances must contain only finite numbers.")
    if np.any(v_raw < 0.0):
        raise ValueError("variances must be non-negative.")

    k = int(len(y))
    v = np.maximum(v_raw, 1e-12)

    if sample_sizes is not None:
        if len(sample_sizes) != k:
            raise ValueError("sample_sizes must have the same length as effects.")
        total_n = int(sum(int(n) for n in sample_sizes))
    else:
        total_n = 0

    if site_names is not None:
        if len(site_names) != k:
            raise ValueError("site_names must have the same length as effects.")
        raw_names = [str(name) for name in site_names]
        if len(set(raw_names)) == k:
            resolved_names = raw_names
        else:
            counts: dict[str, int] = {}
            resolved_names = []
            for name in raw_names:
                counts[name] = counts.get(name, 0) + 1
                resolved_names.append(
                    name if counts[name] == 1 else f"{name} ({counts[name]})"
                )
    else:
        resolved_names = [f"Site {idx + 1}" for idx in range(k)]

    w_fe = 1.0 / v
    sum_w_fe = float(np.sum(w_fe))
    theta_fe = float(np.sum(w_fe * y) / sum_w_fe)

    if k == 1:
        tau2 = 0.0
        i2 = 0.0
        q_stat = 0.0
        q_df = 0
        q_pvalue = 1.0
        theta_dl = float(y[0])
        se_dl = float(math.sqrt(float(v[0])))
        site_weights = {resolved_names[0]: 100.0}
    else:
        q_stat = float(np.sum(w_fe * ((y - theta_fe) ** 2)))
        q_df = k - 1
        c_val = float(sum_w_fe - float(np.sum(w_fe ** 2)) / sum_w_fe)
        tau2 = max(0.0, (q_stat - q_df) / c_val) if c_val > 0.0 else 0.0
        i2 = max(0.0, (q_stat - q_df) / q_stat) * 100.0 if q_stat > 0.0 else 0.0
        q_pvalue = float(stats.chi2.sf(q_stat, q_df))
        w_re = 1.0 / (v + tau2)
        sum_w_re = float(np.sum(w_re))
        theta_dl = float(np.sum(w_re * y) / sum_w_re)
        se_dl = float(math.sqrt(1.0 / sum_w_re))
        site_weights = {
            resolved_names[idx]: round(float(w_re[idx] / sum_w_re * 100.0), 2)
            for idx in range(k)
        }

    ci_low = theta_dl - Z_95 * se_dl
    ci_high = theta_dl + Z_95 * se_dl
    if clip_bounds is not None:
        lo, hi = clip_bounds
        ci_low = float(np.clip(ci_low, lo, hi))
        ci_high = float(np.clip(ci_high, lo, hi))
    else:
        ci_low = float(ci_low)
        ci_high = float(ci_high)

    return PooledMetric(
        metric=metric,
        k=k,
        total_n=total_n,
        pooled=theta_dl,
        ci_low=ci_low,
        ci_high=ci_high,
        se=se_dl,
        tau2=tau2,
        i2=i2,
        q_stat=q_stat,
        q_df=q_df,
        q_pvalue=q_pvalue,
        fixed_effect_pooled=theta_fe,
        heterogeneity_label=_classify_heterogeneity(i2),
        site_weights=site_weights,
    )


def _metric_ci_bounds(
    metric_entry: dict[str, Any],
    metric_name: str,
    cohort_summary: dict[str, Any],
) -> tuple[float, float, float, float]:
    val = float(metric_entry["value"])
    se = derive_standard_error(metric_entry, metric_name, cohort_summary)
    ci_low_raw = metric_entry.get("ci_low")
    ci_high_raw = metric_entry.get("ci_high")
    ci_low = (
        float(ci_low_raw)
        if ci_low_raw is not None and _is_number(ci_low_raw)
        else float(np.clip(val - Z_95 * se, 0.0, 1.0))
    )
    ci_high = (
        float(ci_high_raw)
        if ci_high_raw is not None and _is_number(ci_high_raw)
        else float(np.clip(val + Z_95 * se, 0.0, 1.0))
    )
    return val, ci_low, ci_high, se


def build_leaderboard_dataframe(reports: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a standardized site-level leaderboard DataFrame with DL sensitivity weights."""
    if not reports:
        return pd.DataFrame(columns=LEADERBOARD_COLUMNS)

    sens_effects: list[float] = []
    sens_variances: list[float] = []
    sample_sizes: list[int] = []
    row_keys: list[str] = []

    for idx, report in enumerate(reports):
        cohort = report["cohort_summary"]
        sens_entry = report["local_metrics"]["sensitivity"]
        sens_val = float(sens_entry["value"])
        sens_se = derive_standard_error(sens_entry, "sensitivity", cohort)
        sens_effects.append(sens_val)
        sens_variances.append(sens_se ** 2)
        sample_sizes.append(int(cohort["total_cases"]))
        row_keys.append(f"row_{idx}")

    sens_pooled = dersimonian_laird_pool(
        effects=sens_effects,
        variances=sens_variances,
        sample_sizes=sample_sizes,
        site_names=row_keys,
        metric="sensitivity",
        clip_bounds=(0.0, 1.0),
    )

    rows: list[dict[str, Any]] = []
    for idx, report in enumerate(reports):
        meta = report["site_metadata"]
        cohort = report["cohort_summary"]
        local = report["local_metrics"]
        global_bm = report["global_benchmark"]
        recal = report["recalibration"]

        local_sens, sens_lo, sens_hi, sens_se = _metric_ci_bounds(
            local["sensitivity"], "sensitivity", cohort
        )
        local_spec, spec_lo, spec_hi, _ = _metric_ci_bounds(
            local["specificity"], "specificity", cohort
        )
        local_auroc, auroc_lo, auroc_hi, _ = _metric_ci_bounds(
            local["auroc"], "auroc", cohort
        )
        local_ece = float(local["ece"]["value"])

        global_sens = float(global_bm["sensitivity"])
        global_spec = float(global_bm["specificity"])
        global_auroc = float(global_bm["auroc"])

        sens_shift = local_sens - global_sens
        spec_shift = local_spec - global_spec
        auroc_shift = local_auroc - global_auroc

        rows.append(
            {
                "site_id": str(meta["site_id"]),
                "site_name": str(meta["site_name"]),
                "city": str(meta["city"]),
                "province": str(meta["province"]),
                "specialty": str(meta["specialty"]),
                "model_name": str(meta["model_name"]),
                "clinical_setting": str(meta["clinical_setting"]),
                "scanner_tier": str(meta["scanner_tier"]),
                "device_model": str(meta["device_model"]),
                "total_cases": int(cohort["total_cases"]),
                "local_sensitivity": local_sens,
                "sens_ci_low": sens_lo,
                "sens_ci_high": sens_hi,
                "sens_se": sens_se,
                "global_sensitivity": global_sens,
                "sensitivity_shift": sens_shift,
                "sensitivity_shift_pp": round(sens_shift * 100.0, 2),
                "local_specificity": local_spec,
                "spec_ci_low": spec_lo,
                "spec_ci_high": spec_hi,
                "global_specificity": global_spec,
                "specificity_shift": spec_shift,
                "local_auroc": local_auroc,
                "auroc_ci_low": auroc_lo,
                "auroc_ci_high": auroc_hi,
                "global_auroc": global_auroc,
                "auroc_shift": auroc_shift,
                "local_ece": local_ece,
                "post_recal_ece": float(recal["post_recalibration_ece"]),
                "recommended_threshold": float(recal["recommended_local_threshold"]),
                "data_readiness_score": float(cohort["data_readiness_score"]),
                "certification_status": str(cohort["certification_status"]),
                "dl_weight_pct": float(sens_pooled.site_weights[f"row_{idx}"]),
            }
        )

    return pd.DataFrame(rows, columns=LEADERBOARD_COLUMNS)


def pool_consortium_metrics(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool local metrics and dataset shift across incoming site reports via DL random-effects."""
    if not reports:
        return {
            "site_count": 0,
            "total_cases": 0,
            "pooled_metrics": {},
            "global_benchmarks": {},
            "dataset_shift": {},
            "mean_dataset_shift_drop_pp": 0.0,
            "site_table": [],
        }

    site_names = [str(r["site_metadata"]["site_name"]) for r in reports]
    sample_sizes = [int(r["cohort_summary"]["total_cases"]) for r in reports]
    total_cases = int(sum(sample_sizes))

    pooled_metrics: dict[str, PooledMetric] = {}
    metric_effects: dict[str, list[float]] = {}
    metric_variances: dict[str, list[float]] = {}

    for metric in ("sensitivity", "specificity", "auroc", "ece"):
        if not all(metric in r.get("local_metrics", {}) for r in reports):
            continue
        effects = [float(r["local_metrics"][metric]["value"]) for r in reports]
        ses = [
            derive_standard_error(
                r["local_metrics"][metric], metric, r["cohort_summary"]
            )
            for r in reports
        ]
        variances = [se ** 2 for se in ses]
        metric_effects[metric] = effects
        metric_variances[metric] = variances
        pooled_metrics[metric] = dersimonian_laird_pool(
            effects=effects,
            variances=variances,
            sample_sizes=sample_sizes,
            site_names=site_names,
            metric=metric,
            clip_bounds=(0.0, 1.0),
        )

    global_benchmarks: dict[str, dict[str, float]] = {}
    dataset_shift: dict[str, ShiftSummary] = {}

    for metric in ("sensitivity", "specificity", "auroc"):
        if metric not in pooled_metrics:
            continue
        global_vals = np.asarray(
            [float(r["global_benchmark"][metric]) for r in reports], dtype=float
        )
        local_vals = np.asarray(metric_effects[metric], dtype=float)
        variances = np.asarray(metric_variances[metric], dtype=float)

        w_iv = 1.0 / np.maximum(variances, 1e-12)
        global_mean = float(np.mean(global_vals))
        global_iv_weighted = float(np.sum(w_iv * global_vals) / np.sum(w_iv))

        global_benchmarks[metric] = {
            "mean": global_mean,
            "iv_weighted": global_iv_weighted,
            "weighted_mean": global_iv_weighted,
            "min": float(np.min(global_vals)),
            "max": float(np.max(global_vals)),
        }

        site_deltas = (local_vals - global_vals).tolist()
        mean_site_delta = float(np.mean(site_deltas))
        dl_shift = dersimonian_laird_pool(
            effects=site_deltas,
            variances=variances.tolist(),
            sample_sizes=sample_sizes,
            site_names=site_names,
            metric=f"{metric}_shift",
            clip_bounds=(-1.0, 1.0),
        )

        local_pooled = float(pooled_metrics[metric].pooled)
        pooled_delta = float(local_pooled - global_mean)
        ci_low_delta = float(np.clip(pooled_delta - Z_95 * dl_shift.se, -1.0, 1.0))
        ci_high_delta = float(np.clip(pooled_delta + Z_95 * dl_shift.se, -1.0, 1.0))

        dataset_shift[metric] = ShiftSummary(
            metric=metric,
            local_pooled=local_pooled,
            global_mean=global_mean,
            pooled_delta=pooled_delta,
            mean_site_delta=mean_site_delta,
            mean_drop_pp=round(-pooled_delta * 100.0, 2),
            ci_low_delta=ci_low_delta,
            ci_high_delta=ci_high_delta,
        )

    mean_dataset_shift_drop_pp = (
        round(-dataset_shift["sensitivity"].pooled_delta * 100.0, 2)
        if "sensitivity" in dataset_shift
        else 0.0
    )

    leaderboard_df = build_leaderboard_dataframe(reports)
    site_table = leaderboard_df.to_dict(orient="records")

    return {
        "site_count": len(reports),
        "total_cases": total_cases,
        "pooled_metrics": pooled_metrics,
        "global_benchmarks": global_benchmarks,
        "dataset_shift": dataset_shift,
        "mean_dataset_shift_drop_pp": mean_dataset_shift_drop_pp,
        "site_table": site_table,
    }


def build_subgroup_shift_matrix(
    reports: list[dict[str, Any]],
    dimension: str = "clinical_setting",
    metric: str = "sensitivity",
    as_delta_pp: bool = True,
) -> pd.DataFrame:
    """Build a site-by-subgroup pivot matrix of dataset-shift deltas (pp) or subgroup %."""
    if not reports:
        df_empty = pd.DataFrame()
        df_empty.index.name = "site_name"
        return df_empty

    raw_site_names = [str(r["site_metadata"]["site_name"]) for r in reports]
    has_duplicates = len(set(raw_site_names)) != len(raw_site_names)

    matrix_rows: dict[str, dict[str, float]] = {}
    observed_labels: list[str] = []

    for report in reports:
        meta = report["site_metadata"]
        site_label = (
            f"{meta['site_name']} ({meta['site_id']})"
            if has_duplicates
            else str(meta["site_name"])
        )
        subgroups = report.get("subgroups") or {}
        dim_data = subgroups.get(dimension)
        if not isinstance(dim_data, dict):
            continue

        global_bm = report.get("global_benchmark", {})
        global_ref = global_bm.get(metric)
        row_dict: dict[str, float] = {}

        for sub_label, stats_obj in dim_data.items():
            if not isinstance(stats_obj, dict):
                continue
            val = stats_obj.get(metric)
            if val is None or not _is_number(val):
                continue
            val_f = float(val)
            if as_delta_pp:
                if global_ref is None or not _is_number(global_ref):
                    continue
                cell = round((val_f - float(global_ref)) * 100.0, 2)
            else:
                cell = round(val_f * 100.0, 2)
            label_str = str(sub_label)
            row_dict[label_str] = cell
            if label_str not in observed_labels:
                observed_labels.append(label_str)

        if row_dict:
            matrix_rows[site_label] = row_dict

    if not matrix_rows:
        df_empty = pd.DataFrame()
        df_empty.index.name = "site_name"
        return df_empty

    preferred_orders: dict[str, list[str]] = {
        "clinical_setting": ["Urban", "Semi-Urban", "Rural"],
        "sex": ["Female", "Male"],
        "age_group": ["<40", "40-59", "60+", "<45", "45-64", "65+"],
    }
    pref = preferred_orders.get(dimension, [])
    ordered_cols = [c for c in pref if c in observed_labels] + sorted(
        c for c in observed_labels if c not in pref
    )

    df = pd.DataFrame.from_dict(matrix_rows, orient="index")
    df = df.reindex(columns=ordered_cols)
    df.index.name = "site_name"
    return df


def export_leaderboard_csv(reports: list[dict[str, Any]]) -> str:
    """Export the site-level leaderboard table to CSV string."""
    df = build_leaderboard_dataframe(reports)
    return df.to_csv(index=False)


def generate_policy_brief_markdown(
    reports: list[dict[str, Any]],
    pooled_summary: dict[str, Any] | None = None,
) -> str:
    """Generate an executive Markdown policy brief summarizing federated meta-analysis."""
    summary = pooled_summary if pooled_summary is not None else pool_consortium_metrics(reports)
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines: list[str] = [
        "# MATHECINE Atlas — Federated Clinical AI Safety & Dataset Shift Policy Brief",
        "",
        "**Platform:** MATHECINE Atlas (Incubated at Mathematical Oncology Lab Pakistan — MoLab)  ",
        "**Consortium Launch Target:** January 1, 2027  ",
        f"**Brief Generated:** {generated_utc}  ",
        "**Privacy Architecture:** Zero-PHI Federated Summary Pooling (`<= 10 KB` JSON per site)",
        "",
        "---",
        "",
    ]

    if summary["site_count"] == 0:
        lines.extend(
            [
                "## Executive Status",
                "",
                "No validated `Consortium_Summary.json` reports are currently loaded in the active filter view.",
                "Drop zero-PHI site summaries generated by MATHECINE Lens into `incoming_reports/` to activate live DerSimonian-Laird pooling.",
                "",
            ]
        )
        return "\n".join(lines)

    pooled_metrics: dict[str, PooledMetric] = summary["pooled_metrics"]
    dataset_shift: dict[str, ShiftSummary] = summary["dataset_shift"]

    sens_p = pooled_metrics["sensitivity"]
    spec_p = pooled_metrics["specificity"]
    auroc_p = pooled_metrics["auroc"]
    ece_p = pooled_metrics.get("ece")
    sens_shift = dataset_shift["sensitivity"]
    spec_shift = dataset_shift["specificity"]
    auroc_shift = dataset_shift["auroc"]

    lines.extend(
        [
            "## 1. Executive Summary (DerSimonian-Laird Random-Effects Meta-Analysis)",
            "",
            f"- **Consortium Coverage:** **{summary['site_count']}** clinical sites pooling **{summary['total_cases']:,}** audited patient cases.",
            (
                f"- **Pooled Local Sensitivity:** **{sens_p.pooled * 100:.2f}%** "
                f"(95% CI: {sens_p.ci_low * 100:.2f}%–{sens_p.ci_high * 100:.2f}%) vs. "
                f"Global Benchmark **{sens_shift.global_mean * 100:.2f}%** "
                f"(**{sens_shift.pooled_delta * 100:+.2f} pp** shift; mean sensitivity drop of "
                f"**{summary['mean_dataset_shift_drop_pp']:.2f} pp**)."
            ),
            (
                f"- **Between-Site Heterogeneity (Sensitivity):** "
                f"$I^2 = {sens_p.i2:.1f}\\%$ (**{sens_p.heterogeneity_label}**), "
                f"$\\tau^2 = {sens_p.tau2:.5f}$, Cochran's $Q = {sens_p.q_stat:.2f}$ "
                f"(df = {sens_p.q_df}, $p = {sens_p.q_pvalue:.4g}$)."
            ),
            (
                f"- **Pooled Local Specificity:** **{spec_p.pooled * 100:.2f}%** "
                f"(95% CI: {spec_p.ci_low * 100:.2f}%–{spec_p.ci_high * 100:.2f}%; "
                f"shift **{spec_shift.pooled_delta * 100:+.2f} pp**, $I^2 = {spec_p.i2:.1f}\\%$)."
            ),
            (
                f"- **Pooled Local AUROC:** **{auroc_p.pooled:.3f}** "
                f"(95% CI: {auroc_p.ci_low:.3f}–{auroc_p.ci_high:.3f}; "
                f"shift **{auroc_shift.pooled_delta * 100:+.2f} pp**, $I^2 = {auroc_p.i2:.1f}\\%$)."
            ),
        ]
    )

    if ece_p is not None:
        site_rows = summary.get("site_table") or []
        if site_rows:
            mean_post_recal = float(
                np.mean([float(row["post_recal_ece"]) for row in site_rows])
            )
            lines.append(
                f"- **Calibration Error (ECE):** Pooled pre-recalibration ECE **{ece_p.pooled:.3f}** "
                f"(95% CI: {ece_p.ci_low:.3f}–{ece_p.ci_high:.3f}); mean post-recalibration ECE "
                f"**{mean_post_recal:.3f}**."
            )
        else:
            lines.append(
                f"- **Calibration Error (ECE):** Pooled pre-recalibration ECE **{ece_p.pooled:.3f}** "
                f"(95% CI: {ece_p.ci_low:.3f}–{ece_p.ci_high:.3f})."
            )

    lines.extend(
        [
            "",
            "## 2. Participating Site Performance Leaderboard",
            "",
            "| Site | City | Specialty | Setting | N | Local Sens | Global Sens | Shift (pp) | DL Weight | Post-Recal ECE |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for row in summary["site_table"]:
        lines.append(
            f"| {row['site_name']} | {row['city']} | {row['specialty']} | "
            f"{row['clinical_setting']} | {row['total_cases']:,} | "
            f"{row['local_sensitivity'] * 100:.1f}% | {row['global_sensitivity'] * 100:.1f}% | "
            f"{row['sensitivity_shift_pp']:+.2f} | {row['dl_weight_pct']:.1f}% | "
            f"{row['post_recal_ece']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Policy & Local Recalibration Recommendations",
            "",
            "1. **Mandate Local Pre-Deployment Recalibration:** Global vendor thresholds consistently under-detect pathology in rural clinics and handheld/portable imaging workflows. Hospitals must apply site-specific Platt/isotonic recalibration and local operating thresholds prior to clinical rollout.",
            "2. **Enforce 4-Gate Readiness Certification (>=90%):** Require zero-PHI scrubbing, mandatory schema completeness (<5% missingness), image/label quality screening, and rural/sex/device subgroup power before accepting hospital audit cohorts.",
            "3. **Stratified Monitoring for High Heterogeneity ($I^2 \\ge 50\\%$):** Where substantial or considerable heterogeneity is detected across sites, regulatory clearance should be stratified by scanner tier and clinical setting rather than relying on a single national average.",
            "4. **Preserve Federated Data Sovereignty:** Continue exchanging strictly de-identified, `<10 KB` aggregate `Consortium_Summary.json` payloads so raw Pakistani patient records never leave hospital firewalls.",
            "",
        ]
    )

    return "\n".join(lines)
