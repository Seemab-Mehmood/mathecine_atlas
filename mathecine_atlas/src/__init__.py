"""MATHECINE Atlas core backend package.

Incubated at Mathematical Oncology Lab Pakistan (MoLab).
"""

from __future__ import annotations

from .auditor_portal import (
    APPLICATION_COLUMNS,
    BENCHMARK_FILES_PER_HOUR,
    DEFAULT_APPLICATIONS_CSV,
    HONEYPOT_MIN_ACCURACY_PCT,
    HONEYPOT_RATE,
    HOURLY_RATE_USD,
    QUALIFICATION_QUESTIONS,
    RATE_PER_FILE_USD,
    SANDBOX_PASS_SCORE_PCT,
    calculate_auditor_earnings,
    get_aggregate_application_stats,
    grade_qualification_sandbox,
    save_auditor_application,
)
from .meta_pooler import (
    DEFAULT_REPORTS_DIR,
    MAX_REPORT_BYTES,
    Z_95,
    LoadResult,
    PooledMetric,
    ShiftSummary,
    build_leaderboard_dataframe,
    build_subgroup_shift_matrix,
    contains_phi,
    derive_standard_error,
    dersimonian_laird_pool,
    export_leaderboard_csv,
    filter_reports,
    generate_policy_brief_markdown,
    get_reports_signature,
    load_incoming_reports,
    pool_consortium_metrics,
    validate_report_schema,
)
from .readiness_demo import (
    CERTIFICATION_THRESHOLD,
    MANDATORY_COLUMNS,
    GateResult,
    ReadinessReport,
    evaluate_readiness,
    generate_sample_pakistani_cohort,
    get_sample_csv_bytes,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    # meta_pooler
    "DEFAULT_REPORTS_DIR",
    "MAX_REPORT_BYTES",
    "Z_95",
    "PooledMetric",
    "ShiftSummary",
    "LoadResult",
    "get_reports_signature",
    "contains_phi",
    "validate_report_schema",
    "load_incoming_reports",
    "filter_reports",
    "derive_standard_error",
    "dersimonian_laird_pool",
    "pool_consortium_metrics",
    "build_leaderboard_dataframe",
    "build_subgroup_shift_matrix",
    "export_leaderboard_csv",
    "generate_policy_brief_markdown",
    # readiness_demo
    "MANDATORY_COLUMNS",
    "CERTIFICATION_THRESHOLD",
    "GateResult",
    "ReadinessReport",
    "generate_sample_pakistani_cohort",
    "get_sample_csv_bytes",
    "evaluate_readiness",
    # auditor_portal
    "HOURLY_RATE_USD",
    "BENCHMARK_FILES_PER_HOUR",
    "RATE_PER_FILE_USD",
    "HONEYPOT_RATE",
    "HONEYPOT_MIN_ACCURACY_PCT",
    "SANDBOX_PASS_SCORE_PCT",
    "DEFAULT_APPLICATIONS_CSV",
    "APPLICATION_COLUMNS",
    "QUALIFICATION_QUESTIONS",
    "calculate_auditor_earnings",
    "grade_qualification_sandbox",
    "save_auditor_application",
    "get_aggregate_application_stats",
]
