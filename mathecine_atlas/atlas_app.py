"""MATHECINE Atlas — Post-Model Clinical AI Validation & Benchmarking for LMICs.

Incubated at Mathematical Oncology Lab Pakistan (MoLab) | Launching January 1, 2027.

Public 4-tab Streamlit + Plotly web platform:
  1. Overview & How MATHECINE Works
  2. Live LMIC Benchmark Leaderboard (DerSimonian–Laird Random-Effects Meta-Analysis)
  3. Interactive 4-Gate Data Readiness Validator (Zero-Retention, Zero Raw Row Display)
  4. Sign Up as a Clinical / Data Auditor ($5/hr @ 360 files/hr, 5% Blind Honey-Pot QA)

Privacy Guarantee:
  MATHECINE Atlas NEVER renders raw patient rows anywhere in the interface. All consortium
  analytics consume strictly aggregate (<5 KB) zero-PHI JSON summaries, and uploaded test
  CSVs in Tab 3 are scored transiently in memory with strictly aggregate/redacted outputs.
"""

from __future__ import annotations

import html
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure local `src` package resolves cleanly regardless of working directory.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.auditor_portal import (  # noqa: E402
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
from src.meta_pooler import (  # noqa: E402
    DEFAULT_REPORTS_DIR,
    build_leaderboard_dataframe,
    build_subgroup_shift_matrix,
    export_leaderboard_csv,
    filter_reports,
    generate_policy_brief_markdown,
    get_reports_signature,
    load_incoming_reports,
    pool_consortium_metrics,
)
from src.readiness_demo import (  # noqa: E402
    CERTIFICATION_THRESHOLD,
    MANDATORY_COLUMNS,
    evaluate_readiness,
    generate_sample_pakistani_cohort,
    get_sample_csv_bytes,
)

# ---------------------------------------------------------------------------
# Clinical Journal Design Tokens (NEJM / Lancet Digital Health Aesthetic)
# ---------------------------------------------------------------------------
NAVY = "#0F2942"
NAVY_MID = "#1B3B5C"
SLATE = "#475569"
MUTED = "#64748B"
BORDER = "#E2E8F0"
CANVAS = "#F8FAFC"
WHITE = "#FFFFFF"

TEAL = "#0D9488"
TEAL_DARK = "#0F766E"
TEAL_BG = "#F0FDFA"
TEAL_BORDER = "#99F6E4"

CRIMSON = "#DC2626"
CRIMSON_DARK = "#B91C1C"
CRIMSON_BG = "#FEF2F2"
CRIMSON_BORDER = "#FECACA"

AMBER = "#D97706"
AMBER_BG = "#FFFBEB"
AMBER_BORDER = "#FDE68A"

PLOTLY_FONT = "Inter, Segoe UI, -apple-system, BlinkMacSystemFont, Helvetica Neue, Arial, sans-serif"
PLOTLY_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}

METRIC_LABELS = {
    "sensitivity": "Sensitivity",
    "specificity": "Specificity",
    "auroc": "AUROC",
}

METRIC_COL_MAP = {
    "sensitivity": {
        "local": "local_sensitivity",
        "ci_low": "sens_ci_low",
        "ci_high": "sens_ci_high",
        "global": "global_sensitivity",
        "shift": "sensitivity_shift",
        "shift_pp": "sensitivity_shift_pp",
    },
    "specificity": {
        "local": "local_specificity",
        "ci_low": "spec_ci_low",
        "ci_high": "spec_ci_high",
        "global": "global_specificity",
        "shift": "specificity_shift",
        "shift_pp": None,
    },
    "auroc": {
        "local": "local_auroc",
        "ci_low": "auroc_ci_low",
        "ci_high": "auroc_ci_high",
        "global": "global_auroc",
        "shift": "auroc_shift",
        "shift_pp": None,
    },
}

SUBGROUP_DIM_OPTIONS = {
    "Clinical Setting (Urban vs. Rural)": "clinical_setting",
    "Scanner Tier": "scanner_tier",
    "Age Group": "age_group",
    "Sex": "sex",
}

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MATHECINE Atlas — Post-Model Clinical AI Validation & Benchmarking for LMICs",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Safe Formatting & Defensive Accessor Utilities
# ---------------------------------------------------------------------------
def _esc(value: Any) -> str:
    """HTML-escape any dynamic text before rendering inside static HTML layouts."""
    return html.escape("" if value is None else str(value), quote=True)


def _pick(obj: Any, *keys: str, default: Any = None) -> Any:
    """Read an attribute or dict key gracefully across dataclasses and dicts."""
    if obj is None:
        return default
    for key in keys:
        if isinstance(obj, dict):
            if key in obj and obj[key] is not None:
                return obj[key]
        else:
            val = getattr(obj, key, None)
            if val is not None:
                return val
    return default


def _to_float(value: Any, default: float = float("nan")) -> float:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _fmt_pct(value: Any, decimals: int = 1, is_proportion: bool = True) -> str:
    num = _to_float(value)
    if math.isnan(num):
        return "—"
    scaled = num * 100.0 if (is_proportion and abs(num) <= 1.0001) else num
    return f"{scaled:.{decimals}f}%"


def _normalize_i2_pct(pm: Any) -> float:
    """Return I^2 on a 0–100 percentage scale regardless of backend convention."""
    raw_i2 = _to_float(_pick(pm, "i2"), 0.0)
    if math.isnan(raw_i2):
        return 0.0
    q_stat = _to_float(_pick(pm, "q_stat"), 0.0)
    q_df = _to_float(_pick(pm, "q_df"), 0.0)
    if 0.0 < raw_i2 <= 1.0 and q_stat > 0 and q_stat > q_df:
        expected_frac = max(0.0, (q_stat - q_df) / q_stat)
        if abs(raw_i2 - expected_frac) < 0.03 and expected_frac > 0.02:
            return raw_i2 * 100.0
    return raw_i2


def _extract_global_benchmark_mean(global_benchmarks: dict[str, Any], metric_key: str, shift_obj: Any = None) -> float:
    """Safely extract scalar global benchmark mean whether stored as float or summary dict."""
    raw = global_benchmarks.get(metric_key) if isinstance(global_benchmarks, dict) else None
    if isinstance(raw, dict):
        val = _to_float(_pick(raw, "mean", "iv_weighted", "weighted_mean"))
        if not math.isnan(val):
            return val
    else:
        val = _to_float(raw)
        if not math.isnan(val):
            return val
    return _to_float(_pick(shift_obj, "global_mean"), float("nan"))


def _format_timestamp(ts: Any) -> str:
    if isinstance(ts, datetime):
        return ts.strftime("%Y-%m-%d %H:%M:%S UTC")
    if isinstance(ts, str) and ts.strip():
        return ts.strip().replace("T", " ")[:19] + (" UTC" if "UTC" not in ts else "")
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _heterogeneity_badge_class(i2_pct: float) -> tuple[str, str]:
    if i2_pct < 25.0:
        return "badge-teal", "Low"
    if i2_pct < 75.0:
        return "badge-amber", "Moderate"
    return "badge-crimson", "Substantial / High"


# ---------------------------------------------------------------------------
# Clinical Styling (Static CSS Only — Zero Dynamic User Content)
# ---------------------------------------------------------------------------
def inject_clinical_css() -> None:
    st.markdown(
        f"""
        <style>
        html, body, [class*="css"] {{
            font-family: {PLOTLY_FONT};
            color: {NAVY};
        }}
        .stApp {{
            background-color: {CANVAS};
        }}
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 3rem;
            max-width: 1380px;
        }}

        /* Institutional Masthead */
        .atlas-masthead {{
            background: linear-gradient(135deg, {NAVY} 0%, {NAVY_MID} 72%, #115E59 100%);
            border-top: 4px solid {TEAL};
            border-radius: 12px;
            padding: 1.55rem 1.85rem;
            color: {WHITE};
            box-shadow: 0 6px 20px rgba(15, 41, 66, 0.12);
            margin-bottom: 0.9rem;
        }}
        .atlas-kicker {{
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            background: rgba(13, 148, 136, 0.24);
            border: 1px solid rgba(153, 246, 228, 0.45);
            color: #CCFBF1;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }}
        .atlas-title {{
            margin: 0;
            font-size: 2.05rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: {WHITE};
            line-height: 1.15;
        }}
        .atlas-subtitle {{
            margin: 0.4rem 0 0 0;
            font-size: 1.03rem;
            font-weight: 400;
            color: #E2E8F0;
            line-height: 1.45;
        }}

        /* Auto-Polling Live Strip */
        .poll-strip {{
            background: {WHITE};
            border: 1px solid {BORDER};
            border-left: 4px solid {TEAL};
            border-radius: 10px;
            padding: 0.65rem 1.1rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 1.15rem;
            font-size: 0.86rem;
            color: {SLATE};
            box-shadow: 0 1px 2px rgba(15, 41, 66, 0.04);
        }}
        .poll-dot {{
            display: inline-block;
            width: 9px;
            height: 9px;
            border-radius: 50%;
            background: {TEAL};
            box-shadow: 0 0 0 3px rgba(13, 148, 136, 0.2);
            margin-right: 0.4rem;
            vertical-align: middle;
        }}
        .poll-item strong {{
            color: {NAVY};
            font-variant-numeric: tabular-nums;
        }}
        .poll-mono {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.8rem;
            background: {CANVAS};
            border: 1px solid {BORDER};
            border-radius: 5px;
            padding: 0.1rem 0.4rem;
            color: {NAVY};
        }}

        /* Medical-Grade KPI Cards */
        .kpi-card {{
            background: {WHITE};
            border: 1px solid {BORDER};
            border-top: 3px solid {NAVY};
            border-radius: 10px;
            padding: 1.05rem 1.15rem;
            box-shadow: 0 1px 3px rgba(15, 41, 66, 0.05);
            height: 100%;
        }}
        .kpi-card.teal {{ border-top-color: {TEAL}; }}
        .kpi-card.crimson {{ border-top-color: {CRIMSON}; }}
        .kpi-card.amber {{ border-top-color: {AMBER}; }}
        .kpi-label {{
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {MUTED};
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.72rem;
            font-weight: 800;
            color: {NAVY};
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
            margin-bottom: 0.3rem;
        }}
        .kpi-value.teal {{ color: {TEAL_DARK}; }}
        .kpi-value.crimson {{ color: {CRIMSON}; }}
        .kpi-value.amber {{ color: {AMBER}; }}
        .kpi-sub {{
            font-size: 0.81rem;
            color: {SLATE};
            line-height: 1.35;
        }}

        /* Section Titles & Callouts */
        .section-heading {{
            font-size: 1.25rem;
            font-weight: 700;
            color: {NAVY};
            margin: 1.35rem 0 0.25rem 0;
            letter-spacing: -0.01em;
        }}
        .section-caption {{
            font-size: 0.91rem;
            color: {SLATE};
            margin-bottom: 0.9rem;
            line-height: 1.45;
        }}
        .clinical-card {{
            background: {WHITE};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 1.15rem 1.3rem;
            box-shadow: 0 1px 3px rgba(15, 41, 66, 0.04);
            height: 100%;
        }}
        .pos-card-muted {{
            background: {WHITE};
            border: 1px solid {BORDER};
            border-left: 4px solid #94A3B8;
            border-radius: 10px;
            padding: 1.2rem 1.35rem;
            height: 100%;
        }}
        .pos-card-primary {{
            background: {TEAL_BG};
            border: 1px solid {TEAL_BORDER};
            border-left: 4px solid {TEAL};
            border-radius: 10px;
            padding: 1.2rem 1.35rem;
            height: 100%;
        }}
        .privacy-banner {{
            background: {TEAL_BG};
            border: 1px solid {TEAL_BORDER};
            border-left: 4px solid {TEAL};
            border-radius: 10px;
            padding: 0.9rem 1.15rem;
            color: {NAVY};
            font-size: 0.9rem;
            margin-bottom: 1rem;
            line-height: 1.45;
        }}
        .verdict-pass {{
            background: {TEAL_BG};
            border: 1px solid {TEAL_BORDER};
            border-left: 5px solid {TEAL};
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.9rem;
        }}
        .verdict-fail {{
            background: {CRIMSON_BG};
            border: 1px solid {CRIMSON_BORDER};
            border-left: 5px solid {CRIMSON};
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.9rem;
        }}
        .verdict-warn {{
            background: {AMBER_BG};
            border: 1px solid {AMBER_BORDER};
            border-left: 5px solid {AMBER};
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.9rem;
        }}

        /* Workflow & Roadmap Cards */
        .step-card {{
            background: {WHITE};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 1.1rem 1.15rem;
            height: 100%;
            box-shadow: 0 1px 2px rgba(15, 41, 66, 0.04);
        }}
        .step-num {{
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 800;
            letter-spacing: 0.05em;
            color: {TEAL_DARK};
            background: {TEAL_BG};
            border: 1px solid {TEAL_BORDER};
            border-radius: 6px;
            padding: 0.18rem 0.5rem;
            margin-bottom: 0.55rem;
        }}
        .step-title {{
            font-size: 0.98rem;
            font-weight: 700;
            color: {NAVY};
            margin-bottom: 0.35rem;
        }}
        .step-body {{
            font-size: 0.85rem;
            color: {SLATE};
            line-height: 1.45;
        }}

        /* Gate Cards */
        .gate-card {{
            background: {WHITE};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 1rem 1.05rem;
            height: 100%;
            box-shadow: 0 1px 2px rgba(15, 41, 66, 0.04);
        }}
        .gate-card.pass {{ border-top: 4px solid {TEAL}; }}
        .gate-card.warn {{ border-top: 4px solid {AMBER}; }}
        .gate-card.fail {{ border-top: 4px solid {CRIMSON}; }}

        /* Status Pills */
        .badge {{
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 700;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            letter-spacing: 0.03em;
            text-transform: uppercase;
        }}
        .badge-teal {{
            background: {TEAL_BG};
            color: {TEAL_DARK};
            border: 1px solid {TEAL_BORDER};
        }}
        .badge-amber {{
            background: {AMBER_BG};
            color: #B45309;
            border: 1px solid {AMBER_BORDER};
        }}
        .badge-crimson {{
            background: {CRIMSON_BG};
            color: {CRIMSON_DARK};
            border: 1px solid {CRIMSON_BORDER};
        }}
        .badge-navy {{
            background: #EFF6FF;
            color: {NAVY};
            border: 1px solid #BFDBFE;
        }}

        /* Clinical Comparison Table */
        table.clinical-table {{
            width: 100%;
            border-collapse: collapse;
            background: {WHITE};
            border: 1px solid {BORDER};
            border-radius: 10px;
            overflow: hidden;
            font-size: 0.89rem;
        }}
        table.clinical-table th {{
            background: {NAVY};
            color: {WHITE};
            text-align: left;
            padding: 0.75rem 0.95rem;
            font-weight: 700;
            font-size: 0.82rem;
            letter-spacing: 0.03em;
            text-transform: uppercase;
        }}
        table.clinical-table th.mathecine-col {{
            background: {TEAL_DARK};
        }}
        table.clinical-table td {{
            padding: 0.72rem 0.95rem;
            border-bottom: 1px solid {BORDER};
            vertical-align: top;
            line-height: 1.45;
            color: {SLATE};
        }}
        table.clinical-table td.dim-col {{
            font-weight: 700;
            color: {NAVY};
            width: 22%;
            background: #F8FAFC;
        }}
        table.clinical-table td.mathecine-cell {{
            background: #F0FDFA;
            color: {NAVY};
            font-weight: 500;
        }}
        table.clinical-table tr:last-child td {{
            border-bottom: none;
        }}

        /* Roadmap Bar */
        .roadmap-grid {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.8rem;
            margin-top: 0.6rem;
        }}
        @media (max-width: 900px) {{
            .roadmap-grid {{ grid-template-columns: 1fr; }}
        }}
        .roadmap-item {{
            background: {WHITE};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 0.9rem 1rem;
        }}
        .roadmap-item.launch {{
            background: linear-gradient(135deg, {NAVY} 0%, #115E59 100%);
            color: {WHITE};
            border-color: {TEAL};
        }}
        .roadmap-date {{
            font-size: 0.76rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {TEAL_DARK};
            margin-bottom: 0.25rem;
        }}
        .roadmap-item.launch .roadmap-date {{
            color: #99F6E4;
        }}
        .roadmap-title {{
            font-size: 0.94rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }}
        .roadmap-desc {{
            font-size: 0.81rem;
            color: {SLATE};
            line-height: 1.4;
        }}
        .roadmap-item.launch .roadmap-desc {{
            color: #E2E8F0;
        }}

        /* Tabs Polish */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.5rem;
            border-bottom: 2px solid {BORDER};
            padding-bottom: 0.1rem;
        }}
        .stTabs [data-baseweb="tab"] {{
            font-weight: 600;
            font-size: 0.95rem;
            color: {SLATE};
            padding: 0.65rem 1.15rem;
            border-radius: 8px 8px 0 0;
        }}
        .stTabs [aria-selected="true"] {{
            color: {NAVY} !important;
            background: {WHITE};
            border: 1px solid {BORDER};
            border-bottom: 3px solid {TEAL} !important;
        }}

        /* Footer */
        .atlas-footer {{
            margin-top: 2.5rem;
            padding-top: 1.1rem;
            border-top: 1px solid {BORDER};
            font-size: 0.82rem;
            color: {MUTED};
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 0.5rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _kpi_card_html(
    label: str,
    value: str,
    sub: str,
    accent: str = "",
    value_accent: str = "",
) -> str:
    card_cls = f"kpi-card {accent}".strip()
    val_cls = f"kpi-value {value_accent}".strip()
    return (
        f'<div class="{card_cls}">'
        f'<div class="kpi-label">{_esc(label)}</div>'
        f'<div class="{val_cls}">{_esc(value)}</div>'
        f'<div class="kpi-sub">{_esc(sub)}</div>'
        f"</div>"
    )


# ---------------------------------------------------------------------------
# Auto-Polling Loader (Signature-Keyed Cache)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _cached_load_incoming_reports(reports_dir_str: str, signature: str) -> Any:
    """Load and validate consortium reports; auto-invalidates when folder signature changes."""
    _ = signature  # Explicit cache key binding
    return load_incoming_reports(Path(reports_dir_str))


def _render_live_watcher_if_enabled(reports_dir: Path, active_signature: str) -> None:
    """Optional lightweight signature watcher that triggers rerun only when a new report lands."""
    if not hasattr(st, "fragment"):
        return

    @st.fragment(run_every=15)
    def _poll_signature_fragment() -> None:
        latest_sig = str(get_reports_signature(reports_dir))
        if latest_sig != active_signature:
            st.rerun()

    _poll_signature_fragment()


# ---------------------------------------------------------------------------
# Plotly Builders (Publication-Grade Clinical Visualizations)
# ---------------------------------------------------------------------------
def build_forest_plot(
    leaderboard_df: pd.DataFrame,
    pooled_metric: Any,
    global_mean: float,
    metric_key: str,
) -> go.Figure:
    """Build a Lancet Digital Health-grade DerSimonian–Laird forest plot."""
    metric_label = METRIC_LABELS[metric_key]
    cols = METRIC_COL_MAP[metric_key]

    df = leaderboard_df.copy()
    local_col = cols["local"]
    low_col = cols["ci_low"]
    high_col = cols["ci_high"]
    global_col = cols["global"]

    df = df.sort_values(by=[local_col, "site_name"], ascending=[True, False]).reset_index(drop=True)

    # Site Y-axis labels (ensure uniqueness; bottom-to-top puts highest-performing site at top)
    raw_labels = [
        f"{row['site_name']} ({row['city']}) · n={int(row['total_cases']):,}"
        for _, row in df.iterrows()
    ]
    if len(set(raw_labels)) == len(raw_labels):
        site_labels = raw_labels
    else:
        site_labels = [
            f"{row['site_name']} [{row['site_id']}] ({row['city']}) · n={int(row['total_cases']):,}"
            for _, row in df.iterrows()
        ]
    pooled_label = "Pooled South Asian Estimate (DerSimonian–Laird RE)"
    y_categories = [pooled_label, ""] + site_labels

    local_vals = df[local_col].astype(float) * 100.0
    low_vals = df[low_col].astype(float) * 100.0
    high_vals = df[high_col].astype(float) * 100.0
    global_vals = df[global_col].astype(float) * 100.0
    # Map DL inverse-variance weights for the active metric (fallback to sensitivity dl_weight_pct)
    pm_weights = _pick(pooled_metric, "site_weights", default={}) or {}
    if isinstance(pm_weights, dict) and pm_weights:
        weights = pd.Series(
            [
                _to_float(pm_weights.get(str(row["site_name"])), _to_float(row.get("dl_weight_pct"), 10.0))
                for _, row in df.iterrows()
            ],
            dtype=float,
        )
    elif "dl_weight_pct" in df.columns:
        weights = df["dl_weight_pct"].astype(float).fillna(10.0)
    else:
        weights = pd.Series([10.0] * len(df))

    err_plus = np.maximum(0.0, high_vals - local_vals)
    err_minus = np.maximum(0.0, local_vals - low_vals)
    marker_sizes = np.clip(9.0 + 0.35 * weights.to_numpy(), 9.0, 22.0)

    pooled_pct = _to_float(_pick(pooled_metric, "pooled"), 0.0) * 100.0
    pooled_low_pct = _to_float(_pick(pooled_metric, "ci_low"), 0.0) * 100.0
    pooled_high_pct = _to_float(_pick(pooled_metric, "ci_high"), 0.0) * 100.0
    global_mean_pct = _to_float(global_mean, 0.0) * 100.0

    fig = go.Figure()

    # 1. Subtle shift gap connectors (Local <-> Published Global Benchmark)
    gap_x: list[float | None] = []
    gap_y: list[str | None] = []
    for lbl, loc_v, glob_v in zip(site_labels, local_vals, global_vals):
        if not (math.isnan(loc_v) or math.isnan(glob_v)):
            gap_x.extend([loc_v, glob_v, None])
            gap_y.extend([lbl, lbl, None])
    fig.add_trace(
        go.Scatter(
            x=gap_x,
            y=gap_y,
            mode="lines",
            line=dict(color="rgba(220, 38, 38, 0.30)", width=2, dash="dot"),
            name="Dataset-Shift Gap (Local vs. Global)",
            hoverinfo="skip",
        )
    )

    # 2. Partner Site Local Estimates + 95% CI Whiskers
    # Preserve native Python int/float types in customdata so Plotly formats numbers cleanly
    site_customdata = [
        [
            str(row["site_name"]),
            str(row["city"]),
            str(row["province"]),
            str(row["specialty"]),
            str(row["scanner_tier"]),
            int(row["total_cases"]),
            float(lo_v),
            float(hi_v),
            float(gl_v),
            float(loc_v - gl_v),
            float(wt_v),
        ]
        for (_, row), loc_v, lo_v, hi_v, gl_v, wt_v in zip(
            df.iterrows(), local_vals, low_vals, high_vals, global_vals, weights
        )
    ]
    fig.add_trace(
        go.Scatter(
            x=local_vals,
            y=site_labels,
            mode="markers",
            name=f"Site Local {metric_label} (95% CI)",
            marker=dict(
                symbol="square",
                size=marker_sizes,
                color=NAVY,
                line=dict(color=TEAL, width=1.6),
            ),
            error_x=dict(
                type="data",
                symmetric=False,
                array=err_plus,
                arrayminus=err_minus,
                color=NAVY,
                thickness=1.8,
                width=5,
            ),
            customdata=site_customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[1]}, %{customdata[2]})<br>"
                "Specialty: %{customdata[3]} | Scanner: %{customdata[4]}<br>"
                "Cases: %{customdata[5]:,}<br>"
                f"Local {metric_label}: <b>%{{x:.1f}}%</b> "
                "(95% CI: %{customdata[6]:.1f}% – %{customdata[7]:.1f}%)<br>"
                "Global Benchmark: %{customdata[8]:.1f}% | Shift: <b>%{customdata[9]:+.1f} pp</b><br>"
                "DL Inverse-Variance Weight: %{customdata[10]:.1f}%<extra></extra>"
            ),
        )
    )

    # 3. Published Western / Global Benchmark per Site
    fig.add_trace(
        go.Scatter(
            x=global_vals,
            y=site_labels,
            mode="markers",
            name="Published Western / Global Benchmark",
            marker=dict(
                symbol="diamond-open",
                size=10,
                color=CRIMSON,
                line=dict(color=CRIMSON, width=2.2),
            ),
            customdata=site_customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                f"Published Global {metric_label}: <b>%{{x:.1f}}%</b><br>"
                "Local LMIC Shift: <b>%{customdata[9]:+.1f} pp</b><extra></extra>"
            ),
        )
    )

    # 4. Pooled South Asian DerSimonian–Laird Random-Effects Diamond
    pooled_err_plus = max(0.0, pooled_high_pct - pooled_pct)
    pooled_err_minus = max(0.0, pooled_pct - pooled_low_pct)
    i2_pct = _normalize_i2_pct(pooled_metric)
    tau2 = _to_float(_pick(pooled_metric, "tau2"), 0.0)
    k_sites = int(_pick(pooled_metric, "k", default=len(df)))
    total_n = int(_pick(pooled_metric, "total_n", default=int(df["total_cases"].sum())))

    fig.add_trace(
        go.Scatter(
            x=[pooled_pct],
            y=[pooled_label],
            mode="markers",
            name="Pooled South Asian Estimate (DL Random-Effects)",
            marker=dict(
                symbol="diamond",
                size=18,
                color=TEAL,
                line=dict(color=NAVY, width=2.2),
            ),
            error_x=dict(
                type="data",
                symmetric=False,
                array=[pooled_err_plus],
                arrayminus=[pooled_err_minus],
                color=TEAL_DARK,
                thickness=3.0,
                width=7,
            ),
            hovertemplate=(
                "<b>Pooled South Asian Estimate (DerSimonian–Laird RE)</b><br>"
                f"k = {k_sites} sites | Total N = {total_n:,} cases<br>"
                f"Pooled {metric_label}: <b>{pooled_pct:.1f}%</b> "
                f"(95% CI: {pooled_low_pct:.1f}% – {pooled_high_pct:.1f}%)<br>"
                f"Global Benchmark Mean: {global_mean_pct:.1f}% | "
                f"Δ = {pooled_pct - global_mean_pct:+.1f} pp<br>"
                f"Heterogeneity: I² = {i2_pct:.1f}% | τ² = {tau2:.4f}<extra></extra>"
            ),
        )
    )

    # Vertical reference lines (avoid label collision regardless of shift sign)
    pooled_annot_pos = "top left" if (math.isnan(global_mean_pct) or pooled_pct <= global_mean_pct) else "top right"
    global_annot_pos = "top right" if pooled_annot_pos == "top left" else "top left"

    fig.add_vline(
        x=pooled_pct,
        line_width=1.6,
        line_dash="dash",
        line_color=TEAL,
        annotation_text=f"Pooled LMIC: {pooled_pct:.1f}%",
        annotation_position=pooled_annot_pos,
        annotation_font=dict(size=11, color=TEAL_DARK, family=PLOTLY_FONT),
    )
    if not math.isnan(global_mean_pct) and global_mean_pct > 0:
        fig.add_vline(
            x=global_mean_pct,
            line_width=1.6,
            line_dash="dot",
            line_color=CRIMSON,
            annotation_text=f"Global Mean: {global_mean_pct:.1f}%",
            annotation_position=global_annot_pos,
            annotation_font=dict(size=11, color=CRIMSON, family=PLOTLY_FONT),
        )

    # Subtle separator line between individual sites and pooled summary row
    fig.add_hline(y=1.0, line_width=1.2, line_color=BORDER, line_dash="solid")

    # Compute crisp X-axis bounds
    all_x = [
        v
        for v in (
            list(low_vals)
            + list(high_vals)
            + list(global_vals)
            + [pooled_low_pct, pooled_high_pct, global_mean_pct]
        )
        if not math.isnan(v)
    ]
    x_min = max(0.0, math.floor((min(all_x) - 6.0) / 5.0) * 5.0) if all_x else 40.0
    x_max = min(100.0, math.ceil((max(all_x) + 4.0) / 5.0) * 5.0) if all_x else 100.0
    if x_max - x_min < 20.0:
        x_min = max(0.0, x_max - 25.0)

    chart_height = max(380, 175 + 48 * len(df))

    fig.update_layout(
        template="plotly_white",
        height=chart_height,
        margin=dict(l=16, r=28, t=72, b=52),
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font=dict(family=PLOTLY_FONT, color=NAVY, size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.08,
            xanchor="left",
            x=0.0,
            font=dict(size=11.5),
            bgcolor="rgba(255,255,255,0.85)",
        ),
        xaxis=dict(
            title=dict(text=f"{metric_label} (%)", font=dict(size=12.5, color=NAVY)),
            range=[x_min, x_max],
            ticksuffix="%",
            gridcolor="#F1F5F9",
            zeroline=False,
            showline=True,
            linecolor=BORDER,
        ),
        yaxis=dict(
            type="category",
            categoryorder="array",
            categoryarray=y_categories,
            tickfont=dict(size=11.5, color=NAVY),
            gridcolor="#F8FAFC",
            automargin=True,
        ),
        hoverlabel=dict(bgcolor=WHITE, bordercolor=NAVY, font=dict(color=NAVY, size=12)),
    )
    return fig


def build_subgroup_heatmap(
    matrix_df: pd.DataFrame,
    metric_key: str,
    dimension_label: str,
    as_delta_pp: bool,
) -> go.Figure:
    """Build a diverging dataset-shift or absolute-performance Plotly subgroup heatmap."""
    metric_label = METRIC_LABELS[metric_key]
    df = matrix_df.copy()

    values = df.to_numpy(dtype=float)
    finite_vals = values[np.isfinite(values)]

    if not as_delta_pp and finite_vals.size > 0 and np.nanmax(np.abs(finite_vals)) <= 1.0001:
        values = values * 100.0
        finite_vals = values[np.isfinite(values)]

    text_matrix: list[list[str]] = []
    for row in values:
        row_text = []
        for val in row:
            if not np.isfinite(val):
                row_text.append("N/A")
            elif as_delta_pp:
                row_text.append(f"{val:+.1f} pp")
            else:
                row_text.append(f"{val:.1f}%")
        text_matrix.append(row_text)

    if as_delta_pp:
        max_abs = float(np.nanmax(np.abs(finite_vals))) if finite_vals.size > 0 else 15.0
        bound = max(10.0, math.ceil(max_abs / 5.0) * 5.0)
        colorscale = [
            [0.0, "#B91C1C"],
            [0.25, "#F87171"],
            [0.5, "#F8FAFC"],
            [0.75, "#5EEAD4"],
            [1.0, "#0F766E"],
        ]
        zmin, zmax, zmid = -bound, bound, 0.0
        colorbar_title = "Shift (pp)"
        hover_suffix = "pp vs. global"
    else:
        colorscale = [
            [0.0, "#FEE2E2"],
            [0.35, "#FDE68A"],
            [0.7, "#5EEAD4"],
            [1.0, "#0F2942"],
        ]
        zmin = max(40.0, math.floor((float(np.nanmin(finite_vals)) - 5.0) / 5.0) * 5.0) if finite_vals.size else 50.0
        zmax = 100.0
        zmid = None
        colorbar_title = f"{metric_label} (%)"
        hover_suffix = "%"

    heatmap_kwargs: dict[str, Any] = dict(
        z=values,
        x=[str(c) for c in df.columns],
        y=[str(r) for r in df.index],
        text=text_matrix,
        texttemplate="%{text}",
        textfont=dict(size=12, family=PLOTLY_FONT),
        colorscale=colorscale,
        zmin=zmin,
        zmax=zmax,
        xgap=3,
        ygap=3,
        colorbar=dict(title=colorbar_title, thickness=14),
        hovertemplate=(
            "<b>%{y}</b><br>"
            f"{dimension_label}: <b>%{{x}}</b><br>"
            f"{metric_label}: <b>%{{text}}</b> ({hover_suffix})<extra></extra>"
        ),
    )
    if zmid is not None:
        heatmap_kwargs["zmid"] = zmid

    fig = go.Figure(data=go.Heatmap(**heatmap_kwargs))
    fig.update_layout(
        template="plotly_white",
        height=max(310, 120 + 44 * len(df.index)),
        margin=dict(l=16, r=20, t=34, b=46),
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font=dict(family=PLOTLY_FONT, color=NAVY, size=12),
        xaxis=dict(title=dimension_label, side="bottom", automargin=True),
        yaxis=dict(autorange="reversed", automargin=True),
        hoverlabel=dict(bgcolor=WHITE, bordercolor=NAVY, font=dict(color=NAVY, size=12)),
    )
    return fig


def build_readiness_gauge(score: float, threshold: float = 90.0) -> go.Figure:
    """Build a 0–100% clinical Data Readiness certification gauge."""
    clamped = max(0.0, min(100.0, float(score)))
    if clamped >= threshold:
        bar_color = TEAL
    elif clamped >= 70.0:
        bar_color = AMBER
    else:
        bar_color = CRIMSON

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=clamped,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 40, "color": NAVY}},
            title={
                "text": "MATHECINE 4-Gate Data Readiness Score",
                "font": {"size": 14, "color": SLATE, "family": PLOTLY_FONT},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": SLATE,
                    "tickvals": [0, 25, 50, 70, 90, 100],
                    "ticksuffix": "%",
                },
                "bar": {"color": bar_color, "thickness": 0.30},
                "bgcolor": WHITE,
                "borderwidth": 1,
                "bordercolor": BORDER,
                "steps": [
                    {"range": [0, 70], "color": "#FEE2E2"},
                    {"range": [70, threshold], "color": "#FEF3C7"},
                    {"range": [threshold, 100], "color": "#CCFBF1"},
                ],
                "threshold": {
                    "line": {"color": NAVY, "width": 4},
                    "thickness": 0.82,
                    "value": threshold,
                },
            },
        )
    )
    fig.update_layout(
        height=295,
        margin=dict(l=24, r=24, t=54, b=16),
        paper_bgcolor=WHITE,
        font=dict(family=PLOTLY_FONT, color=NAVY),
    )
    return fig


def build_missingness_chart(missingness_by_column: dict[str, Any]) -> go.Figure:
    """Render Gate 2 missingness bar chart with 5% red consortium threshold line."""
    raw_items = [(str(col), _to_float(val, 0.0)) for col, val in missingness_by_column.items()]
    if not raw_items:
        return go.Figure()

    # src.readiness_demo reports missingness_by_column directly in percent (0.0 - 100.0)
    items = sorted(raw_items, key=lambda x: x[1], reverse=True)

    cols = [c for c, _ in items]
    pcts = [v for _, v in items]
    colors = [CRIMSON if v >= 5.0 else NAVY for v in pcts]

    fig = go.Figure(
        go.Bar(
            x=cols,
            y=pcts,
            marker_color=colors,
            text=[f"{v:.1f}%" for v in pcts],
            textposition="outside",
            hovertemplate="Column: <b>%{x}</b><br>Missingness: <b>%{y:.2f}%</b><extra></extra>",
        )
    )
    fig.add_hline(
        y=5.0,
        line_width=2,
        line_dash="dash",
        line_color=CRIMSON,
        annotation_text="5.0% Consortium Max Limit",
        annotation_position="top right",
        annotation_font=dict(size=11, color=CRIMSON),
    )
    y_upper = max(12.0, math.ceil((max(pcts) + 4.0) / 5.0) * 5.0)
    fig.update_layout(
        template="plotly_white",
        height=315,
        margin=dict(l=16, r=20, t=30, b=52),
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font=dict(family=PLOTLY_FONT, color=NAVY, size=11.5),
        yaxis=dict(
            title="Missing Values (%)",
            range=[0, y_upper],
            ticksuffix="%",
            gridcolor="#F1F5F9",
        ),
        xaxis=dict(title="Mandatory Schema Field", tickangle=-25, automargin=True),
        hoverlabel=dict(bgcolor=WHITE, bordercolor=NAVY, font=dict(color=NAVY)),
    )
    return fig


def build_earnings_curve(
    current_files_per_hour: int,
    current_hours_per_week: int,
    honeypot_accuracy_pct: float,
    usd_to_pkr: float,
) -> go.Figure:
    """Compact Plotly chart projecting monthly USD earnings across weekly hours & throughput tiers."""
    hours_grid = list(range(5, 41, 5))
    tiers = [
        ("Entry Tier (240 files/hr)", 240, "#94A3B8", "dot"),
        (f"MATHECINE Benchmark ({BENCHMARK_FILES_PER_HOUR} files/hr)", int(BENCHMARK_FILES_PER_HOUR), TEAL, "solid"),
        ("Senior Tier (480 files/hr)", 480, NAVY, "dash"),
    ]

    fig = go.Figure()
    for label, fph, color, dash in tiers:
        y_monthly = []
        for hrs in hours_grid:
            calc = calculate_auditor_earnings(
                files_per_hour=fph,
                hours_per_week=hrs,
                honeypot_accuracy_pct=max(honeypot_accuracy_pct, float(HONEYPOT_MIN_ACCURACY_PCT)),
                usd_to_pkr=usd_to_pkr,
            )
            monthly = _to_float(
                _pick(calc, "monthly_usd", "monthly_earnings_usd", "monthly_pay_usd"),
                fph * float(RATE_PER_FILE_USD) * hrs * 4.0,
            )
            y_monthly.append(monthly)
        fig.add_trace(
            go.Scatter(
                x=hours_grid,
                y=y_monthly,
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2.4, dash=dash),
                marker=dict(size=6),
                hovertemplate=f"<b>{label}</b><br>%{{x}} hrs/wk → <b>$%{{y:,.0f}} USD/mo</b><extra></extra>",
            )
        )

    # Highlight user's current selection
    cur = calculate_auditor_earnings(
        files_per_hour=current_files_per_hour,
        hours_per_week=current_hours_per_week,
        honeypot_accuracy_pct=honeypot_accuracy_pct,
        usd_to_pkr=usd_to_pkr,
    )
    cur_eligible = bool(
        _pick(
            cur,
            "qa_eligible",
            "payout_eligible",
            "eligible",
            "is_eligible",
            default=(honeypot_accuracy_pct >= float(HONEYPOT_MIN_ACCURACY_PCT)),
        )
    )
    cur_monthly = _to_float(
        _pick(cur, "monthly_usd", "monthly_earnings_usd", "monthly_pay_usd"),
        current_files_per_hour * float(RATE_PER_FILE_USD) * current_hours_per_week * 4.0,
    )
    fig.add_trace(
        go.Scatter(
            x=[current_hours_per_week],
            y=[cur_monthly],
            mode="markers",
            name="Your Current Plan",
            marker=dict(
                symbol="diamond",
                size=14,
                color=TEAL if cur_eligible else CRIMSON,
                line=dict(color=NAVY, width=2),
            ),
            hovertemplate=(
                f"<b>Your Selection ({current_files_per_hour} files/hr, {current_hours_per_week} hrs/wk)</b><br>"
                f"Projected Monthly: <b>${cur_monthly:,.2f} USD</b><br>"
                f"QA Status: {'Eligible' if cur_eligible else 'Paused (<92% Honey-Pot)'}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        template="plotly_white",
        height=275,
        margin=dict(l=14, r=18, t=30, b=42),
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font=dict(family=PLOTLY_FONT, color=NAVY, size=11.5),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0, font=dict(size=10.5)),
        xaxis=dict(title="Weekly Commitment (Hours / Week)", dtick=5, gridcolor="#F1F5F9"),
        yaxis=dict(title="Monthly Earnings (USD)", tickprefix="$", gridcolor="#F1F5F9"),
        hoverlabel=dict(bgcolor=WHITE, bordercolor=NAVY, font=dict(color=NAVY)),
    )
    return fig


# ---------------------------------------------------------------------------
# Tab 1: Overview & How MATHECINE Works
# ---------------------------------------------------------------------------
def render_tab_overview(reports: list[Any], pooled_all: dict[str, Any] | None) -> None:
    st.markdown(
        '<div class="section-heading">Consortium Telemetry Snapshot</div>'
        '<div class="section-caption">'
        "Live DerSimonian–Laird random-effects synthesis across all validated zero-PHI site "
        "summaries currently synced into MATHECINE Atlas."
        "</div>",
        unsafe_allow_html=True,
    )

    if not reports or not pooled_all:
        st.info(
            "No validated `Consortium_Summary.json` files are currently present in "
            "`incoming_reports/`. Drop any zero-PHI hospital summary JSON generated by "
            "**MATHECINE Lens** into `incoming_reports/` and click **Check for New Reports** "
            "to activate live LMIC pooling."
        )
    else:
        site_count = int(pooled_all.get("site_count", len(reports)))
        total_cases = int(pooled_all.get("total_cases", 0))
        sens_pm = pooled_all["pooled_metrics"]["sensitivity"]
        mean_drop_pp = _to_float(pooled_all.get("mean_dataset_shift_drop_pp"), 0.0)
        i2_pct = _normalize_i2_pct(sens_pm)
        tau2 = _to_float(_pick(sens_pm, "tau2"), 0.0)
        het_label = str(_pick(sens_pm, "heterogeneity_label", default="Heterogeneity"))

        provinces = {
            str(_pick(_pick(r, "site_metadata", default=r), "province", default="")).strip()
            for r in reports
            if _pick(_pick(r, "site_metadata", default=r), "province")
        }
        certified_count = sum(
            1
            for r in reports
            if "cert" in str(_pick(_pick(r, "cohort_summary", default=r), "certification_status", default="")).lower()
            or _to_float(_pick(_pick(r, "cohort_summary", default=r), "data_readiness_score"), 0.0) >= float(CERTIFICATION_THRESHOLD)
        )

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            prov_note = f"{certified_count}/{site_count} Certified • {len(provinces)} Regions" if provinces else f"{certified_count}/{site_count} Certified"
            st.markdown(
                _kpi_card_html("Partner Sites", f"{site_count}", prov_note, accent="teal"),
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                _kpi_card_html(
                    "Validated LMIC Cases",
                    f"{total_cases:,}",
                    "100% zero-PHI aggregate federated cohorts",
                    accent="",
                ),
                unsafe_allow_html=True,
            )
        with c3:
            sens_val = _fmt_pct(_pick(sens_pm, "pooled"))
            sens_ci = f"95% DL CI: {_fmt_pct(_pick(sens_pm, 'ci_low'))} – {_fmt_pct(_pick(sens_pm, 'ci_high'))}"
            st.markdown(
                _kpi_card_html(
                    "Pooled South Asian Sensitivity",
                    sens_val,
                    sens_ci,
                    accent="teal",
                    value_accent="teal",
                ),
                unsafe_allow_html=True,
            )
        with c4:
            drop_str = f"-{abs(mean_drop_pp):.1f} pp" if mean_drop_pp > 0 else f"{mean_drop_pp:+.1f} pp"
            st.markdown(
                _kpi_card_html(
                    "Mean Dataset-Shift Drop",
                    drop_str,
                    "vs. published Western / vendor claims",
                    accent="crimson" if mean_drop_pp > 0 else "teal",
                    value_accent="crimson" if mean_drop_pp > 0 else "teal",
                ),
                unsafe_allow_html=True,
            )
        with c5:
            het_accent = "teal" if i2_pct < 25 else ("amber" if i2_pct < 75 else "crimson")
            st.markdown(
                _kpi_card_html(
                    "Between-Site Heterogeneity (I²)",
                    f"{i2_pct:.1f}%",
                    f"{het_label} • τ² = {tau2:.4f}",
                    accent=het_accent,
                    value_accent=het_accent,
                ),
                unsafe_allow_html=True,
            )

    # Positioning Matrix: Pre-Training vs Post-Model Clinical Auditing
    st.markdown(
        '<div class="section-heading">Strategic Positioning: Where MATHECINE Sits in Clinical AI</div>'
        '<div class="section-caption">'
        "Pre-training annotation vendors build models. MATHECINE independently audits, quantifies "
        "dataset shift, and recalibrates clinical AI <em>after</em> training for safe LMIC deployment."
        "</div>",
        unsafe_allow_html=True,
    )

    p1, p2 = st.columns(2)
    with p1:
        st.markdown(
            """
            <div class="pos-card-muted">
                <span class="badge badge-navy">Upstream Pre-Training Layer</span>
                <h4 style="margin:0.55rem 0 0.35rem 0; color:#0F2942;">
                    Pre-Training Data Platforms (Scale AI, micro1, Mercor)
                </h4>
                <p style="margin:0; font-size:0.9rem; color:#475569; line-height:1.5;">
                    Built to help frontier AI labs curate training corpora, annotate raw cloud-uploaded
                    datasets, and run RLHF preference pipelines <strong>before</strong> a model ships.
                    They do not operate behind LMIC hospital firewalls or issue regulatory local-shift
                    certifications for Ministries of Health.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            """
            <div class="pos-card-primary">
                <span class="badge badge-teal">Post-Model Regulatory &amp; Clinical Layer</span>
                <h4 style="margin:0.55rem 0 0.35rem 0; color:#0F2942;">
                    MATHECINE (Offline Lens + Public Atlas)
                </h4>
                <p style="margin:0; font-size:0.9rem; color:#0F2942; line-height:1.5;">
                    Purpose-built for <strong>post-model clinical AI validation, subgroup dataset-shift
                    auditing, and local probability recalibration</strong> in Pakistan and LMICs. Raw
                    patient records never leave the hospital firewall; only certified <code>&lt;5 KB</code>
                    zero-PHI summaries enter the public Atlas.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    st.markdown(
        """
        <table class="clinical-table">
            <thead>
                <tr>
                    <th>Dimension</th>
                    <th>Pre-Training Data Platforms (Scale AI, micro1, Mercor)</th>
                    <th class="mathecine-col">MATHECINE (Post-Model Clinical AI Auditing for LMICs)</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td class="dim-col">Lifecycle Stage</td>
                    <td>Pre-training data labeling, RLHF &amp; supervised fine-tuning</td>
                    <td class="mathecine-cell">Post-model independent clinical validation, bias auditing &amp; deployment monitoring</td>
                </tr>
                <tr>
                    <td class="dim-col">Primary Customer</td>
                    <td>Frontier foundation-model labs &amp; commercial AI vendors</td>
                    <td class="mathecine-cell">LMIC hospitals, Ministries of Health, DRAP/regulatory bodies &amp; oncology consortia</td>
                </tr>
                <tr>
                    <td class="dim-col">Privacy Boundary</td>
                    <td>Cloud uploads of raw data to distributed external annotator workspaces</td>
                    <td class="mathecine-cell">100% offline execution behind hospital firewall (<code>MATHECINE Lens</code>) + <code>&lt;5 KB</code> Zero-PHI aggregate JSON sync</td>
                </tr>
                <tr>
                    <td class="dim-col">Core Output</td>
                    <td>Labeled training datasets &amp; preference pairs</td>
                    <td class="mathecine-cell">1-Page Regulatory Clinical AI Nutrition Label (PDF) + Live DerSimonian–Laird Random-Effects Meta-Analysis</td>
                </tr>
                <tr>
                    <td class="dim-col">Geographic Focus</td>
                    <td>Predominantly US / European training &amp; benchmark ecosystems</td>
                    <td class="mathecine-cell">Pakistan, South Asia &amp; low-resource LMIC urban/rural hospital networks</td>
                </tr>
                <tr>
                    <td class="dim-col">Clinical Recalibration</td>
                    <td>Out of scope (model behavior fixed at vendor shipping)</td>
                    <td class="mathecine-cell">Site-specific Platt/Isotonic recalibration, Post-Recal ECE tracking &amp; recommended local operating thresholds</td>
                </tr>
            </tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )

    # 4-Step Federated Workflow Guide
    st.markdown(
        '<div class="section-heading">How MATHECINE Works: 4-Step Zero-PHI Federation</div>'
        '<div class="section-caption">'
        "Designed for strict clinical governance: patient-level data remains permanently inside "
        "each participating hospital while national and regional benchmarks update in real time."
        "</div>",
        unsafe_allow_html=True,
    )

    steps = [
        (
            "STEP 01",
            "Offline Site Audit",
            "MATHECINE Lens runs 100% offline behind the hospital firewall directly against local "
            "diagnostic exports and vendor AI probability outputs—requiring zero cloud connectivity.",
        ),
        (
            "STEP 02",
            "4-Gate PHI & Schema Certification",
            "Automated local gates strip CNICs, MRNs, and patient names (Gate 1), enforce <5% schema "
            "missingness (Gate 2), filter corrupted rows (Gate 3), and verify subgroup power (≥90% Certified).",
        ),
        (
            "STEP 03",
            "Zero-PHI Aggregate Sync",
            "Hospital leadership exports a local 1-page Clinical AI Nutrition Label PDF and drops only "
            "the <5 KB zero-PHI Consortium_Summary.json into incoming_reports/.",
        ),
        (
            "STEP 04",
            "Live DL Meta-Analysis & Policy Briefs",
            "MATHECINE Atlas auto-polls incoming summaries, pools South Asian dataset shift via "
            "DerSimonian–Laird random-effects models, and outputs regulator-ready policy briefs.",
        ),
    ]
    step_cols = st.columns(4)
    for col, (num, title, body) in zip(step_cols, steps):
        with col:
            st.markdown(
                f'<div class="step-card">'
                f'<div class="step-num">{_esc(num)}</div>'
                f'<div class="step-title">{_esc(title)}</div>'
                f'<div class="step-body">{_esc(body)}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    # MoLab Pakistan Roadmap Bar
    st.markdown(
        '<div class="section-heading">MoLab Pakistan Launch Roadmap</div>'
        '<div class="section-caption">'
        "Incubated at Mathematical Oncology Lab Pakistan (MoLab) ahead of open public launch on "
        "January 1, 2027."
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="roadmap-grid">
            <div class="roadmap-item">
                <div class="roadmap-date">Q1–Q2 2026</div>
                <div class="roadmap-title">Offline Lens Standard</div>
                <div class="roadmap-desc">4-Gate PHI/Schema engine and 1-page Clinical AI Nutrition Label specification finalized.</div>
            </div>
            <div class="roadmap-item">
                <div class="roadmap-date">Q3 2026</div>
                <div class="roadmap-title">Multi-Center Pakistan Audits</div>
                <div class="roadmap-desc">Federated validation across Breast Oncology, Chest X-Ray TB, and Diabetic Retinopathy cohorts.</div>
            </div>
            <div class="roadmap-item">
                <div class="roadmap-date">Q4 2026</div>
                <div class="roadmap-title">Auditor Network &amp; Policy Briefs</div>
                <div class="roadmap-desc">Honey-pot certified clinical auditor onboarding and provincial health ministry review briefings.</div>
            </div>
            <div class="roadmap-item launch">
                <div class="roadmap-date">January 1, 2027</div>
                <div class="roadmap-title">Public Atlas Launch</div>
                <div class="roadmap-desc">Open LMIC post-model benchmarking registry live from Mathematical Oncology Lab Pakistan (MoLab).</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Tab 2: Live LMIC Benchmark Leaderboard
# ---------------------------------------------------------------------------
def render_tab_leaderboard(reports: list[Any]) -> None:
    st.markdown(
        '<div class="section-heading">Live LMIC Benchmark Leaderboard &amp; Meta-Analysis</div>'
        '<div class="section-caption">'
        "Filter participating South Asian validation sites by clinical specialty, imaging scanner tier, "
        "and care setting. Pooled estimates recalculate dynamically using exact DerSimonian–Laird "
        "random-effects inverse-variance weighting."
        "</div>",
        unsafe_allow_html=True,
    )

    if not reports:
        st.info(
            "No consortium site reports found in `incoming_reports/`. Add valid zero-PHI "
            "`Consortium_Summary.json` files to view the interactive leaderboard, forest plot, "
            "and subgroup shift heatmap."
        )
        return

    all_df = build_leaderboard_dataframe(reports)
    spec_opts = sorted(all_df["specialty"].dropna().astype(str).unique().tolist()) if "specialty" in all_df else []
    tier_opts = sorted(all_df["scanner_tier"].dropna().astype(str).unique().tolist()) if "scanner_tier" in all_df else []
    setting_opts = (
        sorted(all_df["clinical_setting"].dropna().astype(str).unique().tolist())
        if "clinical_setting" in all_df
        else []
    )

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.2, 1.0])
        with f1:
            sel_specialties = st.multiselect(
                "Specialty",
                options=spec_opts,
                default=[],
                placeholder="All specialties",
                key="lb_filter_specialty",
            )
        with f2:
            sel_tiers = st.multiselect(
                "Scanner Tier",
                options=tier_opts,
                default=[],
                placeholder="All scanner tiers",
                key="lb_filter_tier",
            )
        with f3:
            sel_settings = st.multiselect(
                "Clinical Setting (Urban vs. Rural)",
                options=setting_opts,
                default=[],
                placeholder="All settings",
                key="lb_filter_setting",
            )
        with f4:
            metric_display = st.selectbox(
                "Primary Metric",
                options=["Sensitivity", "Specificity", "AUROC"],
                index=0,
                key="lb_primary_metric",
            )

    metric_key = metric_display.lower()
    filtered_reports = filter_reports(
        reports,
        specialties=sel_specialties or None,
        scanner_tiers=sel_tiers or None,
        clinical_settings=sel_settings or None,
    )

    if not filtered_reports:
        st.warning(
            "No partner sites match your active filter combination. Remove one or more filters "
            "above to restore pooled LMIC estimates."
        )
        return

    pooled = pool_consortium_metrics(filtered_reports)
    leaderboard_df = build_leaderboard_dataframe(filtered_reports)
    pm = pooled["pooled_metrics"][metric_key]
    shift = pooled["dataset_shift"][metric_key]
    global_bench = _extract_global_benchmark_mean(pooled.get("global_benchmarks", {}), metric_key, shift)

    i2_pct = _normalize_i2_pct(pm)
    het_badge_cls, het_fallback = _heterogeneity_badge_class(i2_pct)
    het_label = str(_pick(pm, "heterogeneity_label", default=het_fallback))
    raw_pooled_delta = _to_float(_pick(shift, "pooled_delta"), float("nan"))
    delta_pp = (
        raw_pooled_delta * 100.0
        if not math.isnan(raw_pooled_delta)
        else (_to_float(_pick(pm, "pooled"), 0.0) - global_bench) * 100.0
    )
    mean_drop_pp = _to_float(_pick(shift, "mean_drop_pp"), -delta_pp)
    q_stat = _to_float(_pick(pm, "q_stat"), 0.0)
    q_df = int(_pick(pm, "q_df", default=max(0, len(filtered_reports) - 1)))
    q_pval = _to_float(_pick(pm, "q_pvalue"), 1.0)
    tau2 = _to_float(_pick(pm, "tau2"), 0.0)
    k_sites = int(_pick(pm, "k", default=len(filtered_reports)))
    total_n = int(_pick(pm, "total_n", default=int(pooled.get("total_cases", 0))))

    # Dynamic DerSimonian–Laird Random-Effects Summary Strip
    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(
            _kpi_card_html(
                f"Pooled LMIC {metric_display} (DL)",
                _fmt_pct(_pick(pm, "pooled")),
                f"95% CI: {_fmt_pct(_pick(pm, 'ci_low'))} – {_fmt_pct(_pick(pm, 'ci_high'))} • k={k_sites} (N={total_n:,})",
                accent="teal",
                value_accent="teal",
            ),
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            _kpi_card_html(
                "Global Benchmark Mean",
                _fmt_pct(global_bench),
                "Published Western / vendor validation reference",
                accent="",
            ),
            unsafe_allow_html=True,
        )
    with m3:
        shift_accent = "crimson" if delta_pp < -1.0 else "teal"
        st.markdown(
            _kpi_card_html(
                "Dataset-Shift Delta (Δ)",
                f"{delta_pp:+.1f} pp",
                f"Mean site drop: {mean_drop_pp:.1f} pp vs. global claims",
                accent=shift_accent,
                value_accent=shift_accent,
            ),
            unsafe_allow_html=True,
        )
    with m4:
        p_fmt = "<0.001" if q_pval < 0.001 else f"{q_pval:.3f}"
        st.markdown(
            _kpi_card_html(
                "Cochran's Q & τ²",
                f"Q = {q_stat:.2f}",
                f"df = {q_df}, p = {p_fmt} • τ² = {tau2:.4f}",
                accent="",
            ),
            unsafe_allow_html=True,
        )
    with m5:
        het_card_accent = "teal" if i2_pct < 25 else ("amber" if i2_pct < 75 else "crimson")
        st.markdown(
            f'<div class="kpi-card {het_card_accent}">'
            f'<div class="kpi-label">Heterogeneity (I²)</div>'
            f'<div class="kpi-value {het_card_accent}">{i2_pct:.1f}%</div>'
            f'<div class="kpi-sub"><span class="badge {het_badge_cls}">{_esc(het_label)}</span></div>'
            f"</div>",
            unsafe_allow_html=True,
        )

    # Publication-Ready Forest Plot
    st.markdown(
        f'<div class="section-heading">DerSimonian–Laird Random-Effects Forest Plot ({_esc(metric_display)})</div>'
        '<div class="section-caption">'
        "Solid navy squares show each site's local LMIC point estimate with 95% confidence intervals "
        "(square area scaled by DL inverse-variance weight). Hollow crimson diamonds indicate each "
        "model's published Western/global benchmark; the bottom teal diamond reports the pooled "
        "South Asian random-effects estimate."
        "</div>",
        unsafe_allow_html=True,
    )
    forest_fig = build_forest_plot(leaderboard_df, pm, global_bench, metric_key)
    st.plotly_chart(forest_fig, width="stretch", config=PLOTLY_CONFIG)

    # Filterable Aggregate Site Leaderboard Table
    st.markdown(
        '<div class="section-heading">Aggregate Site-Level Validation Leaderboard</div>'
        '<div class="section-caption">'
        "Strictly aggregate site metrics derived from zero-PHI consortium JSON summaries "
        "(including pre- vs. post-recalibration ECE and locally recommended operating thresholds)."
        "</div>",
        unsafe_allow_html=True,
    )

    cols_meta = METRIC_COL_MAP[metric_key]
    pm_site_weights = _pick(pm, "site_weights", default={}) or {}
    table_rows: list[dict[str, Any]] = []
    for _, r in leaderboard_df.iterrows():
        loc_v = _to_float(r.get(cols_meta["local"]))
        lo_v = _to_float(r.get(cols_meta["ci_low"]))
        hi_v = _to_float(r.get(cols_meta["ci_high"]))
        gl_v = _to_float(r.get(cols_meta["global"]))
        if cols_meta["shift_pp"] and cols_meta["shift_pp"] in r:
            sh_pp = _to_float(r.get(cols_meta["shift_pp"]))
        else:
            raw_sh = _to_float(r.get(cols_meta["shift"]))
            sh_pp = (raw_sh * 100.0) if not math.isnan(raw_sh) else (loc_v - gl_v) * 100.0

        site_name_str = str(r.get("site_name", r.get("site_id", "—")))
        dl_wt = _to_float(pm_site_weights.get(site_name_str), _to_float(r.get("dl_weight_pct"), 0.0))

        table_rows.append(
            {
                "Site": site_name_str,
                "Location": f"{r.get('city', '')}, {r.get('province', '')}".strip(", "),
                "Specialty": str(r.get("specialty", "—")),
                "AI Model": str(r.get("model_name", "—")),
                "Setting": str(r.get("clinical_setting", "—")),
                "Scanner Tier": str(r.get("scanner_tier", "—")),
                "Cases (N)": int(_to_float(r.get("total_cases"), 0)),
                f"Local {metric_display} (95% CI)": (
                    f"{loc_v * 100:.1f}% ({lo_v * 100:.1f}–{hi_v * 100:.1f}%)"
                    if not (math.isnan(loc_v) or math.isnan(lo_v) or math.isnan(hi_v))
                    else _fmt_pct(loc_v)
                ),
                "Global Bench": _fmt_pct(gl_v),
                "Shift Δ (pp)": f"{sh_pp:+.1f} pp" if not math.isnan(sh_pp) else "—",
                "Pre-Recal ECE": f"{_to_float(r.get('local_ece')):.3f}" if not math.isnan(_to_float(r.get("local_ece"))) else "—",
                "Post-Recal ECE": f"{_to_float(r.get('post_recal_ece')):.3f}" if not math.isnan(_to_float(r.get("post_recal_ece"))) else "—",
                "Rec. Threshold": f"{_to_float(r.get('recommended_threshold')):.2f}" if not math.isnan(_to_float(r.get("recommended_threshold"))) else "—",
                "Readiness": f"{_to_float(r.get('data_readiness_score'), 0):.0f}%",
                "Status": str(r.get("certification_status", "—")),
                "DL Weight": f"{dl_wt:.1f}%",
            }
        )

    display_lb = pd.DataFrame(table_rows)
    st.dataframe(display_lb, width="stretch", hide_index=True)

    # Subgroup Dataset-Shift Heatmap
    st.markdown(
        '<div class="section-heading">Subgroup Dataset-Shift Heatmap</div>'
        '<div class="section-caption">'
        "Inspect disaggregated performance drops across rural vs. urban acquisition settings, "
        "budget vs. high-end scanners, age strata, and sex."
        "</div>",
        unsafe_allow_html=True,
    )

    h1, h2 = st.columns([1.2, 1.2])
    with h1:
        dim_label = st.selectbox(
            "Subgroup Dimension",
            options=list(SUBGROUP_DIM_OPTIONS.keys()),
            index=0,
            key="heatmap_dimension",
        )
    with h2:
        display_mode = st.radio(
            "Display Mode",
            options=["Shift vs. Global Benchmark (pp)", "Absolute Local Metric (%)"],
            horizontal=True,
            key="heatmap_display_mode",
        )

    dim_key = SUBGROUP_DIM_OPTIONS[dim_label]
    as_delta_pp = display_mode.startswith("Shift")

    matrix_df = build_subgroup_shift_matrix(
        filtered_reports,
        dimension=dim_key,
        metric=metric_key,
        as_delta_pp=as_delta_pp,
    )
    if matrix_df is None or matrix_df.empty or matrix_df.isna().all().all():
        st.info(
            f"No aggregate subgroup breakdown is reported for **{dim_label}** across the "
            "currently filtered sites."
        )
    else:
        heatmap_fig = build_subgroup_heatmap(matrix_df, metric_key, dim_label, as_delta_pp)
        st.plotly_chart(heatmap_fig, width="stretch", config=PLOTLY_CONFIG)

    # One-Click Exports
    st.markdown(
        '<div class="section-heading">Consortium Exports &amp; Regulatory Policy Brief</div>'
        '<div class="section-caption">'
        "Download the filtered aggregate leaderboard table or a regulator-ready Markdown policy "
        "brief summarizing DerSimonian–Laird pooled estimates and recalibration recommendations."
        "</div>",
        unsafe_allow_html=True,
    )

    csv_payload = export_leaderboard_csv(filtered_reports)
    brief_md = generate_policy_brief_markdown(filtered_reports, pooled_summary=pooled)

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="⬇ Download Leaderboard CSV",
            data=csv_payload,
            file_name="mathecine_atlas_leaderboard.csv",
            mime="text/csv",
            width="stretch",
            key="dl_leaderboard_csv",
        )
    with d2:
        st.download_button(
            label="⬇ Download Executive Policy Brief (.md)",
            data=brief_md,
            file_name="MATHECINE_Atlas_Policy_Brief.md",
            mime="text/markdown",
            width="stretch",
            key="dl_policy_brief_md",
        )

    with st.expander("Preview Generated Executive Policy Brief", expanded=False):
        st.markdown(brief_md)


# ---------------------------------------------------------------------------
# Tab 3: Interactive 4-Gate Data Readiness Validator
# ---------------------------------------------------------------------------
def _format_phi_reasons(raw_reasons: Any) -> str:
    if isinstance(raw_reasons, (list, tuple)):
        return ", ".join(str(r).replace("_", " ").title() for r in raw_reasons if r) or "Sensitive identifier"
    return str(raw_reasons).replace("_", " ").title()


def _normalize_phi_rows(phi_flagged: Any) -> list[dict[str, Any]]:
    """Convert phi_flagged_columns into strictly redacted aggregate rows (ZERO raw values)."""
    rows: list[dict[str, Any]] = []
    if not phi_flagged:
        return rows

    if isinstance(phi_flagged, dict):
        for col_name, meta in phi_flagged.items():
            if isinstance(meta, dict):
                reason = _format_phi_reasons(
                    _pick(meta, "reasons", "reason", "phi_type", "rule", "category", "detection_reason", default="Sensitive identifier detected")
                )
                count = _pick(meta, "matching_rows", "redacted_match_count", "match_count", "matches", "count", "non_null_count", default="Redacted")
            else:
                reason = _format_phi_reasons(meta)
                count = "Redacted"
            rows.append(
                {
                    "Flagged Column": str(col_name),
                    "Detection Triggers": reason,
                    "Affected Rows (Redacted Count)": count,
                }
            )
    elif isinstance(phi_flagged, list):
        for item in phi_flagged:
            if isinstance(item, str):
                rows.append(
                    {
                        "Flagged Column": item,
                        "Detection Triggers": "Restricted direct/indirect PHI identifier",
                        "Affected Rows (Redacted Count)": "Redacted",
                    }
                )
            else:
                col_name = _pick(item, "column", "column_name", "name", "field", default="Unknown Column")
                reason = _format_phi_reasons(
                    _pick(item, "reasons", "reason", "phi_type", "rule", "category", "detection_reason", "pattern", default="Sensitive identifier detected")
                )
                count = _pick(item, "matching_rows", "redacted_match_count", "match_count", "matches", "count", "affected_rows", "non_null_count", default="Redacted")
                rows.append(
                    {
                        "Flagged Column": str(col_name),
                        "Detection Triggers": reason,
                        "Affected Rows (Redacted Count)": count,
                    }
                )
    return rows


def _flatten_subgroup_counts(subgroup_counts: Any) -> list[dict[str, Any]]:
    """Normalize aggregate subgroup counts into a clean table with zero patient identifiers."""
    rows: list[dict[str, Any]] = []
    if not isinstance(subgroup_counts, dict):
        return rows
    dim_labels = {
        "ground_truth": "Ground Truth Class",
        "clinical_setting": "Clinical Setting",
        "sex": "Sex",
        "device_model": "Device Model",
    }
    for dim, val in subgroup_counts.items():
        dim_pretty = dim_labels.get(str(dim), str(dim).replace("_", " ").title())
        min_req = 20 if str(dim) == "ground_truth" else 10
        if isinstance(val, dict):
            for stratum, cnt in val.items():
                cnt_int = int(_to_float(cnt, 0))
                stratum_lbl = (
                    {"0": "Negative (0)", "1": "Positive (1)"}.get(str(stratum), str(stratum))
                    if str(dim) == "ground_truth"
                    else str(stratum)
                )
                rows.append(
                    {
                        "Subgroup Dimension": dim_pretty,
                        "Stratum": stratum_lbl,
                        "Aggregate Count (n)": cnt_int,
                        "Gate 4 Power Check": f"Adequate (n ≥ {min_req})" if cnt_int >= min_req else f"Low (n < {min_req})",
                    }
                )
        else:
            cnt_int = int(_to_float(val, 0))
            rows.append(
                {
                    "Subgroup Dimension": "Cohort Stratum",
                    "Stratum": str(dim),
                    "Aggregate Count (n)": cnt_int,
                    "Gate 4 Power Check": "Adequate (n ≥ 10)" if cnt_int >= 10 else "Low (n < 10)",
                }
            )
    return rows


def render_tab_readiness() -> None:
    st.markdown(
        '<div class="section-heading">Interactive 4-Gate Hospital Data Readiness Validator</div>'
        '<div class="section-caption">'
        "Pre-screen hospital CSV exports against MATHECINE's 4-Gate certification rubric "
        "(Privacy Guard, Schema Integrity, Clinical Quality, and Subgroup Power) before running "
        "an offline MATHECINE Lens audit."
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="privacy-banner">
            <strong>Zero-Retention &amp; Zero-Row-Display Guarantee:</strong>
            Uploaded CSVs are evaluated strictly in volatile memory to compute aggregate gate scores
            and redacted PHI counts. Raw patient rows are <strong>never</strong> stored on disk,
            transmitted, logged, or displayed anywhere in this interface.
        </div>
        """,
        unsafe_allow_html=True,
    )

    mandatory_str = ", ".join(f"`{col}`" for col in MANDATORY_COLUMNS)
    st.caption(f"**Mandatory Consortium Schema Columns:** {mandatory_str}")

    ctrl_left, ctrl_right = st.columns([1.25, 1.35])
    with ctrl_left:
        with st.container(border=True):
            st.markdown("**Option A — Upload a Test Hospital Cohort CSV**")
            uploaded_file = st.file_uploader(
                "Upload Test Hospital Cohort CSV",
                type=["csv"],
                key="readiness_csv_uploader",
                help="Transient in-memory validation only. Never upload real unredacted patient data to public demos.",
            )
            template_bytes = get_sample_csv_bytes(scenario="certified_ready", seed=42, n=250)
            st.download_button(
                label="⬇ Download Sample CSV Template (Pre-Cleaned Schema)",
                data=template_bytes,
                file_name="mathecine_sample_cohort_template.csv",
                mime="text/csv",
                width="stretch",
                key="dl_readiness_template",
            )

    with ctrl_right:
        with st.container(border=True):
            st.markdown("**Option B — Run Instant Synthetic Pakistani Hospital Cohorts**")
            st.caption(
                "Test how MATHECINE catches Pakistani CNIC / MRN / patient name leaks, missing "
                "scanner metadata, out-of-range predictions, and rural subgroup power gaps."
            )
            b1, b2 = st.columns(2)
            with b1:
                run_raw = st.button(
                    "🧪 Run Sample Pakistani Cohort (Raw Hospital Export)",
                    width="stretch",
                    type="primary",
                    key="btn_sample_raw",
                )
            with b2:
                run_clean = st.button(
                    "✅ Run Sample Pakistani Cohort (Pre-Cleaned Certified)",
                    width="stretch",
                    key="btn_sample_clean",
                )

    # Evaluate triggers — NEVER store raw DataFrames in session_state; store only aggregate ReadinessReport!
    if run_raw:
        sample_df = generate_sample_pakistani_cohort(seed=42, scenario="raw_hospital_export", n=250)
        st.session_state["readiness_report"] = evaluate_readiness(sample_df)
        st.session_state["readiness_source"] = "Synthetic Pakistani Cohort — Raw Hospital Export (n=250)"
        del sample_df

    if run_clean:
        sample_df = generate_sample_pakistani_cohort(seed=42, scenario="certified_ready", n=250)
        st.session_state["readiness_report"] = evaluate_readiness(sample_df)
        st.session_state["readiness_source"] = "Synthetic Pakistani Cohort — Pre-Cleaned Certified (n=250)"
        del sample_df

    if uploaded_file is None:
        st.session_state.pop("readiness_last_upload_token", None)
    else:
        upload_token = f"{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.get("readiness_last_upload_token") != upload_token:
            try:
                uploaded_df = pd.read_csv(uploaded_file)
                if uploaded_df.empty:
                    st.error("The uploaded CSV contains 0 rows. Please upload a non-empty test cohort CSV.")
                else:
                    st.session_state["readiness_report"] = evaluate_readiness(uploaded_df)
                    st.session_state["readiness_source"] = f"Uploaded CSV: {uploaded_file.name}"
                    st.session_state["readiness_last_upload_token"] = upload_token
                del uploaded_df
            except Exception as exc:
                st.error(f"Could not parse uploaded CSV file cleanly: {exc}")

    report = st.session_state.get("readiness_report")
    source_label = st.session_state.get("readiness_source", "")

    if report is None:
        st.markdown(
            """
            <div class="clinical-card" style="text-align:center; padding:2rem 1.5rem; margin-top:0.8rem;">
                <h4 style="margin:0 0 0.45rem 0; color:#0F2942;">Ready to Audit a Hospital Cohort</h4>
                <p style="margin:0 auto; max-width:680px; color:#475569; font-size:0.93rem; line-height:1.55;">
                    Upload a CSV on the left or click either <strong>Synthetic Pakistani Cohort</strong> button above
                    to compute a live <strong>0–100% Data Readiness Score</strong> across Gate 1 (Privacy Guard),
                    Gate 2 (Schema Integrity), Gate 3 (Clinical Quality), and Gate 4 (Subgroup Power).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    total_score = _to_float(_pick(report, "total_score"), 0.0)
    cert_status = str(_pick(report, "certification_status", default="Evaluated"))
    certified = bool(_pick(report, "certified", default=(total_score >= float(CERTIFICATION_THRESHOLD))))
    total_rows = int(_pick(report, "total_rows", default=0))
    usable_rows = int(_pick(report, "usable_rows", default=0))
    rejected_rows = int(_pick(report, "rejected_rows", default=0))
    usable_pct = (100.0 * usable_rows / total_rows) if total_rows > 0 else 0.0

    # Top Row: Gauge + Aggregate Verdict & Metrics
    g_col, s_col = st.columns([1.05, 1.45])
    with g_col:
        with st.container(border=True):
            gauge_fig = build_readiness_gauge(total_score, float(CERTIFICATION_THRESHOLD))
            st.plotly_chart(gauge_fig, width="stretch", config=PLOTLY_CONFIG)

    with s_col:
        verdict_cls = "verdict-pass" if certified else ("verdict-warn" if total_score >= 70.0 else "verdict-fail")
        badge_cls = "badge-teal" if certified else ("badge-amber" if total_score >= 70.0 else "badge-crimson")
        verdict_note = (
            "Cohort meets the ≥90% MATHECINE consortium standard and is cleared for offline Lens auditing."
            if certified
            else f"Cohort scored below the {float(CERTIFICATION_THRESHOLD):.0f}% certification threshold. Complete the remediation checklist below before consortium submission."
        )
        st.markdown(
            f'<div class="{verdict_cls}">'
            f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">'
            f'<strong style="font-size:1.05rem; color:{NAVY};">{_esc(cert_status)}</strong>'
            f'<span class="badge {badge_cls}">{"CERTIFIED READY" if certified else "REMEDIATION REQUIRED"}</span>'
            f"</div>"
            f'<div style="font-size:0.84rem; color:{SLATE}; margin-top:0.35rem;">'
            f"Evaluated Cohort: <strong>{_esc(source_label)}</strong>"
            f"</div>"
            f'<div style="font-size:0.88rem; color:{NAVY}; margin-top:0.45rem; line-height:1.45;">'
            f"{_esc(verdict_note)}"
            f"</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        k1, k2, k3 = st.columns(3)
        with k1:
            st.markdown(
                _kpi_card_html("Total Rows Scanned", f"{total_rows:,}", "Evaluated transiently in memory"),
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                _kpi_card_html(
                    "Usable Rows",
                    f"{usable_rows:,}",
                    f"{usable_pct:.1f}% passed clinical QA",
                    accent="teal" if usable_pct >= 90 else "amber",
                    value_accent="teal" if usable_pct >= 90 else "amber",
                ),
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                _kpi_card_html(
                    "Quarantined Rows",
                    f"{rejected_rows:,}",
                    "Excluded by schema / quality checks",
                    accent="crimson" if rejected_rows > 0 else "teal",
                    value_accent="crimson" if rejected_rows > 0 else "teal",
                ),
                unsafe_allow_html=True,
            )

    # 4 Gate Scorecards
    st.markdown(
        '<div class="section-heading">4-Gate Clinical Certification Breakdown</div>',
        unsafe_allow_html=True,
    )
    gates = list(_pick(report, "gates", default=[]))
    if gates:
        gate_cols = st.columns(len(gates))
        for idx, (col, gate) in enumerate(zip(gate_cols, gates), start=1):
            g_name = str(_pick(gate, "name", "gate_name", "title", default=f"Gate {idx}"))
            g_score = _to_float(_pick(gate, "score", "points", "earned"), 0.0)
            g_max = _to_float(_pick(gate, "max_score", "max_points", "weight"), 25.0)
            g_status = str(_pick(gate, "status", "badge", "level", default=""))
            g_passed = _pick(gate, "passed", default=None)
            g_summary = str(_pick(gate, "summary", "message", "description", default=""))
            g_rem = _pick(gate, "remediations", "remediation", "recommendation", "remediation_tip", "tips", default=[])
            if isinstance(g_rem, list):
                g_rem_text = " • ".join(str(x) for x in g_rem[:2] if x)
                if len(g_rem) > 2:
                    g_rem_text += f" (+{len(g_rem) - 2} more in checklist)"
            else:
                g_rem_text = str(g_rem or "")

            status_low = g_status.lower()
            if "pass" in status_low or (g_passed is True and "warn" not in status_low):
                card_cls, pill_cls, pill_lbl = "pass", "badge-teal", g_status or "PASS"
            elif "warn" in status_low or "partial" in status_low or (g_max > 0 and g_score / g_max >= 0.6):
                card_cls, pill_cls, pill_lbl = "warn", "badge-amber", g_status or "WARNING"
            else:
                card_cls, pill_cls, pill_lbl = "fail", "badge-crimson", g_status or "FAIL"

            rem_block = (
                f'<div style="margin-top:0.55rem; padding-top:0.5rem; border-top:1px dashed {BORDER}; '
                f'font-size:0.8rem; color:{NAVY};"><strong>Action:</strong> {_esc(g_rem_text)}</div>'
                if g_rem_text.strip()
                else ""
            )
            with col:
                st.markdown(
                    f'<div class="gate-card {card_cls}">'
                    f'<div style="display:flex; justify-content:space-between; align-items:center; gap:0.4rem;">'
                    f'<span style="font-size:0.75rem; font-weight:700; color:{MUTED};">GATE {idx}</span>'
                    f'<span class="badge {pill_cls}">{_esc(pill_lbl)}</span>'
                    f"</div>"
                    f'<div style="font-size:0.96rem; font-weight:700; color:{NAVY}; margin:0.35rem 0 0.25rem 0;">'
                    f"{_esc(g_name)}"
                    f"</div>"
                    f'<div style="font-size:1.45rem; font-weight:800; color:{NAVY}; font-variant-numeric:tabular-nums;">'
                    f"{g_score:.1f} <span style='font-size:0.88rem; font-weight:600; color:{MUTED};'>/ {g_max:.0f}</span>"
                    f"</div>"
                    f'<div style="font-size:0.82rem; color:{SLATE}; margin-top:0.35rem; line-height:1.42;">'
                    f"{_esc(g_summary)}"
                    f"</div>"
                    f"{rem_block}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    # Gate 1 PHI Table + Gate 2 Missingness Chart
    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    d_left, d_right = st.columns([1.0, 1.25])
    with d_left:
        st.markdown(
            '<div class="section-heading" style="margin-top:0.4rem;">Gate 1 — PHI Guard Alerts (Redacted)</div>'
            '<div class="section-caption">'
            "Displays only flagged column names, rule categories, and aggregate redacted counts—never patient values."
            "</div>",
            unsafe_allow_html=True,
        )
        phi_rows = _normalize_phi_rows(_pick(report, "phi_flagged_columns", default=[]))
        if not phi_rows:
            st.success("Zero PHI columns or direct identifiers detected. Gate 1 Privacy Guard passed.")
        else:
            st.error(
                f"Detected {len(phi_rows)} restricted PHI column(s). Strip these fields locally behind the "
                "hospital firewall before running MATHECINE Lens."
            )
            st.dataframe(pd.DataFrame(phi_rows), width="stretch", hide_index=True)

    with d_right:
        st.markdown(
            '<div class="section-heading" style="margin-top:0.4rem;">Gate 2 — Missingness by Schema Field</div>'
            '<div class="section-caption">'
            "Bars exceeding the dashed red 5.0% limit require EHR extraction remediation prior to certification."
            "</div>",
            unsafe_allow_html=True,
        )
        miss_map = _pick(report, "missingness_by_column", default={}) or {}
        if miss_map:
            st.plotly_chart(build_missingness_chart(miss_map), width="stretch", config=PLOTLY_CONFIG)
        else:
            st.info("No missingness diagnostics reported for this cohort.")

    # Gate 3 Rejection Breakdown + Gate 4 Subgroup Power Distribution
    b_left, b_right = st.columns(2)
    with b_left:
        st.markdown(
            '<div class="section-heading" style="margin-top:0.4rem;">Gate 3 — Row Quarantine Breakdown</div>'
            '<div class="section-caption">Aggregate counts of rows rejected for out-of-range scores, invalid labels, or duplicates.</div>',
            unsafe_allow_html=True,
        )
        rej = _pick(report, "rejection_breakdown", default={}) or {}
        rej_rows = [
            {"Quarantine Reason": str(k).replace("_", " ").title(), "Rejected Rows (Aggregate)": int(_to_float(v, 0))}
            for k, v in rej.items()
            if int(_to_float(v, 0)) > 0
        ]
        if not rej_rows:
            st.success("Zero rows quarantined by Gate 3 Clinical Quality checks.")
        else:
            st.dataframe(pd.DataFrame(rej_rows), width="stretch", hide_index=True)

    with b_right:
        st.markdown(
            '<div class="section-heading" style="margin-top:0.4rem;">Gate 4 — Subgroup Statistical Power</div>'
            '<div class="section-caption">Aggregate subgroup sample sizes (≥20 per class; ≥10 per Urban/Rural &amp; sex stratum; ≥2 devices).</div>',
            unsafe_allow_html=True,
        )
        sub_rows = _flatten_subgroup_counts(_pick(report, "subgroup_counts", default={}))
        if not sub_rows:
            st.info("No subgroup count distribution available for this cohort.")
        else:
            st.dataframe(pd.DataFrame(sub_rows), width="stretch", hide_index=True)

    # Actionable Onboarding Remediation Checklist
    st.markdown(
        '<div class="section-heading">Actionable Hospital Onboarding Remediation Checklist</div>',
        unsafe_allow_html=True,
    )
    checklist = list(_pick(report, "remediation_checklist", default=[]))
    if certified:
        st.success(
            checklist[0]
            if checklist
            else "All 4 readiness gates passed. Dataset is certified for local MATHECINE Lens auditing."
        )
    elif not checklist:
        st.info("No specific remediation items reported.")
    else:
        items_html = []
        for idx, item in enumerate(checklist, start=1):
            text = _pick(item, "action", "message", "step", "text", default=str(item)) if isinstance(item, dict) else str(item)
            items_html.append(
                f'<li style="margin-bottom:0.45rem; color:{NAVY}; line-height:1.45;">'
                f"<strong>Step {idx}:</strong> {_esc(text)}</li>"
            )
        st.markdown(
            f'<div class="clinical-card"><ol style="margin:0; padding-left:1.25rem;">'
            f'{"".join(items_html)}</ol></div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Tab 4: Sign Up as a Clinical / Data Auditor
# ---------------------------------------------------------------------------
def render_tab_auditor_portal() -> None:
    st.markdown(
        '<div class="section-heading">MATHECINE Clinical &amp; Data Auditor Network</div>'
        '<div class="section-caption">'
        "Join Pakistan's first transparent, clinician-governed external AI auditing workforce—incubated "
        "at Mathematical Oncology Lab Pakistan (MoLab) for rigorous post-model healthcare verification."
        "</div>",
        unsafe_allow_html=True,
    )

    # Transparent Compensation & QA Hero Pillars
    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown(
            _kpi_card_html(
                "Transparent Benchmark Rate",
                f"${float(HOURLY_RATE_USD):.2f} USD / hr",
                f"Benchmarked at {int(BENCHMARK_FILES_PER_HOUR)} validated files/hr (${float(RATE_PER_FILE_USD):.4f}/file)",
                accent="teal",
                value_accent="teal",
            ),
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            _kpi_card_html(
                "Blind Gold-Standard Honey-Pot QA",
                f"{float(HONEYPOT_RATE) * 100:.0f}% Embedded",
                f"Requires ≥ {float(HONEYPOT_MIN_ACCURACY_PCT):.0f}% accuracy on blind checks for active payout eligibility",
                accent="",
            ),
            unsafe_allow_html=True,
        )
    with p3:
        st.markdown(
            _kpi_card_html(
                "Qualification Standard",
                f"≥ {float(SANDBOX_PASS_SCORE_PCT):.0f}% Sandbox",
                f"{len(QUALIFICATION_QUESTIONS)}-question clinical AI auditing & PHI compliance evaluation",
                accent="teal",
            ),
            unsafe_allow_html=True,
        )

    # Interactive Earnings & Throughput Calculator
    st.markdown(
        '<div class="section-heading">Interactive Auditor Earnings &amp; QA Eligibility Calculator</div>'
        '<div class="section-caption">'
        "Model your effective hourly, weekly, and monthly earnings (USD &amp; PKR) alongside real-time "
        "blind honey-pot QA payout eligibility."
        "</div>",
        unsafe_allow_html=True,
    )

    calc_left, calc_right = st.columns([1.0, 1.4])
    with calc_left:
        with st.container(border=True):
            files_per_hour = st.slider(
                "Validated Files / Hour",
                min_value=120,
                max_value=600,
                value=int(BENCHMARK_FILES_PER_HOUR),
                step=10,
                key="calc_files_per_hour",
            )
            hours_per_week = st.slider(
                "Weekly Availability (Hours / Week)",
                min_value=5,
                max_value=40,
                value=20,
                step=1,
                key="calc_hours_per_week",
            )
            honeypot_acc = st.slider(
                "Simulated Honey-Pot Accuracy (%)",
                min_value=80.0,
                max_value=100.0,
                value=95.0,
                step=0.5,
                key="calc_honeypot_acc",
            )
            usd_to_pkr = st.number_input(
                "USD to PKR Exchange Rate",
                min_value=200.0,
                max_value=360.0,
                value=278.0,
                step=1.0,
                key="calc_usd_to_pkr",
            )

    earnings = calculate_auditor_earnings(
        files_per_hour=files_per_hour,
        hours_per_week=hours_per_week,
        honeypot_accuracy_pct=honeypot_acc,
        usd_to_pkr=usd_to_pkr,
    )

    qa_eligible = bool(
        _pick(
            earnings,
            "qa_eligible",
            "payout_eligible",
            "eligible",
            "is_eligible",
            "meets_qa_threshold",
            default=(honeypot_acc >= float(HONEYPOT_MIN_ACCURACY_PCT)),
        )
    )
    eff_hourly = _to_float(
        _pick(earnings, "effective_hourly_usd", "hourly_rate_usd", "hourly_earnings_usd", "effective_hourly_rate_usd"),
        files_per_hour * float(RATE_PER_FILE_USD),
    )
    weekly_usd = _to_float(
        _pick(earnings, "weekly_usd", "weekly_earnings_usd", "weekly_pay_usd"),
        eff_hourly * hours_per_week,
    )
    monthly_usd = _to_float(
        _pick(earnings, "monthly_usd", "monthly_earnings_usd", "monthly_pay_usd"),
        weekly_usd * 4.0,
    )
    monthly_pkr = _to_float(
        _pick(earnings, "monthly_pkr", "monthly_earnings_pkr", "monthly_pay_pkr"),
        monthly_usd * usd_to_pkr,
    )
    hp_per_hour = _to_float(
        _pick(earnings, "honeypot_files_per_hour", "honeypot_checks_per_hour", "hourly_honeypot_checks", "blind_checks_per_hour"),
        round(files_per_hour * float(HONEYPOT_RATE), 1),
    )
    qa_status_text = str(
        _pick(
            earnings,
            "qa_status",
            default=(
                f"Active Paid Tier (≥{float(HONEYPOT_MIN_ACCURACY_PCT):.0f}% Honeypot Accuracy)"
                if qa_eligible
                else f"Below {float(HONEYPOT_MIN_ACCURACY_PCT):.0f}% QA Floor — Payout Paused"
            ),
        )
    )

    with calc_right:
        if qa_eligible:
            st.markdown(
                f'<div class="verdict-pass">'
                f'<strong style="color:{TEAL_DARK};">{_esc(qa_status_text)}</strong> · '
                f"Simulated honey-pot accuracy (<strong>{honeypot_acc:.1f}%</strong>) meets the "
                f"<strong>≥{float(HONEYPOT_MIN_ACCURACY_PCT):.0f}%</strong> consortium gold-standard threshold."
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="verdict-fail">'
                f'<strong style="color:{CRIMSON_DARK};">{_esc(qa_status_text)}</strong> · '
                f"Simulated honey-pot accuracy (<strong>{honeypot_acc:.1f}%</strong>) is below the "
                f"mandatory <strong>{float(HONEYPOT_MIN_ACCURACY_PCT):.0f}%</strong> blind verification floor."
                f"</div>",
                unsafe_allow_html=True,
            )

        e1, e2, e3, e4 = st.columns(4)
        with e1:
            st.markdown(
                _kpi_card_html("Effective Hourly", f"${eff_hourly:.2f}", "USD / hour", accent="teal" if qa_eligible else "crimson"),
                unsafe_allow_html=True,
            )
        with e2:
            st.markdown(
                _kpi_card_html("Weekly Earnings", f"${weekly_usd:,.2f}", f"At {hours_per_week} hrs / week"),
                unsafe_allow_html=True,
            )
        with e3:
            st.markdown(
                _kpi_card_html("Monthly (USD / PKR)", f"${monthly_usd:,.0f}", f"≈ PKR {monthly_pkr:,.0f}", accent="teal" if qa_eligible else "crimson"),
                unsafe_allow_html=True,
            )
        with e4:
            st.markdown(
                _kpi_card_html("Honey-Pot Checks", f"{hp_per_hour:.0f} / hr", f"{float(HONEYPOT_RATE)*100:.0f}% blind QA rate"),
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        st.plotly_chart(
            build_earnings_curve(files_per_hour, hours_per_week, honeypot_acc, usd_to_pkr),
            width="stretch",
            config=PLOTLY_CONFIG,
        )

    # 10-Question Sample Qualification Sandbox
    st.markdown(
        '<div class="section-heading">10-Question Clinical &amp; Data Auditing Qualification Sandbox</div>'
        '<div class="section-caption">'
        f"Complete the sample qualification test below (passing score: ≥{float(SANDBOX_PASS_SCORE_PCT):.0f}%). "
        "Your score attaches automatically to your auditor application."
        "</div>",
        unsafe_allow_html=True,
    )

    with st.form("auditor_qualification_sandbox"):
        selected_answers: dict[int, int] = {}
        for idx, q in enumerate(QUALIFICATION_QUESTIONS, start=1):
            qid = int(_pick(q, "id", "question_id", "qid", default=idx))
            topic = str(_pick(q, "category", "topic", "domain", "gate", default="Clinical Auditing"))
            prompt = str(_pick(q, "question", "prompt", "text", "stem", default=f"Question {idx}"))
            options = list(_pick(q, "options", "choices", default=[]))

            st.markdown(
                f"**Q{idx}.** `{topic}` — {prompt}"
            )
            chosen_idx = st.radio(
                label=f"Select answer for Question {idx}",
                options=list(range(len(options))),
                format_func=lambda opt_i, opts=options: f"{chr(65 + opt_i)}. {opts[opt_i]}",
                index=0,
                label_visibility="collapsed",
                key=f"sandbox_q_{qid}",
            )
            selected_answers[qid] = int(chosen_idx)
            if idx < len(QUALIFICATION_QUESTIONS):
                st.divider()

        submit_sandbox = st.form_submit_button(
            "Grade 10-Question Qualification Sandbox",
            type="primary",
            width="stretch",
        )

    if submit_sandbox:
        st.session_state["sandbox_result"] = grade_qualification_sandbox(selected_answers)
        st.session_state["sandbox_answers"] = dict(selected_answers)

    sandbox_res = st.session_state.get("sandbox_result")
    if sandbox_res is not None:
        total_q = int(_pick(sandbox_res, "total_questions", "total", "num_questions", default=len(QUALIFICATION_QUESTIONS)))
        correct_q = int(_pick(sandbox_res, "correct_count", "correct", "num_correct", "score", default=0))
        score_pct = _to_float(
            _pick(sandbox_res, "score_pct", "percentage", "percent", "accuracy_pct"),
            (100.0 * correct_q / total_q) if total_q > 0 else 0.0,
        )
        passed_sb = bool(
            _pick(sandbox_res, "passed", "is_passed", "qualified", default=(score_pct >= float(SANDBOX_PASS_SCORE_PCT)))
        )

        if passed_sb:
            st.markdown(
                f'<div class="verdict-pass">'
                f'<strong style="color:{TEAL_DARK};">QUALIFICATION SANDBOX PASSED — {correct_q}/{total_q} ({score_pct:.1f}%)</strong><br>'
                f"Your passing score has been attached to the Auditor Application Form below."
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="verdict-warn">'
                f'<strong style="color:#B45309;">RETRY RECOMMENDED — {correct_q}/{total_q} ({score_pct:.1f}%)</strong><br>'
                f"A score of ≥{float(SANDBOX_PASS_SCORE_PCT):.0f}% is required for fast-track certification. "
                f"Review the clinical explanations below and retake the sandbox anytime."
                f"</div>",
                unsafe_allow_html=True,
            )

        with st.expander("Review All 10 Questions & Clinical Explanations", expanded=False):
            review_items = _pick(sandbox_res, "per_question", "details", "results", "question_results", "review", "breakdown", default=None)
            q_lookup = {int(_pick(q, "id", "question_id", default=idx + 1)): q for idx, q in enumerate(QUALIFICATION_QUESTIONS)}
            saved_ans = st.session_state.get("sandbox_answers", {})
            if isinstance(review_items, list) and review_items:
                for i, item in enumerate(review_items, start=1):
                    qid = int(_pick(item, "id", "question_id", default=i))
                    q_meta = q_lookup.get(qid, {})
                    opts = list(_pick(q_meta, "options", "choices", default=[]))
                    is_ok = bool(_pick(item, "is_correct", "correct", default=False))
                    icon = "✅" if is_ok else "❌"
                    q_domain = str(_pick(item, "domain", default=_pick(q_meta, "domain", default="Clinical Auditing")))
                    q_text = str(_pick(item, "prompt", "question", default=_pick(q_meta, "prompt", "question", default=f"Question {i}")))
                    explanation = str(_pick(item, "explanation", "rationale", default=_pick(q_meta, "explanation", default="")))
                    sel_idx = _pick(item, "selected_index", default=saved_ans.get(qid))
                    corr_idx = _pick(item, "correct_index", default=_pick(q_meta, "correct_index"))
                    user_ans = opts[int(sel_idx)] if sel_idx is not None and 0 <= int(sel_idx) < len(opts) else "Not answered"
                    correct_ans = opts[int(corr_idx)] if corr_idx is not None and 0 <= int(corr_idx) < len(opts) else "—"
                    st.markdown(f"**{icon} Q{i}.** `{q_domain}` — {q_text}")
                    st.caption(f"Your choice: {user_ans} | Correct answer: {correct_ans}")
                    if explanation:
                        st.markdown(f"*{explanation}*")
                    if i < len(review_items):
                        st.divider()
            else:
                for i, q in enumerate(QUALIFICATION_QUESTIONS, start=1):
                    qid = int(_pick(q, "id", "question_id", "qid", default=i))
                    opts = list(_pick(q, "options", "choices", default=[]))
                    corr_i = int(_pick(q, "correct_index", "answer_index", "correct_option", "correct", default=0))
                    sel_i = int(saved_ans.get(qid, -1))
                    icon = "✅" if sel_i == corr_i else "❌"
                    st.markdown(f"**{icon} Q{i}. {_pick(q, 'prompt', 'question', default='')}**")
                    corr_txt = opts[corr_i] if 0 <= corr_i < len(opts) else str(corr_i)
                    sel_txt = opts[sel_i] if 0 <= sel_i < len(opts) else "Not answered"
                    st.caption(f"Your choice: {sel_txt} | Correct answer: {corr_txt}")
                    expl = str(_pick(q, "explanation", "rationale", default=""))
                    if expl:
                        st.markdown(f"*{expl}*")
                    if i < len(QUALIFICATION_QUESTIONS):
                        st.divider()

    # Auditor Application Form + Strictly Aggregate Waitlist Panel
    st.markdown(
        '<div class="section-heading">Submit Your Clinical / Data Auditor Application</div>'
        '<div class="section-caption">'
        "Applications are recorded for cohort onboarding ahead of the January 1, 2027 public launch. "
        "Personal contact details are never exposed in the public UI."
        "</div>",
        unsafe_allow_html=True,
    )

    app_left, app_right = st.columns([1.45, 0.9])
    with app_left:
        with st.form("auditor_application_form", clear_on_submit=False):
            r1c1, r1c2 = st.columns(2)
            with r1c1:
                full_name = st.text_input("Full Name *", placeholder="Dr. Ayesha Siddiqui")
            with r1c2:
                email = st.text_input("Email Address *", placeholder="ayesha.siddiqui@hospital.edu.pk")

            r2c1, r2c2 = st.columns(2)
            with r2c1:
                city = st.text_input("City *", placeholder="Lahore")
            with r2c2:
                country = st.text_input("Country *", value="Pakistan")

            r3c1, r3c2 = st.columns(2)
            with r3c1:
                role = st.selectbox(
                    "Clinical / Technical Role *",
                    options=[
                        "MBBS / Medical Officer",
                        "Radiology / Pathology Resident",
                        "Consultant Oncologist / Clinical Specialist",
                        "Biostatistician / Clinical Data Scientist",
                        "Clinical Research Coordinator",
                        "Biomedical Engineer / Medical Physicist",
                        "Other Healthcare / Data Auditor",
                    ],
                )
            with r3c2:
                specialty_focus = st.selectbox(
                    "Primary Specialty Focus *",
                    options=[
                        "Breast Oncology / Mammography",
                        "Pulmonology / Chest X-Ray & TB",
                        "Ophthalmology / Diabetic Retinopathy",
                        "Histopathology / Digital Pathology",
                        "General Medicine / Multi-Specialty",
                        "Biostatistics & Data QA",
                    ],
                )

            avail_hours = st.slider(
                "Weekly Availability (Hours / Week)",
                min_value=5,
                max_value=40,
                value=15,
                step=1,
            )
            has_setup = st.checkbox(
                "I have reliable internet connectivity and a dedicated laptop for audited QA sessions.",
                value=True,
            )
            notes = st.text_area(
                "Optional Notes (Clinical Experience, Institutional Affiliation, or Audit Credentials)",
                placeholder="e.g., 3 years radiology reporting experience in tertiary public hospital; familiar with PACS/DICOM QA.",
                height=90,
            )

            # Attach current sandbox telemetry transparently
            if sandbox_res is not None:
                attached_score = _to_float(_pick(sandbox_res, "score_pct", "percentage", "percent"), 0.0)
                attached_passed = bool(
                    _pick(sandbox_res, "passed", "is_passed", default=(attached_score >= float(SANDBOX_PASS_SCORE_PCT)))
                )
                st.info(
                    f"Attached Qualification Sandbox Score: **{attached_score:.1f}%** "
                    f"({'Passed' if attached_passed else 'Not Yet Passed'})"
                )
            else:
                attached_score = None
                attached_passed = False
                st.caption(
                    "Qualification Sandbox Status: *Not yet completed — you may apply now and complete the sandbox above.*"
                )

            submitted_app = st.form_submit_button(
                "Submit Auditor Application",
                type="primary",
                width="stretch",
            )

        if submitted_app:
            clean_name = full_name.strip()
            clean_email = email.strip()
            clean_city = city.strip()
            clean_country = country.strip()

            errors: list[str] = []
            if not clean_name:
                errors.append("Full Name is required.")
            if not clean_email or "@" not in clean_email or "." not in clean_email.split("@")[-1]:
                errors.append("Please enter a valid Email Address.")
            if not clean_city:
                errors.append("City is required.")
            if not clean_country:
                errors.append("Country is required.")

            if errors:
                for err in errors:
                    st.error(err)
            else:
                payload = {
                    "full_name": clean_name,
                    "email": clean_email,
                    "city": clean_city,
                    "country": clean_country,
                    "role_background": role,
                    "specialty_focus": specialty_focus,
                    "hours_per_week": int(avail_hours),
                    "device_ready": bool(has_setup),
                    "sandbox_score_pct": 0.0 if attached_score is None else float(attached_score),
                    "sandbox_passed": bool(attached_passed),
                    "notes": notes.strip(),
                }
                try:
                    receipt = save_auditor_application(payload, csv_path=DEFAULT_APPLICATIONS_CSV)
                    sub_id = _pick(receipt, "application_id", "submission_id", "id", default="Recorded")
                    st.success(
                        f"Application received! Submission reference: **{sub_id}**. "
                        "Thank you for applying to the MATHECINE Clinical & Data Auditor Network."
                    )
                except Exception as exc:
                    st.error(f"Unable to record application right now: {exc}")

    # Strictly Aggregate Consortium Auditor Waitlist Counter (ZERO PII)
    with app_right:
        with st.container(border=True):
            st.markdown("**Consortium Auditor Waitlist (Aggregate Only)**")
            st.caption("Public telemetry displays strictly aggregate counts—no applicant names or emails are ever shown.")

            stats = get_aggregate_application_stats(csv_path=DEFAULT_APPLICATIONS_CSV) or {}
            total_apps = int(_pick(stats, "total_applications", "total_applicants", "count", "total", default=0))
            passed_apps = int(
                _pick(stats, "passed_sandbox_count", "qualified_count", "sandbox_passed_count", "passed_count", default=0)
            )
            avg_hrs = _to_float(
                _pick(stats, "avg_hours_per_week", "mean_hours_per_week", "avg_availability_hours"),
                float("nan"),
            )

            st.markdown(
                _kpi_card_html(
                    "Total Waitlist Applicants",
                    f"{total_apps:,}",
                    f"{passed_apps:,} passed qualification sandbox",
                    accent="teal",
                    value_accent="teal",
                ),
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

            if not math.isnan(avg_hrs) and total_apps > 0:
                st.markdown(
                    _kpi_card_html(
                        "Mean Weekly Availability",
                        f"{avg_hrs:.1f} hrs/wk",
                        "Aggregate pledged auditing capacity",
                    ),
                    unsafe_allow_html=True,
                )
                st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

            role_breakdown = _pick(stats, "by_role", "role_counts", "roles", "role_breakdown", default={})
            spec_breakdown = _pick(stats, "by_specialty", "specialty_counts", default={})
            if isinstance(role_breakdown, dict) and role_breakdown:
                st.markdown("**Applicants by Role (Aggregate)**")
                role_df = pd.DataFrame(
                    [
                        {"Role": str(k), "Applicants": int(_to_float(v, 0))}
                        for k, v in sorted(role_breakdown.items(), key=lambda x: -_to_float(x[1], 0))
                    ]
                )
                st.dataframe(role_df, width="stretch", hide_index=True)
            if isinstance(spec_breakdown, dict) and spec_breakdown:
                st.markdown("**Applicants by Specialty (Aggregate)**")
                spec_df = pd.DataFrame(
                    [
                        {"Specialty": str(k), "Applicants": int(_to_float(v, 0))}
                        for k, v in sorted(spec_breakdown.items(), key=lambda x: -_to_float(x[1], 0))
                    ]
                )
                st.dataframe(spec_df, width="stretch", hide_index=True)
            if not role_breakdown and not spec_breakdown:
                st.info("No applications logged yet. Be the first clinical or data auditor to join the waitlist!")


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    inject_clinical_css()

    # Institutional Hero Header
    st.markdown(
        """
        <div class="atlas-masthead">
            <div class="atlas-kicker">
                Incubated at Mathematical Oncology Lab Pakistan (MoLab) • Launching January 1, 2027
            </div>
            <h1 class="atlas-title">MATHECINE Atlas</h1>
            <p class="atlas-subtitle">
                Post-Model Clinical AI Validation, Dataset-Shift Meta-Analysis &amp; Regulatory Benchmarking for LMICs
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Auto-Polling Engine: Signature-Keyed Cache Load
    reports_dir = Path(DEFAULT_REPORTS_DIR)
    current_signature = str(get_reports_signature(reports_dir))
    load_result = _cached_load_incoming_reports(str(reports_dir), current_signature)

    reports = list(_pick(load_result, "reports", default=[]))
    rejected_files = list(_pick(load_result, "rejected_files", default=[]))
    loaded_at_str = _format_timestamp(_pick(load_result, "loaded_at", default=None))
    sig_short = current_signature[:10] if current_signature else "empty"

    pooled_all = pool_consortium_metrics(reports) if reports else None
    active_sites = int(pooled_all.get("site_count", len(reports))) if pooled_all else 0
    active_cases = int(pooled_all.get("total_cases", 0)) if pooled_all else 0

    # Live Auto-Polling Status Strip & Controls
    strip_col, btn_col, toggle_col = st.columns([3.3, 0.95, 1.05])
    with strip_col:
        st.markdown(
            f'<div class="poll-strip">'
            f'<span class="poll-item"><span class="poll-dot"></span><strong>Auto-Polling Active</strong></span>'
            f'<span class="poll-item">Active Sites: <strong>{active_sites}</strong></span>'
            f'<span class="poll-item">Validated Cases: <strong>{active_cases:,}</strong></span>'
            f'<span class="poll-item">Last Polled: <strong>{_esc(loaded_at_str)}</strong></span>'
            f'<span class="poll-item">Sync Hash: <span class="poll-mono">{_esc(sig_short)}</span></span>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with btn_col:
        if st.button("🔄 Check for New Reports", width="stretch", key="btn_check_reports"):
            _cached_load_incoming_reports.clear()
            st.rerun()
    with toggle_col:
        live_watch = st.toggle(
            "Auto-watch (15s)",
            value=False,
            help="Automatically polls incoming_reports/ every 15 seconds and refreshes only if a new JSON report arrives.",
            key="toggle_live_watch",
        )

    if live_watch:
        _render_live_watcher_if_enabled(reports_dir, current_signature)

    # Graceful notice for any quarantined / invalid incoming files (never showing raw contents)
    if rejected_files:
        with st.expander(
            f"⚠️ {len(rejected_files)} incoming file(s) skipped by zero-PHI / schema validation",
            expanded=False,
        ):
            for entry in rejected_files:
                if isinstance(entry, dict):
                    fname = _pick(entry, "filename", "file", "path", default="Unknown file")
                    reason = _pick(entry, "reason", "error", "message", default="Schema or privacy gate failure")
                    st.warning(f"**{fname}** — {reason}")
                elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
                    st.warning(f"**{entry[0]}** — {entry[1]}")
                else:
                    st.warning(str(entry))

    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

    # 4 Interactive Public Platform Tabs
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Overview & How MATHECINE Works",
            "2. Live LMIC Benchmark Leaderboard",
            "3. Interactive 4-Gate Data Readiness Validator",
            "4. Sign Up as a Clinical / Data Auditor",
        ]
    )

    with tab1:
        render_tab_overview(reports, pooled_all)
    with tab2:
        render_tab_leaderboard(reports)
    with tab3:
        render_tab_readiness()
    with tab4:
        render_tab_auditor_portal()

    # Institutional Footer
    st.markdown(
        """
        <div class="atlas-footer">
            <span>
                <strong>MATHECINE Atlas</strong> • Post-Model Clinical AI Validation &amp; Benchmarking for LMICs
            </span>
            <span>
                Incubated at Mathematical Oncology Lab Pakistan (MoLab) • Public Launch: January 1, 2027 • Zero-PHI Architecture
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
