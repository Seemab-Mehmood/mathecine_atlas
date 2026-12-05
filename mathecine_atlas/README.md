# MATHECINE Atlas

**Post-Model Clinical AI Validation & Benchmarking for Low- and Middle-Income Countries (LMICs)**

> **Incubated at Mathematical Oncology Lab Pakistan (MoLab)** • **Public Launch: January 1, 2027**

---

## Executive Overview

Clinical AI diagnostic models routinely report strong performance (`>90%` sensitivity/AUROC) on high-income Western validation cohorts yet suffer substantial **dataset shift** when deployed across South Asian and LMIC hospital networks—driven by budget/older imaging hardware, rural acquisition settings, disease-spectrum differences, and uncalibrated operating thresholds.

**MATHECINE** operates strictly in the **post-model clinical validation & regulatory auditing layer**, complementing rather than competing with pre-training data labeling platforms:

| Dimension | Pre-Training Data Platforms (Scale AI, micro1, Mercor) | MATHECINE (Lens + Atlas) |
| :--- | :--- | :--- |
| **AI Lifecycle Stage** | Pre-training annotation & RLHF data generation | **Post-model independent clinical validation, bias auditing & recalibration** |
| **Primary Users** | Frontier AI labs & model developers | **LMIC hospitals, ministries of health, clinical trial consortia & medical AI regulators** |
| **Data Privacy Boundary** | Raw data uploaded to external cloud labeling pipelines | **100% offline behind hospital firewall (`MATHECINE Lens`); only `<5 KB` zero-PHI aggregate JSON exits** |
| **Core Deliverable** | Labeled training datasets | **Clinical AI Nutrition Label (PDF), 4-Gate Data Readiness Score & Live DerSimonian–Laird Meta-Analysis** |
| **Geographic Focus** | Global / predominantly Western training pipelines | **Pakistan, South Asia & LMIC healthcare networks** |
| **Deployment Safety Output** | Training labels | **Site-specific recalibrated probability thresholds & post-recalibration ECE** |

---

## Architecture: MATHECINE Lens $\rightarrow$ MATHECINE Atlas

```mermaid
flowchart LR
    A["Hospital EHR / PACS<br/>(Behind Hospital Firewall)"] --> B["MATHECINE Lens (Offline)<br/>4-Gate PHI Guard & Local Audit"]
    B --> C["1-Page Clinical AI<br/>Nutrition Label (Local PDF)"]
    B --> D["Zero-PHI Aggregate Summary<br/>Consortium_Summary.json (<5 KB)"]
    D --> E["incoming_reports/<br/>Auto-Polling Drop Folder"]
    E --> F["MATHECINE Atlas (Public)<br/>DerSimonian–Laird Meta-Pooler"]
    F --> G["Interactive Forest Plots,<br/>Shift Heatmaps & Policy Briefs"]
```

```text
[Hospital Firewall - 100% Offline]                [Public Consortium Portal - Zero PHI]
+------------------------------------+            +--------------------------------------+
| Hospital Clinical Cohort + AI Pred |            |  incoming_reports/*.json (<5 KB)     |
|                |                   |            |                 | (auto-polled)      |
|                v                   |            |                 v                    |
|   MATHECINE Lens (Local Runtime)   |  Zero-PHI  |  src/meta_pooler.py (DerSimonian-    |
|   - Gate 1: PHI Stripping (CNIC/MR)|  Aggregate |  Laird Random-Effects Meta-Analysis) |
|   - Gate 2-4: Schema/Quality/Power |  JSON Only |                 |                    |
|   - Calibration + Threshold Tuning | =========> |                 v                    |
|                |                   |            |  atlas_app.py (4-Tab Public Web App) |
|                v                   |            |   1. Overview & Positioning          |
|   Clinical_AI_Nutrition_Label.pdf  |            |   2. Live LMIC Benchmark Leaderboard |
+------------------------------------+            |   3. 4-Gate Data Readiness Validator |
                                                  |   4. Clinical/Data Auditor Portal    |
                                                  +--------------------------------------+
```

---

## Application Modules (4 Interactive Tabs)

1. **Overview & How MATHECINE Works**
   - Live consortium KPI strip (Partner Sites, Validated LMIC Cases, Pooled South Asian Sensitivity with 95% DL CI, Mean Dataset-Shift Drop, and Between-Site Heterogeneity $I^2$).
   - Positioning matrix contrasting pre-training data platforms vs. post-model LMIC clinical auditing.
   - 4-step zero-PHI federation workflow and MoLab Pakistan roadmap toward the January 1, 2027 public launch.
2. **Live LMIC Benchmark Leaderboard**
   - Auto-polling ingestion of all valid JSON summaries in `incoming_reports/` (automatically re-pools whenever a new report is added).
   - Interactive filters by **Specialty**, **Scanner Tier**, **Clinical Setting (Urban vs. Rural)**, and **Primary Metric** (`Sensitivity`, `Specificity`, `AUROC`).
   - Exact **DerSimonian–Laird random-effects meta-analysis** (pooled estimate, 95% CI, Cochran's $Q$ & $p$-value, $\tau^2$, $I^2$, inverse-variance site weights).
   - Publication-grade **Plotly Forest Plot** comparing each partner site's local 95% CI against published global benchmarks plus the pooled South Asian random-effects diamond.
   - Interactive **Subgroup Dataset-Shift Heatmap** across clinical setting, scanner tier, age group, and sex.
   - One-click export of the **Leaderboard CSV** and an **Executive Policy Brief (Markdown)**.
3. **Interactive 4-Gate Data Readiness Validator**
   - Upload any test hospital CSV or launch pre-built synthetic Pakistani cohorts (*Raw Hospital Export* vs. *Pre-Cleaned Certified*).
   - Evaluates **Gate 1 (Privacy Guard)**, **Gate 2 (Schema Integrity)**, **Gate 3 (Clinical Quality Check)**, and **Gate 4 (Subgroup Statistical Power)** into a **0–100% Data Readiness Gauge** (`>=90%` required for official consortium certification).
   - Strict privacy architecture: uploaded data is processed transiently in memory, never retained, and **no raw patient rows are ever rendered**.
4. **Sign Up as a Clinical / Data Auditor**
   - Transparent pay & QA standards: **$5.00 USD/hour** benchmarked at **360 validated files/hour** (`$0.0139/file`), audited via **5% blind gold-standard honey-pot checks** requiring **`>=92%` accuracy**.
   - Interactive earnings & QA eligibility calculator (USD & PKR).
   - **10-Question Clinical & Data Auditing Qualification Sandbox** with instant grading and clinical explanations.
   - Auditor application intake appending to `data/auditor_applications.csv` with strictly aggregate waitlist counters in the public UI.

---

## Repository Structure

```text
mathecine_atlas/
├── atlas_app.py                     # 4-tab Streamlit + Plotly public web application
├── requirements.txt                 # Pinned Streamlit Community Cloud dependencies
├── .gitignore                       # Git exclusion rules (protects PII & caches)
├── README.md                        # Documentation & deployment guide
├── .streamlit/
│   └── config.toml                  # Clinical light theme & server settings
├── src/
│   ├── __init__.py
│   ├── meta_pooler.py               # Auto-polling JSON loader & DerSimonian–Laird meta-analysis
│   ├── readiness_demo.py            # 4-Gate Data Readiness engine & synthetic Pakistani cohorts
│   └── auditor_portal.py            # Pay calculator, 10-Q sandbox & application store
├── incoming_reports/
│   └── *.json                       # Zero-PHI Consortium_Summary.json site submissions (<5 KB)
├── data/
│   └── auditor_applications.csv     # Local auditor intake log (gitignored)
└── tests/
    └── test_atlas.py                # Automated pytest verification suite
```

---

## Zero-PHI `Consortium_Summary.json` Contract

Every report dropped into `incoming_reports/` is validated against a strict zero-PHI aggregate contract (`<5 KB` target, `<10 KB` hard ceiling). No patient identifiers, CNICs, MRNs, names, dates of birth, or patient-level rows are permitted.

```json
{
  "schema_version": "1.0.0",
  "report_id": "MATHECINE-PK-LHR-01-20261204",
  "generated_at": "2026-12-04T10:00:00Z",
  "generator": "MATHECINE Lens v1.0 (Offline)",
  "site_metadata": {
    "site_id": "PK-LHR-01",
    "site_name": "Shaukat Khanum Memorial Cancer Hospital",
    "city": "Lahore",
    "province": "Punjab",
    "country": "Pakistan",
    "region": "South Asia",
    "specialty": "Breast Oncology",
    "task": "Screening Mammography Triage",
    "model_name": "MammoNet-v3.2",
    "clinical_setting": "Urban Tertiary",
    "scanner_tier": "Tier 1 - High-End Digital",
    "device_model": "Hologic Selenia Dimensions"
  },
  "cohort_summary": {
    "total_cases": 420,
    "positive_cases": 118,
    "negative_cases": 302,
    "prevalence": 0.281,
    "data_readiness_score": 96.0,
    "phi_scrubbed": true,
    "certification_status": "Certified Audit-Ready"
  },
  "local_metrics": {
    "sensitivity": { "value": 0.871, "ci_low": 0.834, "ci_high": 0.903, "se": 0.0176 },
    "specificity": { "value": 0.886, "ci_low": 0.851, "ci_high": 0.915, "se": 0.0163 },
    "auroc":       { "value": 0.904, "ci_low": 0.873, "ci_high": 0.931, "se": 0.0148 },
    "ece":         { "value": 0.089 }
  },
  "global_benchmark": {
    "source": "Vendor FDA 510(k) Multi-Center Western Pivotal Study",
    "sensitivity": 0.942,
    "specificity": 0.930,
    "auroc": 0.961
  },
  "recalibration": {
    "method": "Platt Scaling",
    "default_threshold": 0.50,
    "recommended_local_threshold": 0.38,
    "post_recalibration_ece": 0.024
  },
  "subgroups": {
    "clinical_setting": { "Urban": { "n": 280, "sensitivity": 0.892 }, "Rural": { "n": 140, "sensitivity": 0.829 } },
    "scanner_tier":     { "High-End": { "n": 260, "sensitivity": 0.896 }, "Portable": { "n": 160, "sensitivity": 0.831 } },
    "age_group":        { "<40": { "n": 92, "sensitivity": 0.848 }, "40-59": { "n": 210, "sensitivity": 0.881 }, "60+": { "n": 118, "sensitivity": 0.873 } },
    "sex":              { "Female": { "n": 420, "sensitivity": 0.871 } }
  }
}
```

---

## Local Setup & Execution

### 1. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Launch MATHECINE Atlas Locally

```bash
streamlit run atlas_app.py
```

The application opens at `http://localhost:8501`. Drop any valid `Consortium_Summary.json` into `incoming_reports/` and click **Check for New Reports** (or refresh) to watch the DerSimonian–Laird pooled estimate, forest plot, and subgroup heatmaps update live.

### 3. Run the Automated Test Suite

```bash
pip install pytest
pytest -v
```

---

## Deploying to Streamlit Community Cloud

1. Push the `mathecine_atlas/` repository to GitHub (ensure `incoming_reports/*.json` demo summaries are committed and `data/auditor_applications.csv` remains gitignored).
2. Sign in to [share.streamlit.io](https://share.streamlit.io) with your GitHub account and click **Create app** $\rightarrow$ **Yup, I have an app**.
3. Configure deployment settings:
   - **Repository:** `<your-org>/mathecine_atlas`
   - **Branch:** `main`
   - **Main file path:** `atlas_app.py`
   - **Advanced settings $\rightarrow$ Python version:** `3.11`
4. Click **Deploy**. Streamlit Community Cloud automatically installs `requirements.txt` and applies `.streamlit/config.toml`.

---

## Privacy & Ethical Governance

- **Zero Patient Data in Atlas:** `MATHECINE Atlas` processes exclusively aggregate statistical summaries (`Consortium_Summary.json`) and transient, in-memory readiness diagnostics. Raw patient rows are never rendered in the UI or persisted to disk.
- **Fair & Audited Human Evaluation:** Clinical and data auditors contributing to external validation benchmarking are compensated transparently (`$5.00/hr` @ `360 files/hr`) under reproducible blind honey-pot QA (`5%` injection rate, `>=92%` accuracy).

---

## Institutional Attribution

**MATHECINE Atlas** is incubated at the **Mathematical Oncology Lab Pakistan (MoLab)** ahead of the **January 1, 2027** public launch.

```bibtex
@software{mathecine_atlas_2027,
  title   = {MATHECINE Atlas: Post-Model Clinical AI Validation and Benchmarking for LMICs},
  author  = {{Mathematical Oncology Lab Pakistan (MoLab)}},
  year    = {2027},
  note    = {Zero-PHI Federated Clinical AI Meta-Analysis Platform}
}
```
