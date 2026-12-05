# MATHECINE Atlas — Live LMIC Clinical AI Benchmark & Auditor Hub
**Attribution:** Incubated at Mathematical Oncology Lab Pakistan (MoLab) | Launch: January 1, 2027

## Core Architecture & Deployment Standards
1. **Cloud-Ready Deployment:** Must run cleanly on Streamlit Community Cloud (`atlas_app.py` at root + pinned `requirements.txt` with `streamlit`, `plotly`, `pandas`, `numpy`, `scipy`).
2. **Auto-Ingestion Meta-Analysis Engine (`/src/meta_pooler.py`):**
   - Automatically read all `*.json` files inside `/incoming_reports/` matching the `MATHECINE Lens` JSON contract.
   - Perform **DerSimonian–Laird random-effects meta-analysis** across partner sites to compute pooled South Asian Sensitivity, Specificity, AUROC, 95% CIs, heterogeneity ($I^2$), and mean dataset-shift drop vs. Western benchmarks.
3. **4-Tab Public Web App (`atlas_app.py`):**
   - **Tab 1 (Overview & How MATHECINE Works):** Contrast pre-training platforms (Scale AI, micro1, Mercor) with MATHECINE's post-model clinical auditing; display live KPI cards and a 4-step workflow diagram.
   - **Tab 2 (Live LMIC Benchmark Leaderboard):** Filterable leaderboard + Plotly forest plots + subgroup shift heatmaps + one-click CSV/Policy Brief export.
   - **Tab 3 (Interactive 4-Gate Data Readiness Validator):** Live interactive demo allowing hospitals to upload a test CSV (or run a built-in synthetic Pakistani cohort) to preview their 0–100% Readiness Score.
   - **Tab 4 (Sign Up as an Auditor):** Detail the **$5.00 USD/hour rate benchmarked at 360 validated files/hour** (with 5% embedded gold-standard honey-pot checks requiring `>= 92%` accuracy), an interactive throughput/earnings calculator, and a functional 10-question Qualification Sandbox + Application Form saving to `/data/auditor_applications.csv`.