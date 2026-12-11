# Accessing MATHECINE Training & Volunteer Data on GitHub

**MATHECINE Atlas** automatically saves every verified **10–20 Min Training Run** submission and every **Open Pilot Volunteer** sign-up locally to `data/` **and** commits each new row directly to a GitHub repository you own via the GitHub REST API.

## Files Created Automatically in Your GitHub Repository

| File Path on GitHub | Contents |
| :--- | :--- |
| `data/training_starts.csv` | Timestamped email registrations when each trainee starts the training run |
| `data/training_completions.csv` | Verified completions with `verification_code`, `email`, `started_at_utc`, `completed_at_utc`, `elapsed_minutes`, `pacing_status`, `modules_completed` (`4/4`), `phi_exercise_passed`, and `score_pct` |
| `data/volunteer_submissions.csv` | Always-open Pilot Run & Volunteer form registrations |

## 3-Step Setup (2 Minutes)

### Step 1 — Create a Private Data Repository on GitHub
1. Sign in to GitHub and create a new **Private** repository, for example:
   `molab-pakistan/mathecine-pilot-submissions` (initialize with a README so branch `main` exists).
2. Using a **Private** repository ensures trainee emails and volunteer details are visible **only to MoLab Pakistan coordinators**—never exposed publicly.

### Step 2 — Create a Scoped Fine-Grained Personal Access Token
1. Go to **GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**.
2. Under **Repository access**, select **Only select repositories** → choose `mathecine-pilot-submissions`.
3. Under **Repository permissions**, set **Contents** to **Read and write** (no other permissions needed).
4. Generate and copy the token (`github_pat_...`).

### Step 3 — Paste Into Streamlit Secrets (or Local Env)
- **On Streamlit Community Cloud:** Open your app → **Settings → Secrets** and paste:
  ```toml
  [github]
  token = "github_pat_YOUR_TOKEN_HERE"
  repo = "molab-pakistan/mathecine-pilot-submissions"
  branch = "main"
  data_prefix = "data"
  ```
- **When Running Locally:** Save the same block to `.streamlit/secrets.toml` (gitignored automatically) OR set environment variables `MATHECINE_GITHUB_TOKEN` and `MATHECINE_GITHUB_REPO`.

## How to Verify Trainees on GitHub
1. Open your GitHub repository → click `data/training_completions.csv`.
2. GitHub renders it as an interactive searchable table where you can check:
   - **`email`** & **`full_name`**
   - **`started_at_utc`** vs. **`completed_at_utc`** and **`elapsed_minutes`** / **`pacing_status`**
   - **`modules_completed`** (`4/4`), **`phi_exercise_passed`** (`True`), and **`score_pct`** (`>= 80%`)
   - **`verification_code`** (`MLAB-XXXXXXXXXXXX`) matching the trainee's certificate receipt.
3. Click **Raw** or **Download raw file** anytime to export directly into Excel/pandas.
