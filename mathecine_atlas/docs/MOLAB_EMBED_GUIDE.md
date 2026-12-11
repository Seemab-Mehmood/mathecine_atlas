# Embedding MATHECINE Atlas on `molab.pk` & Connecting GitHub

**Live Production URL (Railway):** `https://mathecine-atlas-production.up.railway.app`

---

## 1. Ready-to-Paste `molab.pk` Introductory Page Embed Snippet

Paste this clean responsive block into any page on **`molab.pk`** (WordPress Custom HTML block, Webflow Embed, Wix HTML iFrame, or static HTML page):

```html
<!-- MATHECINE — An Initiative of MoLab Pakistan (Responsive Introductory Embed) -->
<section style="max-width: 1280px; margin: 0 auto; padding: 12px 0;">
  <div style="
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 8px 28px rgba(15, 41, 66, 0.08);
    background: #F8FAFC;
  ">
    <iframe
      src="https://mathecine-atlas-production.up.railway.app/?embed=true&embed_options=light_theme"
      title="MATHECINE — Clinical AI Auditing & Pilot Portal by MoLab Pakistan"
      width="100%"
      height="1150"
      style="border: 0; display: block; width: 100%; min-height: 920px;"
      loading="lazy"
      allow="clipboard-write"
      referrerpolicy="strict-origin-when-cross-origin"
    ></iframe>
  </div>
  <p style="text-align: center; font-size: 13px; color: #64748B; margin-top: 10px;">
    Prefer full-screen view?
    <a
      href="https://mathecine-atlas-production.up.railway.app"
      target="_blank"
      rel="noopener noreferrer"
      style="color: #0D9488; font-weight: 600; text-decoration: none;"
    >
      Open MATHECINE Portal in a new tab &rarr;
    </a>
  </p>
</section>
```

### Recommended Upgrade: Custom `mathecine.molab.pk` Subdomain (Free SSL on Railway)
1. In Railway → project **mathecine-atlas** → service **mathecine-atlas** → **Settings → Networking → Custom Domain**, add `mathecine.molab.pk`.
2. Add the displayed **CNAME** record in your `molab.pk` DNS manager.
3. Replace `mathecine-atlas-production.up.railway.app` in the iframe snippet above with `mathecine.molab.pk` so cookies and file uploads are 100% first-party under `molab.pk`.

---

## 2. Publish Both Repositories to GitHub & Enable Live Auto-Sync

Both local folders (`mathecine_atlas` and `mathecine_lens`) already have clean Git repositories initialized on branch `main` with `.gitignore` protecting `.venv/` and local runtime data.

### Option A — GitHub Desktop (Already Installed on Your PC, 3 Clicks)
1. Open **GitHub Desktop**.
2. Click **File → Add local repository** → choose `mathecine_atlas` → click **Publish repository** (e.g., `mathecine-atlas`).
3. Repeat for `mathecine_lens` → click **Publish repository** (e.g., `mathecine-lens`).

### Option B — Command Line
Create two empty repos on GitHub (`mathecine-atlas` and `mathecine-lens`), then push:
```powershell
$git = "$env:LOCALAPPDATA\GitHubDesktop\app-3.7.2\resources\app\git\cmd\git.exe"

cd "C:\Users\symab mehmood\OneDrive\Attachments\mathecine_atlas"
& $git remote add origin https://github.com/<YOUR-GITHUB-USER>/mathecine-atlas.git
& $git push -u origin main

cd "C:\Users\symab mehmood\OneDrive\Attachments\mathecine_lens"
& $git remote add origin https://github.com/<YOUR-GITHUB-USER>/mathecine-lens.git
& $git push -u origin main
```

---

## 3. Connect Railway to Receive All Training & Volunteer Data on GitHub

1. Create a **Private** GitHub repository (e.g., `<YOUR-GITHUB-USER>/mathecine-pilot-submissions`) initialized with a README.
2. Create a Fine-Grained GitHub Personal Access Token (`github_pat_...`) scoped **only** to that repository with **Contents: Read and write**.
3. In Railway → project **mathecine-atlas** → service **mathecine-atlas** → **Variables**, add:
   - `MATHECINE_GITHUB_TOKEN` = `github_pat_...`
   - `MATHECINE_GITHUB_REPO` = `<YOUR-GITHUB-USER>/mathecine-pilot-submissions`
   - `MATHECINE_GITHUB_BRANCH` = `main`
   - `MATHECINE_GITHUB_DATA_PREFIX` = `data`
4. Railway will redeploy automatically, and every verified 10–20 min training submission (`data/training_completions.csv`), training start (`data/training_starts.csv`), and open volunteer form (`data/volunteer_submissions.csv`) will appear live inside your GitHub repository within 1 second.
