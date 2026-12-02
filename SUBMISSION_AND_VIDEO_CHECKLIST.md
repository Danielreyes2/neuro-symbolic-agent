# Team VeriSolve-RL — Submission, Video & Live Presentation Checklist

**Team Members:** Daniel Reyes, Joe Mota, Gerardo Sillas, Rogelio Lozano  
**Deadline:** **December 2, 2026 @ 5:59 PM** *(Blackboard — no late submissions accepted)*  
**GitHub Repo:** https://github.com/Danielreyes2/neuro-symbolic-agent

---

## 1. Blackboard Upload Checklist (Every Member Uploads Individually!)

> **Important:** All 4 team members (**Daniel, Joe, Gerardo, Rogelio**) must individually submit the exact same files to Blackboard. Keep the slides, PDF, and video **separate** from the source ZIP.

| # | File to Upload | Where to Get It | Notes |
|---|---|---|---|
| 1 | **`VeriSolve_RL_Presentation.pptx`** | Root of this repo | Editable **3-slide** deck (`<= 3 min`) with scripts, references & AI credits in Slide Notes |
| 2 | **`VeriSolve_RL_Presentation.pdf`** | Root of this repo | Pixel-matching PDF copy of the 3-slide deck |
| 3 | **`VeriSolve_RL_Demo.mp4`** | Team's recorded 5-min video | Silent screen recording (`<= 5:00`) narrated **live** in class |
| 4 | **`VeriSolve_RL_Source.zip`** | Shared by Daniel *(or run 1-liner below)* | Clean source ZIP (**must NOT contain** `.env`, `.git`, model weights, `.db`, `.pptx`, `.pdf`, or `.mp4`) |

### Generate a Clean `VeriSolve_RL_Source.zip` Locally (If Pulling Fresh From GitHub)
```bash
python3 -c '
import zipfile
from pathlib import Path
root = Path(".")
out = root / "VeriSolve_RL_Source.zip"
SKIP_DIRS = {".git", "__pycache__", ".venv", ".pytest_cache"}
SKIP_FILES = {".env", ".DS_Store"}
SKIP_EXTS = {".pyc", ".pyo", ".db", ".safetensors", ".pt", ".pptx", ".pdf", ".mp4", ".mov", ".zip", ".log"}
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(root.rglob("*")):
        if p.is_dir(): continue
        rel = p.relative_to(root)
        if any(d in SKIP_DIRS for d in rel.parts) or p.name in SKIP_FILES or p.name.startswith(".env.") or p.suffix.lower() in SKIP_EXTS: continue
        zf.write(p, f"VeriSolve-RL/{rel.as_posix()}")
print("Created:", out, out.stat().st_size, "bytes")
'
```

---

## 2. How to Fulfill Every 5-Minute Video Requirement

### Format & Ground Rules
- **Format:** `.mp4` (separate from source ZIP).
- **Target length:** **`4:40 – 4:55`** (strictly `<= 5:00`, keeping `3 min` slides + `5 min` video under the `8 min` total cap).
- **No pre-recorded voiceover:** Record with **Microphone: None** — the rubric requires the team to **narrate the video live** during playback.
- **Readability:** Set browser zoom to **110%–125%**, close notifications and bookmarks bar so all text/tables are readable from the back of the room.
- **Edits & runtime honesty:** You may cut setup/waiting time, **but** label any sped-up or skipped clips on-screen (e.g., `[Skipped wait — actual runtime: 16.5s]`) and state actual runtimes during live narration.

### Step-by-Step Recording Flow (macOS)
1. Start all 3 offline-capable web demos in one command:
   ```bash
   ./launch_demo.sh
   ```
2. Pre-open 3 clean browser tabs:
   - Tab 1: `http://127.0.0.1:7860` (`📅 Smart Scheduler`)
   - Tab 2: `http://127.0.0.1:7865` (Full-Screen Live Poker Table)
   - Tab 3: `http://127.0.0.1:7866` (Full-Screen Blackjack Casino & Co-Pilot)
3. Press **`Cmd + Shift + 5`** → **Record Selected Portion** (cleanly frame the browser window) → **Options → Microphone: None** → **Record**.
4. Hit all **5 required rubric beats** calmly (pause 3–5 seconds on each key output so live narration isn't rushed):

| Time | Screen / Tab | What to Click & Show | Rubric Requirement Covered |
|---|---|---|---|
| **0:00 – 1:15** | `:7860` (`Smart Scheduler`) | Run **🏥 Hospital ER Roster** → click **`Solve & Verify`** (`<1s`). Scroll over the verified roster, load bars, and generated Python solver code. | Meaningful input → system working → verified output |
| **1:15 – 2:30** | `:7860` (`Smart Scheduler`) | Switch to **🚨 Impossible Roster (UNSAT Proof)** → click **`Solve & Verify`**. Pause on the **Z3 UNSAT Core** + **CP-SAT Cheapest-Fix Table**. *(Optional 10s)* Show Security Lab blocking `import os` (`-1.0`). | **Model-directed decision & result** + **failure handling** |
| **2:30 – 3:35** | `:7865` (Live Poker) | Play **1–2 hands** vs. AI (`~230ms` Nash LP / `treys` equity). Briefly show the Poker `291×` EV-loss comparison in `demo_presentation.html`. | Generalization + measured comparison |
| **3:35 – 4:35** | `:7866` (Live Blackjack) | Click **`Deal Hand`** → highlight `<1ms` exact-shoe DP EV bars, True Count, Kelly bet & SQLite grade (`A+`). Click **`AI Auto-Play`** and expand **`Show 1.5M-Round Benchmark`** (`-0.60% → +0.50%`, `16.5s` actual runtime). | Model-directed decision + statistical evidence |
| **4:35 – 4:55** | Terminal (`python3 test_suite.py`) | Run `python3 test_suite.py` (`ALL 5 VERIFICATION CHECKS PASSED` in `<3s`) while verbally stating our **3 honest limitations** (8B OOD `57%` vs `97%`, Poker Colab 5.5-hr cap, `13%` messy English misses). | Measured results + honest limitations |

5. Convert QuickTime `.mov` → `.mp4` (if needed):
   ```bash
   ffmpeg -i recording.mov -c:v libx264 -crf 20 -an -movflags +faststart VeriSolve_RL_Demo.mp4
   ```

---

## 3. Team Speaker Plan (`10 Minutes Total`)

- **Part 1 — 3 Slides (`3:00` max, see [PRESENTATION_SCRIPT.md](PRESENTATION_SCRIPT.md)):**
  - **Slide 1 (`0:00 – 0:45`):** Daniel Reyes — Title, team, Pure-LLM failure baseline (`0%` / `33%` / `55.7`).
  - **Slide 2 (`0:45 – 1:50`):** Rogelio Lozano (or Daniel) — Objective, visual loop, hardest technical challenges + GRPO curve, honest limits.
  - **Slide 3 (`1:50 – 3:00`):** Joe Mota & Gerardo Sillas — Hybrid model choices (`8B GRPO` vs `Gemini+Sandbox` vs `Exact DP`), team contributions vs. reused work.
- **Part 2 — Live-Narrated Video (`5:00` max, see [VIDEO_RECORDING_GUIDE.md](VIDEO_RECORDING_GUIDE.md)):**
  - `0:00 – 2:30` Daniel Reyes (Scheduler optimal solve + UNSAT proof + Cheapest-Fix + AST security)
  - `2:30 – 3:35` Gerardo Sillas (Live Poker Nash LP + `291×` EV-loss reduction)
  - `3:35 – 4:35` Joe Mota (Live Exact-DP Blackjack + Kelly risk + SQLite grade + 1.5M-round benchmark)
  - `4:35 – 4:55` Rogelio Lozano (Unified offline `test_suite.py` + honest limitations recap)
- **Part 3 — Q&A (`2:00`):** Every teammate ready to explain their component, model choice justification, measured evidence, and limitations!
