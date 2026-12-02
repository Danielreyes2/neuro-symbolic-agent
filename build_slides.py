"""Generate a clean, visual-first, low-text 3-slide rubric deck
(`VeriSolve_RL_Presentation.pptx` + pixel-matching `VeriSolve_RL_Presentation.pdf`).

Strictly adheres to the Capstone Presentation Rubric:
- Exactly 3 slides (designed for <= 3 minutes total talk time):
    1. Title (Project title, Team name, all 4 full names, concise problem + visual baseline)
    2. Objective, Visual Input->Agent->Output Pipeline, Hardest Challenges & Limitations
    3. Contributions & Model Choices (Visual multi-domain evidence chart, 3-role model strip,
       crisp 1-line member contributions, reused components)
- Low-text editorial light-mode styling (warm paper-white #FAFAF8, generous whitespace,
  crisp 300-DPI charts, clean architectural diagrams, zero emojis or neon cards)
- Full References and AI-Assistance Credits embedded in Slide Notes
"""

from __future__ import annotations

import base64
import html
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from build_demo_viz import DEFAULT_V0_V1

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT_PPTX = ROOT / "VeriSolve_RL_Presentation.pptx"
OUT_PDF = ROOT / "VeriSolve_RL_Presentation.pdf"

BG = RGBColor(250, 250, 248)        # #FAFAF8 warm paper white
SURFACE = RGBColor(243, 244, 246)   # #F3F4F6 subtle tint
INK = RGBColor(24, 24, 27)          # #18181B dark charcoal
BODY = RGBColor(63, 63, 70)         # #3F3F46 readable slate
MUTED = RGBColor(113, 113, 122)     # #71717A subtle caption
RULE = RGBColor(224, 224, 228)      # #E0E0E4 hairline rule
NAVY = RGBColor(30, 58, 138)        # #1E3A8A primary accent
TEAL = RGBColor(15, 118, 110)       # #0F766E our-system accent
CRIMSON = RGBColor(185, 28, 28)     # #B91C1C failure accent
AMBER = RGBColor(180, 83, 9)        # #B45309 limitation/branch accent

FONT = "Helvetica Neue"
TOTAL_SLIDES = 3

REFERENCES_AND_AI_CREDITS = (
    "\n\n--- REFERENCES & AI-ASSISTANCE CREDITS ---\n"
    "Models & Frameworks: Qwen/Qwen3-8B (Alibaba Qwen Team, Apache-2.0); "
    "gemini-3.5-flash-lite (Google DeepMind API); GRPO (Shao et al., DeepSeekMath, 2024); "
    "Unsloth, vLLM, Hugging Face TRL & PEFT, bitsandbytes.\n"
    "Solvers & Libraries: Google OR-Tools (CP-SAT & GLOP), Microsoft Z3 Theorem Prover, "
    "treys poker evaluator, Gradio, Playwright, matplotlib, python-pptx.\n"
    "Prior Work Credit: Blackjack risk HUD, SQLite EV-regret audit, and browser-driver "
    "workflow build upon team member Joe Mota's prior repository (JoeMota/tablesense-blackjack-agent).\n"
    "AI Assistance: Google Antigravity (coding assistant) was used for boilerplate scaffolding, "
    "debugging diagnostics, UI cleanup, test authoring, and slide layout generation. "
    "All design choices, RL training runs, mathematical verifiers, and benchmark audits were "
    "directed and verified by the team (Daniel Reyes, Joe Mota, Gerardo Sillas, Rogelio Lozano)."
)


def set_bg(slide: Any) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BG


def add_line(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float = 0.015,
    color: RGBColor = RULE,
) -> None:
    ln = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    ln.fill.solid()
    ln.fill.fore_color.rgb = color
    ln.line.fill.background()


def add_rect(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: RGBColor = SURFACE,
    border_color: RGBColor = RULE,
    border_pt: float = 1.0,
) -> Any:
    sh = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    sh.line.color.rgb = border_color
    sh.line.width = Pt(border_pt)
    return sh


def add_text(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    size: float = 14,
    bold: bool = False,
    color: RGBColor = INK,
    align: Any = PP_ALIGN.LEFT,
    font_name: str = FONT,
    line_spacing: float = 1.18,
) -> Any:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = line
        p.font.name = font_name
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color
        p.alignment = align
        p.line_spacing = line_spacing
    return tb


def add_header(slide: Any, kicker: str, title: str) -> None:
    add_text(slide, 0.75, 0.36, 11.83, 0.24, kicker.upper(), size=10, bold=True, color=NAVY)
    add_text(slide, 0.75, 0.64, 11.83, 0.48, title, size=24, bold=True, color=INK)
    add_line(slide, 0.75, 1.22, 11.83, 0.015, RULE)


def add_footer(slide: Any, num: int) -> None:
    add_text(
        slide,
        0.75,
        7.06,
        8.5,
        0.26,
        "Team VeriSolve-RL  ·  Daniel Reyes, Joe Mota, Gerardo Sillas, Rogelio Lozano",
        size=9.5,
        color=MUTED,
    )
    add_text(
        slide,
        10.8,
        7.06,
        1.78,
        0.26,
        f"{num} / {TOTAL_SLIDES}",
        size=9.5,
        color=MUTED,
        align=PP_ALIGN.RIGHT,
    )


def add_simple_list(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    lines: Sequence[Tuple[str, str]],
    size: float = 13.5,
    gap: float = 11,
    line_spacing: float = 1.20,
    lead_color: RGBColor = INK,
) -> None:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for idx, (lead, rest) in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_before = Pt(0 if idx == 0 else gap)
        p.line_spacing = line_spacing
        if lead:
            r1 = p.add_run()
            r1.text = lead + " "
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = lead_color
        r2 = p.add_run()
        r2.text = rest
        r2.font.name = FONT
        r2.font.size = Pt(size)
        r2.font.color.rgb = BODY


def add_notes(slide: Any, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip() + REFERENCES_AND_AI_CREDITS


def plot_training_mini(out_png: Path, curve_rows: Sequence[dict[str, Any]]) -> None:
    """Compact visual 250-step GRPO curve for Slide 2 (shows RL learning visually)."""
    steps = np.array([r["step"] for r in curve_rows], dtype=float)
    rewards = np.array([r["mean_reward"] for r in curve_rows], dtype=float)
    rew_ma = np.array(
        [float(np.mean(rewards[max(0, i - 14) : i + 1])) for i in range(len(rewards))]
    )

    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "DejaVu Sans", "Arial"]
    fig, ax = plt.subplots(figsize=(3.65, 2.05), dpi=300)
    fig.patch.set_facecolor("#FAFAF8")
    ax.set_facecolor("#FAFAF8")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#D4D4D8")
        ax.spines[sp].set_linewidth(0.85)

    ax.axvline(60.5, color="#D4D4D8", linestyle="--", linewidth=0.9, zorder=1)
    ax.axvline(155.5, color="#D4D4D8", linestyle="--", linewidth=0.9, zorder=1)
    ax.plot(steps, rewards, color="#CBD5E1", linewidth=0.7, alpha=0.7, zorder=2)
    ax.plot(steps, rew_ma, color="#0F766E", linewidth=2.2, zorder=4)
    ax.scatter([250], [rew_ma[-1]], color="#0F766E", s=26, zorder=5)

    ax.text(30, 0.93, "Easy", ha="center", va="top", fontsize=7.8, color="#71717A", fontweight="bold")
    ax.text(108, 0.93, "Medium", ha="center", va="top", fontsize=7.8, color="#71717A", fontweight="bold")
    ax.text(203, 0.93, "Hard", ha="center", va="top", fontsize=7.8, color="#0F766E", fontweight="bold")
    ax.text(245, rew_ma[-1] + 0.09, "+0.70", ha="right", va="bottom", fontsize=8.5, fontweight="bold", color="#0F766E")

    ax.set_xlim(1, 255)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_xticks([1, 125, 250])
    ax.tick_params(labelsize=8, colors="#52525B")
    ax.set_xlabel("GRPO Step (0% truncation)", fontsize=8, color="#52525B")
    ax.set_ylabel("Reward", fontsize=8, color="#52525B")
    ax.set_title("3-Stage GRPO Curve (Qwen3-8B)", loc="left", fontsize=8.8, fontweight="bold", color="#18181B", pad=5)
    ax.yaxis.grid(True, color="#E4E4E7", linewidth=0.6, zorder=0)
    fig.tight_layout(pad=0.6)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_contribution_chart(
    out_png: Path,
    v0_150: float,
    v2_150: float,
    gem_pure_ood: float,
    v2_ood: float,
    gem_sb_ood: float,
    messy_pure_feas: float,
    messy_app_feas: float,
) -> None:
    """Clean, uncluttered horizontal evidence chart for Slide 3."""
    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "DejaVu Sans", "Arial"]
    fig, ax = plt.subplots(figsize=(6.15, 2.75), dpi=300)
    fig.patch.set_facecolor("#FAFAF8")
    ax.set_facecolor("#FAFAF8")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#D4D4D8")
        ax.spines[sp].set_linewidth(0.9)

    labels = [
        "150 Eval · Base 8B",
        "150 Eval · Our 8B GRPO",
        "30 OOD · Gemini Pure",
        "30 OOD · Our 8B GRPO",
        "30 OOD · Gemini + Sandbox",
        "Messy NL · Pure AI",
        "Messy NL · Our 2-Stage App",
    ]
    vals = [v0_150, v2_150, gem_pure_ood, v2_ood, gem_sb_ood, messy_pure_feas, messy_app_feas]
    colors = ["#A1A1AA", "#0F766E", "#B91C1C", "#0F766E", "#1E3A8A", "#B91C1C", "#1E3A8A"]
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.58, color=colors, zorder=3)
    ax.xaxis.grid(True, color="#E4E4E7", linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)

    for b, v in zip(bars, vals):
        ax.text(
            v + 2.0,
            b.get_y() + b.get_height() / 2,
            f"{v:.0f}%",
            ha="left",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#18181B",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2, fontweight="bold", color="#18181B")
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="x", labelsize=8.8, colors="#52525B")
    ax.set_xlabel("Exact Optimal Rate (%)", fontsize=9, color="#52525B")
    ax.set_title("Scheduling Benchmark Results", loc="left", fontsize=10.5, fontweight="bold", color="#18181B", pad=7)
    fig.tight_layout(pad=0.6)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def _rgb_hex(rgb: Any, default: str = "#18181B") -> str:
    if rgb is None:
        return default
    return f"#{rgb}"


def export_prs_to_pdf(prs: Any, out_pdf: Path) -> bool:
    """Render exact 16:9 slide geometry from `prs` to HTML and print to PDF via Chrome headless."""
    chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if not chrome.exists():
        print("Google Chrome not found; skipping automatic PDF export.")
        return False

    slides_html: List[str] = []
    for slide in prs.slides:
        parts: List[str] = []
        for sh in slide.shapes:
            x = sh.left / 914400.0
            y = sh.top / 914400.0
            w = sh.width / 914400.0
            h = sh.height / 914400.0
            pos = f"position:absolute;left:{x:.4f}in;top:{y:.4f}in;width:{w:.4f}in;height:{h:.4f}in;box-sizing:border-box;"

            if sh.shape_type == 13:  # PICTURE
                b64 = base64.b64encode(sh.image.blob).decode("ascii")
                ctype = sh.image.content_type
                parts.append(
                    f'<img src="data:{ctype};base64,{b64}" style="{pos}object-fit:contain;" />'
                )
            elif sh.shape_type == 1:  # AUTO_SHAPE
                fill_css = "transparent"
                try:
                    if sh.fill.type == 1:
                        fill_css = _rgb_hex(sh.fill.fore_color.rgb, "transparent")
                except Exception:
                    pass
                border_css = "none"
                try:
                    if sh.line.fill.type == 1:
                        bw_pt = (sh.line.width / 12700.0) if sh.line.width else 1.0
                        border_css = f"{bw_pt:.2f}pt solid {_rgb_hex(sh.line.color.rgb, '#E0E0E4')}"
                except Exception:
                    pass
                parts.append(f'<div style="{pos}background:{fill_css};border:{border_css};"></div>')
            elif sh.has_text_frame:
                paras: List[str] = []
                for p in sh.text_frame.paragraphs:
                    align_map = {
                        PP_ALIGN.CENTER: "center",
                        PP_ALIGN.RIGHT: "right",
                        PP_ALIGN.LEFT: "left",
                    }
                    align = align_map.get(p.alignment, "left")
                    mt = (p.space_before / 12700.0) if p.space_before else 0.0
                    lh = p.line_spacing if isinstance(p.line_spacing, (int, float)) else 1.18
                    runs_html: List[str] = []
                    if p.runs:
                        for r in p.runs:
                            fsize = (r.font.size / 12700.0) if r.font.size else ((p.font.size / 12700.0) if p.font.size else 14.0)
                            fname = r.font.name or p.font.name or FONT
                            fbold = "700" if (r.font.bold or p.font.bold) else "400"
                            try:
                                fcol = _rgb_hex(r.font.color.rgb)
                            except Exception:
                                try:
                                    fcol = _rgb_hex(p.font.color.rgb)
                                except Exception:
                                    fcol = "#18181B"
                            txt = html.escape(r.text).replace("\x0b", "<br/>").replace("\n", "<br/>")
                            runs_html.append(
                                f'<span style="font-family:\'{fname}\',Helvetica,Arial,sans-serif;'
                                f'font-size:{fsize:.1f}pt;font-weight:{fbold};color:{fcol};">{txt}</span>'
                            )
                    else:
                        fsize = (p.font.size / 12700.0) if p.font.size else 14.0
                        fname = p.font.name or FONT
                        fbold = "700" if p.font.bold else "400"
                        try:
                            fcol = _rgb_hex(p.font.color.rgb)
                        except Exception:
                            fcol = "#18181B"
                        txt = html.escape(p.text).replace("\x0b", "<br/>").replace("\n", "<br/>")
                        runs_html.append(
                            f'<span style="font-family:\'{fname}\',Helvetica,Arial,sans-serif;'
                            f'font-size:{fsize:.1f}pt;font-weight:{fbold};color:{fcol};">{txt}</span>'
                        )
                    paras.append(
                        f'<div style="margin-top:{mt:.1f}pt;line-height:{lh};text-align:{align};">'
                        + "".join(runs_html)
                        + "</div>"
                    )
                parts.append(f'<div style="{pos}overflow:visible;">' + "".join(paras) + "</div>")

        slides_html.append('<section class="slide">' + "".join(parts) + "</section>")

    doc_html = (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        "@page { size: 13.333in 7.5in; margin: 0; }"
        "html,body { margin:0; padding:0; background:#FAFAF8; -webkit-print-color-adjust:exact; print-color-adjust:exact; }"
        ".slide { position:relative; width:13.333in; height:7.5in; background:#FAFAF8; page-break-after:always; overflow:hidden; }"
        ".slide:last-child { page-break-after:auto; }"
        "</style></head><body>"
        + "".join(slides_html)
        + "</body></html>"
    )
    with tempfile.NamedTemporaryFile(suffix=".html", mode="w", encoding="utf-8", delete=False) as tf:
        tf.write(doc_html)
        html_path = Path(tf.name)
    try:
        with tempfile.TemporaryDirectory() as profile_dir:
            cmd = [
                str(chrome),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-crash-reporter",
                f"--user-data-dir={profile_dir}",
                "--no-pdf-header-footer",
                f"--print-to-pdf={out_pdf}",
                html_path.as_uri(),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if res.returncode == 0 and out_pdf.exists():
                print(f"Saved pixel-matching 3-slide PDF -> {out_pdf}")
                return True
            print("Chrome PDF export failed:", res.stderr)
            return False
    finally:
        html_path.unlink(missing_ok=True)


def build_deck() -> None:
    sched_res = json.loads((RESULTS / "neuro_symbolic_v2_and_ood_results.json").read_text(encoding="utf-8"))
    frontier_sched = json.loads((RESULTS / "frontier_gemini_results.json").read_text(encoding="utf-8"))
    messy_res = json.loads((RESULTS / "messy_unsat_eval_results.json").read_text(encoding="utf-8"))
    poker_frontier = json.loads((RESULTS / "poker_frontier_results.json").read_text(encoding="utf-8"))
    bj_sim = json.loads((RESULTS / "blackjack_sim_results.json").read_text(encoding="utf-8"))
    curve_rows = [
        json.loads(line)
        for line in (RESULTS / "v2_full_train_curve.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    e150 = sched_res["eval_150"]
    v0 = e150["v0_base"]["summary"] if e150.get("v0_base") else DEFAULT_V0_V1["v0_base"]
    v2 = e150["v2_full_curriculum_grpo"]["summary"]
    ood = sched_res["ood_30"]
    fs = frontier_sched["ood_30"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    tmp_files: List[Path] = []

    def tmp_png() -> Path:
        f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        f.close()
        p = Path(f.name)
        tmp_files.append(p)
        return p

    try:
        # =====================================================================
        # SLIDE 1 — TITLE, TEAM & PROBLEM (ULTRA-CLEAN VISUAL OPENER)
        # =====================================================================
        s1 = prs.slides.add_slide(blank)
        set_bg(s1)

        add_line(s1, 0.75, 1.35, 0.08, 4.75, NAVY)
        add_text(s1, 1.08, 1.35, 7.1, 0.30, "AGENTIC AI CAPSTONE  ·  TEAM VERISOLVE-RL", size=11, bold=True, color=NAVY)
        add_text(
            s1,
            1.08,
            1.80,
            7.1,
            1.75,
            "VeriSolve-RL:\nAgents That Write and\nVerify Their Own Math",
            size=38,
            bold=True,
            color=INK,
            line_spacing=1.12,
        )
        add_text(
            s1,
            1.08,
            3.92,
            6.8,
            0.90,
            "Pure LLMs fail silently on exact rules and math — breaking schedules, "
            "fabricating impossible rosters, and bleeding value in strategy games.",
            size=16,
            color=BODY,
            line_spacing=1.26,
        )

        add_line(s1, 1.08, 5.10, 6.8, 0.015, RULE)
        add_text(s1, 1.08, 5.26, 7.0, 0.28, "TEAM MEMBERS", size=10, bold=True, color=MUTED)
        add_text(
            s1,
            1.08,
            5.56,
            7.0,
            0.55,
            "Daniel Reyes  ·  Joe Mota  ·  Gerardo Sillas  ·  Rogelio Lozano",
            size=16.5,
            bold=True,
            color=INK,
        )

        # Right visual baseline failure column (concise, high contrast)
        add_line(s1, 8.55, 1.35, 0.015, 4.75, RULE)
        add_text(s1, 8.95, 1.35, 3.6, 0.28, "PURE-LLM BASELINE (GEMINI)", size=10.5, bold=True, color=CRIMSON)

        fail_stats = [
            ("0%", "Optimal on 30 OOD schedules & 30 poker spots"),
            ("33%", "Fake rosters invented on impossible requests"),
            ("55.7", "Chips EV lost per hand in OOD poker"),
        ]
        for i, (big, desc) in enumerate(fail_stats):
            sy = 1.88 + i * 1.44
            add_text(s1, 8.95, sy, 3.6, 0.62, big, size=38, bold=True, color=CRIMSON)
            add_text(s1, 8.95, sy + 0.66, 3.6, 0.60, desc, size=13.5, color=BODY)

        add_text(
            s1,
            0.75,
            7.04,
            11.83,
            0.28,
            "December 2, 2026   ·   github.com/Danielreyes2/neuro-symbolic-agent",
            size=9.5,
            color=MUTED,
        )
        add_notes(
            s1,
            "TALKING SCRIPT (~45s):\n"
            "Hi everyone — we are Team VeriSolve-RL: Daniel Reyes, Joe Mota, Gerardo Sillas, and Rogelio Lozano. "
            "Our project tackles a core failure of pure LLMs: they fail silently whenever exact rules or math matter. "
            "In our baseline tests, Gemini 3.5 Flash-Lite guessing in pure text scored 0% exact optimal on 30 extra-hard schedules and 30 hard poker spots, "
            "hallucinated illegal rosters 33% of the time on impossible workplace requests, and lost 55.7 chips per hand in poker. "
            "VeriSolve-RL replaces text guessing with a closed-loop neuro-symbolic agent that writes, runs, and mathematically verifies its own Python solvers.",
        )

        # =====================================================================
        # SLIDE 2 — OBJECTIVE, VISUAL PIPELINE, HARDEST PART (WITH GRPO CURVE) & LIMITS
        # =====================================================================
        s2 = prs.slides.add_slide(blank)
        set_bg(s2)
        add_header(
            s2,
            "Objective, Agent Loop & Technical Challenges",
            "Private verified scheduling & exact game co-pilots via code synthesis",
        )

        # Short 1-line objective
        add_text(
            s2,
            0.75,
            1.36,
            11.83,
            0.34,
            "Users & Goal:  Private, zero-hallucination shift schedules for ops managers — plus exact EV decision co-pilots for strategy games.",
            size=13.8,
            color=BODY,
        )

        # Clean 4-step Visual Pipeline Diagram (Input -> Synthesize -> Sandbox & Verify -> Output)
        nodes = [
            ("INPUT", "Slack / CSV Roster", "\"4 nurses, 6 ER shifts,\n8AM clash, min cost\"", RULE, BG, MUTED),
            ("SYNTHESIZE", "Custom Python", "Writes bespoke OR-Tools,\nZ3, or Nash LP code", NAVY, SURFACE, NAVY),
            ("VERIFY", "1.5s AST Sandbox", "Blocks exploits (-1.0) +\nrecomputes true cost", NAVY, SURFACE, NAVY),
            ("OUTPUT", "Verified Result", "Optimal roster (<1s) OR\nZ3 UNSAT + Cheapest-Fix", TEAL, BG, TEAL),
        ]
        nw, nh, ngap = 2.66, 1.38, 0.395
        ny = 1.84
        for i, (tag, head, sub, border, fill, accent) in enumerate(nodes):
            nx = 0.75 + i * (nw + ngap)
            add_rect(s2, nx, ny, nw, nh, fill_color=fill, border_color=border, border_pt=1.5 if i in (1, 2, 3) else 1.0)
            add_line(s2, nx, ny, nw, 0.045, accent)
            add_text(s2, nx + 0.14, ny + 0.12, nw - 0.28, 0.20, tag, size=9, bold=True, color=accent)
            add_text(s2, nx + 0.14, ny + 0.34, nw - 0.28, 0.28, head, size=14, bold=True, color=INK)
            add_text(s2, nx + 0.14, ny + 0.68, nw - 0.28, 0.62, sub, size=11.6, color=BODY, line_spacing=1.22)
            if i < 3:
                add_text(s2, nx + nw + 0.03, ny + 0.46, ngap - 0.06, 0.38, "→", size=20, bold=True, color=MUTED, align=PP_ALIGN.CENTER)

        # Clean visual feedback return arrow underneath (Verify -> Synthesize)
        x_syn = 0.75 + 1 * (nw + ngap) + nw / 2
        x_ver = 0.75 + 2 * (nw + ngap) + nw / 2
        ly = ny + nh + 0.38
        add_line(s2, x_ver, ny + nh, 0.02, 0.38, TEAL)
        add_line(s2, x_syn, ly, x_ver - x_syn + 0.02, 0.02, TEAL)
        add_line(s2, x_syn, ny + nh + 0.06, 0.02, 0.34, TEAL)
        add_text(s2, x_syn - 0.14, ny + nh - 0.05, 0.28, 0.22, "▲", size=10, color=TEAL, align=PP_ALIGN.CENTER)
        add_text(
            s2,
            x_syn + 0.05,
            ly + 0.05,
            x_ver - x_syn - 0.10,
            0.24,
            "Self-repair on error (≤3 turns)",
            size=10.8,
            bold=True,
            color=TEAL,
            align=PP_ALIGN.CENTER,
        )

        # Downward branch indicator for UNSAT under Output
        x_out = 0.75 + 3 * (nw + ngap) + 0.12
        add_text(
            s2,
            x_out,
            ny + nh + 0.12,
            nw - 0.12,
            0.44,
            "Impossible? → Z3 UNSAT Core\n+ CP-SAT Cheapest-Fix (0% fakes)",
            size=10.5,
            bold=True,
            color=AMBER,
        )

        add_line(s2, 0.75, 4.02, 11.83, 0.015, RULE)

        # Bottom-Left: Compact GRPO Training Curve Visual + 3 punchy challenge bullets
        p2_curve = tmp_png()
        plot_training_mini(p2_curve, curve_rows)
        s2.shapes.add_picture(str(p2_curve), Inches(0.68), Inches(4.46), width=Inches(3.65))

        add_text(s2, 0.75, 4.18, 7.6, 0.26, "HARDEST TECHNICAL CHALLENGES & SOLUTIONS", size=10, bold=True, color=NAVY)
        add_simple_list(
            s2,
            4.50,
            4.52,
            3.95,
            2.30,
            [
                ("Anti-hacking & safety:", "AST whitelist + 1.5s kill + independent cost check (-1.0 unsafe)."),
                ("Z3 loop collisions:", "AST rewrites s.add() into counter-labeled assert_and_track()."),
                ("Truncation bug:", "Code-only 1,536-token RL cut clipping 58% → 0% (4× reward)."),
            ],
            size=12.4,
            gap=14,
            line_spacing=1.20,
        )

        add_line(s2, 8.66, 4.18, 0.015, 2.66, RULE)

        # Bottom-Right: Remaining Limitations (ultra-concise 1-2 line bullets)
        add_text(s2, 8.92, 4.18, 3.66, 0.26, "REMAINING LIMITATIONS", size=10, bold=True, color=AMBER)
        add_simple_list(
            s2,
            8.92,
            4.52,
            3.66,
            2.30,
            [
                ("Local 8B OOD gap:", "57% Pass@1 vs. 97% Gemini+Sandbox on larger grids."),
                ("Poker RL cap:", "Colab 5.5-hr timeout → Poker OOD uses Gemini+Sandbox."),
                ("Ambiguous Slack:", "13% parse misses on messy English (87% overall)."),
            ],
            size=12.4,
            gap=14,
            line_spacing=1.20,
        )

        add_footer(s2, 2)
        add_notes(
            s2,
            "TALKING SCRIPT (~65s):\n"
            "Our goal is private, zero-hallucination scheduling for operations managers, plus exact EV decision co-pilots for strategy games. "
            "Follow the visual loop: a manager pastes a messy hospital roster; the agent writes custom OR-Tools or Z3 Python, executes it in our 1.5-second AST-whitelisted sandbox, "
            "independently checks every rule and dollar cost, and self-repairs up to 3 turns. Feasible rosters solve in under a second; impossible ones trigger a Z3 UNSAT proof and Cheapest-Fix table. "
            "Below you see our real 250-step GRPO training curve climbing from +0.31 to +0.70 after we solved our three hardest bugs: zero-trust AST whitelisting plus independent grading to block reward hacking, "
            "counter-indexed Z3 assert_and_track rewriting to stop loop collisions, and code-only 1,536-token prompting that cut truncation from 58% to 0%. "
            "On the right are three honest limits: local 8B still trails Gemini+Sandbox on Extra-Hard OOD (57% vs 97%), our Colab Poker GRPO hit the 5.5-hour session cap before saving weights, and ambiguous English causes 13% parse misses.",
        )

        # =====================================================================
        # SLIDE 3 — VISUAL EVIDENCE, 3-ROLE MODEL STRIP & CLEAN TEAM CONTRIBUTIONS
        # =====================================================================
        s3 = prs.slides.add_slide(blank)
        set_bg(s3)
        add_header(
            s3,
            "Contributions, Model Choices & Team Credit",
            "Right-sized models + verified solvers beat pure LLM scale",
        )

        # Top-Left: Crisp 300-DPI Scheduling Evidence Chart
        p3 = tmp_png()
        plot_contribution_chart(
            p3,
            v0_150=v0["overall"]["pass_at_1"] * 100,
            v2_150=v2["overall"]["pass_at_1"] * 100,
            gem_pure_ood=fs["pure_llm"]["summary"]["overall"]["pass_at_1"] * 100,
            v2_ood=ood["v2_full_curriculum_grpo"]["summary"]["overall"]["pass_at_1"] * 100,
            gem_sb_ood=fs["code_sandbox"]["summary"]["overall"]["pass_at_1"] * 100,
            messy_pure_feas=messy_res["pure_llm"]["summary"]["feasible_optimal_rate"] * 100,
            messy_app_feas=messy_res["app_2stage"]["summary"]["feasible_optimal_rate"] * 100,
        )
        s3.shapes.add_picture(str(p3), Inches(0.65), Inches(1.34), width=Inches(6.15))

        # Middle-Left: Clean Visual Multi-Domain Stat Callout Bar (Poker + Blackjack)
        ev_ratio = poker_frontier["pure_llm"]["mean_ev_loss"] / poker_frontier["code_sandbox"]["mean_ev_loss"]
        bj_best = bj_sim["policies"][-1]["edge_pct"]
        bj_basic = next(r for r in bj_sim["policies"] if r["policy"] == "basic_strategy")["edge_pct"]

        add_rect(s3, 0.75, 4.22, 2.90, 0.78, fill_color=SURFACE, border_color=RULE, border_pt=1.0)
        add_line(s3, 0.75, 4.22, 2.90, 0.04, NAVY)
        add_text(s3, 0.90, 4.30, 1.05, 0.44, f"{ev_ratio:.0f}×", size=24, bold=True, color=NAVY)
        add_text(s3, 1.92, 4.32, 1.65, 0.56, "Lower Poker EV loss\n(55.7 → 0.19 chips)", size=10.5, color=BODY)

        add_rect(s3, 3.85, 4.22, 2.95, 0.78, fill_color=SURFACE, border_color=RULE, border_pt=1.0)
        add_line(s3, 3.85, 4.22, 2.95, 0.04, TEAL)
        add_text(s3, 3.98, 4.30, 1.32, 0.44, f"{bj_best:+.2f}%", size=22, bold=True, color=TEAL)
        add_text(s3, 5.26, 4.32, 1.48, 0.56, f"Blackjack DP edge\n(vs {bj_basic:+.2f}% basic)", size=10.5, color=BODY)

        # Bottom-Left: Clean 3-Column Visual Model Choice Justification (Minimal words!)
        add_text(s3, 0.75, 5.16, 6.05, 0.24, "MODEL CHOICES (WHY EACH ROLE FITS)", size=9.8, bold=True, color=NAVY)
        roles = [
            ("Local 8B GRPO", "Private offline rosters,\n$0 API, 1× L4 GPU\n(78% eval, -40% time)", TEAL),
            ("Gemini + Sandbox", "Not a wrapper: 0→97%\nOOD, 0% UNSAT fakes,\n291× Poker gain", NAVY),
            ("Exact Shoe DP", "<1ms provably exact\nBlackjack (1.5M rds) —\nno RL approx. needed", INK),
        ]
        for i, (rt, rd, rc) in enumerate(roles):
            rx = 0.75 + i * 2.06
            add_line(s3, rx, 5.46, 1.90, 0.035, rc)
            add_text(s3, rx, 5.56, 1.92, 0.26, rt, size=11.5, bold=True, color=rc)
            add_text(s3, rx, 5.84, 1.92, 0.98, rd, size=10.6, color=BODY, line_spacing=1.22)

        # Vertical Divider
        add_line(s3, 7.06, 1.38, 0.015, 5.48, RULE)

        # Top-Right: Crisp 1-Line Team Contributions
        add_text(s3, 7.32, 1.38, 5.26, 0.26, "WHAT OUR TEAM BUILT", size=10.5, bold=True, color=TEAL)
        add_simple_list(
            s3,
            7.32,
            1.74,
            5.26,
            3.25,
            [
                ("Daniel Reyes:", "AST <1.5s sandbox, loop-safe Z3 UNSAT rewriter, anti-hacking validator, 3-stage GRPO RL & Cheapest-Fix."),
                ("Joe Mota:", "Blackjack Exact-DP, Kelly/Risk-of-Ruin guardrails, SQLite EV-regret memory & Playwright browser agent."),
                ("Gerardo Sillas:", "Poker domain (isolated poker_tools, OR-Tools GLOP 4×4 Nash LP, HUNL Arena) & benchmarks."),
                ("Rogelio Lozano:", "Unified 3-tab Gradio UI, live web tables, offline launcher, test suite & video/deck production."),
            ],
            size=12.8,
            gap=15,
            line_spacing=1.22,
        )

        # Bottom-Right: Compact Reused Components Strip
        add_line(s3, 7.32, 5.16, 5.26, 0.015, RULE)
        add_text(s3, 7.32, 5.30, 5.26, 0.24, "REUSED COMPONENTS & CREDITS", size=9.8, bold=True, color=MUTED)
        add_simple_list(
            s3,
            7.32,
            5.60,
            5.26,
            1.25,
            [
                ("Models & RL:", "Qwen/Qwen3-8B, gemini-3.5-flash-lite, Unsloth, vLLM, TRL."),
                ("Solvers & UI:", "OR-Tools, Z3, treys, Gradio, Playwright."),
                ("Prior & AI:", "JoeMota/tablesense-blackjack-agent; Google Antigravity (notes/README)."),
            ],
            size=11.4,
            gap=8,
            line_spacing=1.18,
            lead_color=BODY,
        )

        add_footer(s3, 3)
        add_notes(
            s3,
            "TALKING SCRIPT (~70s):\n"
            "Our design pairs each task with the right model rather than wrapping a single API. "
            "On the left you can see our measured scheduling gains alongside Poker (291x lower EV loss) and Blackjack (+0.50% simulated edge). "
            "We trained a small local 8B model (Qwen3-8B QLoRA) via 3-stage GRPO so sensitive rosters run privately offline at zero API cost on a single GPU — jumping from 17% to 78% (10x on Hard, 40% faster) and beating Pure-LLM Gemini on OOD (57% vs 0%). "
            "When we pair Gemini with our AST sandbox, it advances OOD scheduling from 0% to 97%, eliminates UNSAT hallucinations, and cuts Poker EV loss 291x. "
            "And for Blackjack, exact <1ms finite-shoe DP beats RL approximation cleanly. "
            "On the right is each member's contribution — Daniel, Joe, Gerardo, and Rogelio — separated cleanly from reused models, solvers, and AI-assistance credits in our notes and README. "
            "Now let's watch our 5-minute demo video.",
        )

        prs.save(str(OUT_PPTX))
        print(f"Saved visual 3-slide deck -> {OUT_PPTX}")
        export_prs_to_pdf(prs, OUT_PDF)
    finally:
        for f in tmp_files:
            f.unlink(missing_ok=True)


if __name__ == "__main__":
    build_deck()
