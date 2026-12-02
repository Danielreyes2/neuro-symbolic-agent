"""Clean, streamlined Gradio Tab 2: Live Human vs. VeriSolve-RL Poker Table."""

from __future__ import annotations

import random
from typing import Any, Dict, Optional, Tuple

from poker.adapter import SUIT_SYMBOLS
from poker.arena import LiveHUNLSession


def _card_html(code: str) -> str:
    if not code or code == "??":
        return (
            "<div style='width:56px;height:80px;border-radius:8px;"
            "background:repeating-linear-gradient(45deg,#1e3a8a,#1e3a8a 5px,#2563eb 5px,#2563eb 10px);"
            "border:1px solid #60a5fa;display:inline-flex;align-items:center;justify-content:center;"
            "color:#dbeafe;font-weight:800;font-size:20px;box-shadow:0 4px 10px rgba(0,0,0,0.4);'>★</div>"
        )
    rank = "10" if code[0] == "T" else code[0]
    suit = SUIT_SYMBOLS.get(code[1], code[1])
    color = "#dc2626" if code[1] in ("h", "d") else "#0f172a"
    return (
        f"<div style='width:56px;height:80px;border-radius:8px;background:#fff;color:{color};"
        "border:1px solid #cbd5e1;padding:5px 6px;display:inline-flex;flex-direction:column;"
        "justify-content:space-between;font-weight:800;font-size:15px;box-shadow:0 4px 12px rgba(0,0,0,0.35);'>"
        f"<div style='line-height:1;'>{rank}</div>"
        f"<div style='text-align:center;font-size:22px;line-height:1;'>{suit}</div>"
        "</div>"
    )


def _render_ev_bars(ev_by_action: Dict[str, float], chosen: Optional[str] = None) -> str:
    if not ev_by_action:
        return "<div style='color:#94a3b8;font-size:13px;'>Play a move (or enable X-Ray) to inspect AI EV math.</div>"
    max_abs = max([abs(v) for v in ev_by_action.values()] + [1.0])
    out = []
    for act, val in sorted(ev_by_action.items(), key=lambda kv: kv[1], reverse=True):
        pct = min(100.0, max(5.0, abs(val) / max_abs * 100.0))
        col = "#10b981" if val > 0 else ("#64748b" if abs(val) < 1e-6 else "#ef4444")
        border = "1px solid #f5c451" if act == chosen else "1px solid #334155"
        star = " ★" if act == chosen else ""
        out.append(
            f"<div style='margin-bottom:7px;padding:7px 10px;background:#0f172a;border:{border};border-radius:8px;'>"
            f"<div style='display:flex;justify-content:space-between;font-family:monospace;font-size:12px;color:#e2e8f0;margin-bottom:4px;'>"
            f"<span><b>{act.upper()}{star}</b></span><span style='color:{col};font-weight:700;'>{val:+.1f} chips</span></div>"
            f"<div style='height:6px;background:#1e293b;border-radius:999px;overflow:hidden;'>"
            f"<div style='width:{pct:.1f}%;height:100%;background:{col};'></div></div></div>"
        )
    return "".join(out)


def _render_table(pub: Dict[str, Any]) -> str:
    v_cards = "".join(_card_html(c) for c in pub["villain_cards"])
    h_cards = "".join(_card_html(c) for c in pub["hero_cards"])
    b_cards = (
        "".join(_card_html(c) for c in pub["board"])
        if pub["board"]
        else "<span style='color:rgba(255,255,255,0.5);font-size:13px;'>Pre-Flop</span>"
    )
    sess = pub["session"]
    banner = ""
    if pub["finished"]:
        sign = "+" if pub["hero_net_chips"] >= 0 else ""
        b_col = "#10b981" if pub["hero_net_chips"] >= 0 else "#f43f5e"
        banner = (
            f"<div style='margin-top:12px;padding:9px 12px;border-radius:10px;background:rgba(0,0,0,0.65);"
            f"border:1px solid {b_col};font-weight:700;text-align:center;'>"
            f"🏁 {pub['showdown_summary']} ({sign}{pub['hero_net_chips']:.0f} chips)</div>"
        )
    to_call_txt = f" · Call ${pub['to_call']:.0f}" if pub["to_call"] > 0 and not pub["finished"] else ""
    return (
        "<div style='background:radial-gradient(ellipse at center,#0f5132 0%,#082f1e 80%);"
        "border:8px solid #3b2416;border-radius:32px;padding:20px 22px;color:#f8fafc;'>"
        "<div style='display:flex;justify-content:space-between;font-family:monospace;font-size:12px;"
        "background:rgba(0,0,0,0.35);padding:7px 12px;border-radius:10px;margin-bottom:14px;'>"
        f"<span>HAND #{pub['hand_number']} · <b>{pub['street'].upper()}</b></span>"
        f"<span>Score: <b>{sess['hero_total_bb']:+.1f} BB</b></span></div>"
        "<div style='display:flex;flex-direction:column;align-items:center;gap:6px;margin-bottom:14px;'>"
        f"<div style='font-size:13px;font-weight:700;'>🤖 VeriSolve-RL <span style='color:#f5c451;'>${pub['villain_stack']:.0f}</span></div>"
        f"<div style='display:flex;gap:8px;'>{v_cards}</div></div>"
        "<div style='display:flex;flex-direction:column;align-items:center;gap:8px;margin:10px 0;'>"
        f"<div style='background:rgba(0,0,0,0.6);border:2px solid #f5c451;color:#f5c451;padding:4px 14px;"
        f"border-radius:999px;font-weight:800;font-size:14px;'>POT ${pub['pot']:.0f}{to_call_txt}</div>"
        f"<div style='display:flex;gap:8px;min-height:82px;align-items:center;'>{b_cards}</div></div>"
        "<div style='display:flex;flex-direction:column;align-items:center;gap:6px;margin-top:14px;'>"
        f"<div style='display:flex;gap:8px;'>{h_cards}</div>"
        f"<div style='font-size:13px;font-weight:700;'>🧑 You <span style='color:#34d399;'>${pub['hero_stack']:.0f}</span></div></div>"
        f"{banner}</div>"
    )


def _render_brain(pub: Dict[str, Any], xray: bool) -> Tuple[str, str, str]:
    dec = pub.get("last_agent_decision") or {}
    if not dec:
        return "#### 🤖 VeriSolve-RL Brain\nYour turn to act!", _render_ev_bars({}), "# Waiting for AI move."
    lat_ms = float(dec.get("latency_s", 0.0)) * 1000.0
    act = str(dec.get("action", "?")).upper()
    if not xray and not pub["finished"]:
        return (
            f"#### 🤖 Last AI Move: `{act}` (`{lat_ms:.0f} ms` · ✅ AST Verified)\n"
            "_Toggle **X-Ray Mode** (or reach showdown) to see live equity & EV math._",
            "<div style='color:#94a3b8;font-size:12px;'>🔒 Hidden during live play.</div>",
            "# Enable X-Ray Mode to inspect solver code.",
        )
    eq = float(dec.get("equity", 0.5)) * 100.0
    md = f"#### 🧠 AI Move: `{act}` · Equity `{eq:.1f}%` · `{lat_ms:.0f} ms` ✅"
    return md, _render_ev_bars(dec.get("ev_by_action", {}), dec.get("action")), dec.get("code", "")


def build_poker_tab(gr: Any) -> None:
    """Mount a clean, uncluttered Live Poker vs. AI tab."""

    def _to_ui(sess: LiveHUNLSession, xray: bool):
        pub = sess.get_public_state(reveal_opponent=xray)
        legal = set(pub["legal_actions"])
        sizes = pub["action_sizes"]
        b_md, b_ev, b_code = _render_brain(pub, xray)
        return (
            sess,
            _render_table(pub),
            b_md,
            b_ev,
            b_code,
            gr.update(interactive=("fold" in legal)),
            gr.update(interactive=("check" in legal)),
            gr.update(value=f"Call ${sizes.get('call', 0):.0f}" if "call" in legal else "Call", interactive=("call" in legal)),
            gr.update(value=f"Raise ${sizes.get('raise_pot', sizes.get('raise_half', 0)):.0f}" if ("raise_pot" in legal or "raise_half" in legal) else "Raise", interactive=("raise_pot" in legal or "raise_half" in legal)),
            gr.update(value=f"All-In ${sizes.get('all_in', 0):.0f}" if "all_in" in legal else "All-In", interactive=("all_in" in legal)),
            gr.update(interactive=bool(pub["finished"])),
        )

    def _act(sess: Optional[LiveHUNLSession], act: str, xray: bool):
        if sess is None:
            sess = LiveHUNLSession(opponent_mode="verisolve", seed=2026, use_sandbox=True)
        if act == "raise":
            legal = set(sess.get_public_state()["legal_actions"])
            act = "raise_pot" if "raise_pot" in legal else "raise_half"
        sess.human_act(act)
        return _to_ui(sess, xray)

    def _next(sess: Optional[LiveHUNLSession], xray: bool):
        if sess is None:
            sess = LiveHUNLSession(opponent_mode="verisolve", seed=2026, use_sandbox=True)
        else:
            sess.start_new_hand()
        return _to_ui(sess, xray)

    def _reset(xray: bool):
        return _to_ui(LiveHUNLSession(opponent_mode="verisolve", seed=random.randint(1, 99999), use_sandbox=True), xray)

    init_s = LiveHUNLSession(opponent_mode="verisolve", seed=2026, use_sandbox=True)
    init_p = init_s.get_public_state(reveal_opponent=False)
    init_l = set(init_p["legal_actions"])
    init_sz = init_p["action_sizes"]
    init_md, init_ev, init_code = _render_brain(init_p, False)

    with gr.Tab("🃏 Live Poker vs. AI"):
        st_poker = gr.State(value=init_s)
        with gr.Row():
            xray_cb = gr.Checkbox(value=False, label="👁️ X-Ray Mode (Show AI Cards & Live EV Math)", scale=3)
            reset_btn = gr.Button("🔄 New Match", scale=1)

        with gr.Row():
            with gr.Column(scale=3):
                tbl_html = gr.HTML(value=_render_table(init_p))
                with gr.Row():
                    b_fold = gr.Button("Fold", variant="stop", interactive=("fold" in init_l))
                    b_check = gr.Button("Check", interactive=("check" in init_l))
                    b_call = gr.Button(f"Call ${init_sz.get('call', 0):.0f}" if "call" in init_l else "Call", variant="primary", interactive=("call" in init_l))
                    b_raise = gr.Button("Raise", interactive=("raise_pot" in init_l or "raise_half" in init_l))
                    b_allin = gr.Button("All-In", interactive=("all_in" in init_l))
                    b_next = gr.Button("Next Hand →", variant="primary", interactive=bool(init_p["finished"]))
            with gr.Column(scale=2):
                brain_md = gr.Markdown(value=init_md)
                brain_ev = gr.HTML(value=init_ev)
                with gr.Accordion("🔍 View Executed Python Solver Code", open=False):
                    brain_code = gr.Code(value=init_code, language="python", lines=12)

        outs = [st_poker, tbl_html, brain_md, brain_ev, brain_code, b_fold, b_check, b_call, b_raise, b_allin, b_next]
        xray_cb.change(lambda s, x: _to_ui(s or init_s, x), inputs=[st_poker, xray_cb], outputs=outs)
        reset_btn.click(_reset, inputs=[xray_cb], outputs=outs)
        b_fold.click(lambda s, x: _act(s, "fold", x), inputs=[st_poker, xray_cb], outputs=outs)
        b_check.click(lambda s, x: _act(s, "check", x), inputs=[st_poker, xray_cb], outputs=outs)
        b_call.click(lambda s, x: _act(s, "call", x), inputs=[st_poker, xray_cb], outputs=outs)
        b_raise.click(lambda s, x: _act(s, "raise", x), inputs=[st_poker, xray_cb], outputs=outs)
        b_allin.click(lambda s, x: _act(s, "all_in", x), inputs=[st_poker, xray_cb], outputs=outs)
        b_next.click(_next, inputs=[st_poker, xray_cb], outputs=outs)
