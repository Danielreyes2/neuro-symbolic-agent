"""Clean, streamlined Gradio Tab 3: Live Blackjack + Exact-DP AI Co-Pilot."""

from __future__ import annotations

import random
from typing import Any, Dict, Optional, Tuple

from blackjack.engine import BlackjackSession
from poker.adapter import SUIT_SYMBOLS


def _bj_card_html(code: str) -> str:
    if not code or code == "??":
        return (
            "<div style='width:56px;height:82px;border-radius:8px;"
            "background:repeating-linear-gradient(45deg,#1e3a8a,#1e3a8a 5px,#2563eb 5px,#2563eb 10px);"
            "border:1px solid #60a5fa;display:inline-flex;align-items:center;justify-content:center;"
            "color:#dbeafe;font-weight:800;font-size:20px;box-shadow:0 4px 10px rgba(0,0,0,0.4);'>★</div>"
        )
    rank = "10" if code[0] == "T" else code[0]
    suit = SUIT_SYMBOLS.get(code[1], code[1])
    color = "#dc2626" if code[1] in ("h", "d") else "#0f172a"
    return (
        f"<div style='width:56px;height:82px;border-radius:8px;background:#fff;color:{color};"
        "border:1px solid #cbd5e1;padding:5px 6px;display:inline-flex;flex-direction:column;"
        "justify-content:space-between;font-weight:800;font-size:15px;box-shadow:0 4px 12px rgba(0,0,0,0.35);'>"
        f"<div style='line-height:1;'>{rank}</div>"
        f"<div style='text-align:center;font-size:22px;line-height:1;'>{suit}</div>"
        "</div>"
    )


def _render_bj_table(st: Dict[str, Any]) -> str:
    d_cards = "".join(_bj_card_html(c) for c in st["dealer_cards"])
    hands_html = []
    for i, h in enumerate(st["player_hands"]):
        soft = "Soft " if h["is_soft"] else ""
        border = "2px solid #f5c451" if h["active"] else "1px solid rgba(255,255,255,0.18)"
        out = f" · {h['outcome'].upper()}" if h["outcome"] else ""
        lbl = f"Hand {i+1}" if len(st["player_hands"]) > 1 else "You"
        hands_html.append(
            f"<div style='padding:9px 12px;border-radius:14px;background:rgba(0,0,0,0.25);border:{border};"
            "display:inline-flex;flex-direction:column;align-items:center;gap:6px;margin:4px;'>"
            f"<div style='display:flex;gap:8px;'>{''.join(_bj_card_html(c) for c in h['cards'])}</div>"
            f"<div style='font-size:13px;font-weight:700;'>{lbl}: <span style='color:#f5c451;'>{soft}{h['total']}</span>"
            f" · ${h['bet']:.0f}{out}</div></div>"
        )
    tc = st["shoe"]["true_count"]
    aud = st.get("audit") or {}
    hands_inner = "".join(hands_html) or "<span style='color:#bbf7d0;'>Click Deal!</span>"
    return (
        "<div style='background:radial-gradient(ellipse at center,#0c5938 0%,#062e1d 82%);"
        "border:8px solid #3f2616;border-radius:32px;padding:18px 20px;color:#f8fafc;'>"
        "<div style='display:flex;justify-content:space-between;font-family:monospace;font-size:12px;"
        "background:rgba(0,0,0,0.4);padding:7px 12px;border-radius:10px;margin-bottom:14px;'>"
        f"<span>💰 <b>${st['bankroll']:,.0f}</b> ({st['net_profit']:+.0f})</span>"
        f"<span>📊 TC: <b style='color:#f5c451;'>{tc:+.1f}</b></span>"
        f"<span>🏆 Grade: <b>{aud.get('grade', '—')}</b></span></div>"
        "<div style='display:flex;flex-direction:column;align-items:center;gap:6px;margin-bottom:12px;'>"
        f"<div style='font-weight:700;font-size:13px;'>🎩 Dealer <span style='color:#f5c451;'>{st['dealer_total']}</span></div>"
        f"<div style='display:flex;gap:8px;min-height:84px;align-items:center;'>{d_cards}</div></div>"
        f"<div style='text-align:center;padding:8px 12px;border-radius:10px;background:rgba(0,0,0,0.45);font-weight:700;margin:8px 0;'>"
        f"{st['round_summary'] or 'Your turn!'}</div>"
        f"<div style='display:flex;justify-content:center;flex-wrap:wrap;margin-top:8px;'>{hands_inner}</div></div>"
    )


def _render_bj_copilot(st: Dict[str, Any]) -> Tuple[str, str]:
    adv = st.get("advice") or {}
    if not adv.get("ev_by_action"):
        return "#### 🧠 AI Co-Pilot\nClick **Deal** for live exact-shoe EV advice.", ""
    dev = " · 🔥 **Count Deviation!**" if adv.get("is_count_deviation") else ""
    md = (
        f"#### 🧠 Best Move: `{adv['action'].upper()}`{dev}\n"
        f"Dealer Bust: **{float(adv.get('dealer_bust_prob', 0))*100:.0f}%** · "
        f"Your Hit Bust: **{float(adv.get('player_bust_prob', 0))*100:.0f}%** · "
        f"Rec Bet: **${st['recommended_bet']:.0f}**"
    )
    rows = []
    for act, val in sorted(adv["ev_by_action"].items(), key=lambda kv: kv[1], reverse=True):
        best = act == adv["action"]
        col = "#10b981" if val > 0 else ("#f5c451" if val > -0.25 else "#ef4444")
        pct = min(100.0, max(5.0, ((val + 1.0) / 2.0) * 100.0))
        border = "1px solid #f5c451" if best else "1px solid #334155"
        star = " ★" if best else ""
        rows.append(
            f"<div style='margin-bottom:7px;padding:7px 10px;background:#0f172a;border:{border};border-radius:8px;'>"
            f"<div style='display:flex;justify-content:space-between;font-family:monospace;font-size:12px;color:#e2e8f0;margin-bottom:4px;'>"
            f"<span><b>{act.upper()}{star}</b></span><span style='color:{col};font-weight:700;'>{val:+.3f} u</span></div>"
            f"<div style='height:6px;background:#1e293b;border-radius:999px;overflow:hidden;'>"
            f"<div style='width:{pct:.1f}%;height:100%;background:{col};'></div></div></div>"
        )
    return md, "".join(rows)


def build_blackjack_tab(gr: Any) -> None:
    """Mount a clean, uncluttered Live Blackjack + Co-Pilot tab."""

    def _to_ui(sess: BlackjackSession):
        st = sess.get_public_state()
        legal = set(st["legal_actions"])
        md, bars = _render_bj_copilot(st)
        return (
            sess,
            _render_bj_table(st),
            md,
            bars,
            gr.update(interactive=(st["phase"] not in ("player_turn", "insurance"))),
            gr.update(interactive=("hit" in legal)),
            gr.update(interactive=("stand" in legal)),
            gr.update(interactive=("double" in legal)),
            gr.update(interactive=("split" in legal)),
            gr.update(visible=("take_insurance" in legal), interactive=("take_insurance" in legal)),
            gr.update(visible=("decline_insurance" in legal), interactive=("decline_insurance" in legal)),
        )

    def _deal(sess: Optional[BlackjackSession], bet_amt: float):
        sess = sess or BlackjackSession(seed=2026, use_sandbox=False)
        sess.deal_round(bet=float(bet_amt))
        return _to_ui(sess)

    def _act(sess: Optional[BlackjackSession], act: str):
        sess = sess or BlackjackSession(seed=2026, use_sandbox=False)
        sess.act(act, actor="human")
        return _to_ui(sess)

    def _ai(sess: Optional[BlackjackSession]):
        sess = sess or BlackjackSession(seed=2026, use_sandbox=False)
        sess.ai_play_current_hand()
        return _to_ui(sess)

    def _reset():
        s = BlackjackSession(seed=random.randint(1, 99999), use_sandbox=False)
        s.deal_round(bet=25.0)
        return _to_ui(s)

    init_s = BlackjackSession(seed=2026, use_sandbox=False)
    init_s.deal_round(bet=25.0)
    init_st = init_s.get_public_state()
    init_l = set(init_st["legal_actions"])
    init_md, init_bars = _render_bj_copilot(init_st)

    with gr.Tab("🂡 Live Blackjack + Co-Pilot"):
        bj_state = gr.State(value=init_s)
        with gr.Row():
            bet_sl = gr.Slider(minimum=10, maximum=100, value=25, step=5, label="Bet ($)", scale=2)
            ai_btn = gr.Button("🤖 Let AI Play Hand", variant="primary", scale=1)
            reset_btn = gr.Button("🔄 Reset Shoe", scale=1)

        with gr.Row():
            with gr.Column(scale=3):
                bj_tbl = gr.HTML(value=_render_bj_table(init_st))
                with gr.Row():
                    b_deal = gr.Button("Deal", variant="primary", interactive=(init_st["phase"] not in ("player_turn", "insurance")))
                    b_hit = gr.Button("Hit", variant="primary", interactive=("hit" in init_l))
                    b_stand = gr.Button("Stand", variant="stop", interactive=("stand" in init_l))
                    b_dbl = gr.Button("Double", interactive=("double" in init_l))
                    b_spl = gr.Button("Split", interactive=("split" in init_l))
                with gr.Row():
                    b_ins_y = gr.Button("🛡️ Take Insurance", variant="primary", visible=("take_insurance" in init_l), interactive=("take_insurance" in init_l))
                    b_ins_n = gr.Button("✖ Decline Insurance", variant="stop", visible=("decline_insurance" in init_l), interactive=("decline_insurance" in init_l))
            with gr.Column(scale=2):
                bj_md = gr.Markdown(value=init_md)
                bj_bars = gr.HTML(value=init_bars)

        outs = [bj_state, bj_tbl, bj_md, bj_bars, b_deal, b_hit, b_stand, b_dbl, b_spl, b_ins_y, b_ins_n]
        b_deal.click(_deal, inputs=[bj_state, bet_sl], outputs=outs)
        b_hit.click(lambda s: _act(s, "hit"), inputs=[bj_state], outputs=outs)
        b_stand.click(lambda s: _act(s, "stand"), inputs=[bj_state], outputs=outs)
        b_dbl.click(lambda s: _act(s, "double"), inputs=[bj_state], outputs=outs)
        b_spl.click(lambda s: _act(s, "split"), inputs=[bj_state], outputs=outs)
        b_ins_y.click(lambda s: _act(s, "take_insurance"), inputs=[bj_state], outputs=outs)
        b_ins_n.click(lambda s: _act(s, "decline_insurance"), inputs=[bj_state], outputs=outs)
        ai_btn.click(_ai, inputs=[bj_state], outputs=outs)
        reset_btn.click(_reset, inputs=[], outputs=outs)
