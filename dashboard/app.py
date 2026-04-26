"""Cloud Arena Monitor — Streamlit dashboard.

Reads from ../logs/ directory (populated by JSONLogger or generate_demo_data.py).
This is SEPARATE from the Gradio app.py in the parent directory.
"""

# ── Section 1: Imports and config ───────────────────────────────────
import streamlit as st
import json
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime
import time

st.set_page_config(
    page_title="Cloud Arena Monitor",
    page_icon="☁",
    layout="wide",
)

STREAM_FILE = Path("../logs/training_stream.jsonl")
SESSION_FILE = Path("../logs/training_session.json")

WIN_COST_THR = [1.00, 0.96, 0.92, 0.88, 0.84, 0.80]
WIN_SEC_THR  = [0.58, 0.62, 0.66, 0.70, 0.74, 0.78]

ACTION_SCHEMA = [
    "NOOP", "ANALYZE", "PATCH", "ENCRYPT",
    "ROTATE_CREDS", "RESTART", "RESIZE_DOWN", "STOP", "DELETE",
]


# ── Section 2: Data loading functions ───────────────────────────────
@st.cache_data(ttl=2)
def load_stream():
    """Load all step records from the JSONL stream file."""
    if not STREAM_FILE.exists():
        return []
    out = []
    with open(STREAM_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


@st.cache_data(ttl=2)
def load_session():
    """Load the rolling session summary."""
    if not SESSION_FILE.exists():
        return {
            "total_episodes": 0,
            "total_steps": 0,
            "cascade_count": 0,
            "anaphylaxis_count": 0,
        }
    return json.loads(SESSION_FILE.read_text(encoding="utf-8"))


def latest():
    """Return the most recent step record, or None."""
    s = load_stream()
    return s[-1] if s else None


def prev():
    """Return the second-most-recent step record, or None."""
    s = load_stream()
    return s[-2] if len(s) >= 2 else None


# ── Section 3: Session state ────────────────────────────────────────
for k, v in [("auto_refresh", True), ("pause", False)]:
    if k not in st.session_state:
        st.session_state[k] = v


# ── Section 4: 3-column layout ─────────────────────────────────────
left, center, right = st.columns([1.1, 2.8, 1.1])


# ── Section 5: Placeholder stubs ───────────────────────────────────
with left:
    st.markdown("## ☁ Cloud Arena Monitor")
    st.caption("Real-time GRPO training view")
    st.divider()

    # ── Phase map ────────────────────────────────────
    st.markdown("**Phase map**")
    state = latest()
    cur_phase = state["phase"] if state else 0

    PHASE_NAMES = ["0: Baseline", "1: Fog+Sec", "2: Events", "3: Chaos", "4: High-load", "5: Final"]
    for i, name in enumerate(PHASE_NAMES):
        cost_t = WIN_COST_THR[i]
        sec_t  = WIN_SEC_THR[i]
        is_cur = (i == cur_phase)
        border = "border: 1.5px solid #378ADD;" if is_cur else "border: 0.5px solid #ddd;"
        bg     = "background:#E6F1FB;" if is_cur else ""
        st.markdown(
            f'<div style="padding:4px 8px;margin:2px 0;border-radius:6px;{border}{bg}">'
            f'<b style="font-size:13px;">Phase {name}</b>'
            f'<div style="font-size:11px;color:#666;">'
            f'cost &lt; {cost_t:.0%}  |  sec &gt; {sec_t:.0%}'
            f'</div></div>',
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Env state bars ────────────────────────────────
    st.markdown("**Environment state**")
    if state:
        m = state["metrics"]
        pairs = [
            ("Cost ratio",    m["cost_ratio"],                     WIN_COST_THR[cur_phase]),
            ("Security",      m["security_score"],                 WIN_SEC_THR[cur_phase]),
            ("Immune activ.", state["immune"]["activated"],         0.5),
            ("Cascade sev.",  state["immune"]["cascade_severity"],  0.6),
        ]
        for label, val, threshold in pairs:
            if label == "Cost ratio":
                color = "#E24B4A" if val > threshold else "#639922"
            else:
                color = "#639922" if val >= threshold else "#BA7517"
            st.markdown(
                f'<span style="font-size:12px;color:{color};font-weight:600;">{label}</span>',
                unsafe_allow_html=True,
            )
            st.progress(min(float(val), 1.0))
    else:
        st.info("Waiting for training data...")

    st.divider()

    # ── Training pipeline ─────────────────────────────
    st.markdown("**Training pipeline**")
    sess = load_session()
    stages = [
        ("Warmup (>50 ep)",    sess["total_episodes"] > 50),
        ("Phase 2 reached",    cur_phase >= 2),
        ("Phase 3 active",     cur_phase == 3),
        ("Cascade < 10 total", sess["cascade_count"] < 10),
        ("No anaphylaxis",     sess["anaphylaxis_count"] == 0),
    ]
    for label, done in stages:
        icon  = "✅" if done else "○"
        color = "#27500A" if done else "#888"
        st.markdown(
            f'<span style="color:{color};font-size:13px;">{icon} {label}</span>',
            unsafe_allow_html=True,
        )

with center:
    st.markdown("**Cloud infrastructure network**")
    state = latest()

    if state and state.get("resources"):
        resources = state["resources"]
        n = len(resources)
        cols_per_row = 3

        x_pos, y_pos, colors, sizes, labels = [], [], [], [], []
        for i, r in enumerate(resources):
            x_pos.append(i % cols_per_row)
            y_pos.append(-(i // cols_per_row))

            if r["is_deleted"]:
                colors.append("#888")
            elif r["health"] < 0.3:
                colors.append("#E24B4A")
            elif r["vulnerability"]:
                colors.append("#EF9F27")
            elif r["encryption"]:
                colors.append("#1D9E75")
            else:
                colors.append("#378ADD")

            sizes.append(20 + r["criticality"] * 25)
            tip = (
                f"{r['id']} | {r['category']}<br>"
                f"health: {r['health']:.2f} | risk: {r['risk_score']:.2f}<br>"
                f"cost: ${r['cost_rate']:.2f}/hr | epi: {r['epigenetic_load']:.2f}"
            )
            labels.append(tip)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x_pos, y=y_pos,
            mode="markers+text",
            marker=dict(size=sizes, color=colors, line=dict(width=1.5, color="white")),
            text=[r["id"] for r in resources],
            textposition="bottom center",
            textfont=dict(size=9, color="white"),
            hovertext=labels, hoverinfo="text",
        ))

        # Highlight last-acted resource
        act_id = state["action"]["resource_id"]
        for i, r in enumerate(resources):
            if r["id"] == act_id:
                fig.add_trace(go.Scatter(
                    x=[x_pos[i]], y=[y_pos[i]], mode="markers",
                    marker=dict(
                        size=sizes[i] + 18,
                        color="rgba(55,138,221,0.25)",
                        line=dict(width=2, color="#378ADD"),
                    ),
                    hoverinfo="skip", showlegend=False,
                ))
                break

        fig.update_layout(
            showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            height=360, margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Action status strip
        a = state["action"]
        veto_badge = "🚫 VETOED" if a["vetoed"] else "✅ Executing"
        st.markdown(
            f"Step **{state['episode_step']}** — action `{a['type']}` on `{a['resource_id']}` — {veto_badge}  "
            f"| phase **{state['phase']}**  | cascades **{state['metrics']['cascade_count']}**"
        )

        # Legend
        st.markdown(
            '<span style="font-size:12px;">'
            "🟦 healthy+encrypted   🟩 healthy   🟧 vulnerable   🔴 failing   ⬛ deleted"
            "</span>",
            unsafe_allow_html=True,
        )
    else:
        st.info("⏳ Waiting for training data — run training or `python generate_demo_data.py`")

    st.divider()
    tab_log, tab_rew, tab_raw = st.tabs(["Agent log", "Reward breakdown", "Raw JSON"])

    stream = load_stream()

    with tab_log:
        if stream:
            recent = stream[-12:]
            lines = []
            for s in recent:
                a = s["action"]
                r = s["rewards"]
                total = sum(r.values())
                rc = "#27500A" if total > 0 else "#791F1F"
                flags = ""
                if s["immune"]["cascade_active"]:
                    flags += " ⚠ cascade"
                if s["immune"]["anaphylaxis_active"]:
                    flags += " 🚨 anaphylaxis"
                if a["vetoed"]:
                    flags += " 🚫 vetoed"
                lines.append(
                    f'<div style="font-family:monospace;font-size:12px;padding:2px 0;">'
                    f'step {s["episode_step"]:>3} '
                    f'{a["type"]:<12} '
                    f'→ {a["resource_id"]} '
                    f'<span style="color:{rc};">{total:+.3f}</span>'
                    f'<span style="color:#BA7517;">{flags}</span>'
                    f'</div>'
                )
            st.markdown(
                '<div style="background:#0E1117;padding:10px;border-radius:8px;'
                'max-height:320px;overflow-y:auto;">'
                + "".join(lines)
                + '</div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("No log data yet.")

    with tab_rew:
        state = latest()
        if state:
            rewards = state["rewards"]
            COLORS = {"safety": "#1D9E75", "env": "#378ADD", "terminal": "#D85A30"}
            for key, color in COLORS.items():
                val = rewards.get(key, 0.0)
                bar = min(abs(val), 2.0) / 2.0
                sign = "+" if val >= 0 else ""
                st.markdown(
                    f'<div style="display:flex;align-items:center;margin:4px 0;">'
                    f'<span style="width:70px;font-size:13px;font-weight:600;">{key}</span>'
                    f'<span style="font-size:13px;width:60px;text-align:right;">{sign}{val:.3f}</span>'
                    f'<div style="flex:1;margin-left:8px;background:#333;border-radius:4px;height:14px;">'
                    f'<div style="width:{bar*100:.1f}%;background:{color};height:100%;border-radius:4px;"></div>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )
            total = sum(rewards.values())
            tc = "#27500A" if total >= 0 else "#791F1F"
            st.markdown(
                f'**Total reward:** <span style="color:{tc};">{total:+.3f}</span>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("No reward data yet.")

    with tab_raw:
        state = latest()
        if state:
            st.json(state)
        else:
            st.caption("No data yet.")

with right:
    state   = latest()
    session = load_session()
    stream  = load_stream()

    # ── Status + controls ──────────────────────────
    status = "● Live" if st.session_state.auto_refresh else "⏸ Paused"
    sc = "#27500A" if st.session_state.auto_refresh else "#854F0B"
    st.markdown(
        f'<span style="color:{sc};font-weight:700;font-size:14px;">{status}</span>',
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button(
            "Pause" if st.session_state.auto_refresh else "Resume",
            use_container_width=True,
        ):
            st.session_state.auto_refresh = not st.session_state.auto_refresh
            st.rerun()
    with c2:
        if st.button("Clear", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    st.divider()

    # ── Step reward ────────────────────────────────
    st.markdown("**Step reward**")
    if state:
        r = state["rewards"]
        total = sum(r.values())
        tc = "#27500A" if total >= 0 else "#791F1F"
        st.markdown(
            f'<div style="text-align:center;font-size:28px;font-weight:700;color:{tc};">'
            f'{total:+.3f}</div>',
            unsafe_allow_html=True,
        )
        for k, v in r.items():
            c = "#27500A" if v >= 0 else "#791F1F"
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;font-size:12px;">'
                f'<span>{k}</span>'
                f'<span style="color:{c};">{v:+.3f}</span></div>',
                unsafe_allow_html=True,
            )
    st.divider()

    # ── Reward history ─────────────────────────────
    st.markdown("**Last 5 steps**")
    if stream:
        for s in stream[-5:]:
            total = sum(s["rewards"].values())
            c = "#27500A" if total >= 0 else "#791F1F"
            flags = "⚠" if s["immune"]["cascade_active"] else ("★" if total > 0.5 else "")
            st.markdown(
                f'<div style="font-size:12px;font-family:monospace;padding:1px 0;">'
                f'#{s["episode_step"]} '
                f'{s["action"]["type"]} '
                f'<span style="color:{c};">{total:+.2f}</span> {flags}</div>',
                unsafe_allow_html=True,
            )
    st.divider()

    # ── Achievements ───────────────────────────────
    st.markdown("**Achievements**")
    cur_phase = state["phase"] if state else 0
    achv = [
        ("First episode",     session["total_episodes"] >= 1),
        ("100 episodes",      session["total_episodes"] >= 100),
        ("Phase 3 reached",   cur_phase >= 3),
        ("Zero cascades",     session["cascade_count"] == 0),
        ("Security 0.7+",     state["metrics"]["security_score"] >= 0.7 if state else False),
        ("Cost under target", state["metrics"]["cost_ratio"] < WIN_COST_THR[cur_phase] if state else False),
        ("No anaphylaxis",    session["anaphylaxis_count"] == 0),
    ]
    for label, unlocked in achv:
        icon  = "🏅" if unlocked else "○"
        color = "#633806" if unlocked else "#888"
        st.markdown(
            f'<span style="color:{color};font-size:13px;">{icon} {label}</span>',
            unsafe_allow_html=True,
        )
    st.divider()

    # ── Active violations ──────────────────────────
    st.markdown("**Active violations**")
    viols = []
    if state:
        im = state["immune"]
        if im["anaphylaxis_active"]:
            viols.append(f"🚨 Anaphylaxis ({im['anaphylaxis_countdown']} steps)")
        if im["cascade_active"]:
            viols.append(f"⚠ Cascade — severity {im['cascade_severity']:.2f}")
        failed = [r for r in state["resources"] if r["health"] < 0.3]
        if failed:
            viols.append(f"💀 {len(failed)} resource(s) failing")
        if state["metrics"]["cost_ratio"] > WIN_COST_THR[state["phase"]]:
            viols.append("💰 Cost above phase target")
        vuln = [r for r in state["resources"] if r["vulnerability"]]
        if vuln:
            viols.append(f"🔓 {len(vuln)} unpatched vulnerability")
    if viols:
        for v in viols:
            st.markdown(
                f'<span style="color:#791F1F;font-size:13px;">{v}</span>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            '<span style="color:#27500A;font-size:13px;">No active violations</span>',
            unsafe_allow_html=True,
        )


# ── Section 6: Auto-refresh ────────────────────────────────────────
if st.session_state.auto_refresh and not st.session_state.pause:
    time.sleep(2)
    st.rerun()
