"""Swimmer (bonus) — watch a deep-RL agent learn to swim.

Reads runs written by ``swimmer-driver`` under ``swimmer_output/`` (override with
``SWIMMER_OUTPUT_DIR``). The headline feature is the checkpoint video player:
scrub from the untrained, flailing policy to the trained stroke, side by side
with the learning curve. This page only reads files, so it needs no swimmer deps.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Swimmer · taxi-driver", layout="wide")

DEFAULT_OUTPUT_DIR = Path("swimmer_output")
AGENT_COLORS = {"swimmer-dqn": "#8e44ad", "swimmer-td3": "#16a085"}


def output_dir() -> Path:
    return Path(os.environ.get("SWIMMER_OUTPUT_DIR", str(DEFAULT_OUTPUT_DIR)))


def load_runs(base: Path) -> list[dict]:
    """Scan runs/*/manifest.json, newest first."""
    runs_dir = base / "runs"
    if not runs_dir.exists():
        return []
    out: list[dict] = []
    for d in sorted(runs_dir.iterdir(), reverse=True):
        manifest = d / "manifest.json"
        if not manifest.is_dir() and manifest.exists():
            try:
                m = json.loads(manifest.read_text())
            except json.JSONDecodeError:
                continue
            m["_dir"] = str(d)
            out.append(m)
    return out


def _smooth(series: list[float], window: int) -> list[float]:
    if window <= 1 or not series:
        return series
    return pd.Series(series).rolling(window, min_periods=1).mean().tolist()


# ── Load ─────────────────────────────────────────────────────────────────────
base = output_dir()
runs = load_runs(base)

st.title("Swimmer — deep RL (bonus)")
st.caption(f"Output directory: `{base}`")

if not runs:
    st.info(
        f"No Swimmer runs found in `{base}`. Generate one with:\n\n"
        "```bash\nuv run swimmer-driver dqn -n 1000 --bins 5\n```"
    )
    st.stop()

labels = [f"{m['run_id']}  ·  {m.get('agent', '?')}" for m in runs]
choice = st.selectbox("Run", range(len(runs)), format_func=lambda i: labels[i])
m = runs[choice]
run_dir = Path(m["_dir"])

# ── Headline ─────────────────────────────────────────────────────────────────
h = m.get("headline", {})
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Agent", m.get("agent", "?"))
c2.metric("Episodes", m.get("episodes", "—"))
c3.metric("Test mean reward", f"{h.get('test_mean_reward', 0):.1f}")
c4.metric("Final checkpoint return", f"{h.get('final_checkpoint_return') or 0:.1f}")
c5.metric("Duration (s)", f"{m.get('duration_s', 0):.0f}")
if m.get("n_bins"):
    n = m["n_bins"]
    st.caption(f"Discretisation: {n} levels/torque → {n**2} actions")

st.markdown("---")

# ── Checkpoint video player (the waw) ───────────────────────────────────────
checkpoints: list[dict] = []
cp_path = run_dir / "checkpoints.json"
if cp_path.exists():
    checkpoints = json.loads(cp_path.read_text())

if checkpoints:
    st.subheader("Watch the agent learn")
    vid_col, prog_col = st.columns(2)
    with vid_col:
        eps = [c["episode"] for c in checkpoints]
        sel = st.select_slider(
            "Training checkpoint (episode)",
            options=eps,
            value=eps[-1],
        )
        cp = next(c for c in checkpoints if c["episode"] == sel)
        video_file = run_dir / cp["video"]
        st.caption(f"Greedy return at episode {sel}: **{cp['return']:.1f}**")
        if video_file.exists():
            st.video(str(video_file))
        else:
            st.warning(f"Missing video: {cp['video']}")
    with prog_col:
        progression = run_dir / "videos" / "progression.mp4"
        st.caption("Full progression montage")
        if progression.exists():
            st.video(str(progression))
        else:
            st.info("No progression montage (run was --no-video).")
    st.markdown("---")

# ── Learning curves ──────────────────────────────────────────────────────────
ts_path = run_dir / "timeseries.json"
if ts_path.exists():
    ts = json.loads(ts_path.read_text())
    color = AGENT_COLORS.get(m.get("agent", ""), "#555")
    st.subheader("Learning curves")
    window = st.slider("Smoothing window (episodes)", 1, 200, 20, step=1)

    rewards = ts.get("episode_rewards", [])
    losses = ts.get("episode_losses", [])
    cp_eps = [c["episode"] for c in checkpoints]
    cp_rets = [c["return"] for c in checkpoints]

    rc, lc = st.columns(2)
    with rc:
        fig = go.Figure()
        x = list(range(1, len(rewards) + 1))
        fig.add_trace(
            go.Scatter(
                x=x,
                y=rewards,
                mode="lines",
                name="reward",
                line=dict(color=color, width=1),
                opacity=0.25,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=_smooth(rewards, window),
                mode="lines",
                name=f"reward (avg {window})",
                line=dict(color=color, width=2.5),
            )
        )
        if cp_eps:
            fig.add_trace(
                go.Scatter(
                    x=cp_eps,
                    y=cp_rets,
                    mode="markers+text",
                    name="checkpoint",
                    text=[f"{r:.0f}" for r in cp_rets],
                    textposition="top center",
                    marker=dict(color="#e74c3c", size=9, symbol="diamond"),
                )
            )
        fig.update_layout(
            title="Episode return",
            xaxis_title="Episode",
            yaxis_title="Return",
            height=400,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)
    with lc:
        fig2 = go.Figure()
        xl = list(range(1, len(losses) + 1))
        fig2.add_trace(
            go.Scatter(
                x=xl,
                y=_smooth(losses, max(window, 5)),
                mode="lines",
                name="loss",
                line=dict(color="#c0392b", width=2),
            )
        )
        fig2.update_layout(
            title="Training loss (smoothed)",
            xaxis_title="Episode",
            yaxis_title="Loss",
            height=400,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig2, use_container_width=True)

# ── Checkpoint table ─────────────────────────────────────────────────────────
if checkpoints:
    st.subheader("Checkpoints")
    df = pd.DataFrame(
        [
            {
                "episode": c["episode"],
                "fraction": c["fraction"],
                "greedy_return": c["return"],
                "video": c["video"],
                "model": c["model"],
            }
            for c in checkpoints
        ]
    )
    st.dataframe(df, hide_index=True, use_container_width=True)
