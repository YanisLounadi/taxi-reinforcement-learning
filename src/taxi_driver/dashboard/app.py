"""Taxi-driver benchmark dashboard — history landing page.

Run with:
    streamlit run src/taxi_driver/dashboard/app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from taxi_driver.dashboard import data as D
from taxi_driver.dashboard.charts import sparkline

st.set_page_config(
    page_title="Taxi-driver benchmarks",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)


def _header() -> None:
    base = D.output_dir()
    runs = D.load_index(base)
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.title("Taxi-driver · benchmark history")
        st.caption(f"Output directory: `{base}`")
    with col2:
        st.metric("Total runs", len(runs))
    with col3:
        latest = runs[0]["started_at"] if runs else "—"
        st.metric("Latest run", latest or "—")


def _sparklines(runs: list[dict]) -> None:
    if len(runs) < 2:
        return
    st.subheader("Trend across runs")
    all_agents: list[str] = []
    for r in runs:
        for a in r.get("agents", []):
            if a not in all_agents:
                all_agents.append(a)
    cols = st.columns(max(1, len(all_agents)))
    chronological = list(reversed(runs))  # oldest → newest
    for col, agent in zip(cols, all_agents, strict=False):
        vals = [
            r.get("headline", {}).get(agent, {}).get("mean_reward")
            for r in chronological
            if r.get("headline", {}).get(agent) is not None
        ]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        col.caption(f"{agent} · mean reward")
        col.plotly_chart(
            sparkline(vals, D.AGENT_COLORS.get(agent, "#555")),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        col.caption(f"latest: **{vals[-1]:.1f}**")


def _runs_table(runs: list[dict]) -> None:
    st.subheader("Runs")
    if not runs:
        st.info(
            "No runs found. Start one from the **Launch** page or run "
            "`python -m taxi_driver.benchmark` from the shell."
        )
        return

    rows = D.headline_table(runs)
    df = pd.DataFrame(rows)
    # Format numerics
    reward_cols = [c for c in df.columns if c.endswith("_reward")]
    success_cols = [c for c in df.columns if c.endswith("_success")]
    column_config = {
        "run_id": st.column_config.TextColumn("Run ID", width="medium"),
        "started_at": st.column_config.TextColumn("Started", width="small"),
        "duration_s": st.column_config.NumberColumn("Duration (s)", format="%.1f"),
        "n_seeds": st.column_config.NumberColumn("Seeds", format="%d"),
        "train_episodes": st.column_config.NumberColumn("Train ep.", format="%d"),
        "git_sha": st.column_config.TextColumn("Git", width="small"),
        "agents": st.column_config.TextColumn("Agents", width="medium"),
    }
    for c in reward_cols:
        column_config[c] = st.column_config.NumberColumn(c, format="%.1f")
    for c in success_cols:
        column_config[c] = st.column_config.NumberColumn(c, format="%.2f")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config=column_config,
    )

    selected = st.selectbox(
        "Open a run in detail",
        options=[r["run_id"] for r in runs],
        index=0,
        key="history_select",
    )
    col_a, col_b = st.columns([1, 1])
    with col_a:
        if st.button("View run detail", type="primary"):
            st.query_params["run_id"] = selected
            st.switch_page("pages/1_Run_detail.py")
    with col_b:
        if st.button("Compare runs →"):
            st.switch_page("pages/2_Compare.py")


def main() -> None:
    _header()
    with st.sidebar:
        st.markdown("### Navigation")
        if st.button("Refresh", use_container_width=True):
            st.rerun()
        auto = st.toggle("Auto-refresh (10 s)", value=False)
        if auto:
            st.markdown(
                "<meta http-equiv='refresh' content='10'>",
                unsafe_allow_html=True,
            )
    st.markdown("---")
    runs = D.load_index()
    _sparklines(runs)
    _runs_table(runs)


if __name__ == "__main__":
    main()
else:
    main()
