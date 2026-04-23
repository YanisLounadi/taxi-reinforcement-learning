"""Compare N benchmark runs for a single agent.

Mental model: you're tuning one algorithm and want to see how a change in
hyperparameters / code / seeds affected its behaviour across runs. Pivot
the UI around the agent first, then pick which runs to overlay.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from taxi_driver.dashboard import data as D
from taxi_driver.dashboard.charts import (
    overlay_convergence_chart,
    runs_kpi_chart,
)

st.set_page_config(page_title="Compare runs · taxi-driver", layout="wide")
st.title("Compare runs — by agent")

runs = D.load_index()
if not runs:
    st.info("No runs available.")
    st.stop()

# ── Pick agent first ────────────────────────────────────────────────────────
all_agents: list[str] = []
for r in runs:
    for a in r.get("agents", []):
        if a not in all_agents:
            all_agents.append(a)
if not all_agents:
    st.info("No agents found in any run.")
    st.stop()

selected_agent = st.selectbox(
    "Agent",
    options=all_agents,
    help="Pick the algorithm you want to study across runs.",
)

# ── Filter eligible runs ────────────────────────────────────────────────────
eligible = [r for r in runs if selected_agent in r.get("agents", [])]
eligible_ids = [r["run_id"] for r in eligible]
if len(eligible_ids) < 2:
    st.info(
        f"Only {len(eligible_ids)} run(s) contain `{selected_agent}` — need at "
        "least 2 to compare."
    )
    st.stop()

selected = st.multiselect(
    "Runs to compare",
    options=eligible_ids,
    default=eligible_ids[: min(3, len(eligible_ids))],
    help="Only runs that contain the selected agent are listed.",
)
if len(selected) < 2:
    st.info("Pick at least two runs.")
    st.stop()

manifests = {rid: D.load_manifest(rid) for rid in selected}
results_by_run = {rid: D.load_results(rid) for rid in selected}
timeseries_by_run = {rid: D.load_timeseries(rid) for rid in selected}

# ── Convergence overlay ─────────────────────────────────────────────────────
st.markdown(f"### Convergence — {selected_agent}")
smoothing = st.slider("Smoothing window", 1, 200, 50, step=5)
series: list[tuple[str, str, list[list[float]]]] = []
missing_ts: list[str] = []
for rid in selected:
    ts = timeseries_by_run[rid]
    m = manifests[rid]
    if m is None:
        continue
    if ts is None:
        missing_ts.append(rid)
        continue
    if selected_agent not in ts:
        continue
    seeds = D.seeds_of(m)
    runs_list = [ts[selected_agent][str(s)]["episode_rewards"] for s in seeds]
    series.append((rid, selected_agent, runs_list))
if missing_ts:
    st.warning(
        "No timeseries.json for: "
        + ", ".join(missing_ts)
        + " — those runs are skipped from the overlay."
    )
if series:
    st.plotly_chart(
        overlay_convergence_chart(series, smoothing=smoothing),
        use_container_width=True,
    )

# ── KPI comparison ──────────────────────────────────────────────────────────
st.markdown(f"### KPIs — {selected_agent}")
reward: dict[str, tuple[float, float]] = {}
success: dict[str, tuple[float, float]] = {}
train_time: dict[str, tuple[float, float]] = {}
steps: dict[str, tuple[float, float]] = {}
for rid in selected:
    res = results_by_run[rid]
    if res is None or selected_agent not in res.get("summary", {}):
        continue
    s = res["summary"][selected_agent]
    reward[rid] = (s["mean_reward"]["mean"], s["mean_reward"]["std"])
    success[rid] = (s["success_rate"]["mean"], s["success_rate"]["std"])
    train_time[rid] = (s["training_time"]["mean"], s["training_time"]["std"])
    steps[rid] = (s["mean_steps"]["mean"], s["mean_steps"]["std"])

c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(
        runs_kpi_chart(reward, title="Mean reward", yaxis_title="Reward"),
        use_container_width=True,
    )
with c2:
    st.plotly_chart(
        runs_kpi_chart(
            success,
            title="Success rate",
            yaxis_title="%",
            as_percent=True,
        ),
        use_container_width=True,
    )
c3, c4 = st.columns(2)
with c3:
    st.plotly_chart(
        runs_kpi_chart(steps, title="Mean steps", yaxis_title="Steps"),
        use_container_width=True,
    )
with c4:
    st.plotly_chart(
        runs_kpi_chart(train_time, title="Training time", yaxis_title="Seconds"),
        use_container_width=True,
    )

# ── Manifest diff (focused on this agent) ───────────────────────────────────
st.markdown("### Manifest diff")
st.caption(
    f"Keys whose value differs across the selected runs. Hyperparams are "
    f"filtered to `{selected_agent}` only; general meta (seeds, episodes, "
    f"git) is always shown when it differs."
)
full_diff = D.manifest_diff([m for m in manifests.values() if m])
scoped_diff = {
    k: v
    for k, v in full_diff.items()
    if not k.startswith("hp.") or k.startswith(f"hp.{selected_agent}.")
}
if not scoped_diff:
    st.success(
        f"Configurations are identical for `{selected_agent}` across all selected runs."
    )
else:
    rows = []
    for key, values in scoped_diff.items():
        row = {"key": key}
        for i, rid in enumerate(selected):
            row[rid] = values[i] if i < len(values) else None
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
