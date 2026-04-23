"""Compare N benchmark runs side-by-side."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from taxi_driver.dashboard import data as D
from taxi_driver.dashboard.charts import (
    grouped_kpi_chart,
    overlay_convergence_chart,
)

st.set_page_config(page_title="Compare runs · taxi-driver", layout="wide")
st.title("Compare runs")

runs = D.load_index()
if len(runs) < 2:
    st.info("Need at least two runs to compare.")
    st.stop()

all_ids = [r["run_id"] for r in runs]
selected = st.multiselect(
    "Select runs to compare",
    options=all_ids,
    default=all_ids[: min(2, len(all_ids))],
)
if len(selected) < 2:
    st.info("Pick at least two runs.")
    st.stop()

manifests = {rid: D.load_manifest(rid) for rid in selected}
results_by_run = {rid: D.load_results(rid) for rid in selected}
timeseries_by_run = {rid: D.load_timeseries(rid) for rid in selected}

# Intersect agents across selected runs
agent_sets = [set(D.available_agents(m)) for m in manifests.values() if m]
common_agents = sorted(set.intersection(*agent_sets)) if agent_sets else []
if not common_agents:
    st.warning("No common agents across selected runs.")
    st.stop()

agents = st.multiselect(
    "Agents to plot (common to all selected runs)",
    options=common_agents,
    default=common_agents,
)
if not agents:
    st.stop()

# ── Convergence overlay ─────────────────────────────────────────────────────
st.markdown("### Convergence overlay")
smoothing = st.slider("Smoothing window", 1, 200, 50, step=5)
series = []
missing_ts: list[str] = []
for rid in selected:
    ts = timeseries_by_run[rid]
    m = manifests[rid]
    if m is None:
        continue
    if ts is None:
        missing_ts.append(rid)
        continue
    seeds = D.seeds_of(m)
    for agent in agents:
        if agent not in ts:
            continue
        runs_list = [ts[agent][str(s)]["episode_rewards"] for s in seeds]
        series.append((rid, agent, runs_list))
if missing_ts:
    st.warning(
        "No timeseries.json for: "
        + ", ".join(missing_ts)
        + " — those runs are skipped from the overlay."
    )
st.plotly_chart(
    overlay_convergence_chart(series, smoothing=smoothing),
    use_container_width=True,
)

# ── KPI grouped bars ────────────────────────────────────────────────────────
st.markdown("### KPI side-by-side")
per_run_summary: dict[str, dict[str, dict[str, tuple[float, float]]]] = {}
for rid in selected:
    res = results_by_run[rid]
    if res is None:
        continue
    per_run_summary[rid] = {}
    for agent in agents:
        if agent not in res["summary"]:
            continue
        per_run_summary[rid][agent] = {
            "mean_reward": (
                res["summary"][agent]["mean_reward"]["mean"],
                res["summary"][agent]["mean_reward"]["std"],
            ),
            "success_rate": (
                res["summary"][agent]["success_rate"]["mean"],
                res["summary"][agent]["success_rate"]["std"],
            ),
            "training_time": (
                res["summary"][agent]["training_time"]["mean"],
                res["summary"][agent]["training_time"]["std"],
            ),
        }

c1, c2, c3 = st.columns(3)
with c1:
    st.plotly_chart(
        grouped_kpi_chart(
            per_run_summary,
            "mean_reward",
            title="Mean reward",
            yaxis_title="Reward",
        ),
        use_container_width=True,
    )
with c2:
    st.plotly_chart(
        grouped_kpi_chart(
            per_run_summary,
            "success_rate",
            title="Success rate",
            yaxis_title="%",
            as_percent=True,
        ),
        use_container_width=True,
    )
with c3:
    st.plotly_chart(
        grouped_kpi_chart(
            per_run_summary,
            "training_time",
            title="Training time",
            yaxis_title="Seconds",
        ),
        use_container_width=True,
    )

# ── Manifest diff ───────────────────────────────────────────────────────────
st.markdown("### Manifest diff")
st.caption(
    "Only keys whose value differs across the selected runs are shown. "
    "Helps pinpoint what changed between experiments."
)
diff = D.manifest_diff([m for m in manifests.values() if m])
if not diff:
    st.success("Configurations are identical across all selected runs.")
else:
    rows = []
    for key, values in diff.items():
        row = {"key": key}
        for i, rid in enumerate(selected):
            row[rid] = values[i] if i < len(values) else None
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
