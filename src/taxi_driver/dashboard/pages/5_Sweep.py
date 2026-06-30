"""Explore hyperparameter-sweep runs: KPI vs parameter value, per config."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from taxi_driver.dashboard import data as D
from taxi_driver.dashboard.charts import sweep_convergence_chart, sweep_kpi_chart

st.set_page_config(page_title="Sweep · taxi-driver", layout="wide")
st.title("Hyperparameter sweeps")

runs = [r for r in D.load_index() if r.get("type") == "sweep"]
if not runs:
    st.info(
        "No sweep runs yet. Launch one with e.g.\n\n"
        "```bash\n"
        "uv run taxi-driver sweep --agent qlearning --param alpha=0.05,0.1,0.3,0.5\n"
        "```"
    )
    st.stop()

run_ids = [r["run_id"] for r in runs]
default_id = st.query_params.get("run_id")
if default_id not in run_ids:
    default_id = run_ids[0]
selected = st.sidebar.selectbox("Sweep run", run_ids, index=run_ids.index(default_id))
st.query_params["run_id"] = selected

sweep = D.load_sweep(selected)
if sweep is None:
    st.error(f"Missing sweep.json for run {selected}.")
    st.stop()

agent = sweep["agent"]
params = sweep["params"]
configs = sweep["configs"]

st.markdown(
    f"**Agent**: `{agent}` · **Grid**: "
    + " × ".join(f"`{k}` ∈ {v}" for k, v in params.items())
    + f" · **Seeds**: {sweep['seeds']} · **Train episodes**: "
    f"{sweep['train_episodes']} · **Eval**: {sweep['eval_mode']}"
)

# ── Config table ────────────────────────────────────────────────────────────
st.markdown("### Configs (mean ± CI95 across seeds)")
rows = []
for c in configs:
    s = c["summary"]
    rows.append(
        {
            "config": c["label"],
            "mean_reward": f"{s['mean_reward']['mean']:.2f} ± "
            f"{s['mean_reward']['ci95']:.2f}",
            "success_rate": f"{s['success_rate']['mean'] * 100:.1f}% ± "
            f"{s['success_rate']['ci95'] * 100:.1f}",
            "mean_steps": f"{s['mean_steps']['mean']:.1f} ± "
            f"{s['mean_steps']['ci95']:.1f}",
            "train_time_s": f"{s['training_time']['mean']:.1f}",
        }
    )
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

best = max(configs, key=lambda c: c["summary"]["mean_reward"]["mean"])
st.success(f"Best config by mean reward: **{best['label']}**")

# ── KPI vs parameter (single-parameter sweeps) ─────────────────────────────
if len(params) == 1:
    param_name = next(iter(params))
    values = params[param_name]
    st.markdown(f"### KPIs vs `{param_name}`")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.plotly_chart(
            sweep_kpi_chart(
                values,
                [c["summary"]["mean_reward"] for c in configs],
                param_name=param_name,
                kpi_label="Mean reward",
            ),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            sweep_kpi_chart(
                values,
                [c["summary"]["success_rate"] for c in configs],
                param_name=param_name,
                kpi_label="Success rate (%)",
                as_percent=True,
            ),
            use_container_width=True,
        )
    with c3:
        st.plotly_chart(
            sweep_kpi_chart(
                values,
                [c["summary"]["mean_steps"] for c in configs],
                param_name=param_name,
                kpi_label="Mean steps",
            ),
            use_container_width=True,
        )
else:
    st.caption(
        "Multi-parameter grid: KPI-vs-value charts are shown for "
        "single-parameter sweeps; use the table above to compare configs."
    )

# ── Convergence overlay ─────────────────────────────────────────────────────
timeseries = D.load_timeseries(selected)
if timeseries:
    st.markdown("### Convergence by config")
    smoothing = st.slider(
        "Smoothing window (episodes)", min_value=1, max_value=200, value=50, step=5
    )
    convergence = {label: list(seeds.values()) for label, seeds in timeseries.items()}
    st.plotly_chart(
        sweep_convergence_chart(convergence, smoothing=smoothing),
        use_container_width=True,
    )

with st.expander("Raw sweep.json (summaries only)"):
    slim = {
        **{k: v for k, v in sweep.items() if k != "configs"},
        "configs": [{"label": c["label"], "summary": c["summary"]} for c in configs],
    }
    st.code(json.dumps(slim, indent=2), language="json")
