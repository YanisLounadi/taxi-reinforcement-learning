"""Deep-dive view of a single benchmark run."""

from __future__ import annotations

import json
import time

import pandas as pd
import streamlit as st

from taxi_driver.dashboard import data as D
from taxi_driver.dashboard.charts import (
    convergence_chart,
    epsilon_chart,
    kpi_bar_chart,
    loss_chart,
)
from taxi_driver.dashboard.play import (
    ACTION_NAMES,
    parse_model_filename,
    play_episode,
)

st.set_page_config(page_title="Run detail · taxi-driver", layout="wide")

runs = D.load_index()
if not runs:
    st.warning("No runs available.")
    st.stop()

run_ids = [r["run_id"] for r in runs]
default_id = st.query_params.get("run_id")
if default_id not in run_ids:
    default_id = run_ids[0]

selected = st.sidebar.selectbox(
    "Run",
    options=run_ids,
    index=run_ids.index(default_id),
)
st.query_params["run_id"] = selected

manifest = D.load_manifest(selected)
results = D.load_results(selected)
timeseries = D.load_timeseries(selected)
if manifest is None or results is None:
    st.error(f"Missing manifest.json or results.json for run {selected}.")
    st.stop()

agents = D.available_agents(manifest)
seeds = D.seeds_of(manifest)

# ── Header ──────────────────────────────────────────────────────────────────
st.title(selected)
meta_col, hp_col = st.columns([1, 1])
with meta_col:
    st.markdown("#### Meta")
    st.markdown(
        f"**Started**: {manifest.get('started_at')}  \n"
        f"**Duration**: {manifest.get('duration_s', 0):.1f} s  \n"
        f"**Python**: {manifest.get('python')}  \n"
        f"**Platform**: {manifest.get('platform')}  \n"
        f"**Git**: `{(manifest.get('git') or {}).get('short_sha') or '—'}`"
        f" ({(manifest.get('git') or {}).get('branch') or '—'})"
        f"{' · dirty' if (manifest.get('git') or {}).get('dirty') else ''}  \n"
        f"**Agents**: {', '.join(agents)}  \n"
        f"**Seeds**: {', '.join(str(s) for s in seeds)}  \n"
        f"**Train episodes**: {manifest.get('train_episodes')}  \n"
        f"**Test episodes**: {manifest.get('test_episodes')}"
    )
with hp_col:
    st.markdown("#### Effective hyperparameters")
    hp_used = manifest.get("hyperparams_used") or {}
    if not hp_used:
        st.caption("—")
    for agent, hps in hp_used.items():
        if not hps:
            continue
        st.markdown(f"**{agent}**")
        st.dataframe(
            pd.DataFrame([(k, v) for k, v in hps.items()], columns=["key", "value"]),
            hide_index=True,
            use_container_width=True,
        )

st.markdown("---")

# ── KPIs ────────────────────────────────────────────────────────────────────
st.markdown("### Headline KPIs")
headline = manifest.get("headline", {})
cols = st.columns(max(1, len(agents)))
for col, agent in zip(cols, agents, strict=False):
    h = headline.get(agent, {})
    col.metric(
        agent,
        f"{h.get('mean_reward', 0):.1f}",
        help="Mean test reward across seeds",
    )
    col.caption(
        f"Success: **{(h.get('success_rate') or 0) * 100:.1f}%**  \n"
        f"Train time: **{h.get('training_time') or 0:.1f}s**"
    )

# ── Plots ───────────────────────────────────────────────────────────────────
per_seed = results["per_seed"]

if timeseries is None:
    st.warning(
        "No timeseries.json for this run — convergence, epsilon and loss "
        "plots are only available for runs produced after this artifact was "
        "introduced. Re-run the benchmark to regenerate."
    )
else:
    st.markdown("### Convergence")
    convergence = {
        a: [timeseries[a][str(s)]["episode_rewards"] for s in seeds] for a in agents
    }
    smoothing = st.slider(
        "Smoothing window (episodes)", min_value=1, max_value=200, value=50, step=5
    )
    st.plotly_chart(
        convergence_chart(convergence, smoothing=smoothing),
        use_container_width=True,
    )

    # Epsilon & loss (only for learning agents)
    eps_data = {
        a: [timeseries[a][str(s)].get("episode_epsilons") or [] for s in seeds]
        for a in agents
    }
    if any(any(r for r in runs_) for runs_ in eps_data.values()):
        st.plotly_chart(epsilon_chart(eps_data), use_container_width=True)

    loss_data = {
        a: [timeseries[a][str(s)].get("episode_losses") or [] for s in seeds]
        for a in agents
    }
    if any(any(r for r in runs_) for runs_ in loss_data.values()):
        st.plotly_chart(loss_chart(loss_data), use_container_width=True)

# ── KPI bars ────────────────────────────────────────────────────────────────
st.markdown("### KPI summary")
summary = {
    a: {
        "mean_reward": (
            results["summary"][a]["mean_reward"]["mean"],
            results["summary"][a]["mean_reward"]["std"],
        ),
        "mean_steps": (
            results["summary"][a]["mean_steps"]["mean"],
            results["summary"][a]["mean_steps"]["std"],
        ),
        "success_rate": (
            results["summary"][a]["success_rate"]["mean"],
            results["summary"][a]["success_rate"]["std"],
        ),
        "training_time": (
            results["summary"][a]["training_time"]["mean"],
            results["summary"][a]["training_time"]["std"],
        ),
    }
    for a in agents
}
c1, c2, c3 = st.columns(3)
with c1:
    st.plotly_chart(
        kpi_bar_chart(
            summary, "mean_reward", title="Mean reward", yaxis_title="Reward"
        ),
        use_container_width=True,
    )
with c2:
    st.plotly_chart(
        kpi_bar_chart(
            summary,
            "success_rate",
            title="Success rate",
            yaxis_title="%",
            as_percent=True,
        ),
        use_container_width=True,
    )
with c3:
    st.plotly_chart(
        kpi_bar_chart(
            summary,
            "training_time",
            title="Training time",
            yaxis_title="Seconds",
        ),
        use_container_width=True,
    )

# ── Sample efficiency ───────────────────────────────────────────────────────
if timeseries is not None:
    st.markdown("### Sample efficiency")
    eff_rows = []
    for agent in agents:
        seed_eps: list[int] = []
        for s in seeds:
            rewards = timeseries[agent][str(s)]["episode_rewards"]
            ep = D.sample_efficiency(rewards)
            if ep is not None:
                seed_eps.append(ep)
        if seed_eps:
            eff_rows.append(
                {
                    "agent": agent,
                    "episodes_to_95%_final": round(sum(seed_eps) / len(seed_eps)),
                    "n_seeds_converged": len(seed_eps),
                    "n_seeds_total": len(seeds),
                }
            )
        else:
            eff_rows.append(
                {
                    "agent": agent,
                    "episodes_to_95%_final": None,
                    "n_seeds_converged": 0,
                    "n_seeds_total": len(seeds),
                }
            )
    st.dataframe(pd.DataFrame(eff_rows), hide_index=True, use_container_width=True)
    st.caption(
        "Rolling mean reaching 95% of the last-decile mean. Non-learning agents "
        "(random) typically don't reach the threshold."
    )

# ── Per-seed table ──────────────────────────────────────────────────────────
with st.expander("Per-seed breakdown"):
    rows = []
    for agent in agents:
        for s in seeds:
            test = per_seed[agent][str(s)]["test"]
            train = per_seed[agent][str(s)]["train"]
            rows.append(
                {
                    "agent": agent,
                    "seed": s,
                    "test_reward": test["mean_reward"],
                    "test_steps": test["mean_steps"],
                    "test_success": test["success_rate"],
                    "train_time": train["training_time"],
                }
            )
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button(
        "Download CSV",
        df.to_csv(index=False).encode("utf-8"),
        file_name=f"{selected}_per_seed.csv",
        mime="text/csv",
    )

# ── Play live ───────────────────────────────────────────────────────────────
st.markdown("### Play live")
models_dir = D.output_dir() / "runs" / selected / "models"
model_files = sorted(models_dir.glob("*.npz")) if models_dir.exists() else []

if not model_files:
    st.info("No saved models found for this run.")
else:
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        model_stem = st.selectbox(
            "Model",
            options=[f.stem for f in model_files],
            help="Loads a trained agent from this run to play one episode.",
        )
    with c2:
        play_seed = st.number_input(
            "Episode seed",
            value=2026,
            step=1,
            help="Seeds the env reset and action sampling.",
        )
    with c3:
        max_steps = st.number_input(
            "Max steps", value=200, min_value=10, max_value=500, step=10
        )
    with c4:
        delay_ms = st.number_input(
            "Frame delay (ms)", value=300, min_value=0, max_value=2000, step=50
        )

    parsed = parse_model_filename(model_stem)
    if parsed is None:
        st.warning(f"Cannot parse agent from filename: {model_stem}")
    elif st.button("Play one episode", type="primary"):
        agent_name, _ = parsed
        model_path = models_dir / f"{model_stem}.npz"

        frame_box = st.empty()
        info_box = st.empty()
        final: dict | None = None
        for rec in play_episode(agent_name, model_path, int(play_seed), int(max_steps)):
            frame_box.code(rec["frame"] or "(no frame)")
            info_box.markdown(
                f"**Step {rec['step']}** · "
                f"action = {ACTION_NAMES.get(rec['action'], rec['action'])} · "
                f"reward = {rec['reward']:+.0f} · "
                f"total = {rec['total_reward']:+.0f}"
            )
            final = rec
            if delay_ms:
                time.sleep(delay_ms / 1000.0)

        if final is None:
            st.error("No steps played.")
        elif final["terminated"]:
            st.success(
                f"Delivered in {final['step']} steps · "
                f"total reward {final['total_reward']:+.0f}"
            )
        elif final["truncated"]:
            st.warning(
                f"Truncated at {final['step']} steps · "
                f"total reward {final['total_reward']:+.0f}"
            )
        else:
            st.info(
                f"Stopped at max_steps={final['step']} · "
                f"total reward {final['total_reward']:+.0f}"
            )

with st.expander("Raw manifest.json"):
    st.code(json.dumps(manifest, indent=2), language="json")

with st.expander("Raw results.json (summary only)"):
    st.code(json.dumps(results.get("summary", {}), indent=2), language="json")
