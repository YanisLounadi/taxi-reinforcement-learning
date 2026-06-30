"""Plotly chart builders for the dashboard.

Style: clean scientific — white background, thin axes, no gridline clutter,
error ribbons with low alpha.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from taxi_driver.core.stats import ci95_ribbon
from taxi_driver.dashboard.data import AGENT_COLORS

LAYOUT_BASE = dict(
    template="simple_white",
    margin=dict(l=50, r=20, t=40, b=40),
    legend=dict(orientation="h", y=1.08, x=0, font=dict(size=11)),
    font=dict(family="Inter, system-ui, sans-serif", size=12),
)


def _color(agent: str) -> str:
    return AGENT_COLORS.get(agent, "#555555")


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _smooth(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(y) < window:
        return y
    kernel = np.ones(window) / window
    return np.convolve(y, kernel, mode="same")


def _nan_smooth(y: np.ndarray, window: int) -> np.ndarray:
    """Like _smooth but ignores NaN entries (e.g. episodes with no DQN update)."""
    if window <= 1 or len(y) < window:
        return y
    kernel = np.ones(window)
    finite = np.isfinite(y).astype(float)
    total = np.convolve(np.nan_to_num(y), kernel, mode="same")
    count = np.convolve(finite, kernel, mode="same")
    with np.errstate(invalid="ignore"):
        return np.where(count > 0, total / count, np.nan)


def convergence_chart(
    per_agent_seeds: dict[str, list[list[float]]],
    *,
    smoothing: int = 50,
    title: str = "Reward per episode (mean ± CI95 over seeds)",
) -> go.Figure:
    fig = go.Figure()
    for agent, runs in per_agent_seeds.items():
        if not runs:
            continue
        min_len = min(len(r) for r in runs)
        arr = np.array([r[:min_len] for r in runs], dtype=float)
        mean = arr.mean(axis=0)
        std = ci95_ribbon(arr)
        mean_s = _smooth(mean, smoothing)
        std_s = _smooth(std, smoothing)
        episodes = np.arange(1, min_len + 1)
        color = _color(agent)
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([episodes, episodes[::-1]]),
                y=np.concatenate([mean_s + std_s, (mean_s - std_s)[::-1]]),
                fill="toself",
                fillcolor=_rgba(color, 0.12),
                line=dict(width=0),
                hoverinfo="skip",
                showlegend=False,
                name=f"{agent} ±σ",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=episodes,
                y=mean_s,
                mode="lines",
                name=agent,
                line=dict(color=color, width=2),
            )
        )
    fig.update_layout(
        xaxis_title="Episode",
        yaxis_title="Reward",
        title=title,
        **LAYOUT_BASE,
    )
    return fig


def overlay_convergence_chart(
    series: list[tuple[str, str, list[list[float]]]],
    *,
    smoothing: int = 50,
    title: str = "Convergence overlay",
) -> go.Figure:
    """series = [(run_label, agent, [[rewards_seed1], [rewards_seed2], ...]), ...]"""
    fig = go.Figure()
    palette = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
    ]
    run_labels = []
    for label, _, _ in series:
        if label not in run_labels:
            run_labels.append(label)
    run_color = {lbl: palette[i % len(palette)] for i, lbl in enumerate(run_labels)}
    agent_dash = {
        "random": "dot",
        "sarsa": "dash",
        "qlearning": "solid",
        "dqn": "longdash",
    }

    for label, agent, runs in series:
        if not runs:
            continue
        min_len = min(len(r) for r in runs)
        arr = np.array([r[:min_len] for r in runs], dtype=float)
        mean = _smooth(arr.mean(axis=0), smoothing)
        episodes = np.arange(1, min_len + 1)
        fig.add_trace(
            go.Scatter(
                x=episodes,
                y=mean,
                mode="lines",
                name=f"{label} · {agent}",
                line=dict(
                    color=run_color[label],
                    width=2,
                    dash=agent_dash.get(agent, "solid"),
                ),
            )
        )
    fig.update_layout(
        xaxis_title="Episode",
        yaxis_title="Reward (smoothed)",
        title=title,
        **LAYOUT_BASE,
    )
    return fig


def epsilon_chart(per_agent_seeds: dict[str, list[list[float]]]) -> go.Figure:
    # Agents sharing identical epsilon hyperparameters produce identical decay
    # curves that overlap pixel-for-pixel; distinct dash patterns keep every
    # agent visible instead of the last-drawn trace hiding the others.
    agent_dash = {
        "random": "dot",
        "sarsa": "dash",
        "qlearning": "solid",
        "dqn": "longdash",
    }
    fig = go.Figure()
    for agent, runs in per_agent_seeds.items():
        runs = [r for r in runs if r]
        if not runs:
            continue
        min_len = min(len(r) for r in runs)
        arr = np.array([r[:min_len] for r in runs], dtype=float)
        mean = arr.mean(axis=0)
        episodes = np.arange(1, min_len + 1)
        fig.add_trace(
            go.Scatter(
                x=episodes,
                y=mean,
                mode="lines",
                name=agent,
                line=dict(
                    color=_color(agent),
                    width=2,
                    dash=agent_dash.get(agent, "solid"),
                ),
            )
        )
    fig.update_layout(
        xaxis_title="Episode",
        yaxis_title="ε",
        title="Epsilon decay",
        **LAYOUT_BASE,
    )
    return fig


def loss_chart(per_agent_seeds: dict[str, list[list[float]]]) -> go.Figure:
    fig = go.Figure()
    for agent, runs in per_agent_seeds.items():
        runs = [r for r in runs if r]
        if not runs:
            continue
        min_len = min(len(r) for r in runs)
        # None entries (episodes without an optimizer step) become NaN.
        arr = np.array(
            [[np.nan if v is None else v for v in r[:min_len]] for r in runs],
            dtype=float,
        )
        with np.errstate(invalid="ignore"):
            mean = _nan_smooth(np.nanmean(arr, axis=0), 50)
        episodes = np.arange(1, min_len + 1)
        fig.add_trace(
            go.Scatter(
                x=episodes,
                y=mean,
                mode="lines",
                name=agent,
                line=dict(color=_color(agent), width=2),
            )
        )
    fig.update_layout(
        xaxis_title="Episode",
        yaxis_title="Loss",
        title="Training loss (smoothed)",
        yaxis_type="log",
        **LAYOUT_BASE,
    )
    return fig


def exhaustive_success_heatmap(
    grid: np.ndarray, *, title: str = "Success rate by taxi start position"
) -> go.Figure:
    """5x5 heatmap of per-taxi-position success rate (0..1), grid[row][col]."""
    fig = go.Figure(
        go.Heatmap(
            z=grid,
            x=[f"col {c}" for c in range(grid.shape[1])],
            y=[f"row {r}" for r in range(grid.shape[0])],
            zmin=0.0,
            zmax=1.0,
            colorscale="RdYlGn",
            text=[[f"{v * 100:.0f}%" for v in row] for row in grid],
            texttemplate="%{text}",
            colorbar=dict(tickformat=".0%"),
        )
    )
    fig.update_yaxes(autorange="reversed")  # row 0 at the top, like the env
    fig.update_layout(title=title, **LAYOUT_BASE)
    return fig


_SWEEP_PALETTE = [
    "#2980b9", "#e67e22", "#27ae60", "#8e44ad", "#c0392b",
    "#16a085", "#f39c12", "#7f8c8d", "#d35400", "#2c3e50",
]  # fmt: skip


def sweep_convergence_chart(
    per_config_seeds: dict[str, list[list[float]]],
    *,
    smoothing: int = 50,
) -> go.Figure:
    """Convergence overlay for sweep configs (one color per config)."""
    fig = go.Figure()
    for i, (label, runs) in enumerate(per_config_seeds.items()):
        runs = [r for r in runs if r]
        if not runs:
            continue
        min_len = min(len(r) for r in runs)
        arr = np.array([r[:min_len] for r in runs], dtype=float)
        mean_s = _smooth(arr.mean(axis=0), smoothing)
        fig.add_trace(
            go.Scatter(
                x=np.arange(1, min_len + 1),
                y=mean_s,
                mode="lines",
                name=label,
                line=dict(color=_SWEEP_PALETTE[i % len(_SWEEP_PALETTE)], width=2),
            )
        )
    fig.update_layout(
        xaxis_title="Episode",
        yaxis_title="Reward (smoothed mean over seeds)",
        title="Convergence by config",
        **LAYOUT_BASE,
    )
    return fig


def sweep_kpi_chart(
    values: list,
    stats_list: list[dict],
    *,
    param_name: str,
    kpi_label: str,
    as_percent: bool = False,
) -> go.Figure:
    """KPI vs swept-parameter values with CI95 error bars."""
    means = [s["mean"] * (100 if as_percent else 1) for s in stats_list]
    errs = [s["ci95"] * (100 if as_percent else 1) for s in stats_list]
    fig = go.Figure(
        go.Scatter(
            x=values,
            y=means,
            error_y=dict(type="data", array=errs, visible=True),
            mode="lines+markers",
            line=dict(color="#2980b9", width=2),
        )
    )
    span = max(values) / min(values) if min(values) > 0 else 1
    fig.update_layout(
        xaxis_title=param_name,
        yaxis_title=kpi_label,
        title=f"{kpi_label} vs {param_name} (error bars = CI95)",
        xaxis_type="log" if span >= 20 else "linear",
        **LAYOUT_BASE,
    )
    return fig


def kpi_bar_chart(
    summary: dict[str, dict[str, tuple[float, float]]],
    metric_key: str,
    *,
    title: str,
    yaxis_title: str,
    as_percent: bool = False,
) -> go.Figure:
    fig = go.Figure()
    agents = list(summary.keys())
    means = [summary[a][metric_key][0] for a in agents]
    stds = [summary[a][metric_key][1] for a in agents]
    if as_percent:
        means = [m * 100 for m in means]
        stds = [s * 100 for s in stds]
    fig.add_trace(
        go.Bar(
            x=agents,
            y=means,
            error_y=dict(type="data", array=stds, visible=True),
            marker_color=[_color(a) for a in agents],
        )
    )
    fig.update_layout(
        yaxis_title=yaxis_title,
        title=title,
        showlegend=False,
        **LAYOUT_BASE,
    )
    return fig


def runs_kpi_chart(
    run_summaries: dict[str, tuple[float, float]],
    *,
    title: str,
    yaxis_title: str,
    as_percent: bool = False,
) -> go.Figure:
    """Flat bar chart — one bar per run for a single KPI (same agent)."""
    palette = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
    ]
    fig = go.Figure()
    run_ids = list(run_summaries.keys())
    means = [run_summaries[r][0] for r in run_ids]
    stds = [run_summaries[r][1] for r in run_ids]
    if as_percent:
        means = [m * 100 for m in means]
        stds = [s * 100 for s in stds]
    fig.add_trace(
        go.Bar(
            x=run_ids,
            y=means,
            error_y=dict(type="data", array=stds, visible=True),
            marker_color=[palette[i % len(palette)] for i in range(len(run_ids))],
        )
    )
    fig.update_layout(
        yaxis_title=yaxis_title,
        title=title,
        showlegend=False,
        xaxis_tickangle=-30,
        **LAYOUT_BASE,
    )
    return fig


def grouped_kpi_chart(
    per_run_summary: dict[str, dict[str, dict[str, tuple[float, float]]]],
    metric_key: str,
    *,
    title: str,
    yaxis_title: str,
    as_percent: bool = False,
) -> go.Figure:
    """Grouped bar: per-run comparison, one bar group per agent."""
    fig = go.Figure()
    run_ids = list(per_run_summary.keys())
    agents = sorted({a for run in per_run_summary.values() for a in run.keys()})
    for i, run_id in enumerate(run_ids):
        means, stds = [], []
        for a in agents:
            m = per_run_summary[run_id].get(a, {}).get(metric_key, (None, None))
            if m[0] is None:
                means.append(None)
                stds.append(0)
            else:
                val = m[0] * 100 if as_percent else m[0]
                err = m[1] * 100 if as_percent else m[1]
                means.append(val)
                stds.append(err)
        fig.add_trace(
            go.Bar(
                name=run_id,
                x=agents,
                y=means,
                error_y=dict(type="data", array=stds, visible=True),
                marker_color=f"hsl({(i * 67) % 360},55%,50%)",
            )
        )
    fig.update_layout(
        yaxis_title=yaxis_title,
        title=title,
        barmode="group",
        **LAYOUT_BASE,
    )
    return fig


def sparkline(values: list[float], color: str = "#2980b9") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(range(len(values))),
            y=values,
            mode="lines+markers",
            line=dict(color=color, width=1.5),
            marker=dict(size=3),
        )
    )
    fig.update_layout(
        template="simple_white",
        height=60,
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        showlegend=False,
    )
    return fig
