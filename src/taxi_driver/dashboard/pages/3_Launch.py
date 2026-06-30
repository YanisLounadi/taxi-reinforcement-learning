"""Launch a new benchmark run from the dashboard."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st

from taxi_driver.core.defaults import (
    DEFAULT_AGENTS,
    DEFAULT_SEEDS,
    DEFAULT_TEST_EPISODES,
    DEFAULT_TRAIN_EPISODES,
)
from taxi_driver.dashboard import data as D

st.set_page_config(page_title="Launch run · taxi-driver", layout="wide")
st.title("Launch a new benchmark run")


# Map each HP key to how it is rendered / parsed (int vs float vs int-list).
INT_KEYS = {
    "batch_size",
    "replay_buffer_size",
    "target_update_freq",
    "target_update_freq_steps",
}
INT_LIST_KEYS = {"hidden_sizes"}
BOOL_KEYS = {"double_dqn"}


def _format_default(key: str, value) -> str:
    if key in INT_LIST_KEYS and isinstance(value, list):
        return " ".join(str(v) for v in value)
    return str(value)


def _parse_hp(key: str, raw: str):
    if key in INT_LIST_KEYS:
        return [int(x) for x in raw.split()]
    if key in BOOL_KEYS:
        lowered = raw.lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False
        raise ValueError(f"expected a boolean, got {raw!r}")
    if key in INT_KEYS:
        return int(raw)
    return float(raw)


# ── Form ────────────────────────────────────────────────────────────────────
with st.form("launch_form"):
    col1, col2 = st.columns(2)
    with col1:
        selected_agents = st.multiselect(
            "Agents",
            DEFAULT_AGENTS,
            default=DEFAULT_AGENTS,
        )
        seeds_str = st.text_input(
            "Seeds (comma-separated)",
            value=",".join(str(s) for s in DEFAULT_SEEDS),
            help=(
                "A seed fixes every RNG involved in training: the env's "
                "initial-state stream, its action space (random agent), the "
                "agents' numpy generators and torch. Evaluation re-seeds the "
                "env with seed + 10000 so test start states never depend on "
                "training length. Running the same config across several "
                "seeds yields mean ± CI95. 3 = quick iteration, 5 = project "
                "default, 10+ = publication-grade."
            ),
        )
        run_name = st.text_input("Run name (optional)", value="")
    with col2:
        train_ep = st.number_input(
            "Train episodes",
            min_value=10,
            value=DEFAULT_TRAIN_EPISODES,
            step=100,
        )
        test_ep = st.number_input(
            "Test episodes",
            min_value=1,
            value=DEFAULT_TEST_EPISODES,
            step=10,
        )
        output_dir = st.text_input("Output directory", value=str(D.output_dir()))

    st.markdown("#### Hyperparameters")
    st.caption(
        "Fields are pre-filled with each agent's built-in defaults (introspected "
        "from the agent class — single source of truth). Edit to override, or "
        "clear a field to force the agent's default."
    )
    hp_overrides: dict[str, dict] = {}

    for agent in selected_agents:
        defaults = D.agent_defaults(agent)
        if not defaults:
            continue
        with st.expander(f"{agent} hyperparameters", expanded=False):
            hp: dict = {}
            keys = list(defaults.keys())
            # 3 columns per row for density
            for row_start in range(0, len(keys), 3):
                cols = st.columns(3)
                for i, key in enumerate(keys[row_start : row_start + 3]):
                    with cols[i]:
                        raw = st.text_input(
                            key,
                            value=_format_default(key, defaults[key]),
                            key=f"{agent}_{key}",
                        ).strip()
                        if raw:
                            try:
                                hp[key] = _parse_hp(key, raw)
                            except ValueError:
                                st.error(f"Invalid value for {key}: {raw!r}")
            if hp:
                hp_overrides[agent] = hp

    submitted = st.form_submit_button("Launch", type="primary")


def _parse_seeds(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return [int(p) for p in parts]


# ── Run ─────────────────────────────────────────────────────────────────────
if submitted:
    try:
        seeds = _parse_seeds(seeds_str)
    except ValueError:
        st.error("Invalid seeds format. Use comma-separated integers.")
        st.stop()

    if not selected_agents:
        st.error("Select at least one agent.")
        st.stop()
    if not seeds:
        st.error("Provide at least one seed.")
        st.stop()

    argv = [
        sys.executable,
        "-m",
        "taxi_driver.benchmark",
        "--agents",
        *selected_agents,
        "--seeds",
        *[str(s) for s in seeds],
        "--train-episodes",
        str(train_ep),
        "--test-episodes",
        str(test_ep),
        "--output-dir",
        output_dir,
    ]
    if run_name.strip():
        argv += ["--run-name", run_name.strip()]
    if hp_overrides:
        argv += ["--hp-json", json.dumps(hp_overrides)]

    st.markdown("#### Command")
    st.code(" ".join(repr(a) if " " in a else a for a in argv), language="bash")

    log_box = st.empty()
    status = st.status("Running…", expanded=True)
    start = time.time()
    proc = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    # tqdm writes progress via \r which Python's universal newlines turns into
    # one line per refresh — collapse those into a single in-place line keyed
    # by the bar's "desc" prefix so the log stays readable.
    tqdm_re = re.compile(r"^\s*(\S[^|]*?)\s+\d+%\|")
    ansi_re = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
    log_lines: list[str] = []
    tqdm_idx_by_prefix: dict[str, int] = {}

    def _render() -> None:
        tail = log_lines[-400:]
        log_box.code("\n".join(tail) or "…")

    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = ansi_re.sub("", raw_line.rstrip())
            if not line:
                continue
            m = tqdm_re.match(line)
            if m:
                prefix = m.group(1).strip()
                idx = tqdm_idx_by_prefix.get(prefix)
                if idx is not None and 0 <= idx < len(log_lines):
                    log_lines[idx] = line
                else:
                    log_lines.append(line)
                    tqdm_idx_by_prefix[prefix] = len(log_lines) - 1
            else:
                log_lines.append(line)
                # Invalidate tqdm indices if we pruned
                if len(log_lines) > 400:
                    drop = len(log_lines) - 400
                    log_lines = log_lines[-400:]
                    tqdm_idx_by_prefix = {
                        k: v - drop
                        for k, v in tqdm_idx_by_prefix.items()
                        if v - drop >= 0
                    }
            _render()
        rc = proc.wait()
    except Exception as exc:
        status.update(label=f"Error: {exc}", state="error")
        raise

    elapsed = time.time() - start
    if rc == 0:
        status.update(label=f"Completed in {elapsed:.1f}s", state="complete")
        # Find the newest run to link to
        runs = D.load_index(Path(output_dir))
        newest = runs[0]["run_id"] if runs else None
        if newest:
            if st.button(f"Open run {newest}"):
                st.query_params["run_id"] = newest
                st.switch_page("pages/1_Run_detail.py")
    else:
        status.update(
            label=f"Failed with exit code {rc} after {elapsed:.1f}s",
            state="error",
        )
