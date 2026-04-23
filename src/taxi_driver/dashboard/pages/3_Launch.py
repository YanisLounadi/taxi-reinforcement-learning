"""Launch a new benchmark run from the dashboard."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st

from taxi_driver.dashboard import data as D

st.set_page_config(page_title="Launch run · taxi-driver", layout="wide")
st.title("Launch a new benchmark run")

AGENTS_ALL = ["random", "sarsa", "qlearning", "dqn"]
TABULAR_AGENTS = {"sarsa", "qlearning"}

# ── Form ────────────────────────────────────────────────────────────────────
with st.form("launch_form"):
    col1, col2 = st.columns(2)
    with col1:
        selected_agents = st.multiselect(
            "Agents", AGENTS_ALL, default=["qlearning", "dqn"]
        )
        seeds_str = st.text_input("Seeds (comma-separated)", value="42,123,456")
        run_name = st.text_input("Run name (optional)", value="")
    with col2:
        train_ep = st.number_input("Train episodes", min_value=10, value=1000, step=100)
        test_ep = st.number_input("Test episodes", min_value=1, value=50, step=10)
        output_dir = st.text_input("Output directory", value=str(D.output_dir()))

    st.markdown("#### Hyperparameters")
    st.caption(
        "Leave a field blank to use the agent's default. Values are applied "
        "per-agent so different algorithms can share this form."
    )
    hp_overrides: dict[str, dict] = {}

    def _num(label: str, key: str, default: str = "") -> str | None:
        val = st.text_input(label, value=default, key=key)
        return val.strip() or None

    for agent in selected_agents:
        with st.expander(f"{agent} hyperparameters", expanded=False):
            hp: dict = {}
            if agent in TABULAR_AGENTS:
                cols = st.columns(3)
                with cols[0]:
                    v = _num("alpha", f"{agent}_alpha")
                    if v:
                        hp["alpha"] = float(v)
                with cols[1]:
                    v = _num("gamma", f"{agent}_gamma")
                    if v:
                        hp["gamma"] = float(v)
                with cols[2]:
                    v = _num("epsilon", f"{agent}_epsilon")
                    if v:
                        hp["epsilon"] = float(v)
                cols2 = st.columns(3)
                with cols2[0]:
                    v = _num("epsilon_min", f"{agent}_eps_min")
                    if v:
                        hp["epsilon_min"] = float(v)
                with cols2[1]:
                    v = _num("epsilon_decay", f"{agent}_eps_decay")
                    if v:
                        hp["epsilon_decay"] = float(v)
            elif agent == "dqn":
                cols = st.columns(3)
                with cols[0]:
                    v = _num("lr", f"{agent}_lr")
                    if v:
                        hp["lr"] = float(v)
                with cols[1]:
                    v = _num("gamma", f"{agent}_gamma")
                    if v:
                        hp["gamma"] = float(v)
                with cols[2]:
                    v = _num("batch_size", f"{agent}_bs")
                    if v:
                        hp["batch_size"] = int(v)
                cols2 = st.columns(3)
                with cols2[0]:
                    v = _num("replay_buffer_size", f"{agent}_rbuf")
                    if v:
                        hp["replay_buffer_size"] = int(v)
                with cols2[1]:
                    v = _num("target_update_freq", f"{agent}_tuf")
                    if v:
                        hp["target_update_freq"] = int(v)
                with cols2[2]:
                    v = _num("hidden_sizes (e.g. 64 64)", f"{agent}_hs")
                    if v:
                        hp["hidden_sizes"] = [int(x) for x in v.split()]
                cols3 = st.columns(3)
                with cols3[0]:
                    v = _num("epsilon", f"{agent}_eps")
                    if v:
                        hp["epsilon"] = float(v)
                with cols3[1]:
                    v = _num("epsilon_min", f"{agent}_eps_min_dqn")
                    if v:
                        hp["epsilon_min"] = float(v)
                with cols3[2]:
                    v = _num("epsilon_decay", f"{agent}_eps_decay_dqn")
                    if v:
                        hp["epsilon_decay"] = float(v)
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
    log_lines: list[str] = []
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            log_lines.append(line.rstrip())
            # Keep only last 400 lines in view
            if len(log_lines) > 400:
                log_lines = log_lines[-400:]
            log_box.code("\n".join(log_lines) or "…")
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
