const form = document.querySelector("#benchmark-form");
const runButton = document.querySelector("#run-button");
const resetButton = document.querySelector("#reset-button");
const statusEl = document.querySelector("#status");
const durationEl = document.querySelector("#duration");
const metricGrid = document.querySelector("#metric-grid");
const resultBody = document.querySelector("#result-body");
const traceEl = document.querySelector("#episode-trace");
const episodeMeta = document.querySelector("#episode-meta");
const canvas = document.querySelector("#comparison-chart");
const ctx = canvas.getContext("2d");
const modeButtons = [...document.querySelectorAll(".mode-button")];
const timeField = document.querySelector(".time-field");

let mode = "compare";
let defaults = null;

const RUN_LABELS = {
  random_bruteforce: "Random Bruteforce",
  q_learning_first_try: "Premier Q-Learning",
  q_learning_optimized: "Q-Learning optimise",
  deep_q_learning: "Deep Q-Learning",
  sarsa_comparison: "SARSA",
};

const ALGO_LABELS = {
  random: "Random",
  q_learning: "Q-Learning",
  deep_q_learning: "Deep Q-Learning",
  sarsa: "SARSA",
};

const prettyLabel = (value, labels = {}) => {
  if (labels[value]) return labels[value];
  return String(value)
    .split("_")
    .filter(Boolean)
    .map((part) => {
      if (part.toLowerCase() === "q") return "Q";
      if (part.toLowerCase() === "dqn") return "DQN";
      return `${part.charAt(0).toUpperCase()}${part.slice(1)}`;
    })
    .join(" ");
};

const runLabel = (result) => prettyLabel(result.name, RUN_LABELS);
const algoLabel = (result) => prettyLabel(result.algorithm, ALGO_LABELS);

const numberValue = (id) => {
  const value = document.querySelector(`#${id}`).value;
  return value === "" ? 0 : Number(value);
};

const configFromForm = () => ({
  name: mode === "custom" ? `${document.querySelector("#algorithm").value}_custom` : "deep_q_learning",
  algorithm: document.querySelector("#algorithm").value,
  training_episodes: numberValue("training_episodes"),
  evaluation_episodes: numberValue("evaluation_episodes"),
  max_steps: numberValue("max_steps"),
  seed: numberValue("seed"),
  learning_rate: numberValue("learning_rate"),
  discount_factor: numberValue("discount_factor"),
  epsilon: numberValue("epsilon"),
  epsilon_min: numberValue("epsilon_min"),
  epsilon_decay: numberValue("epsilon_decay"),
  hidden_size: numberValue("hidden_size"),
  batch_size: numberValue("batch_size"),
  replay_capacity: numberValue("replay_capacity"),
  target_update_interval: numberValue("target_update_interval"),
  warmup_steps: numberValue("warmup_steps"),
  train_every: numberValue("train_every"),
  gradient_clip: numberValue("gradient_clip"),
  shaping_distance_weight: numberValue("shaping_distance_weight"),
  prefer_gymnasium: true,
});

const setMode = (nextMode) => {
  mode = nextMode;
  modeButtons.forEach((button) => {
    button.classList.toggle("active", button.dataset.mode === mode);
  });
  timeField.classList.toggle("hidden", mode !== "time_limited");
};

const formatNumber = (value, digits = 2) => {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return value;
  if (Math.abs(numeric) >= 100) return numeric.toFixed(1);
  return numeric.toFixed(digits);
};

const metric = (label, value, tone) => `
  <div class="metric ${tone || ""}">
    <span>${label}</span>
    <strong>${value}</strong>
  </div>
`;

const bestResult = (results) => {
  if (!results.length) return null;
  return [...results].sort((a, b) => {
    const successDiff = b.evaluation.success_rate - a.evaluation.success_rate;
    if (successDiff !== 0) return successDiff;
    return a.evaluation.mean_steps - b.evaluation.mean_steps;
  })[0];
};

const renderMetrics = (payload) => {
  const best = bestResult(payload.results);
  if (!best) {
    metricGrid.innerHTML = "";
    return;
  }
  metricGrid.innerHTML = [
    metric("Best run", runLabel(best), ""),
    metric("Mean steps", formatNumber(best.evaluation.mean_steps), "tone-steps"),
    metric("Mean reward", formatNumber(best.evaluation.mean_base_reward), "tone-reward"),
    metric("Success", `${formatNumber(best.evaluation.success_rate * 100, 1)}%`, "tone-success"),
  ].join("");
};

const renderTable = (results) => {
  resultBody.innerHTML = results
    .map((result) => {
      const evaluation = result.evaluation;
      return `
        <tr>
          <td>${runLabel(result)}</td>
          <td>${algoLabel(result)}</td>
          <td>${result.episodes_trained}</td>
          <td>${formatNumber(evaluation.mean_reward)}</td>
          <td>${formatNumber(evaluation.mean_base_reward)}</td>
          <td>${formatNumber(evaluation.mean_steps)}</td>
          <td>${formatNumber(evaluation.success_rate * 100, 1)}%</td>
          <td>${formatNumber(evaluation.mean_illegal_actions)}</td>
        </tr>
      `;
    })
    .join("");
};

const drawChart = (results) => {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(640, rect.width * dpr);
  canvas.height = 360 * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const width = canvas.width / dpr;
  const height = canvas.height / dpr;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, width, height);

  const margin = { top: 40, right: 88, bottom: 30, left: 176 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;
  const maxSteps = Math.max(1, ...results.map((item) => item.evaluation.mean_steps));
  const colors = ["#0f766e", "#2f5f98", "#c97712", "#b4534d", "#5f6f2f"];
  const rowH = plotH / Math.max(1, results.length);
  const barH = Math.min(30, Math.max(18, rowH * 0.54));

  ctx.strokeStyle = "#d9ded9";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(margin.left, margin.top - 4);
  ctx.lineTo(margin.left, margin.top + plotH + 6);
  ctx.stroke();

  ctx.fillStyle = "#65707c";
  ctx.font = "12px system-ui, sans-serif";
  ctx.fillText("Mean steps par episode", margin.left, 18);

  results.forEach((item, index) => {
    const y = margin.top + index * rowH + rowH / 2;
    const barW = (item.evaluation.mean_steps / maxSteps) * plotW;
    const label = runLabel(item);

    ctx.fillStyle = "#20252b";
    ctx.font = "13px system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(label, margin.left - 14, y);

    ctx.fillStyle = colors[index % colors.length];
    ctx.fillRect(margin.left, y - barH / 2, barW, barH);

    ctx.fillStyle = "#20252b";
    ctx.textAlign = "left";
    ctx.font = "12px system-ui, sans-serif";
    ctx.fillText(formatNumber(item.evaluation.mean_steps, 1), margin.left + barW + 8, y);
  });

  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
};

const renderTrace = (result) => {
  if (!result || !result.sample_episode.length) {
    traceEl.textContent = "";
    episodeMeta.innerHTML = "";
    return;
  }

  const rows = result.sample_episode.map((step) => {
    const board = step.board;
    return [
      `#${step.step}  action=${step.action}  reward=${formatNumber(step.base_reward)}  state=${step.state}`,
      board,
    ].join("\n");
  });
  traceEl.textContent = rows.join("\n\n");
  episodeMeta.innerHTML = [
    `<span>${runLabel(result)}</span>`,
    `<span>${algoLabel(result)}</span>`,
    `<span>${result.sample_episode.length} steps affiches</span>`,
  ].join("");
};

const renderResults = (payload) => {
  durationEl.textContent = `${formatNumber(payload.total_duration_s, 2)} s`;
  renderMetrics(payload);
  renderTable(payload.results);
  drawChart(payload.results);
  renderTrace(bestResult(payload.results));
};

const applyDefaults = (profile) => {
  Object.entries(profile).forEach(([key, value]) => {
    const input = document.querySelector(`#${key}`);
    if (input && value !== null && value !== undefined) {
      input.value = value;
    }
  });
};

const buildCompareProfiles = () => {
  const common = {
    evaluation_episodes: numberValue("evaluation_episodes"),
    max_steps: numberValue("max_steps"),
    seed: numberValue("seed"),
    prefer_gymnasium: true,
  };
  return defaults.profiles.map((profile) => {
    const next = { ...profile, ...common };
    if (profile.name === "deep_q_learning") {
      Object.assign(next, configFromForm(), { name: profile.name, algorithm: profile.algorithm });
    }
    return next;
  });
};

const runBenchmark = async () => {
  statusEl.textContent = "Execution";
  durationEl.textContent = "";
  runButton.disabled = true;

  const payload = {
    mode,
    compare: mode === "compare",
    config: configFromForm(),
  };
  if (mode === "compare") {
    payload.profiles = buildCompareProfiles();
  }
  if (mode === "time_limited") {
    payload.time_limit_seconds = numberValue("time_limit_seconds");
  }

  try {
    const response = await fetch("/api/benchmark", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const data = await response.json();
    renderResults(data);
    statusEl.textContent = "Termine";
  } catch (error) {
    statusEl.textContent = `Erreur: ${error.message}`;
  } finally {
    runButton.disabled = false;
  }
};

modeButtons.forEach((button) => {
  button.addEventListener("click", () => setMode(button.dataset.mode));
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  runBenchmark();
});

resetButton.addEventListener("click", () => {
  if (defaults) {
    applyDefaults(defaults.default);
  }
});

const init = async () => {
  const response = await fetch("/api/defaults");
  defaults = await response.json();
  applyDefaults(defaults.default);
  setMode("compare");
};

init();
