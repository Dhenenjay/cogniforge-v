const consoleLog = document.getElementById("console-log");
const summaryOutput = document.getElementById("summary-output");
const executeBtn = document.getElementById("execute-btn");
const rerunBtn = document.getElementById("rerun-btn");
const taskInput = document.getElementById("task-input");
const sceneSummary = document.getElementById("scene-summary");
const visionFrame = document.getElementById("vision-frame");
const gifImg = document.getElementById("rollout-gif");
const simCanvas = document.getElementById("sim-canvas");
const simCtx = simCanvas.getContext("2d");
const lossCtx = document.getElementById("loss-chart").getContext("2d");
const visionOffset = document.getElementById("vision-offset");
const visionNudge = document.getElementById("vision-nudge");
const rewardCtx = document.getElementById("reward-chart").getContext("2d");
const phaseBanner = document.getElementById("phase-banner");
const phaseLabels = {
  connected: "Connected",
  start: "Starting",
  plan: "Planning",
  expert: "Expert Planning",
  behavior_cloning: "Behaviour Cloning",
  optimization: "Optimizing",
  vision: "Vision",
  codegen: "Codegen",
  complete: "Complete",
  error: "Error",
  reconnecting: "Reconnecting",
};

let lossChart;
let rewardChart;

function initCharts() {
  const sharedOptions = {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    scales: {
      x: {
        ticks: { color: "#9ca3af" },
        grid: { color: "rgba(255,255,255,0.05)" },
      },
      y: {
        ticks: { color: "#9ca3af" },
        grid: { color: "rgba(255,255,255,0.05)" },
      },
    },
    plugins: {
      legend: { display: false },
    },
  };

  lossChart = new Chart(lossCtx, {
    type: "line",
    data: {
      labels: [],
      datasets: [
        {
          label: "Loss",
          borderColor: "#f87171",
          backgroundColor: "rgba(248,113,113,0.2)",
          data: [],
          tension: 0.25,
        },
      ],
    },
    options: sharedOptions,
  });

  rewardChart = new Chart(rewardCtx, {
    type: "line",
    data: {
      labels: [],
      datasets: [
        {
          label: "Reward",
          borderColor: "#34d399",
          backgroundColor: "rgba(52,211,153,0.2)",
          data: [],
          tension: 0.25,
        },
      ],
    },
    options: sharedOptions,
  });
}

function log(line) {
  const timestamp = new Date().toLocaleTimeString();
  consoleLog.textContent += `[${timestamp}] ${line}\n`;
  consoleLog.scrollTop = consoleLog.scrollHeight;
}

function updatePhase(phase) {
  if (!phase || phase === "heartbeat") {
    return;
  }
  const label = phaseLabels[phase] || phase.replace(/_/g, ' ');
  if (phaseBanner) {
    phaseBanner.textContent = label;
    phaseBanner.classList.remove('flash');
    // Force reflow so the animation retriggers
    void phaseBanner.offsetWidth;
    phaseBanner.classList.add('flash');
  }
}

function updateVisionMetrics(metrics) {
  if (!metrics) {
    return;
  }
  if (visionOffset && Array.isArray(metrics.offset_px) && metrics.offset_px.length === 2) {
    const [dx, dy] = metrics.offset_px.map(Number);
    visionOffset.innerHTML = `dx/dy px: (<strong>${dx.toFixed(1)}</strong>, <strong>${dy.toFixed(1)}</strong>)`;
  }
  if (visionNudge && Array.isArray(metrics.nudge_m) && metrics.nudge_m.length === 2) {
    const [dx, dy] = metrics.nudge_m.map(Number);
    visionNudge.innerHTML = `dx/dy m: (<strong>${dx.toFixed(3)}</strong>, <strong>${dy.toFixed(3)}</strong>)`;
  }
}

function updateSummary(data) {
  summaryOutput.textContent = JSON.stringify(data, null, 2);
}

async function rerunFinalScript() {
  log('Rerunning final script...');
  updatePhase('codegen');
  try {
    const response = await fetch('/execute/rerun', { method: 'POST' });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      log(`Rerun error: ${error.detail || response.statusText}`);
      return;
    }
    const data = await response.json();
    updateSummary(data);
    log('Final script rerun complete.');
    updatePhase('complete');
  } catch (err) {
    updatePhase('error');
    log(`Rerun failed: ${err.message}`);
  }
}

async function executeWorkflow() {
  const payload = {
    task: taskInput.value.trim(),
    scene_summary: sceneSummary.value.trim(),
    vision_frame_base64: visionFrame.value.trim() || null,
  };
  log("Submitting execute request...");
  updatePhase('start');
  try {
    const response = await fetch("/execute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      log(`Error: ${error.detail || response.statusText}`);
      return;
    }
    const data = await response.json();
    updateSummary(data);
    log("Workflow complete. Summary updated.");
    if (data.resources?.code_prompt_preview) {
      log(`Code preview: ${data.resources.code_prompt_preview}`);
    }
    if (data.resources?.code_prompt) {
      log(`Code prompt link: ${data.resources.code_prompt}`);
    }
    if (data.resources?.planning_prompt) {
      log(`Planning prompt link: ${data.resources.planning_prompt}`);
    }
  } catch (err) {
    updatePhase('error');
    log(`Request failed: ${err.message}`);
  }
}

function pushChartPoint(chart, value) {
  const dataset = chart.data.datasets[0];
  chart.data.labels.push(dataset.data.length);
  dataset.data.push(value);
  if (dataset.data.length > 100) {
    dataset.data.shift();
    chart.data.labels.shift();
  }
  chart.update("none");
}

function startEventStream() {
  const evtSource = new EventSource("/events");
  evtSource.onopen = () => updatePhase('connected');
  evtSource.onmessage = event => {
    try {
      const payload = JSON.parse(event.data);
      const { phase, message, metrics } = payload;
      updatePhase(phase);
      const metricsText = metrics ? ` ${JSON.stringify(metrics)}` : "";
      log(`${phase}: ${message}${metricsText}`);

      if (metrics) {
        updateVisionMetrics(metrics);
        if (typeof metrics.loss === "number") {
          pushChartPoint(lossChart, metrics.loss);
        }
        if (typeof metrics.reward === "number") {
          pushChartPoint(rewardChart, metrics.reward);
        }
        if (metrics.gif_base64) {
          gifImg.src = `data:image/gif;base64,${metrics.gif_base64}`;
        }
        if (metrics.sim_frame) {
          const img = new Image();
          img.onload = () => {
            simCtx.clearRect(0, 0, simCanvas.width, simCanvas.height);
            simCtx.drawImage(img, 0, 0, simCanvas.width, simCanvas.height);
          };
          img.src = `data:image/png;base64,${metrics.sim_frame}`;
        }
      }
    } catch (err) {
      log(`Malformed event: ${event.data}`);
    }
  };
  evtSource.onerror = () => {
    log("Event stream disconnected. Retrying in 3s...");
    updatePhase('reconnecting');
    evtSource.close();
    setTimeout(startEventStream, 3000);
  };
}

function ready(fn) {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", fn);
  } else {
    fn();
  }
}

ready(() => {
  initCharts();
  executeBtn.addEventListener("click", executeWorkflow);
  if (rerunBtn) {
    rerunBtn.addEventListener("click", rerunFinalScript);
  }
  startEventStream();
});
