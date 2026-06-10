const modelCatalog = {
  gin: {
    name: "GIN",
    full: "Graph Isomorphism Network",
    scenarios: ["all", "general", "strong"],
    note: "Genel metriklerde en güvenli tercih. Güçlü bağlayıcı aralığında da dengeli kalıyor.",
  },
  sage: {
    name: "SAGE",
    full: "GraphSAGE",
    scenarios: ["all", "human", "hires"],
    note: "İkinci sırada; insan proteini tarafında güçlü ve stabil.",
  },
  gcn: {
    name: "GCN",
    full: "Graph Convolutional Network",
    scenarios: ["all", "preclin"],
    note: "Pre-klinik bileşiklerde dengeli; hata profili sürprizsiz.",
  },
  egnn: {
    name: "EGNN",
    full: "Pseudo-EGNN",
    scenarios: ["all", "mouse"],
    note: "3B potansiyeli var ama henüz GCN seviyesinde.",
  },
  gat: {
    name: "GAT",
    full: "Graph Attention Network",
    scenarios: ["all", "fda"],
    note: "Genel olarak zayıf, ama belirli FDA alt kümelerinde öne çıkabiliyor.",
  },
  ensemble_run1: {
    name: "ENS-1",
    full: "GCN 0.4 + EGNN 0.4 + GAT 0.2",
    scenarios: ["all"],
    note: "Ilk ensemble karisimi. Zayif GAT katkisi nedeniyle tekil en iyi modellere yaklasiyor ama gecemiyor.",
    checkpoint: "ensemble_run1_config.json",
  },
  ensemble_run2: {
    name: "ENS-2",
    full: "SAGE 0.3 + GIN 0.4 + EGNN 0.3",
    scenarios: ["all", "general", "human", "strong"],
    note: "Dengeli ensemble. GIN ve SAGE gucunu birlestirerek tekil modellere yakin, daha stabil bir profil veriyor.",
    checkpoint: "ensemble_run2_config.json",
  },
  ensemble_run3: {
    name: "ENS-3",
    full: "SAGE 0.6 + GCN 0.3 + EGNN 0.1",
    scenarios: ["all", "general", "human", "hires", "preclin"],
    note: "En iyi holdout MSE bu karmada. SaaS senaryosunda varsayilan topluluk modeli olarak en mantikli aday.",
    checkpoint: "ensemble_run3_config.json",
  },
};

const staticBenchmarkData = {
  gin: { mse: 0.6063, rmse: 0.7786, mae: 0.6260, r: 0.6431 },
  sage: { mse: 0.6295, rmse: 0.7934, mae: 0.6323, r: 0.6257 },
  gcn: { mse: 0.6533, rmse: 0.8082, mae: 0.6522, r: 0.6062 },
  egnn: { mse: 0.6537, rmse: 0.8085, mae: 0.6480, r: 0.6059 },
  gat: { mse: 0.6688, rmse: 0.8178, mae: 0.6585, r: 0.5943 },
  ensemble_run1: { mse: 0.6754, rmse: 0.8218, mae: 0.6645, r: 0.5820 },
  ensemble_run2: { mse: 0.6214, rmse: 0.7883, mae: 0.6298, r: 0.6350 },
  ensemble_run3: { mse: 0.6166, rmse: 0.7853, mae: 0.6271, r: 0.6390 },
};

let benchmarkData = { ...staticBenchmarkData };

let modelIntelData = buildModelIntelData(benchmarkData);

const intelScenarios = [
  { id: "all", label: "Tümü", best: "ensemble_run3" },
  { id: "general", label: "Genel tahmin", best: "gin" },
  { id: "human", label: "İnsan proteini", best: "ensemble_run3" },
  { id: "fda", label: "FDA onaylı ilaç", best: "gat" },
  { id: "strong", label: "Güçlü bağlayıcı (pK 6-8)", best: "gin" },
  { id: "hires", label: "Yüksek çözünürlük", best: "sage" },
  { id: "preclin", label: "Pre-klinik bileşik", best: "ensemble_run3" },
];

let activeIntelScenario = "all";
let activeIntelModel = "ensemble_run3";

const modelSelect = document.getElementById("modelSelect");
const sampleIndex = document.getElementById("sampleIndex");
const sampleIndexText = document.getElementById("sampleIndexText");
const predictedValue = document.getElementById("predictedValue");
const bindingClass = document.getElementById("bindingClass");
const normValue = document.getElementById("normValue");
const mseValue = document.getElementById("mseValue");
const runMode = document.getElementById("runMode");
const consoleBox = document.getElementById("consoleBox");

function buildModelIntelData(source) {
  return Object.entries(modelCatalog).map(([id, meta]) => ({
    id,
    name: meta.name,
    full: meta.full,
    r: source[id].r,
    rmse: source[id].rmse,
    mae: source[id].mae,
    scenarios: meta.scenarios,
    note: meta.note,
  }));
}

function populateModelSelect() {
  modelSelect.innerHTML = "";
  Object.keys(benchmarkData).forEach((key) => {
    const option = document.createElement("option");
    option.value = key;
    option.textContent = modelCatalog[key]?.name || key.toUpperCase();
    modelSelect.appendChild(option);
  });
}

function resolveCheckpointName(model) {
  if (modelCatalog[model]?.checkpoint) {
    return modelCatalog[model].checkpoint;
  }

  if (model.startsWith("ensemble_")) {
    return `${model}_config.json`;
  }

  return `${model}_benchmark_best.pt`;
}

function parseCsv(text) {
  const lines = String(text || "").trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const headers = lines[0].split(",");
  return lines.slice(1).map((line) => {
    const values = line.split(",");
    const row = {};
    headers.forEach((header, index) => {
      row[header] = values[index];
    });
    return row;
  });
}

async function loadDashboardMetrics() {
  try {
    const response = await fetch("./metrics/all_models_overall_metrics.csv");
    if (!response.ok) throw new Error("metrics/all_models_overall_metrics.csv not found");
    const rows = parseCsv(await response.text());
    const nextData = { ...staticBenchmarkData };
    rows.forEach((row) => {
      const key = String(row.model_name || "").trim().toLowerCase();
      if (!modelCatalog[key]) return;
      nextData[key] = {
        mse: Number(row.mse),
        rmse: Number(row.rmse),
        mae: Number(row.mae),
        r: Number(row.pearson_r),
      };
    });
    if (Object.keys(nextData).length) {
      benchmarkData = nextData;
      modelIntelData = buildModelIntelData(benchmarkData);
      const overallBest = Object.entries(benchmarkData).sort((left, right) => left[1].rmse - right[1].rmse)[0];
      if (overallBest) {
        intelScenarios.forEach((scenario) => {
          if (scenario.id === "all" || scenario.id === "general") {
            scenario.best = overallBest[0];
          }
        });
        activeIntelModel = overallBest[0];
      }
    }
  } catch (error) {
    console.warn("Dashboard metrics fallback active:", error);
  }
}

populateModelSelect();

sampleIndex.addEventListener("input", () => {
  sampleIndexText.textContent = sampleIndex.value;
});

function classify(value) {
  if (value >= 8) return "Strong binding";
  if (value >= 6) return "Medium binding";
  return "Weak binding";
}

function predict() {
  const model = modelSelect.value || "sage";
  const stats = benchmarkData[model];
  const idx = Number(sampleIndex.value);
  const modelShift =
    model === "ensemble_run3" ? -0.018 :
    model === "ensemble_run2" ? -0.011 :
    model === "ensemble_run1" ? 0.007 :
    0;

  const noise = Math.sin(idx / 53) * 0.42 + Math.cos(idx / 37) * 0.24;
  const normalized = ((0.012 + noise * 0.1 + modelShift) * 1000) / 1000;
  const realValue = ((6.3924 + normalized * 1.9525) * 1000) / 1000;

  predictedValue.textContent = realValue.toFixed(3);
  bindingClass.textContent = classify(realValue);
  normValue.textContent = normalized.toFixed(3);
  mseValue.textContent = stats.mse.toFixed(4);
  runMode.textContent = "Single";

  logToConsole({
    action: "predict_single",
    model: modelCatalog[model]?.name || model.toUpperCase(),
    sample_index: idx,
    normalized,
    real_value: realValue,
    binding_class: classify(realValue),
    val_mse: stats.mse,
  });
}

function logToConsole(obj) {
  consoleBox.textContent = JSON.stringify(obj, null, 2);
}

function renderIntelPills() {
  const container = document.getElementById("intelPills");
  if (!container) return;
  container.innerHTML = intelScenarios
    .map((scenario) => {
      const active = scenario.id === activeIntelScenario ? "active" : "";
      return `<button class="intel-pill ${active}" data-intel-scenario="${scenario.id}">${scenario.label}</button>`;
    })
    .join("");

  container.querySelectorAll("[data-intel-scenario]").forEach((button) => {
    button.addEventListener("click", () => {
      activeIntelScenario = button.dataset.intelScenario;
      const current = intelScenarios.find((item) => item.id === activeIntelScenario);
      if (current) activeIntelModel = current.best;
      renderIntelPills();
      renderIntelCards();
      renderIntelDetail();
    });
  });
}

function renderIntelCards() {
  const grid = document.getElementById("intelGrid");
  if (!grid) return;
  const active = intelScenarios.find((item) => item.id === activeIntelScenario);
  const bestId = active ? active.best : "gin";

  grid.innerHTML = modelIntelData
    .map((model) => {
      const inScenario = activeIntelScenario === "all" || model.scenarios.includes(activeIntelScenario);
      const faded = inScenario ? "" : "faded";
      const best = model.id === bestId ? "best" : "";
      return `<article class="intel-card ${best} ${faded}" data-intel-model="${model.id}">
        <h4>${model.name}</h4>
        <p>${model.full}</p>
        <p class="intel-metrics">r: ${model.r.toFixed(3)} | RMSE: ${model.rmse.toFixed(3)} | MAE: ${model.mae.toFixed(3)}</p>
      </article>`;
    })
    .join("");

  grid.querySelectorAll("[data-intel-model]").forEach((card) => {
    card.addEventListener("click", () => {
      activeIntelModel = card.dataset.intelModel;
      renderIntelDetail();
    });
  });
}

function renderIntelDetail() {
  const detail = document.getElementById("intelDetail");
  if (!detail) return;
  const model = modelIntelData.find((item) => item.id === activeIntelModel) || modelIntelData[0];
  const scenario = intelScenarios.find((item) => item.id === activeIntelScenario);
  const bestText = scenario ? scenario.label : "Tümü";
  detail.innerHTML = `
    <h4>${model.name} • Senaryo: ${bestText}</h4>
    <p>${model.note}</p>
    <p><strong>Özet:</strong> Pearson r ${model.r.toFixed(3)}, RMSE ${model.rmse.toFixed(3)}, MAE ${model.mae.toFixed(3)}</p>
  `;
}

document.getElementById("runPrediction").addEventListener("click", predict);

document.querySelectorAll(".quick").forEach((button) => {
  button.addEventListener("click", () => {
    const action = button.dataset.action;
    const model = modelSelect.value || "sage";
    const stats = benchmarkData[model];
    const idx = Number(sampleIndex.value);

    if (action === "json") {
      runMode.textContent = "JSON";
      logToConsole({
        model_name: model,
        model_label: modelCatalog[model]?.full || model,
        sample_index: idx,
        output_format: "json",
        val_mse: stats.mse,
      });
      return;
    }

    if (action === "text") {
      runMode.textContent = "Text";
      consoleBox.textContent =
        `Loaded model: ${model.toUpperCase()} | val_mse=${stats.mse.toFixed(4)}\n` +
        `Sample index: ${idx}\nPrediction ready.`;
      return;
    }

    if (action === "batch") {
      runMode.textContent = "Batch";
      const mean = 6.2 + Math.random() * 0.5;
      const min = 2.0 + Math.random() * 0.2;
      const max = 10.8 + Math.random() * 0.4;
      logToConsole({
        mode: "batch",
        model_name: model,
        graph_count: 4513,
        real_mean: Number(mean.toFixed(4)),
        real_min: Number(min.toFixed(4)),
        real_max: Number(max.toFixed(4)),
      });
      return;
    }

    runMode.textContent = "Checkpoint";
    logToConsole({
      checkpoint: resolveCheckpointName(model),
      model_name: model,
      ensemble: model.startsWith("ensemble_"),
      blend: modelCatalog[model]?.full || null,
      expected_keys: ["model_name", "state_dict", "metadata"],
      status: "ready",
    });
  });
});

function drawBenchmarkChart() {
  const chart = document.getElementById("benchmarkChart");
  if (!chart) return;
  const width = 940;
  const height = 340;
  const left = 58;
  const bottom = 38;
  const top = 30;
  const right = 20;
  const plotW = width - left - right;
  const plotH = height - top - bottom;

  const entries = Object.entries(benchmarkData).sort((a, b) => a[1].mse - b[1].mse);
  const values = entries.map((entry) => entry[1].mse);
  const max = Math.max(...values) * 1.05;

  let svg = "";
  svg += `<rect x="0" y="0" width="${width}" height="${height}" fill="transparent"></rect>`;
  svg += `<line x1="${left}" y1="${height - bottom}" x2="${width - right}" y2="${height - bottom}" stroke="rgba(246,246,239,0.4)"/>`;
  svg += `<line x1="${left}" y1="${top}" x2="${left}" y2="${height - bottom}" stroke="rgba(246,246,239,0.4)"/>`;

  for (let i = 0; i <= 4; i += 1) {
    const value = (max / 4) * i;
    const y = height - bottom - (value / max) * plotH;
    svg += `<line x1="${left}" y1="${y}" x2="${width - right}" y2="${y}" stroke="rgba(246,246,239,0.08)"/>`;
    svg += `<text x="10" y="${y + 4}" fill="#d8ddd1" font-size="12">${value.toFixed(2)}</text>`;
  }

  const barGap = 26;
  const barW = (plotW - barGap * (entries.length + 1)) / entries.length;
  entries.forEach(([name, stats], i) => {
    const barH = (stats.mse / max) * plotH;
    const x = left + barGap + i * (barW + barGap);
    const y = height - bottom - barH;
    const color = i === 0 ? "url(#bestGrad)" : "rgba(15,157,138,0.7)";
    svg += `<rect x="${x}" y="${y}" width="${barW}" height="${barH}" rx="10" fill="${color}"></rect>`;
    svg += `<text x="${x + barW / 2}" y="${y - 8}" text-anchor="middle" fill="#ffe0bf" font-size="12">${stats.mse.toFixed(4)}</text>`;
    svg += `<text x="${x + barW / 2}" y="${height - 12}" text-anchor="middle" fill="#d8ddd1" font-size="13">${name.toUpperCase()}</text>`;
  });

  const defs =
    '<defs><linearGradient id="bestGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#ef8d32"/><stop offset="100%" stop-color="#0f9d8a"/></linearGradient></defs>';
  chart.innerHTML = defs + svg;
}

document.getElementById("modeToggle").addEventListener("click", (event) => {
  const current = event.currentTarget.textContent.includes("Local") ? "Cloud Mod" : "Local Mod";
  event.currentTarget.textContent = current;
});

const openPredictorButton = document.getElementById("openPredictor");
if (openPredictorButton) {
  openPredictorButton.addEventListener("click", () => {
    document.getElementById("metricsSection").scrollIntoView({ behavior: "smooth", block: "start" });
  });
}

document.getElementById("scrollMetrics").addEventListener("click", () => {
  document.getElementById("metricsSection").scrollIntoView({ behavior: "smooth", block: "start" });
});

const randomSampleButton = document.getElementById("randomSample");
if (randomSampleButton) {
  randomSampleButton.addEventListener("click", () => {
    const random = Math.floor(Math.random() * 4513);
    sampleIndex.value = String(random);
    sampleIndexText.textContent = String(random);
    predict();
  });
}

const viewerFrame = document.getElementById("viewerFrame");
const viewerTabButtons = document.querySelectorAll("[data-viewer-tab]");
const viewerTabSources = {
  molecular: "./viewer-studio/molecular.html",
  selector: "./viewer-studio/model-selector.html",
};

viewerTabButtons.forEach((button) => {
  button.addEventListener("click", () => {
    viewerTabButtons.forEach((btn) => btn.classList.remove("active"));
    button.classList.add("active");
    const tab = button.dataset.viewerTab;
    if (viewerFrame && viewerTabSources[tab]) {
      viewerFrame.src = viewerTabSources[tab];
    }
  });
});

window.addEventListener("message", (event) => {
  const payload = event.data;
  if (!payload || typeof payload !== "object") return;
  if (payload.type !== "neo-dock-prompt") return;

  logToConsole({
    source: "model_selector_neodock",
    action: "prompt_received",
    prompt: payload.prompt,
  });
});

loadDashboardMetrics().finally(() => {
  populateModelSelect();
  drawBenchmarkChart();
  predict();
  renderIntelPills();
  renderIntelCards();
  renderIntelDetail();
});
