import {
  ALGO_COLORS,
  ALGO_LABELS,
  aggregateCurves,
  drawBoxplots,
  drawLineSeries,
  drawStackedCostBars,
  drawTSPRoute,
} from "./charts.js";

const HISTORY_STORAGE_KEY = "aco_pso_history_v1";

const state = {
  worker: null,
  workerReady: false,
  running: false,
  paused: false,
  currentTSP: null,
  liveAcoCurve: [],
  livePsoCurve: [],
  lastResult: null,
  history: [],
  selectedHistoryIds: new Set(),
};

const $ = (id) => document.getElementById(id);

function showAlert(message) {
  const el = $("globalAlert");
  if (!message) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.textContent = message;
  el.classList.remove("hidden");
}

function setStatus(kind, text) {
  const dot = $("statusDot");
  dot.className = `status-dot ${kind}`;
  $("statusText").textContent = text;
}

function switchView(viewName) {
  document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
  const target = $(`view-${viewName}`);
  if (target) target.classList.add("active");
  const nav = document.querySelector(`.nav-btn[data-view="${viewName}"]`);
  if (nav) nav.classList.add("active");
}

function initWorker() {
  if (state.worker) {
    state.worker.terminate();
  }
  state.workerReady = false;
  setStatus("loading", "Inicializando Pyodide (Python WebAssembly)...");

  state.worker = new Worker("js/worker.js");
  state.worker.onmessage = handleWorkerMessage;
  state.worker.onerror = (err) => {
    setStatus("error", "Erro no Web Worker");
    showAlert(`Erro ao executar Web Worker: ${err.message}`);
    resetRunControls();
  };
  state.worker.postMessage({ type: "init" });
}

function handleWorkerMessage(event) {
  const msg = event.data;
  if (msg.type === "status") {
    setStatus(msg.state || "loading", msg.message);
    return;
  }
  if (msg.type === "ready") {
    state.workerReady = true;
    setStatus("ready", `Pyodide ${msg.pyodideVersion} pronto (aco-pso v${msg.projectVersion})`);
    showAlert("");
    requestPreviewTSP();
    return;
  }
  if (msg.type === "preview_tsp") {
    state.currentTSP = msg.tsp;
    drawTSPRoute(
      $("previewCanvas"),
      msg.tsp.cities,
      [],
      `${msg.tsp.num_cities} cidades (seed ${msg.tsp.seed})`
    );
    return;
  }
  if (msg.type === "started") {
    state.currentTSP = msg.tsp_instance;
    state.liveAcoCurve = [];
    state.livePsoCurve = [];
    drawTSPRoute($("liveRouteCanvas"), msg.tsp_instance.cities, [], "Iniciando busca...");
    $("monitorSubtitle").textContent = `Executando experimento ${msg.experiment_id}...`;
    return;
  }
  if (msg.type === "progress") {
    updateLiveMonitor(msg);
    return;
  }
  if (msg.type === "paused") {
    state.paused = true;
    $("btnPauseResume").textContent = "Continuar";
    setStatus("loading", "Execução pausada");
    return;
  }
  if (msg.type === "resumed") {
    state.paused = false;
    $("btnPauseResume").textContent = "Pausar";
    setStatus("running", "Executando experimento no Web Worker...");
    return;
  }
  if (msg.type === "stopped") {
    resetRunControls();
    setStatus("ready", "Execução interrompida pelo usuário");
    $("progressLabel").textContent = "Interrompido";
    return;
  }
  if (msg.type === "done") {
    resetRunControls();
    setStatus("ready", "Experimento concluído com sucesso");
    $("progressFill").style.width = "100%";
    $("progressPct").textContent = "100%";
    $("progressLabel").textContent = "Concluído";
    state.lastResult = msg.result;
    saveToHistory(msg.result);
    renderResults(msg.result);
    renderAnalysisCharts(msg.result);
    switchView("results");
    return;
  }
  if (msg.type === "export_csv") {
    triggerDownload(msg.csv, msg.filename || "resultados_aco_pso.csv", "text/csv;charset=utf-8");
    return;
  }
  if (msg.type === "error") {
    resetRunControls();
    setStatus("error", "Erro na execução");
    showAlert(`Erro Python/Pyodide: ${msg.message}`);
  }
}

function resetRunControls() {
  state.running = false;
  state.paused = false;
  $("btnPauseResume").disabled = true;
  $("btnPauseResume").textContent = "Pausar";
  $("btnStopExperiment").disabled = true;
  $("btnRunExperiment").disabled = false;
}

function updateLiveMonitor(msg) {
  const algoLabel = ALGO_LABELS[msg.algorithm] || msg.algorithm;
  const phaseLabel = msg.phase === "pso" ? "PSO Tuning" : "ACO";
  $("kpiPhase").textContent = `${algoLabel} (${phaseLabel})`;
  $("kpiIter").textContent = `${msg.iteration} / ${msg.max_iterations} (Exec ${msg.run_index}/${msg.total_runs})`;
  $("kpiElapsed").textContent = `${(msg.elapsed_time || 0).toFixed(2)}s`;

  if (performance && performance.memory) {
    const mb = performance.memory.usedJSHeapSize / (1024 * 1024);
    $("kpiMemory").textContent = `${mb.toFixed(1)} MB`;
  } else {
    $("kpiMemory").textContent = "N/D";
  }

  const pct = Math.min(99, Math.round((msg.iteration / Math.max(1, msg.max_iterations)) * 100));
  $("progressFill").style.width = `${pct}%`;
  $("progressPct").textContent = `${pct}%`;
  $("progressLabel").textContent = `${algoLabel} — ${phaseLabel} (Execução ${msg.run_index}/${msg.total_runs})`;

  if (msg.phase === "pso") {
    $("kpiCurrent").textContent = msg.mean_fitness ? msg.mean_fitness.toFixed(2) : "—";
    $("kpiBest").textContent = msg.best_fitness ? msg.best_fitness.toFixed(2) : "—";
    state.livePsoCurve.push(msg.best_fitness);
    drawLineSeries(
      $("livePsoChart"),
      [{ label: "Melhor Fitness PSO", values: state.livePsoCurve, color: "#264653" }],
      { xLabel: "Geração PSO", yLabel: "Fitness" }
    );
    if (msg.best_params) {
      renderPsoParams(msg.best_params);
    }
  } else {
    $("kpiCurrent").textContent = msg.current_distance ? msg.current_distance.toFixed(2) : "—";
    $("kpiBest").textContent = msg.best_distance ? msg.best_distance.toFixed(2) : "—";
    if (msg.iteration === 1) state.liveAcoCurve = [];
    state.liveAcoCurve.push(msg.best_distance);
    drawLineSeries(
      $("liveAcoChart"),
      [{ label: `${algoLabel}`, values: state.liveAcoCurve, color: ALGO_COLORS[msg.algorithm] || "#1b7f79" }],
      { xLabel: "Iteração ACO", yLabel: "Distância" }
    );
    if (msg.best_params) {
      renderPsoParams(msg.best_params);
    }
  }

  if (state.currentTSP && msg.best_route && msg.best_route.length > 0) {
    const dist = msg.best_distance || msg.best_fitness || 0;
    drawTSPRoute(
      $("liveRouteCanvas"),
      state.currentTSP.cities,
      msg.best_route,
      `${algoLabel} — Melhor Distância: ${dist.toFixed(2)}`
    );
  }
}

function renderPsoParams(p) {
  $("livePsoParams").innerHTML = `
    <span>α: ${Number(p.alpha).toFixed(3)}</span>
    <span>β: ${Number(p.beta).toFixed(3)}</span>
    <span>ρ: ${Number(p.rho).toFixed(3)}</span>
    <span>Q: ${Number(p.q).toFixed(2)}</span>
    <span>na: ${p.num_ants ?? "—"}</span>
  `;
}

function readFormConfig() {
  const numCities = parseInt($("numCities").value, 10);
  const tspSeed = parseInt($("tspSeed").value, 10);
  const numRuns = parseInt($("numRuns").value, 10);
  const acoMaxIter = parseInt($("acoMaxIter").value, 10);
  const acoStag = parseInt($("acoStagnation").value, 10);
  const alpha = parseFloat($("acoAlpha").value);
  const beta = parseFloat($("acoBeta").value);
  const rho = parseFloat($("acoRho").value);
  const q = parseFloat($("acoQ").value);
  const numAnts = parseInt($("acoAnts").value, 10);
  const baseSeed = parseInt($("baseSeed").value, 10);
  const psoParticles = parseInt($("psoParticles").value, 10);
  const psoMaxIter = parseInt($("psoMaxIter").value, 10);
  const psoStag = parseInt($("psoStagnation").value, 10);
  const psoInertia = $("psoInertia").value;
  const psoC1 = parseFloat($("psoC1").value);
  const psoC2 = parseFloat($("psoC2").value);
  const hybridEvalRuns = parseInt($("hybridEvalRuns").value, 10);
  const hybridEvalIter = parseInt($("hybridEvalIter").value, 10);

  const errors = [];
  if (isNaN(numCities) || numCities < 3 || numCities > 100) errors.push("Cidades deve estar entre 3 e 100.");
  if (isNaN(numRuns) || numRuns < 1 || numRuns > 30) errors.push("Execuções deve estar entre 1 e 30.");
  if (isNaN(acoMaxIter) || acoMaxIter < 5) errors.push("Iterações do ACO deve ser >= 5.");
  if (isNaN(rho) || rho <= 0 || rho >= 1) errors.push("Rho (evaporação) deve estar estritamente entre 0 e 1.");
  if (isNaN(q) || q <= 0) errors.push("Q deve ser maior que 0.");
  if (isNaN(numAnts) || numAnts < 2) errors.push("Número de formigas deve ser >= 2.");
  if (isNaN(psoParticles) || psoParticles < 2) errors.push("Partículas do PSO deve ser >= 2.");
  if (isNaN(psoMaxIter) || psoMaxIter < 1) errors.push("Iterações do PSO deve ser >= 1.");

  if (errors.length > 0) {
    return { errors, config: null };
  }

  return {
    errors: [],
    config: {
      experiment_name: $("expName").value.trim() || "experimento_web",
      algorithm: $("algorithmMode").value,
      num_runs: numRuns,
      base_seed: baseSeed,
      tsp: {
        num_cities: numCities,
        seed: tspSeed,
        perimeter: 1000,
      },
      aco: {
        alpha,
        beta,
        rho,
        q,
        num_ants: numAnts,
        initial_pheromone: 0.1,
        max_iterations: acoMaxIter,
        stagnation_limit: acoStag,
      },
      pso: {
        num_particles: psoParticles,
        max_iterations: psoMaxIter,
        stagnation_limit: psoStag,
        inertia_strategy: psoInertia,
        w_start: 0.9,
        w_end: 0.4,
        w_decay: 0.95,
        c1: psoC1,
        c2: psoC2,
        chi: 0.7298,
        use_cache: true,
        seed: 42,
      },
      hybrid_eval_runs: hybridEvalRuns,
      hybrid_eval_max_iterations: hybridEvalIter,
      hybrid_eval_stagnation_limit: Math.max(5, Math.floor(hybridEvalIter / 3)),
      dynamic_adaptation_interval: 8,
      dynamic_swarm_size: 6,
      cooperative_elite_size: 5,
      cooperative_warm_start_strength: 0.5,
      cooperative_elitist_weight: 1.0,
      save_results: false,
      generate_plots: false,
    },
  };
}

function applyConfigToForm(cfg) {
  $("expName").value = cfg.experiment_name || "experimento_web";
  $("algorithmMode").value = cfg.algorithm || "comparative";
  $("numRuns").value = cfg.num_runs ?? 3;
  $("baseSeed").value = cfg.base_seed ?? 1000;
  if (cfg.tsp) {
    $("numCities").value = cfg.tsp.num_cities ?? 15;
    $("tspSeed").value = cfg.tsp.seed ?? 2020;
  }
  if (cfg.aco) {
    $("acoAlpha").value = cfg.aco.alpha ?? 1.0;
    $("acoBeta").value = cfg.aco.beta ?? 2.0;
    $("acoRho").value = cfg.aco.rho ?? 0.3;
    $("acoQ").value = cfg.aco.q ?? 10;
    $("acoAnts").value = cfg.aco.num_ants ?? 15;
    $("acoMaxIter").value = cfg.aco.max_iterations ?? 80;
    $("acoStagnation").value = cfg.aco.stagnation_limit ?? 20;
  }
  if (cfg.pso) {
    $("psoParticles").value = cfg.pso.num_particles ?? 6;
    $("psoMaxIter").value = cfg.pso.max_iterations ?? 5;
    $("psoStagnation").value = cfg.pso.stagnation_limit ?? 4;
    $("psoInertia").value = cfg.pso.inertia_strategy ?? "linear_decay";
    $("psoC1").value = cfg.pso.c1 ?? 2.05;
    $("psoC2").value = cfg.pso.c2 ?? 2.05;
  }
  if (cfg.hybrid_eval_runs) $("hybridEvalRuns").value = cfg.hybrid_eval_runs;
  if (cfg.hybrid_eval_max_iterations) $("hybridEvalIter").value = cfg.hybrid_eval_max_iterations;
  requestPreviewTSP();
}

function requestPreviewTSP() {
  if (!state.workerReady) return;
  const numCities = Math.max(3, Math.min(100, parseInt($("numCities").value, 10) || 15));
  const seed = parseInt($("tspSeed").value, 10) || 2020;
  state.worker.postMessage({ type: "preview_tsp", numCities, seed, perimeter: 1000 });
}

function startExperiment(configOverride = null) {
  if (!state.workerReady) {
    showAlert("Aguarde o carregamento do Pyodide finalizar antes de iniciar o experimento.");
    return;
  }
  let cfg = configOverride;
  if (!cfg) {
    const { errors, config } = readFormConfig();
    const box = $("validationErrors");
    if (errors.length > 0) {
      box.innerHTML = errors.join("<br>");
      box.classList.remove("hidden");
      return;
    }
    box.classList.add("hidden");
    cfg = config;
  }

  showAlert("");
  state.running = true;
  state.paused = false;
  $("btnPauseResume").disabled = false;
  $("btnStopExperiment").disabled = false;
  $("btnRunExperiment").disabled = true;
  $("progressFill").style.width = "0%";
  $("progressPct").textContent = "0%";
  setStatus("running", "Executando experimento no Web Worker...");
  switchView("monitor");

  state.worker.postMessage({ type: "run", config: cfg });
}

function renderResults(data) {
  $("resultsEmpty").classList.add("hidden");
  $("resultsContent").classList.remove("hidden");
  $("btnExportCSV").disabled = false;
  $("btnExportJSON").disabled = false;
  $("resultsSubtitle").textContent =
    `ID: ${data.experiment_id} | ${data.tsp_instance.num_cities} cidades | Tempo total: ${data.total_wall_time_s.toFixed(2)}s`;

  const algos = Object.entries(data.algorithms || {});
  let overallBestAlgo = "";
  let overallBestDist = Infinity;
  algos.forEach(([name, info]) => {
    if (info.best_distance < overallBestDist) {
      overallBestDist = info.best_distance;
      overallBestAlgo = ALGO_LABELS[name] || name;
    }
  });

  $("resultsSummaryCards").innerHTML = `
    <div class="card kpi"><span>Melhor Estratégia</span><strong>${overallBestAlgo}</strong></div>
    <div class="card kpi"><span>Melhor Distância</span><strong>${overallBestDist.toFixed(2)}</strong></div>
    <div class="card kpi"><span>Cidades (Seed)</span><strong>${data.tsp_instance.num_cities} (${data.tsp_instance.seed})</strong></div>
    <div class="card kpi"><span>Tempo Total</span><strong>${data.total_wall_time_s.toFixed(2)}s</strong></div>
  `;

  const statsBody = $("statsTable").querySelector("tbody");
  statsBody.innerHTML = "";
  const compBody = $("compTable").querySelector("tbody");
  compBody.innerHTML = "";

  algos.forEach(([name, info]) => {
    const s = info.statistics;
    const c = info.computational_summary;
    const label = ALGO_LABELS[name] || name;

    const trS = document.createElement("tr");
    trS.innerHTML = `
      <td><strong>${label}</strong></td>
      <td>${s.mean.toFixed(2)}</td>
      <td>${s.median.toFixed(2)}</td>
      <td>${s.std.toFixed(2)}</td>
      <td>${s.variance.toFixed(2)}</td>
      <td>${s.min.toFixed(2)}</td>
      <td>${s.max.toFixed(2)}</td>
      <td>${s.q1.toFixed(2)} / ${s.q3.toFixed(2)}</td>
      <td>[${s.ci95_low.toFixed(2)}, ${s.ci95_high.toFixed(2)}]</td>
    `;
    statsBody.appendChild(trS);

    const trC = document.createElement("tr");
    trC.innerHTML = `
      <td><strong>${label}</strong></td>
      <td>${c.total_time_mean_s.toFixed(4)}</td>
      <td>${c.tuning_time_mean_s.toFixed(4)}</td>
      <td>${c.final_aco_time_mean_s.toFixed(4)}</td>
      <td>${c.total_evaluations_mean.toFixed(1)}</td>
      <td>${c.iterations_mean.toFixed(1)}</td>
    `;
    compBody.appendChild(trC);
  });

  const testsEl = $("statTestsContainer");
  testsEl.innerHTML = "";
  const tests = Object.entries(data.statistical_tests || {});
  if (tests.length === 0) {
    testsEl.innerHTML = `<p class="hint">Execute um modo comparativo (2 ou mais estratégias) para visualizar testes de Wilcoxon e Friedman.</p>`;
  } else {
    tests.forEach(([key, t]) => {
      const div = document.createElement("div");
      div.className = `test-item ${t.significant ? "" : "nonsig"}`;
      div.innerHTML = `
        <strong>${key.replaceAll("_", " ").toUpperCase()}</strong>
        <div>${t.interpretation}</div>
      `;
      testsEl.appendChild(div);
    });
  }
}

function renderAnalysisCharts(data) {
  $("chartsEmpty").classList.add("hidden");
  $("chartsGrid").classList.remove("hidden");

  const algos = Object.entries(data.algorithms || {});

  // 1. Convergência comparativa
  const convSeries = algos.map(([name, info]) => {
    const agg = aggregateCurves(info.runs.map((r) => r.history_best));
    return {
      label: ALGO_LABELS[name] || name,
      values: agg.means,
      stds: agg.stds,
      color: ALGO_COLORS[name] || "#1b7f79",
    };
  });
  drawLineSeries($("chartConvergence"), convSeries, { xLabel: "Iteração ACO", yLabel: "Distância" });

  // 2. Boxplots
  const bpEntries = algos.map(([name, info]) => ({
    label: ALGO_LABELS[name] || name,
    values: info.distances,
    stats: info.statistics,
    color: ALGO_COLORS[name] || "#1b7f79",
  }));
  drawBoxplots($("chartBoxplot"), bpEntries);

  // 3. Convergência PSO
  const psoSeries = [];
  algos.forEach(([name, info]) => {
    const psoHist = info.runs.map((r) => r.pso_history_best).filter((h) => h && h.length > 0);
    if (psoHist.length > 0) {
      const agg = aggregateCurves(psoHist);
      psoSeries.push({
        label: ALGO_LABELS[name] || name,
        values: agg.means,
        stds: agg.stds,
        color: ALGO_COLORS[name] || "#264653",
      });
    }
  });
  drawLineSeries($("chartPso"), psoSeries, { xLabel: "Geração PSO", yLabel: "Fitness" });

  // 4. Custo computacional empilhado
  const costEntries = algos.map(([name, info]) => ({
    label: ALGO_LABELS[name] || name,
    tuning: info.computational_summary.tuning_time_mean_s || 0,
    aco: info.computational_summary.final_aco_time_mean_s || 0,
  }));
  drawStackedCostBars($("chartCost"), costEntries);

  // 5. Melhor rota global TSP
  let bestRoute = [];
  let bestDist = Infinity;
  let bestName = "";
  algos.forEach(([name, info]) => {
    if (info.best_distance < bestDist) {
      bestDist = info.best_distance;
      bestRoute = info.best_route;
      bestName = ALGO_LABELS[name] || name;
    }
  });
  drawTSPRoute(
    $("chartBestRoute"),
    data.tsp_instance.cities,
    bestRoute,
    `${bestName} — Distância Total: ${bestDist.toFixed(2)}`
  );
}

function loadHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
    state.history = raw ? JSON.parse(raw) : [];
  } catch (_) {
    state.history = [];
  }
  renderHistoryTable();
}

function saveToHistory(result) {
  state.history.unshift(result);
  if (state.history.length > 25) state.history = state.history.slice(0, 25);
  try {
    localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(state.history));
  } catch (_) {
    // Limite de quota do navegador
  }
  renderHistoryTable();
}

function renderHistoryTable() {
  $("historyCount").textContent = String(state.history.length);
  const empty = $("historyEmpty");
  const wrap = $("historyTableWrap");
  const tbody = $("historyTable").querySelector("tbody");
  tbody.innerHTML = "";

  if (state.history.length === 0) {
    empty.classList.remove("hidden");
    wrap.classList.add("hidden");
    $("comparePanel").classList.add("hidden");
    return;
  }

  empty.classList.add("hidden");
  wrap.classList.remove("hidden");

  state.history.forEach((item) => {
    const bestDist = Math.min(...Object.values(item.algorithms).map((a) => a.best_distance));
    const tr = document.createElement("tr");
    const checked = state.selectedHistoryIds.has(item.experiment_id) ? "checked" : "";
    tr.innerHTML = `
      <td><input type="checkbox" class="hist-check" data-id="${item.experiment_id}" ${checked}></td>
      <td><code>${item.experiment_id}</code></td>
      <td>${item.experiment_name}</td>
      <td>${item.algorithm_mode}</td>
      <td>${item.tsp_instance.num_cities}</td>
      <td><strong>${bestDist.toFixed(2)}</strong></td>
      <td>
        <button class="btn ghost small hist-view" data-id="${item.experiment_id}">Abrir</button>
        <button class="btn ghost small hist-load" data-id="${item.experiment_id}">Reutilizar Config</button>
        <button class="btn ghost small hist-export" data-id="${item.experiment_id}">JSON</button>
      </td>
    `;
    tbody.appendChild(tr);
  });

  updateCompareButton();
}

function updateCompareButton() {
  const count = state.selectedHistoryIds.size;
  const btn = $("btnCompareSelected");
  btn.textContent = `Comparar Selecionados (${count}/2)`;
  btn.disabled = count !== 2;
}

function compareSelectedHistory() {
  const ids = Array.from(state.selectedHistoryIds);
  const items = ids.map((id) => state.history.find((h) => h.experiment_id === id)).filter(Boolean);
  if (items.length !== 2) return;

  const rows = items.map((item) => {
    const bestAlgo = Object.entries(item.algorithms).sort((a, b) => a[1].best_distance - b[1].best_distance)[0];
    return `
      <tr>
        <td><code>${item.experiment_id}</code></td>
        <td>${item.experiment_name}</td>
        <td>${item.tsp_instance.num_cities}</td>
        <td>${ALGO_LABELS[bestAlgo[0]] || bestAlgo[0]}</td>
        <td>${bestAlgo[1].statistics.mean.toFixed(2)} (±${bestAlgo[1].statistics.std.toFixed(2)})</td>
        <td><strong>${bestAlgo[1].best_distance.toFixed(2)}</strong></td>
        <td>${item.total_wall_time_s.toFixed(2)}s</td>
      </tr>
    `;
  });

  $("compareTableWrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>ID</th><th>Nome</th><th>Cidades</th><th>Melhor Algoritmo</th>
          <th>Média (±DP)</th><th>Melhor Distância</th><th>Tempo Total</th>
        </tr>
      </thead>
      <tbody>${rows.join("")}</tbody>
    </table>
  `;
  $("comparePanel").classList.remove("hidden");
}

function triggerDownload(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

const PRESETS = {
  didatico: {
    experiment_name: "preset_didatico_10c",
    algorithm: "comparative",
    num_runs: 3,
    tsp: { num_cities: 10, seed: 1010, perimeter: 1000 },
    aco: { alpha: 1.0, beta: 2.0, rho: 0.3, q: 10, num_ants: 12, max_iterations: 60, stagnation_limit: 18 },
    pso: { num_particles: 6, max_iterations: 4, stagnation_limit: 3, inertia_strategy: "linear_decay", c1: 2.05, c2: 2.05 },
    hybrid_eval_runs: 2,
    hybrid_eval_max_iterations: 25,
  },
  comparativo: {
    experiment_name: "preset_comparativo_20c",
    algorithm: "comparative",
    num_runs: 5,
    tsp: { num_cities: 20, seed: 2020, perimeter: 1000 },
    aco: { alpha: 1.0, beta: 2.0, rho: 0.3, q: 10, num_ants: 15, max_iterations: 90, stagnation_limit: 22 },
    pso: { num_particles: 6, max_iterations: 5, stagnation_limit: 4, inertia_strategy: "linear_decay", c1: 2.05, c2: 2.05 },
    hybrid_eval_runs: 2,
    hybrid_eval_max_iterations: 35,
  },
  cientifico: {
    experiment_name: "preset_4_estrategias_15c",
    algorithm: "all_strategies",
    num_runs: 3,
    tsp: { num_cities: 15, seed: 1515, perimeter: 1000 },
    aco: { alpha: 1.0, beta: 2.0, rho: 0.3, q: 10, num_ants: 12, max_iterations: 70, stagnation_limit: 20 },
    pso: { num_particles: 6, max_iterations: 4, stagnation_limit: 3, inertia_strategy: "clerc", c1: 2.05, c2: 2.05 },
    hybrid_eval_runs: 2,
    hybrid_eval_max_iterations: 30,
  },
};

function bindEvents() {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.querySelectorAll("[data-goto]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.goto));
  });

  $("advancedModeToggle").addEventListener("change", (e) => {
    document.querySelectorAll(".advanced-only").forEach((el) => {
      el.classList.toggle("hidden", !e.target.checked);
    });
  });

  $("btnPreviewTSP").addEventListener("click", requestPreviewTSP);
  $("numCities").addEventListener("change", requestPreviewTSP);
  $("tspSeed").addEventListener("change", requestPreviewTSP);

  $("experimentForm").addEventListener("submit", (e) => {
    e.preventDefault();
    startExperiment();
  });

  $("btnQuickStart").addEventListener("click", () => {
    applyConfigToForm(PRESETS.didatico);
    startExperiment();
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = PRESETS[btn.dataset.preset];
      if (p) {
        applyConfigToForm(p);
        switchView("config");
      }
    });
  });

  $("btnPauseResume").addEventListener("click", () => {
    if (!state.running) return;
    state.worker.postMessage({ type: state.paused ? "resume" : "pause" });
  });

  $("btnStopExperiment").addEventListener("click", () => {
    if (!state.running) return;
    state.worker.postMessage({ type: "stop" });
  });

  $("btnDownloadConfig").addEventListener("click", () => {
    const { errors, config } = readFormConfig();
    if (errors.length > 0) {
      showAlert(errors.join(" "));
      return;
    }
    triggerDownload(JSON.stringify(config, null, 2), `${config.experiment_name}_config.json`, "application/json");
  });

  $("btnLoadConfig").addEventListener("click", () => $("configFileInput").click());
  $("configFileInput").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const cfg = JSON.parse(await file.text());
      applyConfigToForm(cfg);
      showAlert("");
    } catch (err) {
      showAlert(`Arquivo JSON inválido: ${err.message}`);
    }
  });

  $("btnExportJSON").addEventListener("click", () => {
    if (!state.lastResult) return;
    triggerDownload(
      JSON.stringify(state.lastResult, null, 2),
      `${state.lastResult.experiment_id}.json`,
      "application/json"
    );
  });

  $("btnExportCSV").addEventListener("click", () => {
    if (!state.lastResult || !state.workerReady) return;
    state.worker.postMessage({
      type: "export_csv",
      result: state.lastResult,
      filename: `${state.lastResult.experiment_id}_runs.csv`,
    });
  });

  document.querySelectorAll(".download-chart").forEach((btn) => {
    btn.addEventListener("click", () => {
      const canvas = $(btn.dataset.canvas);
      if (!canvas) return;
      const a = document.createElement("a");
      a.href = canvas.toDataURL("image/png");
      a.download = btn.dataset.name || "grafico.png";
      a.click();
    });
  });

  $("historyTable").addEventListener("click", (e) => {
    const id = e.target.dataset?.id;
    if (!id) return;
    const item = state.history.find((h) => h.experiment_id === id);
    if (!item) return;

    if (e.target.classList.contains("hist-check")) {
      if (e.target.checked) {
        if (state.selectedHistoryIds.size >= 2) {
          e.target.checked = false;
          return;
        }
        state.selectedHistoryIds.add(id);
      } else {
        state.selectedHistoryIds.delete(id);
      }
      updateCompareButton();
    } else if (e.target.classList.contains("hist-view")) {
      state.lastResult = item;
      renderResults(item);
      renderAnalysisCharts(item);
      switchView("results");
    } else if (e.target.classList.contains("hist-load")) {
      applyConfigToForm(item.config);
      switchView("config");
    } else if (e.target.classList.contains("hist-export")) {
      triggerDownload(JSON.stringify(item, null, 2), `${item.experiment_id}.json`, "application/json");
    }
  });

  $("btnCompareSelected").addEventListener("click", compareSelectedHistory);
  $("btnClearHistory").addEventListener("click", () => {
    state.history = [];
    state.selectedHistoryIds.clear();
    localStorage.removeItem(HISTORY_STORAGE_KEY);
    renderHistoryTable();
  });
}

bindEvents();
loadHistory();
initWorker();
