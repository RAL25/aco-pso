/**
 * Web Worker responsável por carregar o Pyodide (WebAssembly), montar os módulos
 * Python puros do pacote `aco_pso` e executar os experimentos fora da thread da UI.
 * Suporta progresso em tempo real, pausa/retomada cooperativa e interrupção imediata.
 */

const PYODIDE_INDEX_URL = "https://cdn.jsdelivr.net/pyodide/v0.27.5/full/";

let pyodide = null;
let bridge = null;
let currentSession = null;
let isPaused = false;
let isStopped = false;
let loopTimer = null;

function ensureDir(fs, dirPath) {
  const parts = dirPath.split("/").filter(Boolean);
  let acc = "";
  for (const part of parts) {
    acc += "/" + part;
    try {
      fs.mkdir(acc);
    } catch (_) {
      // Diretório já existe
    }
  }
}

async function initPyodide() {
  if (pyodide && bridge) {
    return;
  }
  self.postMessage({ type: "status", state: "loading", message: "Baixando runtime Pyodide (WebAssembly)..." });
  importScripts(PYODIDE_INDEX_URL + "pyodide.js");

  pyodide = await loadPyodide({ indexURL: PYODIDE_INDEX_URL });
  self.postMessage({ type: "status", state: "loading", message: "Montando módulos Python aco_pso..." });

  const resp = await fetch("../py/aco_pso_pkg.json");
  if (!resp.ok) {
    throw new Error(`Falha ao carregar bundle Python (HTTP ${resp.status}). Execute scripts/build_web_bundle.py.`);
  }
  const bundle = await resp.json();
  const baseDir = "/home/pyodide";

  for (const [relPath, content] of Object.entries(bundle.files)) {
    const fullPath = `${baseDir}/${relPath}`;
    const parent = fullPath.slice(0, fullPath.lastIndexOf("/"));
    ensureDir(pyodide.FS, parent);
    pyodide.FS.writeFile(fullPath, content, { encoding: "utf8" });
  }

  await pyodide.runPythonAsync(`
import sys
if "/home/pyodide" not in sys.path:
    sys.path.insert(0, "/home/pyodide")
import aco_pso.web_bridge as web_bridge
`);
  bridge = pyodide.globals.get("web_bridge");

  self.postMessage({
    type: "ready",
    pyodideVersion: pyodide.version,
    projectVersion: bridge.get_project_version(),
  });
}

function scheduleNextStep() {
  if (isPaused || isStopped || !currentSession) {
    return;
  }
  loopTimer = setTimeout(() => {
    if (isPaused || isStopped || !currentSession) return;
    try {
      const payloadStr = currentSession.step_json();
      const payload = JSON.parse(payloadStr);

      if (payload.type === "done") {
        currentSession.destroy();
        currentSession = null;
        self.postMessage({ type: "done", result: payload.result });
        return;
      }

      self.postMessage(payload);
      scheduleNextStep();
    } catch (err) {
      if (currentSession) {
        currentSession.destroy();
        currentSession = null;
      }
      self.postMessage({ type: "error", message: String(err) });
    }
  }, 0);
}

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    if (msg.type === "init") {
      await initPyodide();
      return;
    }

    if (!pyodide || !bridge) {
      await initPyodide();
    }

    if (msg.type === "preview_tsp") {
      const jsonStr = bridge.generate_preview_tsp_json(msg.numCities, msg.seed, msg.perimeter || 1000);
      self.postMessage({ type: "preview_tsp", tsp: JSON.parse(jsonStr) });
      return;
    }

    if (msg.type === "run") {
      if (loopTimer) clearTimeout(loopTimer);
      if (currentSession) {
        currentSession.destroy();
        currentSession = null;
      }
      isPaused = false;
      isStopped = false;
      currentSession = bridge.InteractiveExperimentSession(JSON.stringify(msg.config));
      scheduleNextStep();
      return;
    }

    if (msg.type === "pause") {
      isPaused = true;
      if (loopTimer) clearTimeout(loopTimer);
      self.postMessage({ type: "paused" });
      return;
    }

    if (msg.type === "resume") {
      isPaused = false;
      self.postMessage({ type: "resumed" });
      scheduleNextStep();
      return;
    }

    if (msg.type === "stop") {
      isStopped = true;
      isPaused = false;
      if (loopTimer) clearTimeout(loopTimer);
      if (currentSession) {
        currentSession.destroy();
        currentSession = null;
      }
      self.postMessage({ type: "stopped" });
      return;
    }

    if (msg.type === "export_csv") {
      const csvText = bridge.export_runs_csv(JSON.stringify(msg.result));
      self.postMessage({ type: "export_csv", csv: csvText, filename: msg.filename });
    }
  } catch (err) {
    self.postMessage({ type: "error", message: err?.message || String(err) });
  }
};
