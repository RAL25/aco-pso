/**
 * Renderização leve em Canvas 2D (sem dependências externas) para rotas TSP,
 * curvas de convergência com dispersão, boxplots e barras de custo computacional.
 */

export const ALGO_LABELS = {
  aco: "ACO Puro",
  aco_pso: "ACO-PSO Padrão",
  dynamic_hybrid: "ACO-PSO Dinâmico",
  cooperative_hybrid: "ACO-PSO Cooperativo",
};

export const ALGO_COLORS = {
  aco: "#e07a5f",
  aco_pso: "#1b7f79",
  dynamic_hybrid: "#457b9d",
  cooperative_hybrid: "#8d5b96",
};

function clearCanvas(canvas) {
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  return ctx;
}

export function drawTSPRoute(canvas, cities, route = [], subtitle = "") {
  const ctx = clearCanvas(canvas);
  const w = canvas.width;
  const h = canvas.height;
  const pad = 34;

  if (!cities || cities.length === 0) {
    ctx.fillStyle = "#6b7c8a";
    ctx.font = "14px sans-serif";
    ctx.fillText("Nenhuma instância TSP carregada.", 20, h / 2);
    return;
  }

  const xs = cities.map((c) => c[0]);
  const ys = cities.map((c) => c[1]);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs) || 1;
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys) || 1;
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;

  const mapX = (x) => pad + ((x - minX) / spanX) * (w - 2 * pad);
  const mapY = (y) => h - pad - ((y - minY) / spanY) * (h - 2 * pad);

  // Grade suave
  ctx.strokeStyle = "#eef3f7";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const gx = pad + (i / 4) * (w - 2 * pad);
    const gy = pad + (i / 4) * (h - 2 * pad);
    ctx.beginPath();
    ctx.moveTo(gx, pad);
    ctx.lineTo(gx, h - pad);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(pad, gy);
    ctx.lineTo(w - pad, gy);
    ctx.stroke();
  }

  // Rota fechada
  if (route && route.length > 1) {
    ctx.strokeStyle = "#1b7f79";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    const first = cities[route[0]];
    ctx.moveTo(mapX(first[0]), mapY(first[1]));
    for (let i = 1; i < route.length; i++) {
      const pt = cities[route[i]];
      ctx.lineTo(mapX(pt[0]), mapY(pt[1]));
    }
    ctx.lineTo(mapX(first[0]), mapY(first[1]));
    ctx.stroke();
  }

  // Cidades
  cities.forEach((pt, idx) => {
    const cx = mapX(pt[0]);
    const cy = mapY(pt[1]);
    const isStart = route && route.length > 0 && route[0] === idx;
    ctx.beginPath();
    ctx.arc(cx, cy, isStart ? 6 : 4.2, 0, Math.PI * 2);
    ctx.fillStyle = isStart ? "#e63946" : "#16232e";
    ctx.fill();

    if (cities.length <= 35) {
      ctx.fillStyle = "#415466";
      ctx.font = "10px sans-serif";
      ctx.fillText(String(idx), cx + 6, cy - 4);
    }
  });

  if (subtitle) {
    ctx.fillStyle = "#16232e";
    ctx.font = "bold 12px sans-serif";
    ctx.fillText(subtitle, pad, 19);
  }
}

export function drawLineSeries(canvas, seriesList, { xLabel = "Iteração", yLabel = "Distância" } = {}) {
  const ctx = clearCanvas(canvas);
  const w = canvas.width;
  const h = canvas.height;
  const padL = 62;
  const padR = 20;
  const padT = 26;
  const padB = 34;

  const nonEmpty = seriesList.filter((s) => s.values && s.values.length > 0);
  if (nonEmpty.length === 0) {
    ctx.fillStyle = "#6b7c8a";
    ctx.font = "13px sans-serif";
    ctx.fillText("Sem dados disponíveis para este gráfico.", padL, h / 2);
    return;
  }

  let minY = Infinity;
  let maxY = -Infinity;
  let maxLen = 1;
  nonEmpty.forEach((s) => {
    maxLen = Math.max(maxLen, s.values.length);
    s.values.forEach((v, i) => {
      const std = s.stds ? s.stds[i] || 0 : 0;
      minY = Math.min(minY, v - std);
      maxY = Math.max(maxY, v + std);
    });
  });

  if (minY === maxY) {
    minY -= 1;
    maxY += 1;
  }
  const marginY = (maxY - minY) * 0.08;
  minY -= marginY;
  maxY += marginY;

  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const toX = (i) => padL + (maxLen > 1 ? (i / (maxLen - 1)) * plotW : plotW / 2);
  const toY = (v) => padT + ((maxY - v) / (maxY - minY)) * plotH;

  // Eixos e grade
  ctx.strokeStyle = "#e6edf3";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#586978";
  ctx.font = "11px sans-serif";
  for (let i = 0; i <= 4; i++) {
    const val = minY + ((4 - i) / 4) * (maxY - minY);
    const y = padT + (i / 4) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillText(val.toFixed(1), 6, y + 4);
  }

  ctx.strokeStyle = "#9fb0bf";
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, h - padB);
  ctx.lineTo(w - padR, h - padB);
  ctx.stroke();

  // Séries + banda de desvio
  nonEmpty.forEach((s) => {
    const color = s.color || "#1b7f79";
    if (s.stds && s.stds.some((d) => d > 0)) {
      ctx.beginPath();
      s.values.forEach((v, i) => {
        const x = toX(i);
        const y = toY(v + (s.stds[i] || 0));
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      for (let i = s.values.length - 1; i >= 0; i--) {
        ctx.lineTo(toX(i), toY(s.values[i] - (s.stds[i] || 0)));
      }
      ctx.closePath();
      ctx.fillStyle = `${color}28`;
      ctx.fill();
    }

    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    s.values.forEach((v, i) => {
      const x = toX(i);
      const y = toY(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });

  // Legenda
  let legX = padL;
  nonEmpty.forEach((s) => {
    ctx.fillStyle = s.color || "#1b7f79";
    ctx.fillRect(legX, 8, 12, 8);
    ctx.fillStyle = "#16232e";
    ctx.font = "11px sans-serif";
    ctx.fillText(s.label, legX + 16, 16);
    legX += ctx.measureText(s.label).width + 32;
  });

  ctx.fillStyle = "#586978";
  ctx.fillText(xLabel, w / 2 - 20, h - 8);
  ctx.fillText(yLabel, 6, 16);
}

export function drawBoxplots(canvas, algoEntries) {
  const ctx = clearCanvas(canvas);
  const w = canvas.width;
  const h = canvas.height;
  const padL = 62;
  const padR = 20;
  const padT = 26;
  const padB = 40;

  if (!algoEntries || algoEntries.length === 0) return;

  const allVals = algoEntries.flatMap((e) => e.values);
  let minY = Math.min(...allVals);
  let maxY = Math.max(...allVals);
  if (minY === maxY) {
    minY -= 1;
    maxY += 1;
  }
  const margin = (maxY - minY) * 0.1;
  minY -= margin;
  maxY += margin;

  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const toY = (v) => padT + ((maxY - v) / (maxY - minY)) * plotH;

  ctx.strokeStyle = "#e6edf3";
  ctx.fillStyle = "#586978";
  ctx.font = "11px sans-serif";
  for (let i = 0; i <= 4; i++) {
    const val = minY + ((4 - i) / 4) * (maxY - minY);
    const y = padT + (i / 4) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillText(val.toFixed(1), 6, y + 4);
  }

  const slotW = plotW / algoEntries.length;
  const boxW = Math.min(54, slotW * 0.45);

  algoEntries.forEach((entry, idx) => {
    const cx = padL + slotW * (idx + 0.5);
    const s = entry.stats;
    const col = entry.color || "#1b7f79";

    // Bigodes
    ctx.strokeStyle = "#334756";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(cx, toY(s.min));
    ctx.lineTo(cx, toY(s.max));
    ctx.moveTo(cx - boxW / 3, toY(s.min));
    ctx.lineTo(cx + boxW / 3, toY(s.min));
    ctx.moveTo(cx - boxW / 3, toY(s.max));
    ctx.lineTo(cx + boxW / 3, toY(s.max));
    ctx.stroke();

    // Caixa Q1-Q3
    const yQ3 = toY(s.q3);
    const yQ1 = toY(s.q1);
    ctx.fillStyle = `${col}99`;
    ctx.fillRect(cx - boxW / 2, yQ3, boxW, Math.max(3, yQ1 - yQ3));
    ctx.strokeStyle = col;
    ctx.strokeRect(cx - boxW / 2, yQ3, boxW, Math.max(3, yQ1 - yQ3));

    // Mediana
    ctx.strokeStyle = "#102433";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(cx - boxW / 2, toY(s.median));
    ctx.lineTo(cx + boxW / 2, toY(s.median));
    ctx.stroke();

    // Rótulo
    ctx.fillStyle = "#16232e";
    ctx.font = "11px sans-serif";
    const textW = ctx.measureText(entry.label).width;
    ctx.fillText(entry.label, cx - textW / 2, h - 14);
  });
}

export function drawStackedCostBars(canvas, costEntries) {
  const ctx = clearCanvas(canvas);
  const w = canvas.width;
  const h = canvas.height;
  const padL = 62;
  const padR = 20;
  const padT = 32;
  const padB = 40;

  if (!costEntries || costEntries.length === 0) return;

  const maxTotal = Math.max(...costEntries.map((c) => c.tuning + c.aco), 0.001) * 1.15;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const toY = (v) => padT + ((maxTotal - v) / maxTotal) * plotH;

  ctx.strokeStyle = "#e6edf3";
  ctx.fillStyle = "#586978";
  ctx.font = "11px sans-serif";
  for (let i = 0; i <= 4; i++) {
    const val = ((4 - i) / 4) * maxTotal;
    const y = padT + (i / 4) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillText(`${val.toFixed(2)}s`, 6, y + 4);
  }

  const slotW = plotW / costEntries.length;
  const barW = Math.min(60, slotW * 0.48);

  costEntries.forEach((c, idx) => {
    const x = padL + slotW * (idx + 0.5) - barW / 2;
    const base = padT + plotH;
    const acoH = (c.aco / maxTotal) * plotH;
    const tuneH = (c.tuning / maxTotal) * plotH;

    ctx.fillStyle = "#1b7f79";
    ctx.fillRect(x, base - acoH, barW, acoH);
    ctx.fillStyle = "#f4a261";
    ctx.fillRect(x, base - acoH - tuneH, barW, tuneH);

    ctx.fillStyle = "#16232e";
    ctx.font = "11px sans-serif";
    const tw = ctx.measureText(c.label).width;
    ctx.fillText(c.label, x + barW / 2 - tw / 2, h - 14);
  });

  ctx.fillStyle = "#1b7f79";
  ctx.fillRect(padL, 8, 12, 10);
  ctx.fillStyle = "#16232e";
  ctx.fillText("ACO Final (s)", padL + 16, 17);
  ctx.fillStyle = "#f4a261";
  ctx.fillRect(padL + 115, 8, 12, 10);
  ctx.fillStyle = "#16232e";
  ctx.fillText("Otimização PSO (s)", padL + 131, 17);
}

export function aggregateCurves(curves) {
  const valid = (curves || []).filter((c) => c && c.length > 0);
  if (valid.length === 0) return { means: [], stds: [] };
  const maxLen = Math.max(...valid.map((c) => c.length));
  const means = [];
  const stds = [];
  for (let i = 0; i < maxLen; i++) {
    const vals = valid.map((c) => (i < c.length ? c[i] : c[c.length - 1]));
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
    const variance =
      vals.length > 1
        ? vals.reduce((acc, v) => acc + (v - mean) ** 2, 0) / (vals.length - 1)
        : 0;
    means.push(mean);
    stds.push(Math.sqrt(variance));
  }
  return { means, stds };
}
