(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const ACTIVATION_VARS = {
    input: "--p-1",
    bias: "--p-2",
    output: "--p-6",
    linear: "--p-1",
    sigmoid: "--p-3",
    tanh: "--p-4",
    relu: "--p-9",
    gaussian: "--p-8",
    sin: "--p-7",
    cos: "--p-10",
    abs: "--p-5",
    mult: "--p-2",
    add: "--p-1",
  };
  const ACTIVATION_SYMBOLS = {
    linear: "-",
    sigmoid: "σ",
    tanh: "tanh",
    relu: "relu",
    gaussian: "G",
    sin: "sin",
    cos: "cos",
    abs: "|x|",
    mult: "x",
    add: "+",
  };
  const HEAT_NEGATIVE = [85, 169, 238];
  const HEAT_ZERO = [42, 52, 66];
  const HEAT_POSITIVE = [238, 85, 87];

  let api = null;
  let state = null;
  let busy = false;
  let selectedTick = null;
  let presets = [];
  let statusTimer = null;

  const el = {
    loading: document.getElementById("loading"),
    status: document.getElementById("status"),
    trainingBadge: document.getElementById("trainingBadge"),
    taskPairs: document.getElementById("taskPairs"),
    statAccuracy: document.getElementById("statAccuracy"),
    statLoss: document.getElementById("statLoss"),
    statEpochs: document.getElementById("statEpochs"),
    statNetwork: document.getElementById("statNetwork"),
    statCPPN: document.getElementById("statCPPN"),
    statMemory: document.getElementById("statMemory"),
    trainButton: document.getElementById("trainButton"),
    resetTrainingButton: document.getElementById("resetTrainingButton"),
    episodeList: document.getElementById("episodeList"),
    controllerGraphSummary: document.getElementById("controllerGraphSummary"),
    cppnGraphSummary: document.getElementById("cppnGraphSummary"),
    controllerGraph: document.getElementById("controllerGraph"),
    cppnGraph: document.getElementById("cppnGraph"),
    tickToolbar: document.getElementById("tickToolbar"),
    traceButtons: document.getElementById("traceButtons"),
    replaySummary: document.getElementById("replaySummary"),
    replayRole: document.getElementById("replayRole"),
    replayDetails: document.getElementById("replayDetails"),
    memorySummary: document.getElementById("memorySummary"),
    memoryBadge: document.getElementById("memoryBadge"),
    memoryHeatmap: document.getElementById("memoryHeatmap"),
    heatMin: document.getElementById("heatMin"),
    heatMax: document.getElementById("heatMax"),
    usageBars: document.getElementById("usageBars"),
    writeWeights: document.getElementById("writeWeights"),
    readWeights: document.getElementById("readWeights"),
    lastAction: document.getElementById("lastAction"),
    queryForm: document.getElementById("queryForm"),
    opRead: document.getElementById("opRead"),
    opWrite: document.getElementById("opWrite"),
    presetSelect: document.getElementById("presetSelect"),
    keyInput: document.getElementById("keyInput"),
    valueInput: document.getElementById("valueInput"),
    strengthInput: document.getElementById("strengthInput"),
    addressing: document.getElementById("addressing"),
    overwrite: document.getElementById("overwrite"),
    applyButton: document.getElementById("applyButton"),
    restoreButton: document.getElementById("restoreButton"),
  };

  function setStatus(message, isError = false) {
    if (statusTimer) {
      clearTimeout(statusTimer);
      statusTimer = null;
    }
    el.status.textContent = message || "";
    el.status.classList.toggle("error", Boolean(isError));
    el.status.hidden = !message;
    if (message && !isError) {
      statusTimer = setTimeout(() => {
        el.status.hidden = true;
      }, 5000);
    }
  }

  function call(method, ...args) {
    if (!api || typeof api[method] !== "function") {
      throw new Error(`WASM API method ${method} is unavailable`);
    }
    const response = JSON.parse(api[method](...args));
    if (!response.ok) {
      throw new Error(response.error || `${method} failed`);
    }
    return response;
  }

  function waitForAPI() {
    return new Promise((resolve, reject) => {
      const started = performance.now();
      const check = () => {
        if (window.goneatMemoryInspector) {
          resolve(window.goneatMemoryInspector);
          return;
        }
        if (performance.now() - started > 15000) {
          reject(new Error("Timed out waiting for the Go WebAssembly bridge"));
          return;
        }
        setTimeout(check, 20);
      };
      check();
    });
  }

  async function loadWasm() {
    if (typeof Go !== "function") {
      throw new Error("wasm_exec.js did not load (Go runtime is missing)");
    }
    const go = new Go();
    let instance = null;
    try {
      const loaded = await WebAssembly.instantiateStreaming(fetch("memory_inspector.wasm"), go.importObject);
      instance = loaded.instance;
    } catch (streamingError) {
      const response = await fetch("memory_inspector.wasm");
      if (!response.ok) {
        throw new Error(`Failed to fetch memory_inspector.wasm: HTTP ${response.status}`);
      }
      const bytes = await response.arrayBuffer();
      const loaded = await WebAssembly.instantiate(bytes, go.importObject);
      instance = loaded.instance;
    }
    go.run(instance);
    api = await waitForAPI();
  }

  function formatNumber(value, digits = 3) {
    if (!Number.isFinite(Number(value))) return "-";
    const number = Number(value);
    if (Math.abs(number) < 0.5 * 10 ** -digits) {
      return (0).toFixed(digits);
    }
    return number.toFixed(digits);
  }

  function formatSigned(value, digits = 3) {
    if (!Number.isFinite(Number(value))) return "-";
    const number = Number(value);
    const text = formatNumber(number, digits);
    return number > 0 ? `+${text}` : text;
  }

  function formatPercent(value) {
    if (!Number.isFinite(Number(value))) return "-";
    return `${(Number(value) * 100).toFixed(1)}%`;
  }

  function vectorText(values, digits = 3) {
    return `[${(values || []).map((value) => formatSigned(value, digits)).join(", ")}]`;
  }

  function parseVector(text, expected, label) {
    const parts = String(text).split(/[\s,]+/).map((part) => part.trim()).filter(Boolean);
    if (parts.length !== expected) {
      throw new Error(`${label} needs ${expected} comma-separated values, got ${parts.length}`);
    }
    const values = parts.map((part) => Number(part));
    if (values.some((value) => !Number.isFinite(value))) {
      throw new Error(`${label} contains a value that is not a finite number`);
    }
    return values;
  }

  function cssValue(name, fallback) {
    const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return value || fallback;
  }

  function cssRgb(name, fallback) {
    const value = cssValue(name, "");
    if (!value) return fallback;
    const parts = value.split(",").map((part) => Number(part.trim()));
    if (parts.length !== 3 || parts.some((part) => !Number.isFinite(part))) return fallback;
    return parts;
  }


  function svgElement(name, attributes = {}) {
    const node = document.createElementNS(SVG_NS, name);
    for (const [key, value] of Object.entries(attributes)) {
      if (value !== null && value !== undefined && value !== "") {
        node.setAttribute(key, String(value));
      }
    }
    return node;
  }

  function activationColor(node) {
    if (node.type === "input") return cssValue(ACTIVATION_VARS.input, "#55a9ee");
    if (node.type === "bias") return cssValue(ACTIVATION_VARS.bias, "#5d55ee");
    if (node.type === "output") return cssValue(ACTIVATION_VARS.output, "#ee5557");
    return cssValue(ACTIVATION_VARS[node.activation] || ACTIVATION_VARS.linear, "#55a9ee");
  }

  function slotText(slot, key) {
    const keyInfo = state.keys.find((item) => item.name === key);
    if (!keyInfo) return `${key} (${slot})`;
    return `${key} = (${formatSigned(keyInfo.x, 0)}, ${formatSigned(keyInfo.y, 0)})`;
  }

  function currentEpisode() {
    return state.episodes[state.trace_index] || null;
  }

  function renderTask() {
    const episode = currentEpisode();
    el.taskPairs.replaceChildren();
    if (!episode) return;
    const writeA = episode.write_a.split(" = ");
    const writeB = episode.write_b.split(" = ");
    const rows = [
      { verb: "Write", key: writeA[0], text: `value ${writeA[1] ?? "?"}`, isQuery: false },
      { verb: "Write", key: writeB[0], text: `value ${writeB[1] ?? "?"}`, isQuery: false },
      { verb: "Query", key: episode.query, text: `recall target ${episode.target}`, isQuery: true },
    ];
    for (const item of rows) {
      const row = document.createElement("div");
      row.className = `task-pair${item.isQuery ? " query" : ""}`;
      const left = document.createElement("span");
      const keyBadge = document.createElement("span");
      keyBadge.className = "key-name";
      keyBadge.textContent = item.key;
      const description = document.createElement("span");
      description.textContent = item.text;
      left.append(keyBadge, description);
      const right = document.createElement("strong");
      right.textContent = item.verb;
      row.append(left, right);
      el.taskPairs.append(row);
    }

    el.episodeList.replaceChildren();
    for (const item of state.episodes) {
      const row = document.createElement("div");
      row.className = "episode-row";
      const index = document.createElement("span");
      index.textContent = String(item.index + 1).padStart(2, "0");
      const text = document.createElement("span");
      const title = document.createElement("strong");
      title.textContent = `${item.write_a} · ${item.write_b}`;
      text.append(title, document.createTextNode(` · query ${item.query} → ${item.target}`));
      row.append(index, text);
      el.episodeList.append(row);
    }
  }

  function updateStats() {
    const stats = state.stats;
    el.statAccuracy.textContent = formatPercent(stats.accuracy);
    el.statLoss.textContent = formatNumber(stats.loss, 4);
    el.statEpochs.textContent = `${stats.epochs} / ${stats.target_epochs}`;
    el.statNetwork.textContent = `${stats.nodes} nodes · ${stats.connections} links`;
    el.statCPPN.textContent = `${stats.cppn_nodes} nodes · ${stats.cppn_connections} links`;
    el.statMemory.textContent = `${state.memory.slots} slots · ${state.memory.width} features`;
    el.memorySummary.textContent = `${state.memory.slots} slots × ${state.memory.width} features · ${state.memory.read_heads} read head · ${state.memory.initialization} init · floor ${state.memory.magnitude_floor}`;

    el.trainingBadge.textContent = stats.trained ? "trained" : "untrained";
    el.trainingBadge.className = `badge${stats.trained ? "" : " neutral"}`;
    if (stats.trained) {
      el.trainButton.textContent = "Model trained";
    } else if (stats.epochs > 0) {
      el.trainButton.textContent = "Continue training";
    } else {
      el.trainButton.textContent = "Train model";
    }
    updateBusyUI();
  }

  function updateBusyUI() {
    const stats = state.stats;
    el.trainButton.disabled = busy || stats.trained;
    el.resetTrainingButton.disabled = busy;
    el.applyButton.disabled = busy;
    el.restoreButton.disabled = busy;
    el.presetSelect.disabled = busy;
  }

  function renderTraceButtons() {
    if (!state || !Array.isArray(state.trace) || state.trace.length === 0) {
      el.traceButtons.replaceChildren();
      el.replayRole.textContent = "-";
      el.replayDetails.textContent = "-";
      return;
    }
    el.traceButtons.replaceChildren();
    state.trace.forEach((step) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = `tick-button${selectedTick === step.tick ? " active" : ""}`;
      const shortRole = step.role.replace(/ \(expect.*\)$/, "");
      button.textContent = `${step.tick} · ${shortRole}`;
      button.addEventListener("click", () => {
        selectedTick = step.tick;
        renderControllerGraph();
        renderTraceButtons();
      });
      el.traceButtons.append(button);
    });
    const step = state.trace[selectedTick] || state.trace[state.trace.length - 1];
    el.replayRole.textContent = `Tick ${step.tick}: ${step.role}`;
    const topRead = topSlot(step.state_after.read_weighting, state.memory.read_heads);
    el.replayDetails.textContent = `action ${step.action} · readout ${vectorText(step.readout)} · top read slot ${topRead}`;
  }

  function topSlot(weighting, heads = 1) {
    if (!Array.isArray(weighting) || weighting.length === 0) return "-";
    const slots = weighting.length / heads;
    let best = 0;
    let bestValue = -Infinity;
    for (let slot = 0; slot < slots; slot++) {
      const value = weighting[slot] || 0;
      if (value > bestValue) {
        bestValue = value;
        best = slot;
      }
    }
    return `${best} (${formatNumber(bestValue, 3)})`;
  }

  function renderControllerGraph() {
    if (!state) return;
    const graph = state.trace[selectedTick]?.graph || state.graph || {};
    el.controllerGraphSummary.textContent = graph.node_count !== undefined ? `${graph.node_count} nodes · ${graph.link_count} connections` : "- nodes · - connections";
    drawNetworkGraph(el.controllerGraph, graph);
  }

  function renderGraphs() {
    if (!state) return;
    renderControllerGraph();
    const cppn = state.cppn_graph || {};
    el.cppnGraphSummary.textContent = cppn.node_count !== undefined ? `${cppn.node_count} nodes · ${cppn.link_count} connections` : "- nodes · - connections";
    drawNetworkGraph(el.cppnGraph, cppn);
  }

  function drawNetworkGraph(svg, graph) {
    svg.replaceChildren();
    const nodes = graph.nodes || [];
    const connections = graph.connections || [];
    if (nodes.length === 0) {
      const text = svgElement("text", {
        x: 410,
        y: 330,
        "text-anchor": "middle",
        fill: cssValue("--muted-text", "#93a4bd"),
        "font-size": 14,
      });
      text.textContent = "No network yet";
      svg.append(text);
      return;
    }

    const defs = svgElement("defs");
    const marker = svgElement("marker", {
      id: "network-arrow",
      viewBox: "0 -5 10 10",
      refX: 8,
      refY: 0,
      markerWidth: 6,
      markerHeight: 6,
      orient: "auto",
    });
    marker.append(svgElement("path", { d: "M0,-4L10,0L0,4", fill: cssValue("--edge-arrow", "#b8c4d6") }));
    defs.append(marker);
    svg.append(defs);

    const width = 820;
    const height = 660;
    const left = 164;
    const right = 642;
    const top = 24;
    const bottom = 636;
    const columnGroups = new Map();
    for (const node of nodes) {
      if (!columnGroups.has(node.column)) columnGroups.set(node.column, []);
      columnGroups.get(node.column).push(node);
    }
    const columns = [...columnGroups.keys()].sort((a, b) => a - b);
    const maxColumn = Math.max(...columns);
    const positions = new Map();

    for (const column of columns) {
      const group = columnGroups.get(column);
      group.sort((a, b) => a.id - b.id);
      const x = columns.length === 1 ? width / 2 : left + ((right - left) * column) / Math.max(1, maxColumn);
      const spacing = Math.min(29, (bottom - top) / Math.max(1, group.length - 1));
      const total = spacing * Math.max(0, group.length - 1);
      const start = (top + bottom) / 2 - total / 2;
      group.forEach((node, index) => {
        positions.set(node.id, { x, y: start + spacing * index, node });
      });
    }

    const edgeLayer = svgElement("g");
    for (const connection of connections) {
      const source = positions.get(connection.in);
      const target = positions.get(connection.out);
      if (!source || !target) continue;
      const dx = target.x - source.x;
      const dy = target.y - source.y;
      const length = Math.hypot(dx, dy) || 1;
      const ux = dx / length;
      const uy = dy / length;
      const sourceRadius = nodeRadius(source.node);
      const targetRadius = nodeRadius(target.node);
      const x1 = source.x + ux * (sourceRadius + 3);
      const y1 = source.y + uy * (sourceRadius + 3);
      const x2 = target.x - ux * (targetRadius + 7);
      const y2 = target.y - uy * (targetRadius + 7);
      const weight = Number(connection.weight) || 0;
      const positive = weight >= 0;
      const path = svgElement("path", {
        d: `M ${x1.toFixed(1)} ${y1.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)}`,
        fill: "none",
        stroke: positive ? cssValue("--edge-positive", "#55a9ee") : cssValue("--edge-negative", "#e25252"),
        "stroke-width": Math.max(0.7, Math.min(4, 0.7 + Math.log1p(Math.abs(weight)) * 1.05)).toFixed(2),
        "stroke-opacity": connection.enabled ? Math.min(0.7, 0.18 + Math.abs(weight) * 0.08).toFixed(2) : "0.14",
        "stroke-dasharray": connection.enabled ? "" : "5 5",
        "marker-end": connection.enabled ? "url(#network-arrow)" : "",
      });
      const title = svgElement("title");
      title.textContent = `#${connection.innovation}: ${formatNumber(weight, 4)}${connection.enabled ? "" : " (disabled)"}`;
      path.append(title);
      edgeLayer.append(path);
    }
    svg.append(edgeLayer);

    const nodeLayer = svgElement("g");
    for (const { x, y, node: data } of positions.values()) {
      const radius = nodeRadius(data);
      const isInputSide = data.type === "input" || data.type === "bias";
      const group = svgElement("g", { opacity: data.used ? 1 : 0.42 });
      const circle = svgElement("circle", {
        cx: x,
        cy: y,
        r: radius,
        fill: data.used ? activationColor(data) : cssValue("--disabled-bg", "#304050"),
        stroke: data.type === "output" ? cssValue("--main-text", "#ffffff") : cssValue("--node-outline", "#151515"),
        "stroke-width": data.type === "output" ? 2.2 : 1.6,
        "stroke-dasharray": data.used ? "" : "3 3",
      });
      const title = svgElement("title");
      title.textContent = `${data.label} (${data.type}) #${data.id} · ${data.activation} · activation ${formatNumber(data.value, 4)}`;
      circle.append(title);
      group.append(circle);

      let symbol = ACTIVATION_SYMBOLS[data.activation] || "?";
      if (isInputSide) symbol = "";
      if (data.type === "output") symbol = ACTIVATION_SYMBOLS[data.activation] || "out";
      if (symbol) {
        const symbolText = svgElement("text", {
          x,
          y: y + 1,
          "text-anchor": "middle",
          "dominant-baseline": "middle",
          fill: "#101018",
          "font-size": symbol.length > 3 ? 6.5 : symbol.length > 2 ? 7.5 : 10,
          "font-weight": 700,
          "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
        });
        symbolText.textContent = symbol;
        group.append(symbolText);
      }

      if (isInputSide) {
        const label = svgElement("text", {
          x: x - radius - 6,
          y: y + 3,
          "text-anchor": "end",
          fill: cssValue("--muted-text", "#b8c4d6"),
          "font-size": 8.5,
          "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
        });
        label.textContent = data.label;
        group.append(label);
      } else if (data.type === "output") {
        const label = svgElement("text", {
          x: x + radius + 7,
          y: y,
          fill: cssValue("--main-text", "#ffffff"),
          "font-size": 9,
          "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
        });
        label.textContent = data.label;
        const value = svgElement("text", {
          x: x + radius + 7,
          y: y + 11,
          fill: cssValue("--muted-text", "#b8c4d6"),
          "font-size": 8.5,
          "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
        });
        value.textContent = formatSigned(data.value, 3);
        group.append(label, value);
      } else {
        const label = svgElement("text", {
          x,
          y: y + radius + 11,
          "text-anchor": "middle",
          fill: cssValue("--muted-text", "#b8c4d6"),
          "font-size": 7.5,
          "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
        });
        label.textContent = data.activation;
        group.append(label);
      }
      nodeLayer.append(group);
    }
    svg.append(nodeLayer);
  }

  function nodeRadius(node) {
    if (node.type === "input" || node.type === "bias") return 10;
    if (node.type === "output") return 12;
    return 12;
  }

  function interpolateColor(from, to, t) {
    const mix = from.map((value, index) => Math.round(value + (to[index] - value) * t));
    return `rgb(${mix[0]}, ${mix[1]}, ${mix[2]})`;
  }

  function heatColor(value, maxAbs) {
    const zero = cssRgb("--heat-zero", HEAT_ZERO);
    const negative = cssRgb("--heat-negative", HEAT_NEGATIVE);
    const positive = cssRgb("--heat-positive", HEAT_POSITIVE);
    if (!Number.isFinite(value) || maxAbs <= 0) {
      return `rgb(${zero.join(", ")})`;
    }
    const t = Math.max(-1, Math.min(1, value / maxAbs));
    if (t < 0) return interpolateColor(zero, negative, Math.abs(t));
    return interpolateColor(zero, positive, t);
  }

  function setOf(list) {
    return new Set((list || []).map((value) => Number(value)));
  }

  function renderHeatmap() {
    const svg = el.memoryHeatmap;
    svg.replaceChildren();
    const memory = state.inspector.state;
    const slots = state.memory.slots;
    const width = state.memory.width;
    const action = state.inspector.last_action || null;
    const changed = new Set((action?.changed_cells || []).map((item) => `${item.slot}:${item.dim}`));
    const writtenSlots = setOf(action?.written_slots);
    const readSlots = setOf(action?.read_slots);
    const maxAbs = Math.max(0.05, ...memory.memory.map((value) => Math.abs(Number(value) || 0)));
    el.heatMin.textContent = formatSigned(-maxAbs, 2);
    el.heatMax.textContent = formatSigned(maxAbs, 2);

    const cellW = 70;
    const cellH = 48;
    const gapX = 10;
    const gapY = 10;
    const left = 76;
    const top = 34;
    const widthPx = left + width * cellW + Math.max(0, width - 1) * gapX + 14;
    const heightPx = top + slots * cellH + Math.max(0, slots - 1) * gapY + 12;
    svg.setAttribute("viewBox", `0 0 ${widthPx} ${heightPx}`);

    for (let dim = 0; dim < width; dim++) {
      const label = svgElement("text", {
        x: left + dim * (cellW + gapX) + cellW / 2,
        y: 18,
        "text-anchor": "middle",
        fill: cssValue("--muted-text", "#b8c4d6"),
        "font-size": 10,
        "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
      });
      label.textContent = `feature ${dim}`;
      svg.append(label);
    }

    for (let slot = 0; slot < slots; slot++) {
      const y = top + slot * (cellH + gapY);
      const activeWrite = writtenSlots.has(slot);
      const activeRead = readSlots.has(slot);
      if (activeWrite || activeRead) {
        svg.append(svgElement("rect", {
          x: left - 6,
          y: y - 5,
          width: width * cellW + Math.max(0, width - 1) * gapX + 12,
          height: cellH + 10,
          rx: 8,
          fill: activeWrite ? "rgba(255, 224, 102, 0.14)" : "rgba(85, 238, 215, 0.12)",
          stroke: activeWrite ? cssValue("--highlight-write", "#ffe066") : cssValue("--highlight-read", "#55eed7"),
          "stroke-width": 1.5,
          "stroke-dasharray": "5 4",
        }));
      }

      const rowLabel = svgElement("text", {
        x: left - 14,
        y: y + cellH / 2 + 4,
        "text-anchor": "end",
        fill: activeWrite
          ? cssValue("--highlight-write", "#ffe066")
          : activeRead
            ? cssValue("--highlight-read", "#55eed7")
            : cssValue("--muted-text", "#b8c4d6"),
        "font-size": 10.5,
        "font-weight": activeWrite || activeRead ? 700 : 500,
        "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
      });
      rowLabel.textContent = `slot ${slot}`;
      svg.append(rowLabel);

      for (let dim = 0; dim < width; dim++) {
        const index = slot * width + dim;
        const value = Number(memory.memory[index]) || 0;
        const x = left + dim * (cellW + gapX);
        const isChanged = changed.has(`${slot}:${dim}`);
        const cell = svgElement("rect", {
          x,
          y,
          width: cellW,
          height: cellH,
          rx: 6,
          fill: heatColor(value, maxAbs),
          stroke: isChanged ? cssValue("--highlight-change", "#ffffff") : "rgba(255, 255, 255, 0.12)",
          "stroke-width": isChanged ? 3 : 1,
        });
        const title = svgElement("title");
        const writeWeight = memory.write_weighting[slot] ?? 0;
        const readWeight = memory.read_weighting[slot] ?? 0;
        const usage = memory.usage[slot] ?? 0;
        title.textContent = `slot ${slot}, feature ${dim}: ${formatSigned(value, 5)} · usage ${formatNumber(usage, 3)} · write w ${formatNumber(writeWeight, 3)} · read w ${formatNumber(readWeight, 3)}${isChanged ? " · changed by last write" : ""}`;
        cell.append(title);
        svg.append(cell);

        const text = svgElement("text", {
          x: x + cellW / 2,
          y: y + cellH / 2 + 4,
          "text-anchor": "middle",
          fill: "#ffffff",
          stroke: "rgba(0, 0, 0, 0.55)",
          "stroke-width": 2.4,
          "paint-order": "stroke",
          "font-size": 10.5,
          "font-weight": 600,
          "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
        });
        text.textContent = formatNumber(value, 3);
        svg.append(text);
      }
    }
  }

  function renderBars(container, values, kind, activeSlots, limit = 1) {
    container.replaceChildren();
    const list = values || [];
    const maxValue = Math.max(limit > 0 ? limit : 0.001, ...list.map((value) => Math.abs(Number(value) || 0)));
    list.forEach((rawValue, slot) => {
      const value = Number(rawValue) || 0;
      const row = document.createElement("div");
      row.className = `bar-row${activeSlots.has(slot) ? " active" : ""}`;
      const label = document.createElement("span");
      label.className = "bar-label";
      label.textContent = `s${slot}`;
      const track = document.createElement("span");
      track.className = "bar-track";
      const fill = document.createElement("span");
      fill.className = `bar-fill ${kind}`;
      fill.style.width = `${Math.min(100, Math.max(0, (Math.abs(value) / maxValue) * 100))}%`;
      track.append(fill);
      const amount = document.createElement("span");
      amount.className = "bar-value";
      amount.textContent = formatNumber(value, 3);
      row.append(label, track, amount);
      container.append(row);
    });
  }

  function renderMemory() {
    const action = state.inspector.last_action || null;
    const written = setOf(action?.written_slots);
    const read = setOf(action?.read_slots);
    const usageActive = new Set();
    if (action) {
      const before = action.before.usage || [];
      const after = action.after.usage || [];
      for (let slot = 0; slot < Math.min(before.length, after.length); slot++) {
        if (Math.abs(before[slot] - after[slot]) > 1e-9) usageActive.add(slot);
      }
    }
    renderBars(el.usageBars, state.inspector.state.usage, "usage", usageActive, 1);
    renderBars(el.writeWeights, state.inspector.state.write_weighting, "write", action?.kind === "write" ? written : new Set(), 1);
    renderBars(el.readWeights, state.inspector.state.read_weighting, "read", action?.kind === "read" ? read : new Set(), 1);
    renderHeatmap();

    if (!action) {
      el.memoryBadge.textContent = "learned baseline";
      el.memoryBadge.className = "badge";
    } else {
      el.memoryBadge.textContent = action.kind === "read" ? "inspector clone · read step" : "inspector clone · modified";
      el.memoryBadge.className = "badge modified";
    }
  }

  function chips(values, digits = 3) {
    const wrapper = document.createElement("div");
    wrapper.className = "value-chips";
    (values || []).forEach((value, index) => {
      const chip = document.createElement("span");
      chip.className = "value-chip";
      chip.textContent = `v${index} ${formatSigned(value, digits)}`;
      wrapper.append(chip);
    });
    return wrapper;
  }

  function renderLastAction() {
    const action = state.inspector.last_action;
    el.lastAction.replaceChildren();
    if (!action) {
      const title = document.createElement("h3");
      title.textContent = "Last operation";
      const empty = document.createElement("p");
      empty.className = "empty";
      empty.textContent = `No manual operation yet. The inspector is an exact clone of the learned memory after replay tick ${state.trace.length - 1}. Use the form below to probe it.`;
      el.lastAction.append(title, empty);
      return;
    }

    const kicker = document.createElement("span");
    kicker.className = `action-kicker ${action.kind}`;
    kicker.textContent = action.kind === "read" ? "read completed" : "write completed";
    const title = document.createElement("h3");
    title.textContent = action.kind === "read"
      ? (action.changed_cells.length === 0 ? "Memory values unchanged" : `${action.changed_cells.length} memory cells changed`)
      : `${action.changed_cells.length} memory cells changed`;

    const metrics = document.createElement("div");
    metrics.className = "metric-line";
    const addMetric = (label, value) => {
      const item = document.createElement("span");
      item.append(document.createTextNode(`${label} `));
      const strong = document.createElement("strong");
      strong.textContent = value;
      item.append(strong);
      metrics.append(item);
    };
    addMetric("key", vectorText(action.key));
    addMetric("raw strength", formatNumber(action.strength, 2));
    addMetric("effective write gate", formatNumber(action.effective_write_gate, 4));
    addMetric("effective read strength", formatNumber(action.effective_read_strength, 3));
    if (action.kind === "write") {
      addMetric("addressing", action.addressing === "allocate" ? "least-used slot" : "content key");
      addMetric("erase", action.overwrite ? "on" : "off");
      addMetric("effective alloc gate", formatNumber(action.effective_alloc_gate, 4));
    }
    const slots = action.kind === "read" ? action.read_slots : action.written_slots;
    addMetric(action.kind === "read" ? "top read-weighted slots" : "top write-weighted slots", (slots || []).join(", ") || "-");
    el.lastAction.append(kicker, title, metrics);

    if (action.kind === "write") {
      const valueTitle = document.createElement("div");
      valueTitle.className = "metric-line";
      valueTitle.innerHTML = "<span>value <strong>" + vectorText(action.value) + "</strong></span>";
      el.lastAction.append(valueTitle);
      const table = document.createElement("table");
      table.className = "change-table";
      const head = document.createElement("thead");
      head.innerHTML = "<tr><th>cell</th><th>before</th><th>after</th><th>delta</th></tr>";
      table.append(head);
      const body = document.createElement("tbody");
      action.changed_cells.slice(0, 12).forEach((change) => {
        const row = document.createElement("tr");
        row.innerHTML = `<td>slot ${change.slot} · feature ${change.dim}</td><td>${formatSigned(change.before, 4)}</td><td>${formatSigned(change.after, 4)}</td><td>${formatSigned(change.delta, 4)}</td>`;
        body.append(row);
      });
      table.append(body);
      el.lastAction.append(table);
      if (action.changed_cells.length > 12) {
        const note = document.createElement("p");
        note.className = "more-note";
        note.textContent = `…and ${action.changed_cells.length - 12} more changed cells.`;
        el.lastAction.append(note);
      }
    } else {
      const readoutLabel = document.createElement("div");
      readoutLabel.className = "metric-line";
      readoutLabel.innerHTML = "<span>readout</span>";
      el.lastAction.append(readoutLabel, chips(action.readout, 4));
      const note = document.createElement("p");
      note.className = "more-note";
      note.textContent = "The write gate was forced closed. Memory cell values are unchanged; read weighting and usage may still update.";
      el.lastAction.append(note);
    }

    const details = document.createElement("details");
    details.className = "signal-details";
    const summary = document.createElement("summary");
    summary.textContent = `Raw memory signals (${action.signals.length})`;
    const wrap = document.createElement("div");
    wrap.className = "signal-table-wrap";
    const table = document.createElement("table");
    table.className = "signal-table";
    const head = document.createElement("thead");
    head.innerHTML = "<tr><th>signal</th><th>index</th><th>raw</th></tr>";
    table.append(head);
    const body = document.createElement("tbody");
    (state.signals || []).forEach((signal) => {
      const row = document.createElement("tr");
      row.innerHTML = `<td>${signal.label}</td><td>${signal.index}</td><td>${formatSigned(action.signals[signal.index], 4)}</td>`;
      body.append(row);
    });
    table.append(body);
    wrap.append(table);
    details.append(summary, wrap);
    el.lastAction.append(details);
  }

  function populatePresets() {
    const previous = el.presetSelect.value;
    presets = [];
    el.presetSelect.replaceChildren();
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = "Load from learned trace…";
    el.presetSelect.append(placeholder);

    const addPreset = (label, data) => {
      const index = presets.length;
      presets.push(data);
      const option = document.createElement("option");
      option.value = String(index);
      option.textContent = label;
      el.presetSelect.append(option);
    };

    const layout = state.layout;
    const width = state.memory.width;
    for (const step of state.trace) {
      if (step.role.startsWith("Write")) {
        const key = step.signals.slice(layout.write_key, layout.write_key + width);
        const value = step.signals.slice(layout.write_vector, layout.write_vector + width);
        const strength = step.signals[layout.write_strength];
        const addressing = step.signals[layout.alloc_gate] >= 0 ? "allocate" : "content";
        const eraseRaw = step.signals[layout.erase_vector];
        addPreset(`Tick ${step.tick}: learned write (${step.role})`, {
          operation: "write",
          key,
          value,
          strength,
          addressing,
          overwrite: eraseRaw >= 0,
        });
      }
      if (step.role.startsWith("Query")) {
        const key = step.signals.slice(layout.read_keys, layout.read_keys + width);
        const strength = step.signals[layout.read_strengths];
        addPreset(`Tick ${step.tick}: learned query key (${step.role.replace(/ \(expect.*\)$/, "")})`, {
          operation: "read",
          key,
          value: null,
          strength,
        });
      }
    }
    const memory = state.inspector.state.memory;
    for (let slot = 0; slot < state.memory.slots; slot++) {
      const key = memory.slice(slot * width, (slot + 1) * width);
      if (key.every((value) => Math.abs(value) < 1e-4)) continue;
      addPreset(`Slot ${slot}: use stored row as read key`, {
        operation: "read",
        key,
        value: null,
        strength: 4,
      });
    }
    if (previous && Number(previous) < presets.length) {
      el.presetSelect.value = previous;
    }
  }

  function applyPreset() {
    const index = Number(el.presetSelect.value);
    if (!Number.isInteger(index) || index < 0 || index >= presets.length) return;
    const preset = presets[index];
    if (preset.operation === "write") {
      el.opWrite.checked = true;
    } else {
      el.opRead.checked = true;
    }
    el.keyInput.value = preset.key.map((value) => formatSigned(value, 4)).join(", ");
    if (Array.isArray(preset.value)) {
      el.valueInput.value = preset.value.map((value) => formatSigned(value, 4)).join(", ");
    }
    el.strengthInput.value = String(Number(preset.strength.toFixed(4)));
    if (preset.addressing) el.addressing.value = preset.addressing;
    if (typeof preset.overwrite === "boolean") el.overwrite.checked = preset.overwrite;
    syncOperationUI();
    setStatus(`Loaded preset: ${el.presetSelect.selectedOptions[0].textContent}`);
  }

  function syncOperationUI() {
    const isRead = el.opRead.checked;
    el.queryForm.classList.toggle("is-read", isRead);
    el.applyButton.textContent = isRead ? "Read memory" : "Write memory";
  }

  function applyState(next) {
    state = next;
    if (!Array.isArray(state.trace) || state.trace.length === 0) {
      selectedTick = null;
    } else if (selectedTick === null || selectedTick >= state.trace.length) {
      selectedTick = state.trace.length - 1;
    }
    updateStats();
    renderTask();
    renderTraceButtons();
    renderGraphs();
    renderMemory();
    renderLastAction();
    populatePresets();
    syncOperationUI();
  }

  async function trainRemaining() {
    if (busy || !state || state.stats.trained) return;
    busy = true;
    updateBusyUI();
    try {
      while (state.stats.epochs < state.stats.target_epochs) {
        const remaining = state.stats.target_epochs - state.stats.epochs;
        const chunk = Math.min(10, remaining);
        setStatus(`Training sequence BPTT… ${state.stats.epochs} / ${state.stats.target_epochs} epochs`);
        const response = call("train", chunk);
        applyState(response.state);
        await new Promise((resolve) => requestAnimationFrame(resolve));
      }
      setStatus(`Training complete: accuracy ${formatPercent(state.stats.accuracy)}, loss ${formatNumber(state.stats.loss, 4)}`);
    } catch (error) {
      setStatus(error.message || String(error), true);
    } finally {
      busy = false;
      if (state) updateBusyUI();
    }
  }

  async function resetTraining() {
    if (busy) return;
    busy = true;
    updateBusyUI();
    try {
      const response = call("resetTraining");
      applyState(response.state);
      setStatus("Training reset. The inspector now starts from the untrained initial state.");
    } catch (error) {
      setStatus(error.message || String(error), true);
    } finally {
      busy = false;
      if (state) updateBusyUI();
    }
  }

  async function submitQuery(event) {
    event.preventDefault();
    if (busy || !state) return;
    busy = true;
    updateBusyUI();
    try {
      const width = state.memory.width;
      const key = parseVector(el.keyInput.value, width, "Content key vector");
      const strength = Number(el.strengthInput.value);
      if (!Number.isFinite(strength)) {
        throw new Error("Strength must be a finite number");
      }
      let response = null;
      if (el.opRead.checked) {
        response = call("read", JSON.stringify({ key, strength }));
      } else {
        const value = parseVector(el.valueInput.value, width, "Value vector");
        response = call("write", JSON.stringify({
          key,
          value,
          strength,
          addressing: el.addressing.value,
          overwrite: el.overwrite.checked,
        }));
      }
      applyState(response.state);
      const action = state.inspector.last_action;
      if (action.kind === "read") {
        setStatus(`Read complete. Readout ${vectorText(action.readout, 3)} · cells changed: ${action.changed_cells.length}`);
      } else {
        setStatus(`Write complete. ${action.changed_cells.length} cells changed · selected slots: ${(action.written_slots || []).join(", ")}`);
      }
    } catch (error) {
      setStatus(error.message || String(error), true);
    } finally {
      busy = false;
      if (state) updateBusyUI();
    }
  }

  async function restoreInspector() {
    if (busy || !state) return;
    busy = true;
    updateBusyUI();
    try {
      const response = call("resetInspector");
      applyState(response.state);
      setStatus("Inspector restored to the learned baseline memory state.");
    } catch (error) {
      setStatus(error.message || String(error), true);
    } finally {
      busy = false;
      if (state) updateBusyUI();
    }
  }

  function bindEvents() {
    el.trainButton.addEventListener("click", trainRemaining);
    el.resetTrainingButton.addEventListener("click", resetTraining);
    el.restoreButton.addEventListener("click", restoreInspector);
    el.queryForm.addEventListener("submit", submitQuery);
    el.opRead.addEventListener("change", syncOperationUI);
    el.opWrite.addEventListener("change", syncOperationUI);
    el.presetSelect.addEventListener("change", applyPreset);
  }

  async function boot() {
    bindEvents();
    try {
      await loadWasm();
      const response = call("create", "");
      applyState(response.state);
      el.loading.classList.add("hidden");
      renderGraphs();
      await trainRemaining();
    } catch (error) {
      el.loading.textContent = `Initialization failed: ${error.message || String(error)}`;
      setStatus(error.message || String(error), true);
    }
  }

  boot();
})();
