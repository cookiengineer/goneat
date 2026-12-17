(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const GRID_RESOLUTION = 64;
  const ACTIVATION_VARS = {
    input: "--palette-1",
    bias: "--palette-2",
    output: "--palette-6",
    linear: "--muted-text",
    sigmoid: "--palette-3",
    tanh: "--palette-4",
    relu: "--palette-9",
    gaussian: "--palette-8",
    sin: "--palette-7",
    cos: "--palette-10",
    abs: "--palette-5",
    mult: "--palette-2",
    add: "--palette-1",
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

  let api = null;
  let state = null;
  let selectedLabel = 0;
  let running = false;
  let busy = false;
  let addingPoint = false;
  let lastDragPos = null;
  let gridToken = 0;
  let gridTimer = null;
  let gridCanvas = null;
  let gridReady = false;
  let lastGrid = null;

  const canvas = document.getElementById("field");
  const context = canvas.getContext("2d");
  const loading = document.getElementById("loading");
  const status = document.getElementById("status");
  const graphSvg = document.getElementById("graph");

  const el = {
    datasetLabel: document.getElementById("datasetLabel"),
    datasetSelect: document.getElementById("datasetSelect"),
    statGeneration: document.getElementById("statGeneration"),
    statSpecies: document.getElementById("statSpecies"),
    statAccuracy: document.getElementById("statAccuracy"),
    statTestAccuracy: document.getElementById("statTestAccuracy"),
    statLoss: document.getElementById("statLoss"),
    statNetwork: document.getElementById("statNetwork"),
    graphSummary: document.getElementById("graphSummary"),
    activationLegend: document.getElementById("activationLegend"),
    evolveButton: document.getElementById("evolveButton"),
    backpropButton: document.getElementById("backpropButton"),
    toggleButton: document.getElementById("toggleButton"),
    resetButton: document.getElementById("resetButton"),
    clearButton: document.getElementById("clearButton"),
    class0: document.getElementById("class0"),
    class1: document.getElementById("class1"),
    penalty: document.getElementById("penalty"),
    penaltyValue: document.getElementById("penaltyValue"),
    learningRate: document.getElementById("learningRate"),
    learningRateValue: document.getElementById("learningRateValue"),
    backpropIterations: document.getElementById("backpropIterations"),
    backpropIterationsValue: document.getElementById("backpropIterationsValue"),
    backpropMore: document.getElementById("backpropMore"),
    backpropMoreValue: document.getElementById("backpropMoreValue"),
    addNodeRate: document.getElementById("addNodeRate"),
    addNodeRateValue: document.getElementById("addNodeRateValue"),
    addLinkRate: document.getElementById("addLinkRate"),
    addLinkRateValue: document.getElementById("addLinkRateValue"),
  };

  function setStatus(message, isError = false) {
    status.textContent = message || "";
    status.classList.toggle("error", Boolean(isError));
  }

  function call(method, ...args) {
    if (!api || typeof api[method] !== "function") {
      throw new Error(`WASM API method ${method} is unavailable`);
    }
    const raw = api[method](...args);
    const response = JSON.parse(raw);
    if (!response.ok) {
      throw new Error(response.error || `${method} failed`);
    }
    return response;
  }

  function waitForAPI() {
    return new Promise((resolve, reject) => {
      const started = performance.now();
      const check = () => {
        if (window.goneatPointClassifier) {
          resolve(window.goneatPointClassifier);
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
      const loaded = await WebAssembly.instantiateStreaming(fetch("point_classifier.wasm"), go.importObject);
      instance = loaded.instance;
    } catch (streamingError) {
      const response = await fetch("point_classifier.wasm");
      if (!response.ok) {
        throw new Error(`Failed to fetch point_classifier.wasm: HTTP ${response.status}`);
      }
      const bytes = await response.arrayBuffer();
      const loaded = await WebAssembly.instantiate(bytes, go.importObject);
      instance = loaded.instance;
    }
    go.run(instance);
    api = await waitForAPI();
  }

  function formatNumber(value, digits = 3) {
    if (!Number.isFinite(value)) {
      return "-";
    }
    return Number(value).toFixed(digits);
  }

  function formatPercent(value) {
    if (!Number.isFinite(value)) {
      return "-";
    }
    return `${(value * 100).toFixed(1)}%`;
  }

  function cssValue(name, fallback) {
    const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return value || fallback;
  }

  function cssRgb(name, fallback) {
    const value = cssValue(name, "");
    if (!value) return fallback;
    const parts = value.split(",").map((part) => Number(part.trim()));
    if (parts.length !== 3 || parts.some((part) => !Number.isFinite(part))) {
      return fallback;
    }
    return parts;
  }

  function activationColor(node) {
    if (node.type === "input") return cssValue(ACTIVATION_VARS.input, "#55a9ee");
    if (node.type === "bias") return cssValue(ACTIVATION_VARS.bias, "#5d55ee");
    if (node.type === "output") return cssValue(ACTIVATION_VARS.output, "#ee5557");
    const variable = ACTIVATION_VARS[node.activation] || ACTIVATION_VARS.linear;
    return cssValue(variable, "#55a9ee");
  }

  function buildLegend() {
    const entries = [
      ["input", ACTIVATION_VARS.input],
      ["bias", ACTIVATION_VARS.bias],
      ["output", ACTIVATION_VARS.output],
      ["sigmoid", ACTIVATION_VARS.sigmoid],
      ["tanh", ACTIVATION_VARS.tanh],
      ["relu", ACTIVATION_VARS.relu],
      ["gaussian", ACTIVATION_VARS.gaussian],
      ["sin", ACTIVATION_VARS.sin],
      ["cos", ACTIVATION_VARS.cos],
      ["abs", ACTIVATION_VARS.abs],
      ["mult", ACTIVATION_VARS.mult],
      ["add", ACTIVATION_VARS.add],
    ];
    el.activationLegend.replaceChildren();
    for (const [name, variable] of entries) {
      const item = document.createElement("span");
      item.className = "legend-item";
      const swatch = document.createElement("span");
      swatch.className = "legend-swatch";
      swatch.style.background = cssValue(variable, "#55a9ee");
      item.append(swatch, document.createTextNode(name));
      el.activationLegend.append(item);
    }
  }

  function updateStats() {
    const stats = state.stats;
    el.statGeneration.textContent = String(state.generation);
    el.statSpecies.textContent = String(state.species);
    el.statAccuracy.textContent = formatPercent(stats.accuracy);
    el.statTestAccuracy.textContent = stats.has_test ? formatPercent(stats.test_accuracy) : "";
    el.statLoss.textContent = formatNumber(stats.loss, 4);
    el.statNetwork.textContent = `${stats.nodes} nodes · ${stats.connections} links`;
    el.datasetLabel.textContent = state.dataset;
    el.graphSummary.textContent = `${stats.nodes} nodes · ${stats.connections} connections`;
    if (["custom", "circle", "xor", "gaussians", "spiral"].includes(state.dataset)) {
      el.datasetSelect.value = state.dataset;
    } else {
      el.datasetSelect.value = "custom";
    }
  }

  function syncConfigControls() {
    const config = state.config;
    const bind = (input, output, value, formatter) => {
      if (document.activeElement !== input) {
        input.value = String(value);
      }
      output.textContent = formatter(Number(input.value));
    };
    bind(el.penalty, el.penaltyValue, config.connection_penalty, (value) => value.toFixed(3));
    bind(el.learningRate, el.learningRateValue, config.learning_rate, (value) => value.toFixed(3));
    bind(el.backpropIterations, el.backpropIterationsValue, config.backprop_iterations, (value) => String(Math.round(value)));
    bind(el.addNodeRate, el.addNodeRateValue, config.add_node_rate, (value) => value.toFixed(2));
    bind(el.addLinkRate, el.addLinkRateValue, config.add_link_rate, (value) => value.toFixed(2));
    el.backpropMoreValue.textContent = String(Math.round(Number(el.backpropMore.value)));
  }

  function decodeGrid(grid) {
    const binary = atob(grid.data);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
      bytes[i] = binary.charCodeAt(i);
    }
    return bytes;
  }

  function renderHeatmap(bytes, width, height) {
    if (!gridCanvas) {
      gridCanvas = document.createElement("canvas");
    }
    lastGrid = { bytes, width, height };
    gridCanvas.width = width;
    gridCanvas.height = height;
    const gridContext = gridCanvas.getContext("2d");
    const image = gridContext.createImageData(width, height);
    const color0 = cssRgb("--class-0-rgb", [85, 169, 238]);
    const color1 = cssRgb("--class-1-rgb", [226, 82, 82]);
    for (let i = 0; i < bytes.length; i++) {
      const t = bytes[i] / 255;
      const offset = i * 4;
      image.data[offset] = Math.round(color0[0] + (color1[0] - color0[0]) * t);
      image.data[offset + 1] = Math.round(color0[1] + (color1[1] - color0[1]) * t);
      image.data[offset + 2] = Math.round(color0[2] + (color1[2] - color0[2]) * t);
      image.data[offset + 3] = 255;
    }
    gridContext.putImageData(image, 0, 0);
    gridReady = true;
    drawCanvas();
  }

  function cancelGridRefresh() {
    if (gridTimer !== null) {
      clearTimeout(gridTimer);
      gridTimer = null;
    }
  }

  function scheduleGridRefresh() {
    cancelGridRefresh();
    gridTimer = setTimeout(() => {
      gridTimer = null;
      refreshGrid();
    }, 25);
  }

  async function refreshGrid() {
    cancelGridRefresh();
    const token = ++gridToken;
    try {
      const response = call("predictGrid", GRID_RESOLUTION, GRID_RESOLUTION);
      if (token !== gridToken) {
        return;
      }
      renderHeatmap(decodeGrid(response.grid), response.grid.width, response.grid.height);
    } catch (error) {
      if (token === gridToken) {
        setStatus(error.message, true);
      }
    }
  }

  function drawMarker(ctx, x, y, color, radius) {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
  }

  function drawCanvas() {
    const width = canvas.width;
    const height = canvas.height;
    context.clearRect(0, 0, width, height);
    context.fillStyle = cssValue("--viz-bg", "#151515");
    context.fillRect(0, 0, width, height);
    if (gridReady && gridCanvas) {
      context.imageSmoothingEnabled = true;
      context.drawImage(gridCanvas, 0, 0, width, height);
    }

    context.strokeStyle = cssValue("--viz-grid", "rgba(255, 255, 255, 0.06)");
    context.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const position = (width * i) / 4;
      context.beginPath();
      context.moveTo(position, 0);
      context.lineTo(position, height);
      context.stroke();
      context.beginPath();
      context.moveTo(0, position);
      context.lineTo(width, position);
      context.stroke();
    }

    if (!state) {
      return;
    }

    const toCanvas = (point) => ({
      x: ((point.x + 1) / 2) * width,
      y: ((1 - point.y) / 2) * height,
    });

    const class0 = cssValue("--class-0", "#55a9ee");
    const class1 = cssValue("--class-1", "#e25252");
    const outline = cssValue("--main-text", "#ffffff");
    for (const point of state.test_points || []) {
      const position = toCanvas(point);
      const color = point.label === 1 ? class1 : class0;
      context.beginPath();
      context.arc(position.x, position.y, 5.5, 0, Math.PI * 2);
      context.strokeStyle = outline;
      context.lineWidth = 2;
      context.stroke();
      context.beginPath();
      context.arc(position.x, position.y, 2.5, 0, Math.PI * 2);
      context.fillStyle = color;
      context.fill();
    }

    for (const point of state.training_points || []) {
      const position = toCanvas(point);
      const color = point.label === 1 ? class1 : class0;
      drawMarker(context, position.x, position.y, cssValue("--viz-bg", "#151515"), 6.5);
      drawMarker(context, position.x, position.y, color, 5);
    }
  }

  function svgElement(name, attributes = {}) {
    const element = document.createElementNS(SVG_NS, name);
    for (const [key, value] of Object.entries(attributes)) {
      element.setAttribute(key, String(value));
    }
    return element;
  }

  function renderGraph(graph) {
    graphSvg.replaceChildren();
    const nodes = graph.nodes || [];
    const connections = graph.connections || [];
    if (nodes.length === 0) {
      const text = svgElement("text", {
        x: 320,
        y: 220,
        "text-anchor": "middle",
        fill: cssValue("--muted-text", "#93a4bd"),
        "font-size": 14,
      });
      text.textContent = "No network yet";
      graphSvg.append(text);
      return;
    }
    if (nodes.length > 220) {
      const text = svgElement("text", {
        x: 320,
        y: 220,
        "text-anchor": "middle",
        fill: cssValue("--muted-text", "#93a4bd"),
        "font-size": 14,
      });
      text.textContent = `Network has ${nodes.length} nodes; graph rendering skipped for readability.`;
      graphSvg.append(text);
      return;
    }

    const defs = svgElement("defs");
    const marker = svgElement("marker", {
      id: "arrow",
      viewBox: "0 -5 10 10",
      refX: 8,
      refY: 0,
      markerWidth: 6,
      markerHeight: 6,
      orient: "auto",
    });
    marker.append(svgElement("path", { d: "M0,-4L10,0L0,4", fill: cssValue("--edge-arrow", "#b8c4d6") }));
    defs.append(marker);
    graphSvg.append(defs);

    const maxColumn = Math.max(...nodes.map((node) => node.column));
    const columnGroups = new Map();
    for (const node of nodes) {
      if (!columnGroups.has(node.column)) {
        columnGroups.set(node.column, []);
      }
      columnGroups.get(node.column).push(node);
    }
    const columns = [...columnGroups.keys()].sort((a, b) => a - b);
    const positions = new Map();
    const left = 64;
    const right = 576;
    const top = 52;
    const bottom = 392;

    for (const column of columns) {
      const group = columnGroups.get(column);
      const x = columns.length === 1 ? 320 : left + ((right - left) * column) / Math.max(1, maxColumn);
      group.forEach((node, index) => {
        const y = group.length === 1
          ? 220
          : top + ((bottom - top) * index) / (group.length - 1);
        positions.set(node.id, { x, y, node });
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
      const sourceRadius = ["input", "bias", "output"].includes(source.node.type) ? 19 : 14;
      const targetRadius = ["input", "bias", "output"].includes(target.node.type) ? 19 : 14;
      const x1 = source.x + ux * (sourceRadius + 3);
      const y1 = source.y + uy * (sourceRadius + 3);
      const x2 = target.x - ux * (targetRadius + 8);
      const y2 = target.y - uy * (targetRadius + 8);
      const weight = Number(connection.weight) || 0;
      const positive = weight >= 0;
      const path = svgElement("path", {
        d: `M ${x1.toFixed(1)} ${y1.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)}`,
        fill: "none",
        stroke: positive ? cssValue("--edge-positive", "#55a9ee") : cssValue("--edge-negative", "#e25252"),
        "stroke-width": Math.max(0.8, Math.min(5, 0.8 + Math.log1p(Math.abs(weight)) * 1.3)).toFixed(2),
        "stroke-opacity": connection.enabled ? Math.min(0.85, 0.25 + Math.abs(weight) * 0.08).toFixed(2) : "0.16",
        "stroke-dasharray": connection.enabled ? "" : "5 5",
        "marker-end": connection.enabled ? "url(#arrow)" : "",
      });
      const title = svgElement("title");
      title.textContent = `#${connection.innovation}: ${weight.toFixed(3)}${connection.enabled ? "" : " (disabled)"}`;
      path.append(title);
      edgeLayer.append(path);
    }
    graphSvg.append(edgeLayer);

    const nodeLayer = svgElement("g");
    for (const node of positions.values()) {
      const { x, y, node: data } = node;
      const baseRadius = ["input", "bias", "output"].includes(data.type) ? 19 : 14;
      const radius = data.used ? baseRadius : baseRadius * 0.78;
      const group = svgElement("g", {
        opacity: data.used ? 1 : 0.42,
      });
      const circle = svgElement("circle", {
        cx: x,
        cy: y,
        r: radius,
        fill: data.used ? activationColor(data) : cssValue("--disabled-bg", "#304050"),
        stroke: data.type === "output" ? cssValue("--main-text", "#ffffff") : cssValue("--node-outline", "#151515"),
        "stroke-width": data.type === "output" ? 2.5 : 2,
        "stroke-dasharray": data.used ? "" : "3 3",
      });
      const title = svgElement("title");
      title.textContent = `${data.label} (${data.type}) #${data.id} · ${data.activation} · activation ${formatNumber(data.value, 4)}`;
      circle.append(title);
      group.append(circle);

      const symbol = (() => {
        if (data.type === "input" || data.type === "bias") return data.label;
        if (data.type === "output") return "σ";
        return ACTIVATION_SYMBOLS[data.activation] || "?";
      })();
      const symbolText = svgElement("text", {
        x,
        y: y + 1,
        "text-anchor": "middle",
        "dominant-baseline": "middle",
        fill: "#101018",
        "font-size": symbol.length > 3 ? 7 : symbol.length > 2 ? 8.5 : 11,
        "font-weight": 700,
        "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
      });
      symbolText.textContent = symbol;
      group.append(symbolText);

      if (data.type === "hidden" || data.type === "output") {
        const label = svgElement("text", {
          x,
          y: y + radius + 13,
          "text-anchor": "middle",
          fill: cssValue("--muted-text", "#b8c4d6"),
          "font-size": 9.5,
          "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
        });
        label.textContent = data.type === "output" ? "class" : data.activation;
        group.append(label);
      }
      nodeLayer.append(group);
    }
    graphSvg.append(nodeLayer);
  }

  function applyState(nextState, refreshMode = "debounced") {
    state = nextState;
    updateStats();
    syncConfigControls();
    renderGraph(state.graph || {});
    drawCanvas();
    if (refreshMode === "immediate") {
      refreshGrid();
    } else if (refreshMode === "debounced") {
      scheduleGridRefresh();
    }
  }

  function updateBusyUI() {
    el.evolveButton.disabled = busy;
    el.backpropButton.disabled = busy;
    el.resetButton.disabled = busy;
    el.clearButton.disabled = busy;
    el.toggleButton.textContent = running ? "Pause auto-run" : "Start auto-run";
  }

  function runAction(action, message = "") {
    if (busy) return;
    busy = true;
    updateBusyUI();
    try {
      const response = action();
      applyState(response.state, "immediate");
      setStatus(message);
    } catch (error) {
      setStatus(error.message, true);
    } finally {
      busy = false;
      updateBusyUI();
    }
  }

  function applyConfigFromControls() {
    if (!state) return;
    const config = {
      ...state.config,
      connection_penalty: Number(el.penalty.value),
      learning_rate: Number(el.learningRate.value),
      backprop_iterations: Math.round(Number(el.backpropIterations.value)),
      add_node_rate: Number(el.addNodeRate.value),
      add_link_rate: Number(el.addLinkRate.value),
    };
    runAction(() => call("setConfig", JSON.stringify(config)), "Settings updated.");
  }

  function scheduleAutoRun() {
    if (!running) return;
    requestAnimationFrame(async () => {
      if (!running) return;
      if (busy) {
        scheduleAutoRun();
        return;
      }
      busy = true;
      updateBusyUI();
      try {
        const response = call("evolve");
        applyState(response.state, "none");
        setStatus("");
        await refreshGrid();
      } catch (error) {
        running = false;
        setStatus(error.message, true);
      } finally {
        busy = false;
        updateBusyUI();
        if (running) {
          scheduleAutoRun();
        }
      }
    });
  }

  function eventToPoint(event) {
    const rect = canvas.getBoundingClientRect();
    const px = ((event.clientX - rect.left) / rect.width) * canvas.width;
    const py = ((event.clientY - rect.top) / rect.height) * canvas.height;
    return {
      x: (px / canvas.width) * 2 - 1,
      y: 1 - (py / canvas.height) * 2,
      px,
      py,
    };
  }

  function addPointAtEvent(event, force = false) {
    if (busy || addingPoint) return;
    const point = eventToPoint(event);
    if (!force && lastDragPos) {
      const distance = Math.hypot(point.px - lastDragPos.px, point.py - lastDragPos.py);
      if (distance < 14) return;
    }
    lastDragPos = { px: point.px, py: point.py };
    addingPoint = true;
    try {
      const response = call("addPoint", point.x, point.y, selectedLabel);
      applyState(response.state);
      setStatus("");
    } catch (error) {
      setStatus(error.message, true);
    } finally {
      addingPoint = false;
    }
  }

  function bindUI() {
    el.class0.addEventListener("click", () => {
      selectedLabel = 0;
      el.class0.classList.add("active");
      el.class1.classList.remove("active");
    });
    el.class1.addEventListener("click", () => {
      selectedLabel = 1;
      el.class1.classList.add("active");
      el.class0.classList.remove("active");
    });

    el.datasetSelect.addEventListener("change", () => {
      const kind = el.datasetSelect.value;
      runAction(() => call("setDataset", kind), `Loaded ${kind} dataset.`);
    });
    el.clearButton.addEventListener("click", () => {
      runAction(() => call("clearPoints"), "Cleared points.");
    });
    el.evolveButton.addEventListener("click", () => {
      runAction(() => call("evolve"), "");
    });
    el.backpropButton.addEventListener("click", () => {
      const iterations = Math.max(1, Math.round(Number(el.backpropMore.value)));
      runAction(() => call("backprop", iterations), `Applied ${iterations} backprop steps per genome.`);
    });
    el.resetButton.addEventListener("click", () => {
      runAction(() => call("resetPopulation"), "Population reset.");
    });
    el.toggleButton.addEventListener("click", () => {
      running = !running;
      updateBusyUI();
      if (running) {
        setStatus("Auto-run active.");
        scheduleAutoRun();
      } else {
        setStatus("");
      }
    });

    const configInputs = [
      el.penalty, el.learningRate, el.backpropIterations, el.addNodeRate, el.addLinkRate,
    ];
    for (const input of configInputs) {
      input.addEventListener("input", syncConfigControls);
      input.addEventListener("change", applyConfigFromControls);
    }
    el.backpropMore.addEventListener("input", () => {
      el.backpropMoreValue.textContent = String(Math.round(Number(el.backpropMore.value)));
    });

    canvas.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      canvas.setPointerCapture(event.pointerId);
      lastDragPos = null;
      addPointAtEvent(event, true);
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!canvas.hasPointerCapture(event.pointerId)) return;
      addPointAtEvent(event, false);
    });
    const endDrag = (event) => {
      if (canvas.hasPointerCapture(event.pointerId)) {
        canvas.releasePointerCapture(event.pointerId);
      }
      lastDragPos = null;
    };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);
    window.addEventListener("resize", drawCanvas);
  }

  async function boot() {
    buildLegend();
    bindUI();
    try {
      await loadWasm();
      const response = call("create", "");
      applyState(response.state);
      loading.classList.add("hidden");
      setStatus("");
    } catch (error) {
      loading.textContent = `Failed to initialize: ${error.message}`;
      setStatus(error.message, true);
    }
  }

  boot();
})();
