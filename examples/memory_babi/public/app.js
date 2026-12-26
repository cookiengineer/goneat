(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  let api = null;
  let state = null;
  let busy = false;
  let selectedIndex = null;

  const el = {
    loading: document.getElementById("loading"),
    status: document.getElementById("status"),
    undoButton: document.getElementById("undoButton"),
    restartButton: document.getElementById("restartButton"),
    historyList: document.getElementById("historyList"),
    composer: document.getElementById("composer"),
    sentenceInput: document.getElementById("sentenceInput"),
    sendButton: document.getElementById("sendButton"),
    composerError: document.getElementById("composerError"),
    exampleChips: document.getElementById("exampleChips"),
    selectedMeta: document.getElementById("selectedMeta"),
    selectedBadge: document.getElementById("selectedBadge"),
    selectedSentence: document.getElementById("selectedSentence"),
    tokenStrip: document.getElementById("tokenStrip"),
    memoryHeatmap: document.getElementById("memoryHeatmap"),
    heatMin: document.getElementById("heatMin"),
    heatMax: document.getElementById("heatMax"),
    answerCard: document.getElementById("answerCard"),
    usageBars: document.getElementById("usageBars"),
    writeWeights: document.getElementById("writeWeights"),
    readWeights: document.getElementById("readWeights"),
    factsList: document.getElementById("factsList"),
    statTrain: document.getElementById("statTrain"),
    statEval: document.getElementById("statEval"),
    statLoss: document.getElementById("statLoss"),
    statNetwork: document.getElementById("statNetwork"),
    statMemory: document.getElementById("statMemory"),
    statDataset: document.getElementById("statDataset"),
  };

  function setStatus(message, isError = false) {
    el.status.textContent = message || "";
    el.status.classList.toggle("error", Boolean(isError));
    el.status.hidden = !message;
    if (message && !isError) {
      setTimeout(() => {
        if (el.status.textContent === message) el.status.hidden = true;
      }, 5000);
    }
  }

  function call(method, ...args) {
    if (!api || typeof api[method] !== "function") {
      throw new Error(`WASM API method ${method} is unavailable`);
    }
    const response = JSON.parse(api[method](...args));
    if (!response.ok) throw new Error(response.error || `${method} failed`);
    return response;
  }

  function waitForAPI() {
    return new Promise((resolve, reject) => {
      const started = performance.now();
      const check = () => {
        if (window.goneatMemoryBabi) {
          resolve(window.goneatMemoryBabi);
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
    if (typeof Go !== "function") throw new Error("wasm_exec.js did not load");
    const go = new Go();
    let instance = null;
    try {
      const loaded = await WebAssembly.instantiateStreaming(fetch("memory_babi.wasm"), go.importObject);
      instance = loaded.instance;
    } catch (streamingError) {
      const response = await fetch("memory_babi.wasm");
      if (!response.ok) throw new Error(`Failed to fetch memory_babi.wasm: HTTP ${response.status}`);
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
    if (Math.abs(number) < 0.5 * 10 ** -digits) return (0).toFixed(digits);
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

  function svgElement(name, attributes = {}) {
    const node = document.createElementNS(SVG_NS, name);
    for (const [key, value] of Object.entries(attributes)) {
      if (value !== null && value !== undefined && value !== "") node.setAttribute(key, String(value));
    }
    return node;
  }

  function setOf(list) {
    return new Set((list || []).map(Number));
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

  function selectedEntry() {
    if (!state || selectedIndex === null) return null;
    return state.history[selectedIndex] || null;
  }

  function updateStats() {
    const stats = state.stats;
    el.statTrain.textContent = formatPercent(stats.train_accuracy);
    el.statEval.textContent = formatPercent(stats.eval_accuracy);
    el.statLoss.textContent = formatNumber(stats.loss, 4);
    el.statNetwork.textContent = `${stats.nodes} nodes · ${stats.connections} links`;
    el.statMemory.textContent = `${state.memory.slots} slots × ${state.memory.width} features`;
    el.statDataset.textContent = `${stats.train_episodes} stories · ${stats.eval_episodes} held-out`;
  }

  function updateButtons() {
    const hasHistory = state && state.history.length > 0;
    el.undoButton.disabled = busy || !hasHistory;
    el.restartButton.disabled = busy || !hasHistory;
    el.sendButton.disabled = busy;
    el.sentenceInput.disabled = busy;
  }

  function renderExamples() {
    el.exampleChips.replaceChildren();
    (state.examples || []).forEach((example) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "chip example";
      button.textContent = example;
      button.addEventListener("click", () => {
        el.sentenceInput.value = example;
        hideComposerError();
        el.sentenceInput.focus();
      });
      el.exampleChips.append(button);
    });
  }

  function historySummary(entry) {
    if (entry.kind === "statement" && entry.fact) {
      return `Recorded ${entry.fact.person_name} → ${entry.fact.place_name} · ${entry.changed_cells.length} memory cells changed`;
    }
    if (entry.kind === "question" && entry.answer) {
      const answer = entry.answer;
      const truth = answer.truth_known
        ? (answer.correct ? "matches parsed story" : `parsed story says ${answer.truth_name}`)
        : "no parsed fact for this person";
      return `${formatPercent(answer.confidence)} confidence · ${truth}`;
    }
    return "";
  }

  function renderHistory() {
    el.historyList.replaceChildren();
    if (!state.history.length) {
      const empty = document.createElement("div");
      empty.className = "history-empty";
      empty.textContent = "No sentences yet. Write a fact such as “Mary went to the kitchen.”, add another sentence or question, and select any turn to inspect the memory after it.";
      el.historyList.append(empty);
      return;
    }
    state.history.forEach((entry) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = `history-entry${selectedIndex === entry.index ? " selected" : ""}`;
      button.setAttribute("aria-pressed", String(selectedIndex === entry.index));

      const top = document.createElement("span");
      top.className = "entry-top";
      const type = document.createElement("span");
      type.className = `entry-type ${entry.kind}`;
      type.textContent = entry.kind === "statement" ? "Statement · write" : "Question · read";
      const index = document.createElement("span");
      index.className = "entry-index";
      index.textContent = `Turn ${entry.index + 1}`;
      top.append(type, index);

      const text = document.createElement("span");
      text.className = "entry-text";
      text.textContent = entry.text;

      const summary = document.createElement("span");
      summary.className = "entry-summary";
      summary.textContent = historySummary(entry);

      button.append(top, text, summary);

      if (entry.kind === "question" && entry.answer) {
        const answer = entry.answer;
        const answerBox = document.createElement("span");
        answerBox.className = `entry-answer${answer.truth_known && !answer.correct ? " wrong" : ""}`;
        const main = document.createElement("span");
        main.textContent = `Model: ${answer.predicted_name} (${formatPercent(answer.confidence)})`;
        const detail = document.createElement("small");
        if (answer.truth_known) {
          detail.textContent = answer.correct
            ? "Matches the parsed story."
            : `Parsed story expects ${answer.truth_name}.`;
        } else {
          detail.textContent = "The parsed story has no fact for this person yet.";
        }
        answerBox.append(main, detail);
        button.append(answerBox);
      }

      button.addEventListener("click", () => {
        selectedIndex = entry.index;
        renderAll();
      });
      el.historyList.append(button);
    });
  }

  function renderSelectedHeader(entry) {
    if (!entry) {
      el.selectedMeta.textContent = "Send a sentence to begin";
      el.selectedBadge.className = "badge neutral";
      el.selectedBadge.textContent = "no event selected";
      el.selectedSentence.textContent = "Write “Mary went to the kitchen.” to begin a story.";
      el.tokenStrip.replaceChildren();
      return;
    }
    el.selectedMeta.textContent = `Turn ${entry.index + 1} · ${entry.kind === "statement" ? "write operation" : "read operation"}`;
    el.selectedBadge.className = `badge ${entry.kind}`;
    el.selectedBadge.textContent = entry.kind;
    el.selectedSentence.textContent = entry.text;
    el.tokenStrip.replaceChildren();
    const caption = document.createElement("span");
    caption.className = "muted";
    caption.textContent = "Canonical model input:";
    caption.style.fontSize = "0.67rem";
    el.tokenStrip.append(caption);
    (entry.tokens || []).forEach((token) => {
      const chip = document.createElement("span");
      chip.className = `token ${token.kind}`;
      chip.textContent = token.label;
      chip.title = `Token ${token.id}`;
      el.tokenStrip.append(chip);
    });
  }

  function interpolateColor(from, to, t) {
    const mix = from.map((value, index) => Math.round(value + (to[index] - value) * t));
    return `rgb(${mix[0]}, ${mix[1]}, ${mix[2]})`;
  }

  function heatColor(value, maxAbs) {
    const zero = cssRgb("--heat-zero", [42, 52, 66]);
    const negative = cssRgb("--heat-negative", [85, 169, 238]);
    const positive = cssRgb("--heat-positive", [238, 85, 87]);
    if (!Number.isFinite(value) || maxAbs <= 0) return `rgb(${zero.join(", ")})`;
    const t = Math.max(-1, Math.min(1, value / maxAbs));
    if (t < 0) return interpolateColor(zero, negative, Math.abs(t));
    return interpolateColor(zero, positive, t);
  }

  function renderHeatmap() {
    const svg = el.memoryHeatmap;
    svg.replaceChildren();
    const slots = state.memory.slots;
    const width = state.memory.width;
    const entry = selectedEntry();
    const memory = entry ? entry.after : null;
    const values = memory ? memory.memory : Array(slots * width).fill(0);
    const maxAbs = Math.max(0.05, ...values.map((value) => Math.abs(Number(value) || 0)));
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
        fill: "rgba(255,255,255,0.64)",
        "font-size": 10,
        "font-family": "ui-monospace, monospace",
      });
      label.textContent = `feature ${dim}`;
      svg.append(label);
    }

    const changed = new Set((entry?.changed_cells || []).map((item) => `${item.slot}:${item.dim}`));
    const activeSlots = entry
      ? setOf(entry.kind === "statement" ? entry.top_write_slots : entry.top_read_slots)
      : new Set();
    const activeColor = entry?.kind === "statement" ? cssValue("--highlight-write", "#ffe066") : cssValue("--highlight-read", "#55eed7");
    const activeFill = entry?.kind === "statement" ? "rgba(255,224,102,0.14)" : "rgba(85,238,215,0.12)";

    for (let slot = 0; slot < slots; slot++) {
      const y = top + slot * (cellH + gapY);
      const active = activeSlots.has(slot);
      if (active) {
        svg.append(svgElement("rect", {
          x: left - 6,
          y: y - 5,
          width: width * cellW + Math.max(0, width - 1) * gapX + 12,
          height: cellH + 10,
          rx: 8,
          fill: activeFill,
          stroke: activeColor,
          "stroke-width": 1.5,
          "stroke-dasharray": "5 4",
        }));
      }
      const rowLabel = svgElement("text", {
        x: left - 14,
        y: y + cellH / 2 + 4,
        "text-anchor": "end",
        fill: active ? activeColor : "rgba(255,255,255,0.64)",
        "font-size": 10.5,
        "font-weight": active ? 700 : 500,
        "font-family": "ui-monospace, monospace",
      });
      rowLabel.textContent = `slot ${slot}`;
      svg.append(rowLabel);

      for (let dim = 0; dim < width; dim++) {
        const index = slot * width + dim;
        const value = Number(values[index]) || 0;
        const x = left + dim * (cellW + gapX);
        const isChanged = changed.has(`${slot}:${dim}`);
        const cell = svgElement("rect", {
          x,
          y,
          width: cellW,
          height: cellH,
          rx: 6,
          fill: heatColor(value, maxAbs),
          stroke: isChanged ? cssValue("--highlight-change", "#ffffff") : "rgba(255,255,255,0.12)",
          "stroke-width": isChanged ? 3 : 1,
        });
        const title = svgElement("title");
        const usage = memory?.usage?.[slot] ?? 0;
        const writeWeight = memory?.write_weighting?.[slot] ?? 0;
        const readWeight = memory?.read_weighting?.[slot] ?? 0;
        title.textContent = `slot ${slot}, feature ${dim}: ${formatSigned(value, 5)} · usage ${formatNumber(usage, 3)} · write w ${formatNumber(writeWeight, 3)} · read w ${formatNumber(readWeight, 3)}${isChanged ? " · changed this turn" : ""}`;
        cell.append(title);
        svg.append(cell);

        const text = svgElement("text", {
          x: x + cellW / 2,
          y: y + cellH / 2 + 4,
          "text-anchor": "middle",
          fill: cssValue("--main-text", "#ffffff"),
          stroke: "rgba(0,0,0,0.55)",
          "stroke-width": 2.4,
          "paint-order": "stroke",
          "font-size": 10.5,
          "font-weight": 600,
          "font-family": "ui-monospace, monospace",
        });
        text.textContent = formatNumber(value, 3);
        svg.append(text);
      }
    }
  }

  function renderBars(container, values, kind, activeSlots, limit = 1) {
    container.replaceChildren();
    const list = values || [];
    const maxValue = Math.max(limit, ...list.map((value) => Math.abs(Number(value) || 0)));
    list.forEach((raw, slot) => {
      const value = Number(raw) || 0;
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

  function renderWeights() {
    const entry = selectedEntry();
    const memory = entry ? entry.after : null;
    const usage = memory?.usage || Array(state.memory.slots).fill(0);
    const write = memory?.write_weighting || Array(state.memory.slots).fill(0);
    const read = memory?.read_weighting || Array(state.memory.slots).fill(0);
    const usageActive = new Set();
    const writeActive = new Set();
    const readActive = new Set();
    if (entry) {
      (entry.changed_cells || []).forEach((change) => usageActive.add(change.slot));
      if (entry.kind === "statement") setOf(entry.top_write_slots).forEach((slot) => writeActive.add(slot));
      if (entry.kind === "question") setOf(entry.top_read_slots).forEach((slot) => readActive.add(slot));
    }
    renderBars(el.usageBars, usage, "usage", usageActive, 1);
    renderBars(el.writeWeights, write, "write", writeActive, 1);
    renderBars(el.readWeights, read, "read", readActive, 1);
  }

  function renderAnswer() {
    const entry = selectedEntry();
    el.answerCard.replaceChildren();
    if (!entry || entry.kind !== "question" || !entry.answer) {
      el.answerCard.hidden = true;
      return;
    }
    el.answerCard.hidden = false;
    const answer = entry.answer;
    const wrong = answer.truth_known && !answer.correct;
    el.answerCard.className = `answer-card${wrong ? " wrong" : ""}`;

    const kicker = document.createElement("div");
    kicker.className = "answer-kicker";
    kicker.textContent = `Model answer · querying ${state.people[answer.person]?.label || "person"}`;
    const main = document.createElement("div");
    main.className = `answer-main${wrong ? " wrong" : ""}`;
    const strong = document.createElement("strong");
    strong.textContent = answer.predicted_name;
    const conf = document.createElement("span");
    conf.textContent = `${formatPercent(answer.confidence)} confidence`;
    main.append(strong, conf);

    const list = document.createElement("div");
    list.className = "probability-list";
    (answer.probabilities || []).forEach((probability, placeIndex) => {
      const row = document.createElement("div");
      row.className = `probability-row${placeIndex === answer.predicted ? " chosen" : ""}${answer.truth_known && placeIndex === answer.truth_place ? " truth" : ""}`;
      const label = document.createElement("span");
      label.className = "probability-label";
      label.textContent = state.places[placeIndex]?.label || String(placeIndex);
      const track = document.createElement("span");
      track.className = "probability-track";
      const fill = document.createElement("span");
      fill.className = "probability-fill";
      fill.style.width = `${Math.max(0, Math.min(100, probability * 100))}%`;
      track.append(fill);
      const value = document.createElement("span");
      value.className = "probability-value";
      value.textContent = formatPercent(probability);
      row.append(label, track, value);
      list.append(row);
    });

    const note = document.createElement("p");
    note.className = "truth-note";
    if (answer.truth_known) {
      note.textContent = answer.correct
        ? `Matches the parsed story: ${state.people[answer.person]?.label} is in the ${answer.truth_name}.`
        : `The parsed story says ${state.people[answer.person]?.label} is in the ${answer.truth_name}. The learned memory read selected a different place.`;
    } else {
      note.textContent = "The parsed story has no statement about this person, so there is no simulator truth to compare.";
    }
    el.answerCard.append(kicker, main, list, note);
  }

  function renderFacts() {
    el.factsList.replaceChildren();
    (state.facts || []).forEach((fact) => {
      const row = document.createElement("div");
      row.className = `fact-row${fact.known ? "" : " unknown"}`;
      const person = document.createElement("span");
      person.className = "fact-person";
      const dot = document.createElement("i");
      dot.className = "fact-dot";
      const name = document.createElement("span");
      name.textContent = fact.person_name;
      person.append(dot, name);
      const value = document.createElement("strong");
      value.textContent = fact.known ? `in the ${fact.place_name}` : "not mentioned";
      row.append(person, value);
      el.factsList.append(row);
    });
  }

  function renderAll() {
    updateStats();
    updateButtons();
    renderExamples();
    renderHistory();
    renderSelectedHeader(selectedEntry());
    renderHeatmap();
    renderWeights();
    renderAnswer();
    renderFacts();
  }

  function applyState(next, selectLast = false) {
    state = next;
    state.history = state.history || [];
    state.facts = state.facts || [];
    state.examples = state.examples || [];
    if (state.history.length === 0) {
      selectedIndex = null;
    } else if (selectLast || selectedIndex === null || selectedIndex >= state.history.length) {
      selectedIndex = state.history.length - 1;
    }
    renderAll();
  }

  function showComposerError(message) {
    el.composerError.textContent = message;
    el.composerError.hidden = !message;
  }

  function hideComposerError() {
    el.composerError.hidden = true;
    el.composerError.textContent = "";
  }

  async function submitSentence(event) {
    event.preventDefault();
    if (busy || !state) return;
    const text = el.sentenceInput.value.trim();
    if (!text) {
      showComposerError("Type a statement or a question first.");
      el.sentenceInput.focus();
      return;
    }
    hideComposerError();
    busy = true;
    updateButtons();
    try {
      const response = call("submit", text);
      applyState(response.state, true);
      el.sentenceInput.value = "";
      const last = state.history[state.history.length - 1];
      if (last.kind === "question" && last.answer) {
        setStatus(`Model answered: ${last.answer.predicted_name} (${formatPercent(last.answer.confidence)} confidence)`);
      } else if (last.fact) {
        setStatus(`Recorded ${last.fact.person_name} → ${last.fact.place_name} in story memory.`);
      }
    } catch (error) {
      showComposerError(error.message || String(error));
      setStatus(error.message || String(error), true);
    } finally {
      busy = false;
      updateButtons();
      el.sentenceInput.focus();
    }
  }

  async function undoLast() {
    if (busy || !state || !state.history.length) return;
    busy = true;
    updateButtons();
    try {
      const response = call("undo");
      applyState(response.state, true);
      hideComposerError();
      setStatus("Removed the last sentence and replayed the remaining story.");
    } catch (error) {
      setStatus(error.message || String(error), true);
    } finally {
      busy = false;
      updateButtons();
    }
  }

  async function restartStory() {
    if (busy || !state) return;
    busy = true;
    updateButtons();
    try {
      const response = call("restart");
      selectedIndex = null;
      applyState(response.state, false);
      hideComposerError();
      setStatus("Story cleared and memory reset. The pretrained model is unchanged.");
    } catch (error) {
      setStatus(error.message || String(error), true);
    } finally {
      busy = false;
      updateButtons();
    }
  }

  function insertText(text) {
    const input = el.sentenceInput;
    const start = input.selectionStart ?? input.value.length;
    const end = input.selectionEnd ?? input.value.length;
    input.value = input.value.slice(0, start) + text + input.value.slice(end);
    const caret = start + text.length;
    input.focus();
    input.setSelectionRange(caret, caret);
    hideComposerError();
  }

  function bindEvents() {
    el.composer.addEventListener("submit", submitSentence);
    el.undoButton.addEventListener("click", undoLast);
    el.restartButton.addEventListener("click", restartStory);
    document.querySelectorAll("[data-insert]").forEach((button) => {
      button.addEventListener("click", () => insertText(button.dataset.insert));
    });
    el.sentenceInput.addEventListener("input", hideComposerError);
  }

  async function boot() {
    bindEvents();
    try {
      await loadWasm();
      const response = call("create", "");
      applyState(response.state, false);
      el.loading.classList.add("hidden");
      el.sentenceInput.focus();
    } catch (error) {
      el.loading.textContent = `Initialization failed: ${error.message || String(error)}`;
      setStatus(error.message || String(error), true);
    }
  }

  boot();
})();
