"use strict";

/* app.js — UI wiring and rendering for the playground. */

(function () {
  // ---------- state ----------

  const state = {
    datasetKey: "circle",
    noise: 0.1,          // 0..0.5
    lr: 0.03,
    activation: "tanh",
    batchSize: 10,
    hidden: [4, 2],      // neurons per hidden layer
    featureKeys: new Set(["x1", "x2"]),
    playing: false,
    epoch: 0,
    train: [],           // { p:[x1,x2], x:[features], y:±1 }
    test: [],
    net: null,
    lossHistory: [],     // { train, test }
  };

  const N_POINTS = 320;
  const TRAIN_RATIO = 0.8;
  const MAX_HIDDEN_LAYERS = 5;
  const MAX_NEURONS = 8;
  const GRID = 64;       // heatmap resolution

  // ---------- DOM ----------

  const $ = (id) => document.getElementById(id);
  const els = {
    play: $("btn-play"), step: $("btn-step"), reset: $("btn-reset"), regen: $("btn-regen"),
    epoch: $("stat-epoch"), trainLoss: $("stat-train"), testLoss: $("stat-test"), acc: $("stat-acc"),
    dataset: $("sel-dataset"), noise: $("rng-noise"), noiseLbl: $("lbl-noise"),
    features: $("features"), lr: $("sel-lr"), act: $("sel-act"),
    batch: $("rng-batch"), batchLbl: $("lbl-batch"),
    layerMinus: $("btn-layer-minus"), layerPlus: $("btn-layer-plus"),
    layerControls: $("layer-controls"),
    cvOut: $("cv-output"), cvNet: $("cv-network"), cvLoss: $("cv-loss"),
  };
  const ctxOut = els.cvOut.getContext("2d");
  const ctxNet = els.cvNet.getContext("2d");
  const ctxLoss = els.cvLoss.getContext("2d");
  const heat = document.createElement("canvas");
  heat.width = GRID;
  heat.height = GRID;
  const ctxHeat = heat.getContext("2d");

  // ---------- colours ----------

  const POS = [110, 168, 254]; // --accent  (class +1)
  const NEG = [255, 158, 87];  // --accent2 (class -1)
  const MID = [24, 27, 34];    // background between the classes

  function lerp(a, b, t) { return a + (b - a) * t; }

  function valueToRGB(v) {
    // v ∈ [-1, 1] → blend from MID toward the class colour
    const c = v >= 0 ? POS : NEG;
    const t = Math.min(1, Math.abs(v)) * 0.85;
    return [lerp(MID[0], c[0], t), lerp(MID[1], c[1], t), lerp(MID[2], c[2], t)];
  }

  // ---------- data / network lifecycle ----------

  function activeFeatures() {
    return FEATURES.filter((f) => state.featureKeys.has(f.key));
  }

  function refeaturize() {
    const feats = activeFeatures();
    for (const ex of state.train) ex.x = featurize(ex.p, feats);
    for (const ex of state.test) ex.x = featurize(ex.p, feats);
  }

  function regenerateData() {
    const pts = Datasets[state.datasetKey].gen(N_POINTS, state.noise);
    // shuffle, then split
    for (let i = pts.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [pts[i], pts[j]] = [pts[j], pts[i]];
    }
    const cut = Math.floor(pts.length * TRAIN_RATIO);
    state.train = pts.slice(0, cut);
    state.test = pts.slice(cut);
    refeaturize();
  }

  function resetNetwork() {
    const sizes = [activeFeatures().length, ...state.hidden, 1];
    state.net = new Network(sizes, state.activation);
    state.epoch = 0;
    state.lossHistory = [];
    updateStats();
    drawAll();
  }

  function trainEpoch() {
    const train = state.train;
    // fresh order every epoch
    const idx = train.map((_, i) => i);
    for (let i = idx.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    for (let s = 0; s < idx.length; s += state.batchSize) {
      const batch = [];
      for (let k = s; k < Math.min(s + state.batchSize, idx.length); k++) {
        batch.push(train[idx[k]]);
      }
      state.net.trainBatch(batch, state.lr);
    }
    state.epoch++;
    state.lossHistory.push({
      train: state.net.meanLoss(state.train),
      test: state.net.meanLoss(state.test),
    });
    if (state.lossHistory.length > 2000) state.lossHistory.shift();
  }

  // ---------- rendering ----------

  function drawOutput() {
    const feats = activeFeatures();
    const img = ctxHeat.createImageData(GRID, GRID);
    const d = img.data;
    for (let gy = 0; gy < GRID; gy++) {
      // canvas y grows downward; domain x2 grows upward
      const x2 = DOMAIN - (gy + 0.5) * (2 * DOMAIN / GRID);
      for (let gx = 0; gx < GRID; gx++) {
        const x1 = -DOMAIN + (gx + 0.5) * (2 * DOMAIN / GRID);
        const v = state.net.predict(featurize([x1, x2], feats));
        const [r, g, b] = valueToRGB(v);
        const o = (gy * GRID + gx) * 4;
        d[o] = r; d[o + 1] = g; d[o + 2] = b; d[o + 3] = 255;
      }
    }
    ctxHeat.putImageData(img, 0, 0);

    const W = els.cvOut.width;
    ctxOut.imageSmoothingEnabled = true;
    ctxOut.drawImage(heat, 0, 0, W, W);

    const toPx = (p) => [
      ((p[0] + DOMAIN) / (2 * DOMAIN)) * W,
      ((DOMAIN - p[1]) / (2 * DOMAIN)) * W,
    ];
    const dot = (ex, ring) => {
      const [px, py] = toPx(ex.p);
      if (px < -4 || px > W + 4 || py < -4 || py > W + 4) return;
      const c = ex.y === 1 ? POS : NEG;
      ctxOut.beginPath();
      ctxOut.arc(px, py, 3, 0, 2 * Math.PI);
      ctxOut.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`;
      ctxOut.fill();
      ctxOut.lineWidth = ring ? 1.6 : 1;
      ctxOut.strokeStyle = ring ? "rgba(230,233,239,.95)" : "rgba(15,17,21,.8)";
      ctxOut.stroke();
    };
    for (const ex of state.train) dot(ex, false);
    for (const ex of state.test) dot(ex, true);
  }

  function drawNetwork() {
    const W = els.cvNet.width;
    const H = els.cvNet.height;
    ctxNet.clearRect(0, 0, W, H);

    const sizes = state.net.sizes;
    const cols = sizes.length;
    const xPad = 46;
    const colX = (l) => xPad + (l * (W - 2 * xPad)) / (cols - 1);
    const rowY = (l, i) => {
      const n = sizes[l];
      const span = Math.min(H - 60, n * 52);
      const top = (H - span) / 2;
      return n === 1 ? H / 2 : top + (i * span) / (n - 1);
    };

    // edges
    for (let l = 0; l < state.net.weights.length; l++) {
      for (let j = 0; j < sizes[l + 1]; j++) {
        for (let i = 0; i < sizes[l]; i++) {
          const w = state.net.weights[l][j][i];
          const mag = Math.min(1, Math.abs(w) / 2);
          const c = w >= 0 ? POS : NEG;
          ctxNet.strokeStyle = `rgba(${c[0]},${c[1]},${c[2]},${0.15 + 0.75 * mag})`;
          ctxNet.lineWidth = 0.4 + 3 * mag;
          ctxNet.beginPath();
          ctxNet.moveTo(colX(l), rowY(l, i));
          ctxNet.lineTo(colX(l + 1), rowY(l + 1, j));
          ctxNet.stroke();
        }
      }
    }

    // nodes
    const feats = activeFeatures();
    for (let l = 0; l < cols; l++) {
      for (let i = 0; i < sizes[l]; i++) {
        const x = colX(l);
        const y = rowY(l, i);
        ctxNet.beginPath();
        ctxNet.arc(x, y, 11, 0, 2 * Math.PI);
        ctxNet.fillStyle = "#20242e";
        ctxNet.fill();
        ctxNet.strokeStyle = "#3a4252";
        ctxNet.lineWidth = 1.5;
        ctxNet.stroke();
        if (l === 0) {
          ctxNet.fillStyle = "#9aa3b2";
          ctxNet.font = "11px sans-serif";
          ctxNet.textAlign = "right";
          ctxNet.textBaseline = "middle";
          ctxNet.fillText(feats[i] ? feats[i].label : "?", x - 16, y);
        }
        if (l === cols - 1) {
          ctxNet.fillStyle = "#9aa3b2";
          ctxNet.font = "11px sans-serif";
          ctxNet.textAlign = "left";
          ctxNet.textBaseline = "middle";
          ctxNet.fillText("out", x + 16, y);
        }
      }
    }
  }

  function drawLoss() {
    const W = els.cvLoss.width;
    const H = els.cvLoss.height;
    ctxLoss.clearRect(0, 0, W, H);
    const hist = state.lossHistory;
    if (hist.length < 2) return;

    const view = hist.slice(-400);
    let max = 0;
    for (const h of view) max = Math.max(max, h.train, h.test);
    max = Math.max(max, 1e-6);

    const line = (key, color) => {
      ctxLoss.strokeStyle = color;
      ctxLoss.lineWidth = 1.6;
      ctxLoss.beginPath();
      view.forEach((h, i) => {
        const x = (i / (view.length - 1)) * (W - 8) + 4;
        const y = H - 6 - (h[key] / max) * (H - 14);
        if (i === 0) ctxLoss.moveTo(x, y);
        else ctxLoss.lineTo(x, y);
      });
      ctxLoss.stroke();
    };
    line("test", `rgb(${NEG[0]},${NEG[1]},${NEG[2]})`);
    line("train", `rgb(${POS[0]},${POS[1]},${POS[2]})`);
  }

  function drawAll() {
    drawOutput();
    drawNetwork();
    drawLoss();
  }

  function updateStats() {
    els.epoch.textContent = state.epoch;
    const last = state.lossHistory[state.lossHistory.length - 1];
    els.trainLoss.textContent = last ? last.train.toFixed(3) : "—";
    els.testLoss.textContent = last ? last.test.toFixed(3) : "—";
    els.acc.textContent = state.net
      ? (state.net.accuracy(state.test) * 100).toFixed(0) + "%"
      : "—";
  }

  // ---------- controls ----------

  function renderLayerControls() {
    els.layerControls.innerHTML = "";
    state.hidden.forEach((n, li) => {
      const chip = document.createElement("span");
      chip.className = "layer-chip";
      const minus = document.createElement("button");
      minus.textContent = "−";
      minus.title = "Remove a neuron";
      const label = document.createElement("strong");
      label.textContent = n;
      const plus = document.createElement("button");
      plus.textContent = "+";
      plus.title = "Add a neuron";
      minus.addEventListener("click", () => {
        if (state.hidden[li] > 1) {
          state.hidden[li]--;
          renderLayerControls();
          resetNetwork();
        }
      });
      plus.addEventListener("click", () => {
        if (state.hidden[li] < MAX_NEURONS) {
          state.hidden[li]++;
          renderLayerControls();
          resetNetwork();
        }
      });
      chip.append(minus, label, plus);
      els.layerControls.appendChild(chip);
    });
    if (!state.hidden.length) {
      const note = document.createElement("span");
      note.className = "layer-chip";
      note.textContent = "no hidden layers (linear model)";
      els.layerControls.appendChild(note);
    }
  }

  function setPlaying(on) {
    state.playing = on;
    els.play.textContent = on ? "⏸ Pause" : "▶ Train";
  }

  function initControls() {
    // dataset select
    for (const [key, ds] of Object.entries(Datasets)) {
      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = ds.label;
      if (key === state.datasetKey) opt.selected = true;
      els.dataset.appendChild(opt);
    }
    els.dataset.addEventListener("change", () => {
      state.datasetKey = els.dataset.value;
      regenerateData();
      resetNetwork();
    });

    els.noise.addEventListener("input", () => {
      state.noise = els.noise.value / 100;
      els.noiseLbl.textContent = els.noise.value + "%";
      regenerateData();
      resetNetwork();
    });

    // feature checkboxes
    for (const f of FEATURES) {
      const label = document.createElement("label");
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = state.featureKeys.has(f.key);
      cb.addEventListener("change", () => {
        if (cb.checked) {
          state.featureKeys.add(f.key);
        } else if (state.featureKeys.size > 1) {
          state.featureKeys.delete(f.key);
        } else {
          cb.checked = true; // keep at least one input
          return;
        }
        refeaturize();
        resetNetwork();
      });
      label.append(cb, document.createTextNode(" " + f.label));
      els.features.appendChild(label);
    }

    els.lr.addEventListener("change", () => { state.lr = parseFloat(els.lr.value); });
    els.act.addEventListener("change", () => {
      state.activation = els.act.value;
      resetNetwork();
    });
    els.batch.addEventListener("input", () => {
      state.batchSize = parseInt(els.batch.value, 10);
      els.batchLbl.textContent = els.batch.value;
    });

    els.layerPlus.addEventListener("click", () => {
      if (state.hidden.length < MAX_HIDDEN_LAYERS) {
        state.hidden.push(state.hidden.length ? state.hidden[state.hidden.length - 1] : 4);
        renderLayerControls();
        resetNetwork();
      }
    });
    els.layerMinus.addEventListener("click", () => {
      if (state.hidden.length > 0) {
        state.hidden.pop();
        renderLayerControls();
        resetNetwork();
      }
    });

    els.play.addEventListener("click", () => setPlaying(!state.playing));
    els.step.addEventListener("click", () => {
      setPlaying(false);
      trainEpoch();
      updateStats();
      drawAll();
    });
    els.reset.addEventListener("click", () => {
      setPlaying(false);
      resetNetwork();
    });
    els.regen.addEventListener("click", () => {
      regenerateData();
      resetNetwork();
    });

    document.addEventListener("keydown", (e) => {
      if (e.code === "Space" && e.target === document.body) {
        e.preventDefault();
        setPlaying(!state.playing);
      }
    });
  }

  // ---------- main loop ----------

  function tick() {
    if (state.playing) {
      trainEpoch();
      updateStats();
      drawAll();
    }
    requestAnimationFrame(tick);
  }

  initControls();
  renderLayerControls();
  regenerateData();
  resetNetwork();
  requestAnimationFrame(tick);

  // exposed for the self-test page
  window.__playground = { state, trainEpoch, regenerateData, resetNetwork };
})();
