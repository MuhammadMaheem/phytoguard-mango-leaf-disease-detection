/* Interactive experiments for the live demo. Uses the globals defined in app.js. */
const Lab = (() => {
  const $ = (id) => document.getElementById(id);
  const timers = {};
  let knnStep = 0;      // neighbours revealed so far
  let occModel = "XGBoost";
  let occSeq = 0;

  const stop = (name) => {
    clearInterval(timers[name]);
    cancelAnimationFrame(timers[name]);
    delete timers[name];
  };

  /* ---------- kNN: the nearest training leaves vote one by one ---------- */
  const classColour = (name) => CLASS_PALETTE[Math.max(0, state.metrics.dataset.classes.indexOf(name)) % CLASS_PALETTE.length];
  const showDistance = (d) => (d < 1 ? d.toFixed(3) : d.toFixed(2));
  /* Same rule as the server: one vote each, or 1 / distance when the model is distance-weighted. */
  const voteWeight = (ex, n) => (ex.knn_weights === "distance" ? 1 / Math.max(n.distance, 1e-9) : 1);

  function buildKnn(ex) {
    const near = ex.knn_neighbours;
    const farthest = Math.max(...near.map((n) => n.distance), 1e-9);
    const sweep = state.metrics.training_curves.knn;
    $("knn-desc").textContent =
      (ex.knn_k === 1 ? "The nearest training leaf. " : `The ${ex.knn_k} nearest training leaves, closest first. `) +
      (ex.knn_weights === "distance" ? "Closer leaves count more." : "Each one gets one vote.") +
      (ex.knn_k === 1 ? " With k = 1 a single leaf decides the answer." : "");
    $("knn-bar-note").textContent =
      `Bar length is the ${sweep.metric} distance to this leaf, so a shorter bar is a closer match`;
    $("knn-list").innerHTML = near
      .map((n, i) => `<button type="button" class="knn-row" role="listitem" data-i="${i}" style="--c:${classColour(n.class_name)}">
        <span class="num knn-rank">${i + 1}</span>
        <span class="knn-name">${escapeHtml(n.class_name)}</span>
        <span class="knn-bar"><i style="width:${Math.max(3, (n.distance / farthest) * 100).toFixed(1)}%"></i></span>
        <span class="num knn-dist">${showDistance(n.distance)}</span>
      </button>`)
      .join("");
    $("knn-votes").innerHTML = state.metrics.dataset.classes
      .map((c) => `<div class="vote-row" data-c="${escapeHtml(c)}" style="--c:${classColour(c)}">
        <span class="vote-name">${escapeHtml(c)}</span>
        <div class="vote-track"><div class="vote-fill"></div><i class="vote-final" style="left:${((ex.knn_votes[c] || 0) * 100).toFixed(1)}%" title="Final share ${((ex.knn_votes[c] || 0) * 100).toFixed(1)}%"></i></div>
        <span class="num vote-pct">0%</span>
      </div>`)
      .join("");
    $("knn-list").querySelectorAll(".knn-row").forEach((row) =>
      row.addEventListener("click", () => {
        pauseVote();
        showNeighbours(Number(row.dataset.i) + 1);
      })
    );
  }

  function showNeighbours(count) {
    const ex = state.currentDiagnosis?.explain;
    if (!ex) return;
    const near = ex.knn_neighbours;
    knnStep = Math.max(0, Math.min(near.length, count));
    const tally = {};
    near.slice(0, knnStep).forEach((n) => (tally[n.class_name] = (tally[n.class_name] || 0) + voteWeight(ex, n)));
    const total = Object.values(tally).reduce((a, b) => a + b, 0);
    const lead = Object.keys(tally).sort((a, b) => tally[b] - tally[a])[0];

    document.querySelectorAll("#knn-list .knn-row").forEach((row, i) => {
      row.classList.toggle("shown", i < knnStep);
      row.classList.toggle("current", i === knnStep - 1);
    });
    document.querySelectorAll("#knn-votes .vote-row").forEach((row) => {
      const share = total ? (tally[row.dataset.c] || 0) / total : 0;
      row.classList.toggle("lead", row.dataset.c === lead);
      row.querySelector(".vote-fill").style.width = `${share * 100}%`;
      row.querySelector(".vote-pct").textContent = `${(share * 100).toFixed(0)}%`;
    });
    const last = near[knnStep - 1];
    $("knn-step-label").textContent = last
      ? `Neighbour ${knnStep} of ${near.length} · ${last.class_name} · distance ${showDistance(last.distance)}`
      : `No neighbours yet · ${near.length} to come`;
    $("knn-leader").textContent = lead ? `${lead} ${((tally[lead] / total) * 100).toFixed(0)}%` : "--";
    if (last) {
      const list = $("knn-list");
      const row = list.children[knnStep - 1];
      list.scrollTop = row.offsetTop - (list.clientHeight - row.offsetHeight) / 2;
    }
  }

  function pauseVote() {
    stop("knn");
    $("knn-play").textContent = "Play vote";
  }

  function toggleVote() {
    if (timers.knn) return pauseVote();
    const k = state.currentDiagnosis.explain.knn_neighbours.length;
    if (reducedMotion()) return showNeighbours(k);
    showNeighbours(0);
    $("knn-play").textContent = "Pause";
    timers.knn = setInterval(() => (knnStep >= k ? pauseVote() : showNeighbours(knnStep + 1)), Math.min(520, Math.max(90, 2800 / k)));
  }

  /* ---------- XGBoost: confidence as trees are added ---------- */
  function buildRace() {
    $("xgb-race").innerHTML = state.metrics.dataset.classes
      .map((c, i) => `<div class="race-row" data-i="${i}"><span>${c}</span><div class="race-track"><div class="race-fill"></div></div><span class="num race-pct">0%</span></div>`)
      .join("");
  }

  function showRound(index) {
    const ex = state.currentDiagnosis?.explain;
    if (!ex) return;
    const probs = ex.xgb_staged[index];
    const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).map(([, i]) => i);
    document.querySelectorAll(".race-row").forEach((rowEl) => {
      const i = Number(rowEl.dataset.i);
      rowEl.style.transform = `translateY(${order.indexOf(i) * 38}px)`;
      rowEl.querySelector(".race-fill").style.width = `${probs[i] * 100}%`;
      rowEl.querySelector(".race-pct").textContent = `${(probs[i] * 100).toFixed(0)}%`;
    });
    const rounds = ex.xgb_rounds[index];
    $("xgb-slider").value = index;
    $("xgb-round").textContent = rounds;
    $("xgb-trees").textContent = (rounds * state.metrics.dataset.num_classes).toLocaleString();
    $("xgb-leader").textContent = `${state.metrics.dataset.classes[order[0]]} ${(probs[order[0]] * 100).toFixed(1)}%`;
  }

  function pauseForest() {
    stop("xgb");
    $("xgb-play").textContent = "Grow forest";
  }

  function toggleForest() {
    if (timers.xgb) return pauseForest();
    const last = state.currentDiagnosis.explain.xgb_rounds.length - 1;
    let i = 0;
    showRound(0);
    $("xgb-play").textContent = "Pause";
    timers.xgb = setInterval(() => {
      showRound(++i);
      if (i >= last) pauseForest();
    }, 190);
  }

  /* ---------- Occlusion heatmap ---------- */
  function clearOcclusion() {
    occSeq++;
    $("occ-grid").innerHTML = "";
    $("occ-leaf").parentElement.classList.remove("busy");
    $("occ-run").disabled = false;
    $("occ-notes").innerHTML = "<p>Pick a model and press <strong>Run</strong>. It takes a few seconds on this CPU.</p>";
  }

  async function runOcclusion() {
    const data = state.currentDiagnosis;
    if (!data) return;
    clearOcclusion();
    const token = occSeq;
    $("occ-run").disabled = true;
    $("occ-leaf").parentElement.classList.add("busy");
    $("occ-notes").innerHTML = `<p>Covering 49 spots one at a time and asking ${occModel} again…</p>`;
    try {
      const form = new FormData();
      form.append("file", await (await fetch(data.previewUrl)).blob(), "leaf.jpg");
      form.append("model", occModel);
      const res = await fetch("/api/occlusion", { method: "POST", body: form });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const out = await res.json();
      if (token !== occSeq) return;
      // Colour scale is relative, but a tiny absolute drop is never painted as important.
      const scale = Math.max(out.max_drop, 0.1);
      $("occ-grid").innerHTML = out.grid.flat()
        .map((v, i) => `<div class="occ-cell" title="Confidence lost when covered here: ${(v * 100).toFixed(1)}%" style="background: rgba(${palette.badRgb}, ${((v / scale) * 0.75).toFixed(3)}); animation-delay: ${i * 14}ms"></div>`)
        .join("");
      const verdict = out.max_drop < 0.05
        ? "Covering any one area barely changes the answer: the evidence is spread over the leaf."
        : `Covering the most important area costs ${(out.max_drop * 100).toFixed(1)} points of confidence.`;
      $("occ-notes").innerHTML = `
        <p><strong>${out.model}</strong> predicts <strong>${out.class_name}</strong> with ${(out.base_probability * 100).toFixed(1)}% confidence.</p>
        <p>${verdict}</p>
        <p>Red on the leaf is a good sign. Red on the plain background would mean the model learned a shortcut.</p>`;
    } catch (err) {
      if (token === occSeq) showToast(`Heatmap failed: ${err.message}`, true);
    } finally {
      if (token === occSeq) {
        $("occ-run").disabled = false;
        $("occ-leaf").parentElement.classList.remove("busy");
      }
    }
  }

  /* ---------- Cover-up experiment ---------- */
  function canvasPoint(e) {
    const canvas = $("specimen-canvas");
    const rect = canvas.getBoundingClientRect(); // already includes zoom and pan
    const fit = Math.min(rect.width / canvas.width, rect.height / canvas.height);
    const x = (e.clientX - rect.left - (rect.width - canvas.width * fit) / 2) / fit;
    const y = (e.clientY - rect.top - (rect.height - canvas.height * fit) / 2) / fit;
    const toEdit = state.editCanvas.width / canvas.width;
    return { x: x * toEdit, y: y * toEdit, perCssPx: toEdit / fit };
  }

  /* Brush colour = typical leaf colour: the median of the colourful (non-background) pixels. */
  function leafColour() {
    const probe = document.createElement("canvas");
    probe.width = probe.height = 64;
    const p = probe.getContext("2d", { willReadFrequently: true });
    p.drawImage(state.loadedImageEl, 0, 0, 64, 64);
    const d = p.getImageData(0, 0, 64, 64).data;
    const all = [];
    for (let i = 0; i < d.length; i += 4) all.push([d[i], d[i + 1], d[i + 2]]);
    const colourful = all.filter(([r, g, b]) => {
      const max = Math.max(r, g, b);
      return max > 60 && (max - Math.min(r, g, b)) / max > 0.28;
    });
    const pool = colourful.length > 100 ? colourful : all;
    const median = (k) => pool.map((px) => px[k]).sort((a, b) => a - b)[pool.length >> 1];
    return `rgb(${median(0)}, ${median(1)}, ${median(2)})`;
  }

  function initPainting() {
    const viewport = $("specimen-viewport");
    let last = null;
    let brush = "";
    const paint = (e) => {
      const ctx = state.editCanvas.getContext("2d");
      const pt = canvasPoint(e);
      ctx.strokeStyle = brush;
      ctx.lineWidth = Number($("brush-size").value) * pt.perCssPx;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(last?.x ?? pt.x, last?.y ?? pt.y);
      ctx.lineTo(pt.x + 0.01, pt.y);
      ctx.stroke();
      last = pt;
      state.painted = true;
      drawSpecimenCanvas();
    };
    let down = false;
    viewport.addEventListener("pointerdown", (e) => {
      if (!state.painting || !state.editCanvas) return;
      down = true;
      last = null;
      brush = leafColour();
      viewport.setPointerCapture(e.pointerId);
      paint(e);
    });
    viewport.addEventListener("pointermove", (e) => down && paint(e));
    ["pointerup", "pointercancel"].forEach((evt) => viewport.addEventListener(evt, () => (down = false)));

    $("paint-toggle").addEventListener("click", () => setPainting(!state.painting));
    $("paint-reset-btn").addEventListener("click", () => {
      resetEditCanvas();
      drawSpecimenCanvas();
    });
    $("rediagnose-btn").addEventListener("click", rediagnose);
  }

  function setPainting(on) {
    state.painting = on;
    $("paint-toggle").setAttribute("aria-pressed", String(on));
    $("paint-toggle").textContent = on ? "Stop painting" : "Start painting";
    $("cover-controls").hidden = !on;
    $("specimen-viewport").classList.toggle("painting", on);
  }

  async function predictCanvas(canvas) {
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    const form = new FormData();
    form.append("file", blob, "edited.png");
    const res = await fetch("/api/predict", { method: "POST", body: form });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  async function rediagnose() {
    if (!state.painted) return showToast("Paint over part of the leaf first.", true);
    const edited = state.editCanvas;
    const original = document.createElement("canvas");
    original.width = edited.width;
    original.height = edited.height;
    original.getContext("2d").drawImage(state.loadedImageEl, 0, 0, original.width, original.height);

    $("rediagnose-btn").disabled = true;
    setBusy(true);
    $("cover-result").innerHTML = '<p class="muted">Models are reading the painted leaf…</p>';
    try {
      // Both versions go through the same path, so only the paint differs.
      const before = await predictCanvas(original);
      const after = await predictCanvas(edited);
      if (state.editCanvas !== edited) return; // another leaf was loaded meanwhile
      setBusy(false);
      await window.Flow?.play(after, edited.toDataURL("image/png"), { before });
      if (state.editCanvas !== edited) return;
      $("cover-result").innerHTML = MODEL_ORDER.map((name) => {
        const a = before.models[name];
        const b = after.models[name];
        const flipped = a.predicted_class !== b.predicted_class;
        return `<div class="cover-line${flipped ? " flipped" : ""}" style="--c:${MODEL_COLORS[name]}">
          <strong>${name}</strong>
          <span class="num">${a.predicted_class} ${(a.confidence * 100).toFixed(0)}% → ${b.predicted_class} ${(b.confidence * 100).toFixed(0)}%</span>
        </div>`;
      }).join("");
    } catch (err) {
      $("cover-result").innerHTML = "";
      showToast(`Re-diagnosis failed: ${err.message}`, true);
    } finally {
      setBusy(false);
      $("rediagnose-btn").disabled = false;
    }
  }

  /* ---------- Training replay ---------- */
  function setProgress(value) {
    state.curveProgress = value;
    $("replay-slider").value = Math.round(value * 100);
    renderTrainingCurves(value);
  }

  function replay() {
    stop("replay");
    const duration = reducedMotion() ? 1 : 6000;
    const start = performance.now();
    let drawn = 0;
    const frame = (now) => {
      const p = Math.min(1, (now - start) / duration);
      if (now - drawn > 60 || p === 1) {
        setProgress(Math.max(0.01, p));
        drawn = now;
      }
      if (p < 1) timers.replay = requestAnimationFrame(frame);
    };
    timers.replay = requestAnimationFrame(frame);
  }

  /* ---------- 3D auto-rotate ---------- */
  function toggleSpin(force) {
    const on = force ?? !timers.spin;
    stop("spin");
    $("pca-spin").setAttribute("aria-pressed", String(on));
    if (!on || state.pcaDim !== "3d") return;
    let angle = 0.8;
    timers.spin = setInterval(() => {
      angle += 0.025;
      Plotly.relayout("plot-pca-space", {
        "scene.camera.eye": { x: 1.7 * Math.cos(angle), y: 1.7 * Math.sin(angle), z: 0.7 },
      });
    }, 60);
  }

  /* ---------- Guided demo ---------- */
  const leafOfClass = (name) => state.demoImages.find((d) => d.true_label === name) || state.demoImages[0];
  const TOUR = [
    ["Pick an unseen leaf", "A powdery mildew leaf from the test set goes through the whole pipeline. Watch the model graph light up step by step.",
      () => { switchTab("diagnosis"); runDemoPrediction(leafOfClass("Powdery Mildew"), false); }],
    ["Cover the evidence", "Paint over the diseased area, then press Re-diagnose. If the answer changes, the model was using that area.",
      () => { switchTab("diagnosis"); setPainting(true); $("paint-toggle").scrollIntoView({ block: "center", behavior: "smooth" }); }],
    ["How kNN votes", "The 96 numbers place the leaf among the training leaves. kNN takes the k closest ones and lets each vote for its own disease; the tally builds as they are revealed.",
      () => { setPainting(false); switchTab("inside"); pauseVote(); setTimeout(toggleVote, 500); }],
    ["How XGBoost decides", () => `Each boosting round adds ${state.metrics.dataset.num_classes} small trees, one per disease. The race shows the diseases overtaking each other as trees are added.`,
      () => { switchTab("inside"); pauseForest(); setTimeout(() => { $("xgb-play").scrollIntoView({ block: "center", behavior: "smooth" }); toggleForest(); }, 500); }],
    ["Where it looks", "A patch slides over the leaf. Red marks the places where covering it hurts the answer most.",
      () => { switchTab("inside"); setTimeout(() => { $("occ-run").scrollIntoView({ block: "start", behavior: "smooth" }); runOcclusion(); }, 400); }],
    ["Watch them learn", "kNN's 50 steps (k = 1 to 50) and every XGBoost round, replayed. Time taken on this laptop is below.",
      () => { switchTab("benchmarks"); setTimeout(replay, 400); }],
    ["Where they fail", "Click a red cell to see which disease gets confused with which, for either model, then test a leaf of that class.",
      () => switchTab("confusion")],
  ];
  let tourAt = -1;

  function showTour(i) {
    if (i < 0 || i >= TOUR.length) return endTour();
    tourAt = i;
    const [title, text, action] = TOUR[i];
    $("tour").hidden = false;
    $("tour-step").textContent = `Step ${i + 1} of ${TOUR.length} · arrow keys work`;
    $("tour-title").textContent = title;
    $("tour-text").textContent = typeof text === "function" ? text() : text;
    $("tour-prev").disabled = i === 0;
    $("tour-next").textContent = i === TOUR.length - 1 ? "Finish" : "Next";
    action();
  }

  function endTour() {
    tourAt = -1;
    $("tour").hidden = true;
    setPainting(false);
  }

  function onKey(e) {
    if (e.target.matches("input, textarea") || e.ctrlKey || e.metaKey || e.altKey) return;
    const tabs = ["diagnosis", "inside", "benchmarks", "confusion", "explorer"];
    if (tourAt >= 0 && e.key === "ArrowRight") showTour(tourAt + 1);
    else if (tourAt >= 0 && e.key === "ArrowLeft") showTour(Math.max(0, tourAt - 1));
    else if (e.key === "Escape") endTour();
    else if (/^[1-5]$/.test(e.key)) switchTab(tabs[Number(e.key) - 1]);
    else if (e.key.toLowerCase() === "r") { switchTab("diagnosis"); $("random-leaf-btn").click(); }
  }

  /* ---------- Hooks called by app.js ---------- */
  function onDiagnosis(data) {
    pauseVote();
    pauseForest();
    clearOcclusion();
    $("occ-leaf").src = data.previewUrl;
    buildKnn(data.explain);
    showNeighbours(data.explain.knn_neighbours.length);
    $("xgb-slider").max = data.explain.xgb_rounds.length - 1;
    showRound(data.explain.xgb_rounds.length - 1);
  }

  function onTab(name) {
    if (name !== "inside") { pauseVote(); pauseForest(); }
    if (name !== "benchmarks") stop("replay");
    if (name !== "explorer") toggleSpin(false);
  }

  /* Neighbour colours are copied from the palette when drawn, so redraw them after a theme change. */
  function onTheme() {
    const data = state.currentDiagnosis;
    if (!data) return;
    const shown = knnStep;
    buildKnn(data.explain);
    showNeighbours(shown);
  }

  function ready() {
    $("knn-play").addEventListener("click", toggleVote);
    $("xgb-play").addEventListener("click", toggleForest);
    $("xgb-slider").addEventListener("input", (e) => { pauseForest(); showRound(Number(e.target.value)); });
    $("occ-run").addEventListener("click", runOcclusion);
    document.querySelectorAll("#occ-model-group .seg-btn").forEach((btn) =>
      btn.addEventListener("click", () => {
        occModel = btn.dataset.model;
        document.querySelectorAll("#occ-model-group .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        clearOcclusion();
      })
    );
    $("replay-btn").addEventListener("click", replay);
    $("replay-slider").addEventListener("input", (e) => { stop("replay"); setProgress(e.target.value / 100); });
    $("pca-spin").addEventListener("click", () => toggleSpin());
    $("tour-btn").addEventListener("click", () => showTour(0));
    $("tour-next").addEventListener("click", () => showTour(tourAt + 1));
    $("tour-prev").addEventListener("click", () => showTour(tourAt - 1));
    $("tour-exit").addEventListener("click", endTour);
    window.addEventListener("keydown", onKey);
    initPainting();
    if (state.metrics) buildRace();
    if (state.currentDiagnosis) onDiagnosis(state.currentDiagnosis);
  }

  return { ready, onDiagnosis, onTab, onTheme };
})();
window.Lab = Lab;

/* Number count-up used by the confidence dial. */
function countUp(el, target) {
  cancelAnimationFrame(el._raf);
  if (reducedMotion()) {
    el.textContent = `${target.toFixed(1)}%`;
    return;
  }
  const from = parseFloat(el.textContent) || 0;
  const start = performance.now();
  const frame = (now) => {
    const p = Math.min(1, (now - start) / 700);
    el.textContent = `${(from + (target - from) * (1 - (1 - p) ** 3)).toFixed(1)}%`;
    if (p < 1) el._raf = requestAnimationFrame(frame);
  };
  el._raf = requestAnimationFrame(frame);
}
