/* The model graph: replays one real prediction step by step, slowed down enough to follow.
   app.js calls reset / play / fail / setDriver; every value shown comes from the server's response. */
const Flow = (() => {
  const $ = (id) => document.getElementById(id);
  const DELAY = { slow: 1500, normal: 600 };
  const LAST = 3;
  const MODEL_NODES = { xgb: "XGBoost", knn: "kNN" };
  const EDGES = [
    ["photo", "hand"], ["hand", "xgb"], ["hand", "knn"], ["xgb", "verdict"], ["knn", "verdict"],
  ];

  let speed = "normal";
  let run = 0;          // a newer reset or play cancels the one in progress
  let stage = -1;
  let manual = false;
  let shown = null;     // { data, preview, before }
  let open = null;      // node whose details are open

  const node = (name) => document.querySelector(`.pipe-node[data-node="${name}"]`);
  const stageOf = (name) => Number(node(name).dataset.stage);
  const percent = (value) => `${(value * 100).toFixed(1)}%`;
  const verdictModel = (data) => data.models[state.activeDriver] || data.models[state.metrics.best_model];
  const featureCount = () => state.metrics.features?.count ?? 96;
  const groupCount = () => Object.keys(state.metrics.features?.groups || {}).length || 8;

  /* ---------- Edges ---------- */
  function drawEdges() {
    const graph = $("flow-graph");
    const box = graph.getBoundingClientRect();
    if (!box.width) return;
    const svg = $("flow-edges");
    svg.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
    svg.innerHTML = EDGES.map(([from, to]) => {
      const a = node(from).getBoundingClientRect();
      const b = node(to).getBoundingClientRect();
      const x1 = a.right - box.left;
      const y1 = a.top + a.height / 2 - box.top;
      const x2 = b.left - box.left;
      const y2 = b.top + b.height / 2 - box.top;
      const mid = (x1 + x2) / 2;
      const d = `M${x1} ${y1}C${mid} ${y1} ${mid} ${y2} ${x2} ${y2}`;
      return `<g data-to="${to}"><path class="edge-rail" d="${d}"/><path class="edge-fill" pathLength="1" d="${d}"/><path class="edge-pulse" pathLength="1" d="${d}"/></g>`;
    }).join("");
    markEdges();
  }

  function markEdges() {
    document.querySelectorAll("#flow-edges g").forEach((edge) => {
      const target = stageOf(edge.dataset.to);
      edge.classList.toggle("lit", target <= stage);
      edge.classList.toggle("now", target === stage && stage < LAST);
    });
  }

  /* ---------- Node values ---------- */
  function values() {
    const { data, before } = shown;
    const chosen = verdictModel(data);
    const out = {
      photo: "224×224 pixels",
      hand: `${featureCount()} numbers · ${groupCount()} groups · ${data.feature_extraction_ms.toFixed(0)} ms`,
      verdict: chosen.predicted_class,
    };
    for (const [key, name] of Object.entries(MODEL_NODES)) {
      const m = data.models[name];
      out[key] = `${m.predicted_class} ${percent(m.confidence)}`;
      if (before && before.models[name].predicted_class !== m.predicted_class) {
        out[key] = `${before.models[name].predicted_class} → ${m.predicted_class}`;
      }
    }
    return out;
  }

  function caption() {
    if (stage < 0) return "Sending the photo to the models…";
    const { data, before } = shown;
    const steps = [
      "1 of 4 · The photo is resized to 224×224 pixels",
      `2 of 4 · ${featureCount()} hand-made measures are computed from the pixels: colour, spots, edges and texture`,
      "3 of 4 · XGBoost and kNN each read the same row of numbers",
    ];
    if (stage < LAST) return steps[stage];
    const chosen = verdictModel(data);
    const lead = before ? "Painted leaf" : "4 of 4";
    return `${lead} · ${chosen.predicted_class} (${percent(chosen.confidence)}). A slowed replay of ${data.total_inference_ms.toFixed(0)} ms of real work; click a step for details`;
  }

  function paint(next) {
    stage = next;
    const text = shown ? values() : {};
    document.querySelectorAll(".pipe-node").forEach((el) => {
      const name = el.dataset.node;
      const at = Number(el.dataset.stage);
      const lit = at <= stage;
      el.classList.toggle("lit", lit);
      el.classList.toggle("now", at === stage && stage < LAST);
      el.querySelector(".pipe-sub").textContent = lit ? text[name] : "waiting";
      const model = MODEL_NODES[name];
      if (model) {
        const m = lit ? shown.data.models[model] : null;
        el.style.setProperty("--model", MODEL_COLORS[model]);
        el.style.setProperty("--p", m ? String(m.confidence) : "0");
        el.classList.toggle("flipped", Boolean(m && shown.before && shown.before.models[model].predicted_class !== m.predicted_class));
      }
    });
    const done = stage === LAST;
    const c = shown?.data.consensus;
    $("pipe-models").textContent = done && c ? (c.unanimous ? "Both models agree" : "The models disagree") : "";
    $("flow-caption").textContent = caption();
    markEdges();
    renderDetail();
  }

  /* ---------- Details for one step ---------- */
  function detail(name) {
    if (!shown) return ["Waiting", ["Choose a leaf to fill this step."]];
    const { data, before } = shown;
    const tel = data.botanical_telemetry;
    const ex = data.explain;
    const modelLines = (model) => {
      const m = data.models[model];
      const lines = [`Top three: ${m.top_3.map((t) => `${t.class_name} ${percent(t.probability)}`).join(", ")}.`, `It took ${m.latency_ms.toFixed(2)} ms.`];
      if (before) lines.unshift(`Before painting: ${before.models[model].predicted_class} ${percent(before.models[model].confidence)}.`);
      return lines;
    };
    switch (name) {
      case "photo":
        return ["Leaf photo", [`The photo (${data.source?.dimensions || "any size"}) is resized to 224×224 pixels before anything measures it.`]];
      case "hand": {
        const groups = Object.entries(state.metrics.features?.groups || {})
          .map(([g, n]) => `${groupLabel(g)} ${n}`).join(", ");
        return [`${featureCount()} hand-made features in ${groupCount()} groups`, [
          "Colour histograms, Lab and RGB statistics, vegetation indices, spot ratios, edges, local texture and a 3×3 colour grid, all measured from the pixels. No neural network is involved.",
          `Numbers per group: ${groups}.`,
          `This leaf: excess green ${tel.excess_green_index}, green-red difference ${tel.ngrdi_chlorophyll}, dark spots ${tel.dark_lesion_pct}%, white mildew ${tel.white_mildew_pct}%, brown spots ${tel.brown_spot_pct}%, yellow ${tel.yellow_pct}%, edge density ${tel.edge_density_pct}%, texture sharpness ${tel.texture_sharpness}.`,
          `Measuring them took ${data.feature_extraction_ms.toFixed(0)} ms. XGBoost and kNN read this same row.`]];
      }
      case "xgb": {
        const classes = state.metrics.dataset.classes;
        const leader = (probs) => {
          const i = probs.indexOf(Math.max(...probs));
          return `${classes[i]} ${percent(probs[i])}`;
        };
        const rounds = ex.xgb_rounds;
        return ["XGBoost: small trees added round by round", [
          `After 1 round it leans to ${leader(ex.xgb_staged[0])}; after ${rounds.at(-1)} rounds, ${leader(ex.xgb_staged.at(-1))}.`,
          ...modelLines("XGBoost")]];
      }
      case "knn": {
        const near = ex.knn_neighbours;
        const votes = Object.entries(ex.knn_votes).filter(([, share]) => share > 0).sort((a, b) => b[1] - a[1]);
        const how = ex.knn_weights === "distance" ? "closer ones counting more" : "each counting one vote";
        const first = `Nearest: ${near[0].class_name} at distance ${near[0].distance}`;
        const span = near.length > 1 ? `; farthest of the ${ex.knn_k}: ${near.at(-1).class_name} at ${near.at(-1).distance}.` : ".";
        return ["kNN: nearest training leaves vote", [
          near.length > 1
            ? `It finds the ${ex.knn_k} most similar training leaves and lets them vote, ${how}.`
            : "It finds the single most similar training leaf (k = 1), and that leaf decides the answer.",
          first + span,
          `Vote shares: ${votes.map(([c, share]) => `${c} ${percent(share)}`).join(", ")}.`,
          ...modelLines("kNN")]];
      }
      default: {
        const chosen = verdictModel(data);
        const c = data.consensus;
        const lines = [`${state.activeDriver} says ${chosen.predicted_class} with ${percent(chosen.confidence)} confidence.`,
          c.unanimous ? "Both models give the same answer."
            : `The models disagree: ${Object.entries(data.models).map(([n, m]) => `${n} says ${m.predicted_class}`).join(", ")}.`];
        const truth = data.source?.ground_truth;
        if (truth && !before) lines.push(`The true label is ${truth}, so this answer is ${truth === chosen.predicted_class ? "correct" : "wrong"}.`);
        return ["Verdict", lines];
      }
    }
  }

  function renderDetail() {
    const panel = $("flow-detail");
    panel.hidden = !open;
    document.querySelectorAll(".pipe-node").forEach((el) => el.setAttribute("aria-expanded", String(el.dataset.node === open)));
    if (!open) return;
    const [title, lines] = detail(open);
    $("flow-detail-title").textContent = title;
    $("flow-detail-text").innerHTML = lines.map((line) => `<p>${escapeHtml(line)}</p>`).join("");
  }

  /* ---------- Playback ---------- */
  function controls(busy) {
    $("flow-replay").disabled = busy || !shown;
    $("flow-step").disabled = busy || !shown;
  }

  function endStepping() {
    manual = false;
    $("flow-step").textContent = "Step through";
  }

  function reset(previewUrl) {
    run++;
    endStepping();
    shown = null;
    $("flow-photo").src = previewUrl;
    controls(true);
    paint(-1);
  }

  /* Resolves when the verdict step is reached, or at once if a newer run takes over. */
  async function play(data, previewUrl, { animate = true, before = null, delay = DELAY[speed] } = {}) {
    const id = ++run;
    endStepping();
    shown = { data, preview: previewUrl, before };
    $("flow-photo").src = previewUrl;
    if (animate && delay && !reducedMotion()) {
      controls(true);
      if (state.activeTab === "diagnosis") $("pipeline").scrollIntoView({ block: "nearest", behavior: "smooth" });
      for (let s = 0; s < LAST; s++) {
        paint(s);
        await sleep(delay);
        if (id !== run) return;
      }
    }
    paint(LAST);
    controls(false);
  }

  function fail() {
    run++;
    controls(true);
    $("flow-caption").textContent = "The prediction failed. Choose another leaf.";
  }

  function setDriver() {
    if (shown && !shown.before && shown.data === state.currentDiagnosis && stage === LAST) paint(LAST);
  }

  function stepThrough() {
    if (!shown) return;
    run++;
    if (!manual) {
      manual = true;
      $("flow-step").textContent = "Next step";
      paint(0);
      return;
    }
    paint(stage + 1);
    if (stage === LAST) endStepping();
  }

  function init() {
    $("flow-replay").addEventListener("click", () =>
      play(shown.data, shown.preview, { before: shown.before, delay: DELAY[speed] || DELAY.normal }));
    $("flow-step").addEventListener("click", stepThrough);
    document.querySelectorAll("#flow-speed .seg-btn").forEach((btn) =>
      btn.addEventListener("click", () => {
        speed = btn.dataset.speed;
        document.querySelectorAll("#flow-speed .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      }));
    document.querySelectorAll(".pipe-node").forEach((el) =>
      el.addEventListener("click", () => {
        open = open === el.dataset.node ? null : el.dataset.node;
        renderDetail();
        drawEdges();
      }));
    $("flow-detail-close").addEventListener("click", () => {
      open = null;
      renderDetail();
    });
    new ResizeObserver(drawEdges).observe($("flow-graph"));
    document.fonts.ready.then(drawEdges);
    controls(true);
  }

  document.addEventListener("DOMContentLoaded", init);
  return { reset, play, fail, setDriver };
})();
window.Flow = Flow;
