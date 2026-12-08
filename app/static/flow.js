/* The model graph: replays one real prediction step by step, slowed down enough to follow.
   app.js calls reset / play / fail / setDriver; every value shown comes from the server's response. */
const Flow = (() => {
  const $ = (id) => document.getElementById(id);
  const DELAY = { slow: 1500, normal: 600 };
  const LAST = 4;
  const MODEL_NODES = { rnn: "RNN (BiGRU)", xgb: "XGBoost", knn: "KNN", tree: "Decision Tree" };
  const EDGES = [
    ["photo", "cnn"], ["photo", "hand"], ["cnn", "strips"], ["cnn", "table"], ["hand", "table"],
    ["strips", "rnn"], ["table", "xgb"], ["table", "knn"], ["table", "tree"],
    ["rnn", "verdict"], ["xgb", "verdict"], ["knn", "verdict"], ["tree", "verdict"],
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
  const verdictModel = (data) =>
    data.models[state.activeDriver] || (state.activeDriver === "Ensemble" ? computeEnsembleModel(data.models) : data.models.XGBoost);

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
      cnn: `7×7×576 · ${data.feature_extraction_ms.toFixed(0)} ms`,
      hand: "50 pixel measures",
      strips: "7 rows + 7 columns",
      table: "576 + 50 = 626",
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
      "1 of 5 · The photo is resized to 224×224 pixels",
      "2 of 5 · A pretrained network reads shapes and textures; 50 measures come straight from the pixels",
      "3 of 5 · The network's 7×7 map becomes two inputs: 14 strips and a table of 626 numbers",
      "4 of 5 · The RNN reads the strips; XGBoost, KNN and the decision tree read the table",
    ];
    if (stage < LAST) return steps[stage];
    const chosen = verdictModel(data);
    const lead = before ? "Painted leaf" : "5 of 5";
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
    $("pipe-models").textContent = done ? `${shown.data.consensus.agreement_count} of 4 agree` : "";
    $("flow-caption").textContent = caption();
    markEdges();
    renderDetail();
  }

  /* ---------- Details for one step ---------- */
  function detail(name) {
    if (!shown) return ["Waiting", ["Choose a leaf to fill this step."]];
    const { data, before } = shown;
    const tel = data.botanical_telemetry;
    const params = (model) => state.metrics.models[model].best_params;
    const modelLines = (model) => {
      const m = data.models[model];
      const lines = [`Top three: ${m.top_3.map((t) => `${t.class_name} ${percent(t.probability)}`).join(", ")}.`, `It took ${m.latency_ms.toFixed(2)} ms.`];
      if (before) lines.unshift(`Before painting: ${before.models[model].predicted_class} ${percent(before.models[model].confidence)}.`);
      return lines;
    };
    switch (name) {
      case "photo":
        return ["Leaf photo", [`The photo (${data.source?.dimensions || "any size"}) is resized to 224×224 pixels before anything reads it.`]];
      case "cnn":
        return ["MobileNetV3, pretrained and frozen", [
          "It turns the photo into a 7×7 grid with 576 numbers in each cell. It was not trained on these leaves.",
          `Feature extraction for this leaf took ${data.feature_extraction_ms.toFixed(0)} ms.`]];
      case "hand":
        return ["50 hand-made measures", [
          "Colour histograms and statistics, greenness indices, edges and lesion areas, measured from the pixels.",
          `This leaf: excess green ${tel.excess_green_index}, dark lesion ${tel.dark_lesion_pct}%, white mildew ${tel.white_mildew_pct}%, edge density ${tel.edge_density_pct}%.`]];
      case "strips":
        return ["14 strips for the RNN", ["The 7×7 grid is averaged into 7 rows and 7 columns, read one after another as a 14-step sequence."]];
      case "table":
        return ["626-number table", ["576 averages from the network plus the 50 hand-made measures. XGBoost, KNN and the tree read this same row."]];
      case "rnn": {
        const att = data.explain.rnn_attention;
        const peak = att.indexOf(Math.max(...att));
        return ["RNN: 2-layer bidirectional GRU with attention", [
          `Most attention went to step ${peak + 1} of 14 (${peak < 7 ? "row" : "column"} ${(peak % 7) + 1}), ${percent(att[peak])}.`,
          ...modelLines(MODEL_NODES.rnn)]];
      }
      case "xgb": {
        const classes = state.metrics.dataset.classes;
        const leader = (probs) => {
          const i = probs.indexOf(Math.max(...probs));
          return `${classes[i]} ${percent(probs[i])}`;
        };
        const rounds = data.explain.xgb_rounds;
        return ["XGBoost: small trees added round by round", [
          `After 1 round it leans to ${leader(data.explain.xgb_staged[0])}; after ${rounds.at(-1)} rounds, ${leader(data.explain.xgb_staged.at(-1))}.`,
          ...modelLines(MODEL_NODES.xgb)]];
      }
      case "knn": {
        const k = params("KNN").knn__n_neighbors ?? params("KNN").n_neighbors;
        return ["KNN: nearest training leaves", [`It finds the ${k} most similar training leaves and lets them vote, closer ones counting more.`, ...modelLines(MODEL_NODES.knn)]];
      }
      case "tree":
        return ["Decision tree: one chain of questions", [`A single tree, at most ${params("Decision Tree").max_depth} questions deep.`, ...modelLines(MODEL_NODES.tree)]];
      default: {
        const chosen = verdictModel(data);
        const lines = [`${state.activeDriver === "Ensemble" ? "The average of all four models" : state.activeDriver} says ${chosen.predicted_class} with ${percent(chosen.confidence)} confidence.`,
          `${data.consensus.agreement_count} of 4 models agree.`];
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
