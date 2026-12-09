/* PhytoGuard: diagnosis, results, error and feature-space views for kNN and XGBoost.
   lab.js adds the experiments; flow.js draws the model graph. */

const escapeHtml = (value) =>
  String(value).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/* Only the newest request / image load may update the screen. */
let predictionSeq = 0;
let imageSeq = 0;

const MODEL_ORDER = ["XGBoost", "kNN"];

/* Names shown for the feature groups in metrics.feature_importance and metrics.features. */
const GROUP_LABELS = {
  color_hsv: "Colour HSV",
  color_lab: "Colour Lab",
  color_rgb: "Colour RGB",
  vegetation: "Vegetation",
  spots: "Spots",
  edges: "Edges",
  texture_lbp: "Texture LBP",
  layout_grid: "Colour layout",
};
const groupLabel = (group) => GROUP_LABELS[group] || group;

/* One palette per theme. Colour means a model, a disease class, or right/wrong. */
const PALETTES = {
  light: {
    models: ["#1f6b40", "#2c5c94"],
    classes: ["#a8433b", "#a8611f", "#87701c", "#7d3b35", "#654f8c", "#1f6b40", "#2c5c94", "#5f5f66"],
    good: "#1f6b40", bad: "#b3352f", warn: "#8a5a12", info: "#2c5c94", neutral: "#a1a1a6",
    text: "#27272a", grid: "#e7e7ea", goodRgb: "31, 107, 64", badRgb: "179, 53, 47",
  },
  dark: {
    models: ["#74d3a0", "#8cbcf2"],
    classes: ["#ee8a83", "#eda15f", "#d9c05c", "#d98078", "#c3ade9", "#74d3a0", "#8cbcf2", "#b4b4bb"],
    good: "#74d3a0", bad: "#f2807a", warn: "#ecba6c", info: "#8cbcf2", neutral: "#7a7a82",
    text: "#d4d4d8", grid: "#34343a", goodRgb: "116, 211, 160", badRgb: "242, 128, 122",
  },
};
const MODEL_COLORS = {};
const CLASS_PALETTE = [];
let palette = PALETTES.light;

function applyPalette(theme) {
  palette = PALETTES[theme];
  MODEL_ORDER.forEach((name, i) => (MODEL_COLORS[name] = palette.models[i]));
  CLASS_PALETTE.splice(0, CLASS_PALETTE.length, ...palette.classes);
}
applyPalette("light");

const state = {
  theme: "light",
  activeTab: "diagnosis",
  metrics: null,
  embeddings: null,
  diseases: {},
  demoImages: [],
  demoFilter: "All",
  currentDiagnosis: null,
  activeDriver: "XGBoost",
  visionMode: "rgb",
  zoom: 1.0,
  panX: 0,
  panY: 0,
  loadedImageEl: null,
  history: [],
  sortCol: "f1_macro",
  sortAsc: false,
  cmModel: "XGBoost",
  cmNorm: "counts",
  selectedCmCell: [0, 0],
  pcaDim: "3d",
  pcaColor: "class",
  featFilter: "all",
  specimenSrc: null,
  editCanvas: null,
  painted: false,
  painting: false,
  curveProgress: 1,
};

document.addEventListener("DOMContentLoaded", () => {
  initNavigation();
  initThemeToggle();
  initUploadAndMicroscope();
  initDiagnosisControls();
  initBenchmarkControls();
  initExplorerControls();
  bootstrapStudio().then(() => window.Lab?.ready());
});

/* ---------------- Toast Helper ---------------- */
function showToast(message, isError = false) {
  const box = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = `toast${isError ? " error" : ""}`;
  el.textContent = message;
  box.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transition = "opacity 0.25s ease";
    setTimeout(() => el.remove(), 260);
  }, 3200);
}

/* ---------------- Navigation & Responsive Resize ---------------- */
function moveNavIndicator() {
  const active = document.querySelector(".nav-tab.active");
  const bar = document.getElementById("nav-indicator");
  if (!active) return;
  bar.style.width = `${active.offsetWidth}px`;
  bar.style.transform = `translateX(${active.offsetLeft}px)`;
}

function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll(".nav-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
    b.setAttribute("aria-selected", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
  moveNavIndicator();
  window.scrollTo({ top: 0, behavior: reducedMotion() ? "auto" : "smooth" });

  requestAnimationFrame(() => {
    if (tabName === "benchmarks" && state.metrics) {
      renderBenchmarkCharts();
    } else if (tabName === "explorer" && state.metrics) {
      renderExplorerCharts();
    } else if (tabName === "diagnosis" && state.currentDiagnosis) {
      renderLiveProbabilityChart();
    }
    resizeVisiblePlots();
    window.Lab?.onTab(tabName);
  });
}

function initNavigation() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  window.addEventListener("resize", () => {
    resizeVisiblePlots();
    moveNavIndicator();
  });
  requestAnimationFrame(moveNavIndicator);
}

function resizeVisiblePlots() {
  if (typeof Plotly === "undefined") return;
  const activePanel = document.getElementById(`tab-${state.activeTab}`);
  if (!activePanel) return;
  activePanel.querySelectorAll(".js-plotly-plot").forEach((el) => {
    Plotly.Plots.resize(el);
  });
}

/* ---------------- Theme Toggle ---------------- */
function initThemeToggle() {
  const btn = document.getElementById("theme-toggle");
  btn.addEventListener("click", () => {
    state.theme = state.theme === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", state.theme);
    document.getElementById("theme-label").textContent =
      state.theme === "dark" ? "Light" : "Dark";

    applyPalette(state.theme);
    if (state.metrics) {
      renderBenchmarkKPIsAndTable();
      renderConfusionMatrixAndTable();
    }
    if (state.currentDiagnosis) renderDiagnosisBench();
    if (state.activeTab === "benchmarks" && state.metrics) renderBenchmarkCharts();
    if (state.activeTab === "explorer" && state.metrics) renderExplorerCharts();
    window.Lab?.onTheme();
  });
}

function plotlyThemeLayout(overrides = {}) {
  const gridCol = palette.grid;
  const bg = "rgba(0,0,0,0)";
  const { xaxis, yaxis, ...rest } = overrides;
  const axis = (extra) => ({ gridcolor: gridCol, zerolinecolor: gridCol, ...extra });
  return {
    paper_bgcolor: bg,
    plot_bgcolor: bg,
    font: { family: "Geist, system-ui, sans-serif", color: palette.text, size: 12, weight: 500 },
    margin: { l: 52, r: 22, t: 24, b: 46 },
    hovermode: "closest",
    ...rest,
    xaxis: axis(xaxis),
    yaxis: axis(yaxis),
  };
}

const PLOTLY_CONFIG = {
  responsive: true,
  scrollZoom: true,
  displaylogo: false,
  modeBarButtonsToRemove: ["lasso2d"],
};

/* ---------------- Bootstrap API Data ---------------- */
async function bootstrapStudio() {
  try {
    const [metricsRes, demoRes, diseasesRes, embRes] = await Promise.all([
      fetch("/api/metrics"),
      fetch("/api/demo-images"),
      fetch("/api/diseases"),
      fetch("/api/embeddings"),
    ]);

    state.metrics = await metricsRes.json();
    state.demoImages = await demoRes.json();
    state.diseases = await diseasesRes.json();
    state.embeddings = await embRes.json();

    document.getElementById("dataset-chip").textContent =
      `${state.metrics.dataset.total_images.toLocaleString()} leaves · ${state.metrics.dataset.num_classes} classes`;
    document.getElementById("demo-count-chip").textContent = `${state.demoImages.length} leaves`;
    state.activeDriver = state.metrics.best_model;
    syncDriverButtons();
    describeFeatures();

    renderDemoFilters();
    renderDemoGallery();
    renderBenchmarkKPIsAndTable();
    initConfusionTab();
    renderDiseaseCards();

    if (state.demoImages.length > 0) {
      await runDemoPrediction(state.demoImages[0], false, false);
    }
  } catch (err) {
    console.error("Studio bootstrap error:", err);
    showToast("Could not connect to FastAPI inference backend.", true);
  }
}

/* Texts that quote the number of features come from metrics.features, never from a literal. */
function describeFeatures() {
  const f = state.metrics.features || {};
  const n = f.count ?? "the";
  document.getElementById("telemetry-desc").textContent =
    `Measured from the pixels; these 8 readings come from the ${n} hand-made features`;
  document.getElementById("pca-desc").textContent = `PCA of the ${n} hand-made features. Drag to rotate`;
}

/* ---------------- Upload, Clipboard & Spectral Microscope ---------------- */
function initUploadAndMicroscope() {
  const fileInput = document.getElementById("leaf-file-input");
  const uploadBtn = document.getElementById("upload-leaf-btn");
  const randomBtn = document.getElementById("random-leaf-btn");
  const dropzone = document.getElementById("upload-dropzone");

  const openPicker = () => {
    fileInput.value = "";
    fileInput.click();
  };

  uploadBtn.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    openPicker();
  });

  randomBtn.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (!state.demoImages.length) return;
    const currentId = state.currentDiagnosis?.source?.id;
    const pool = state.demoImages.filter((d) => d.id !== currentId);
    const pick = pool[Math.floor(Math.random() * pool.length)] || state.demoImages[0];
    runDemoPrediction(pick, true);
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    if (file) {
      handleUploadedFile(file);
      fileInput.value = "";
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleUploadedFile(file);
  });

  // Clipboard paste support (Ctrl+V anywhere)
  window.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items || [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          switchTab("diagnosis");
          handleUploadedFile(file);
          break;
        }
      }
    }
  });

  // Spectral Vision Mode Buttons
  document.querySelectorAll("#vision-mode-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.visionMode = btn.dataset.mode;
      document.querySelectorAll("#vision-mode-group .seg-btn").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      drawSpecimenCanvas();
    });
  });

  // Zoom & Pan Controls
  const viewport = document.getElementById("specimen-viewport");
  document.getElementById("zoom-in-btn").addEventListener("click", () => setZoom(state.zoom + 0.35));
  document.getElementById("zoom-out-btn").addEventListener("click", () => setZoom(state.zoom - 0.35));
  document.getElementById("zoom-reset-btn").addEventListener("click", () => {
    state.panX = 0;
    state.panY = 0;
    setZoom(1.0);
  });

  viewport.addEventListener(
    "wheel",
    (e) => {
      if (!state.loadedImageEl) return;
      e.preventDefault();
      const delta = e.deltaY < 0 ? 0.22 : -0.22;
      setZoom(state.zoom + delta);
    },
    { passive: false }
  );

  let isDragging = false;
  let startX = 0;
  let startY = 0;

  viewport.addEventListener("pointerdown", (e) => {
    if (state.painting || !state.loadedImageEl || state.zoom <= 1.02) return;
    isDragging = true;
    startX = e.clientX - state.panX;
    startY = e.clientY - state.panY;
    viewport.classList.add("dragging");
  });

  window.addEventListener("pointermove", (e) => {
    if (!isDragging) return;
    state.panX = e.clientX - startX;
    state.panY = e.clientY - startY;
    applyCanvasTransform();
  });

  ["pointerup", "pointercancel"].forEach((evt) =>
    window.addEventListener(evt, () => {
      isDragging = false;
      viewport.classList.remove("dragging");
    })
  );
}

function setZoom(nextZoom) {
  state.zoom = Math.max(1.0, Math.min(4.0, Number(nextZoom.toFixed(2))));
  if (state.zoom === 1.0) {
    state.panX = 0;
    state.panY = 0;
  }
  document.getElementById("zoom-level-label").textContent = `${state.zoom.toFixed(1)}×`;
  applyCanvasTransform();
}

function applyCanvasTransform() {
  const canvas = document.getElementById("specimen-canvas");
  canvas.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
}

function loadSpecimenImage(srcUrl) {
  const token = ++imageSeq;
  const img = new Image();
  img.onload = () => {
    if (token !== imageSeq) return;
    state.loadedImageEl = img;
    state.specimenSrc = srcUrl;
    state.panX = 0;
    state.panY = 0;
    setZoom(1.0);
    resetEditCanvas();
    document.getElementById("specimen-empty").style.display = "none";
    document.getElementById("specimen-canvas").style.display = "block";
    document.getElementById("specimen-dims").textContent = `${img.naturalWidth}×${img.naturalHeight}px`;
    drawSpecimenCanvas();
  };
  img.onerror = () => showToast("Could not display that image.", true);
  img.src = srcUrl;
}

/* Painting happens on this copy; the original image is never modified. */
function resetEditCanvas() {
  const img = state.loadedImageEl;
  if (!img) return;
  const scale = Math.min(1, 1200 / Math.max(img.naturalWidth, img.naturalHeight));
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(img.naturalWidth * scale));
  c.height = Math.max(1, Math.round(img.naturalHeight * scale));
  c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
  state.editCanvas = c;
  state.painted = false;
  document.getElementById("cover-result").innerHTML = "";
}

function drawSpecimenCanvas() {
  const img = state.editCanvas;
  if (!img) return;
  const canvas = document.getElementById("specimen-canvas");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  const scale = Math.min(1, 640 / Math.max(img.width, img.height));
  const w = Math.max(1, Math.round(img.width * scale));
  const h = Math.max(1, Math.round(img.height * scale));
  canvas.width = w;
  canvas.height = h;
  ctx.drawImage(img, 0, 0, w, h);

  if (state.visionMode === "rgb") return;

  const imgData = ctx.getImageData(0, 0, w, h);
  const d = imgData.data;

  if (state.visionMode === "chlorophyll") {
    for (let i = 0; i < d.length; i += 4) {
      const r = d[i] / 255;
      const g = d[i + 1] / 255;
      const b = d[i + 2] / 255;
      const exg = Math.max(-0.5, Math.min(0.8, 2 * g - r - b));
      const norm = (exg + 0.5) / 1.3;
      if (norm > 0.52) {
        const t = (norm - 0.52) / 0.48;
        d[i] = Math.round(18 + t * 40);
        d[i + 1] = Math.round(135 + t * 115);
        d[i + 2] = Math.round(85 - t * 35);
      } else {
        const t = norm / 0.52;
        d[i] = Math.round(185 - t * 130);
        d[i + 1] = Math.round(35 + t * 55);
        d[i + 2] = Math.round(75 + t * 25);
      }
    }
    ctx.putImageData(imgData, 0, 0);
  } else if (state.visionMode === "edges") {
    const gray = new Float32Array(w * h);
    for (let p = 0; p < w * h; p++) {
      const idx = p * 4;
      gray[p] = 0.299 * d[idx] + 0.587 * d[idx + 1] + 0.114 * d[idx + 2];
    }
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const p = y * w + x;
        const gx =
          -gray[p - w - 1] + gray[p - w + 1] -
          2 * gray[p - 1] + 2 * gray[p + 1] -
          gray[p + w - 1] + gray[p + w + 1];
        const gy =
          -gray[p - w - 1] - 2 * gray[p - w] - gray[p - w + 1] +
          gray[p + w - 1] + 2 * gray[p + w] + gray[p + w + 1];
        const mag = Math.min(255, Math.hypot(gx, gy));
        const idx = p * 4;
        if (mag > 48) {
          d[idx] = Math.round(mag * 0.22);
          d[idx + 1] = Math.min(255, Math.round(mag * 1.05));
          d[idx + 2] = Math.min(255, Math.round(mag * 0.85));
        } else {
          d[idx] = Math.round(d[idx] * 0.28);
          d[idx + 1] = Math.round(d[idx + 1] * 0.32);
          d[idx + 2] = Math.round(d[idx + 2] * 0.3);
        }
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }
}

/* ---------------- Demo Specimen Tray & Live Inference ---------------- */
function renderDemoFilters() {
  const classes = ["All", ...(state.metrics?.dataset?.classes || [])];
  const container = document.getElementById("demo-filter-pills");
  container.innerHTML = classes
    .map(
      (cls) =>
        `<button type="button" class="filter-pill${cls === state.demoFilter ? " active" : ""}" data-cls="${cls}">${cls}</button>`
    )
    .join("");

  container.querySelectorAll(".filter-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.demoFilter = btn.dataset.cls;
      renderDemoFilters();
      renderDemoGallery();
    });
  });
}

function renderDemoGallery() {
  const container = document.getElementById("demo-gallery");
  const filtered =
    state.demoFilter === "All"
      ? state.demoImages
      : state.demoImages.filter((d) => d.true_label === state.demoFilter);

  const activeId = state.currentDiagnosis?.source?.id;
  container.innerHTML = filtered
    .map(
      (item, i) => `
      <button type="button" class="demo-card${item.id === activeId ? " active" : ""}" data-id="${item.id}" style="animation-delay: ${i * 22}ms">
        <img src="${item.url}" alt="${item.display_name}" loading="lazy" />
        <span title="${item.display_name}">${item.display_name}</span>
      </button>`
    )
    .join("");

  container.querySelectorAll(".demo-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      const item = state.demoImages.find((d) => d.id === btn.dataset.id);
      if (item) runDemoPrediction(item, true);
    });
  });
}

function setBusy(busy) {
  document.getElementById("specimen-viewport").classList.toggle("scanning", busy);
}

/* While a new leaf is being read, the previous answer is hidden so it cannot be mistaken for the new one. */
function setReading(reading) {
  document.getElementById("tab-diagnosis").classList.toggle("reading", reading);
  if (!reading) return;
  document.getElementById("verdict-eyebrow").textContent = "Models are reading";
  document.getElementById("verdict-disease").textContent = "Reading leaf…";
}

async function requestDiagnosis(url, options, previewUrl, animate = true) {
  const token = ++predictionSeq;
  window.Flow?.reset(previewUrl);
  setBusy(true);
  setReading(true);
  try {
    const res = await fetch(url, options);
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(typeof body.detail === "string" ? body.detail : `HTTP ${res.status}`);
    }
    const data = await res.json();
    if (token !== predictionSeq) return null; // a newer leaf was chosen meanwhile
    setBusy(false);
    await window.Flow?.play(data, previewUrl, { animate });
    if (token !== predictionSeq) return null;
    setReading(false);
    applyDiagnosisResult(data, previewUrl);
    renderDemoGallery();
    return data;
  } catch (err) {
    if (token !== predictionSeq) return null;
    setBusy(false);
    setReading(false);
    window.Flow?.fail();
    document.getElementById("verdict-disease").textContent = "No result";
    showToast(`Prediction failed: ${err.message}`, true);
    return null;
  }
}

async function runDemoPrediction(item, notify = true, animate = true) {
  loadSpecimenImage(item.url);
  document.getElementById("specimen-meta").textContent = `Test leaf · ${item.filename}`;
  const data = await requestDiagnosis(
    `/api/predict-demo/${encodeURIComponent(item.id)}`, { method: "POST" }, item.url, animate
  );
  if (data && notify) showToast(`Diagnosed ${item.display_name} in ${data.total_inference_ms.toFixed(0)} ms`);
}

async function handleUploadedFile(file) {
  if (!file.type.startsWith("image/")) {
    showToast("Please choose an image file (JPG, PNG or WEBP).", true);
    return;
  }
  const objectUrl = URL.createObjectURL(file);
  loadSpecimenImage(objectUrl);
  document.getElementById("specimen-meta").textContent = `Uploaded · ${file.name}`;

  const formData = new FormData();
  formData.append("file", file);
  const data = await requestDiagnosis("/api/predict", { method: "POST", body: formData }, objectUrl);
  if (data) showToast(`Diagnosed your photo in ${data.total_inference_ms.toFixed(0)} ms`);
}

/* ---------------- Diagnosis Controls & Rendering ---------------- */
function initDiagnosisControls() {
  document.querySelectorAll("#driver-model-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeDriver = btn.dataset.driver;
      syncDriverButtons();
      if (state.currentDiagnosis) renderDiagnosisBench();
    });
  });

  document.getElementById("export-json-btn").addEventListener("click", () => {
    if (!state.currentDiagnosis) return;
    const blob = new Blob([JSON.stringify(state.currentDiagnosis, null, 2)], {
      type: "application/json",
    });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `phytoguard_diagnosis_${Date.now()}.json`;
    a.click();
    showToast("Exported JSON diagnosis report.");
  });

  document.getElementById("clear-history-btn").addEventListener("click", () => {
    state.history = [];
    renderHistoryStrip();
  });
}

function syncDriverButtons() {
  document.querySelectorAll("#driver-model-group .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.driver === state.activeDriver);
  });
}

function applyDiagnosisResult(data, previewUrl) {
  data.previewUrl = previewUrl;
  state.currentDiagnosis = data;

  state.history.unshift({
    label: data.source?.filename || "leaf.jpg",
    pred: data.models[state.activeDriver]?.predicted_class || data.primary_prediction,
    conf: data.models[state.activeDriver]?.confidence || data.primary_confidence,
    data,
    previewUrl,
  });
  state.history = state.history.slice(0, 10);

  renderDiagnosisBench();
  renderHistoryStrip();
  window.Lab?.onDiagnosis(data);
}

function renderDiagnosisBench() {
  const data = state.currentDiagnosis;
  if (!data) return;

  const activeObj = data.models[state.activeDriver] || data.models[state.metrics.best_model];
  const predClass = activeObj.predicted_class;
  const predConf = activeObj.confidence;
  const info = state.diseases[predClass] || data.disease_info;

  document.getElementById("verdict-eyebrow").textContent = `${state.activeDriver} says`;
  const title = document.getElementById("verdict-disease");
  title.textContent = predClass;
  title.classList.remove("swap");
  void title.offsetWidth; // restart the animation
  title.classList.add("swap");
  document.getElementById("verdict-card").style.setProperty("--conf", String(predConf));
  countUp(document.getElementById("verdict-confidence"), predConf * 100);
  document.getElementById("verdict-latency").textContent =
    `${data.total_inference_ms.toFixed(0)} ms total · ${activeObj.latency_ms.toFixed(1)} ms model`;
  window.Flow?.setDriver();

  const c = data.consensus;
  const agreement = c.unanimous
    ? `Both models agree (${escapeHtml(c.class_name)})`
    : `The models disagree: ${MODEL_ORDER.map((n) => `${n} ${escapeHtml(data.models[n].predicted_class)}`).join(", ")}`;
  let badgesHtml = `
    <span class="badge ${c.unanimous ? "badge-emerald" : "badge-amber"}">${agreement}</span>
    <span class="badge badge-cyan">Severity: ${info.severity}</span>
  `;
  if (data.source?.ground_truth) {
    const match = data.source.ground_truth === predClass;
    badgesHtml += `
      <span class="badge ${match ? "badge-emerald" : "badge-rose"}">
        Ground truth: ${data.source.ground_truth} ${match ? "✓" : "✗"}
      </span>
    `;
  }
  document.getElementById("verdict-badges").innerHTML = badgesHtml;

  document.getElementById("models-grid").innerHTML = MODEL_ORDER.map((mName) => {
    const m = data.models[mName];
    const color = MODEL_COLORS[mName];
    const isSel = state.activeDriver === mName;
    const bars = m.top_3
      .map(
        (t) => `
        <div class="prob-row">
          <div class="prob-meta">
            <span>${t.class_name}</span>
            <span class="num">${(t.probability * 100).toFixed(1)}%</span>
          </div>
          <div class="prob-bar">
            <div class="prob-fill" style="width: ${(t.probability * 100).toFixed(1)}%; background: ${color};"></div>
          </div>
        </div>`
      )
      .join("");

    return `
      <div class="model-card${isSel ? " selected" : ""}" data-select-model="${mName}" role="button" tabindex="0">
        <div class="model-head">
          <span class="model-label"><span class="dot" style="background: ${color};"></span>${mName}</span>
          <span class="num model-ms">${m.latency_ms.toFixed(2)} ms</span>
        </div>
        <div class="model-pred">
          ${m.predicted_class} <span class="num">(${(m.confidence * 100).toFixed(1)}%)</span>
        </div>
        ${bars}
      </div>
    `;
  }).join("");

  document.querySelectorAll("[data-select-model]").forEach((card) => {
    const choose = () => {
      state.activeDriver = card.dataset.selectModel;
      syncDriverButtons();
      renderDiagnosisBench();
    };
    card.addEventListener("click", choose);
    card.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        choose();
      }
    });
  });

  const tel = data.botanical_telemetry;
  const gauges = [
    ["Excess green", tel.excess_green_index],
    ["Green-red (NGRDI)", tel.ngrdi_chlorophyll],
    ["Dark spots", `${tel.dark_lesion_pct}%`],
    ["White mildew", `${tel.white_mildew_pct}%`],
    ["Brown spots", `${tel.brown_spot_pct}%`],
    ["Yellow", `${tel.yellow_pct}%`],
    ["Edge density", `${tel.edge_density_pct}%`],
    ["Texture sharpness", tel.texture_sharpness],
  ];
  document.getElementById("telemetry-grid").innerHTML = gauges
    .map(([name, value]) => `<div class="tel-card"><div class="tel-name">${name}</div><div class="tel-val num">${value}</div></div>`)
    .join("");

  document.getElementById("advisory-heading").textContent = `Agronomic guidance · ${predClass}`;
  document.getElementById("advisory-agent").textContent = `Causal agent: ${info.scientific_agent}`;
  document.getElementById("advisory-symptoms").innerHTML = `<strong>Visual symptoms:</strong> ${info.symptoms}`;
  document.getElementById("advisory-treatment").innerHTML = `<strong>Recommended field action:</strong> ${info.treatment}`;

  renderLiveProbabilityChart();
}

function renderLiveProbabilityChart() {
  if (typeof Plotly === "undefined" || !state.currentDiagnosis) return;
  const classes = state.metrics.dataset.classes;
  const models = state.currentDiagnosis.models;

  const traces = MODEL_ORDER.map((mName) => ({
    name: mName,
    type: "bar",
    x: classes,
    y: classes.map((c) => Number(((models[mName].probabilities[c] || 0) * 100).toFixed(2))),
    marker: { color: MODEL_COLORS[mName] },
    hovertemplate: `<b>${mName}</b><br>%{x}: %{y:.2f}%<extra></extra>`,
  }));

  const layout = plotlyThemeLayout({
    barmode: "group",
    margin: { l: 46, r: 16, t: 14, b: 64 },
    yaxis: { title: "Probability (%)", range: [0, 105] },
    xaxis: { tickangle: -18 },
    legend: { orientation: "h", y: 1.16, x: 0 },
  });

  Plotly.react("live-prob-chart", traces, layout, PLOTLY_CONFIG);
}

function renderHistoryStrip() {
  const panel = document.getElementById("history-panel");
  const strip = document.getElementById("history-strip");
  panel.hidden = !state.history.length;
  strip.innerHTML = state.history
    .map(
      (h, idx) => `
      <button type="button" class="history-item" data-hist="${idx}">
        <span class="history-pred">${h.pred}</span>
        <span class="num">${(h.conf * 100).toFixed(0)}%</span>
        <span class="muted">${escapeHtml(h.label)}</span>
      </button>`
    )
    .join("");

  strip.querySelectorAll(".history-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      const item = state.history[Number(btn.dataset.hist)];
      if (item) {
        predictionSeq++; // cancel anything still in flight
        setBusy(false);
        setReading(false);
        window.Flow?.play(item.data, item.previewUrl, { animate: false });
        state.currentDiagnosis = item.data;
        loadSpecimenImage(item.previewUrl);
        document.getElementById("specimen-meta").textContent = `From history · ${item.label}`;
        renderDiagnosisBench();
        renderDemoGallery();
        window.Lab?.onDiagnosis(item.data);
      }
    });
  });
}

/* ---------------- Tab 2: Zoomable Benchmarks & Curves ---------------- */
function initBenchmarkControls() {
  document.getElementById("roc-full-btn").addEventListener("click", () => {
    document.getElementById("roc-full-btn").classList.add("active");
    document.getElementById("roc-zoom-btn").classList.remove("active");
    Plotly.relayout("plot-roc-curves", {
      "xaxis.range": [-0.02, 1.02],
      "yaxis.range": [0.0, 1.02],
    });
  });

  document.getElementById("roc-zoom-btn").addEventListener("click", () => {
    document.getElementById("roc-zoom-btn").classList.add("active");
    document.getElementById("roc-full-btn").classList.remove("active");
    Plotly.relayout("plot-roc-curves", {
      "xaxis.range": [-0.003, 0.08],
      "yaxis.range": [0.9, 1.004],
    });
  });

  document.querySelectorAll("#leaderboard-table th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      const col = th.dataset.sort;
      if (state.sortCol === col) {
        state.sortAsc = !state.sortAsc;
      } else {
        state.sortCol = col;
        state.sortAsc = col === "log_loss" || col === "single_latency_ms" || col === "name";
      }
      renderLeaderboardRows();
    });
  });
}

function renderBenchmarkKPIsAndTable() {
  const models = state.metrics.models;
  document.getElementById("kpi-row").innerHTML = MODEL_ORDER.map((name) => {
    const m = models[name];
    const col = MODEL_COLORS[name];
    return `
      <div class="kpi-box" style="--accent: ${col};">
        <div class="kpi-title">
          <span>${name}</span>
          ${name === state.metrics.best_model ? '<span class="badge badge-emerald">Best on validation</span>' : ""}
        </div>
        <div class="kpi-big">${(m.accuracy * 100).toFixed(2)}%</div>
        <div class="kpi-sub num">
          F1 ${(m.f1_macro * 100).toFixed(2)}% · log loss ${m.log_loss.toFixed(4)}<br/>
          CV: ${(m.cv_accuracy_mean * 100).toFixed(2)}% ± ${(m.cv_accuracy_std * 100).toFixed(2)}%
        </div>
      </div>
    `;
  }).join("");

  renderLeaderboardRows();
}

function renderLeaderboardRows() {
  const models = state.metrics.models;
  const rows = MODEL_ORDER.map((name) => ({ name, ...models[name] }));
  rows.sort((a, b) => {
    const va = a[state.sortCol];
    const vb = b[state.sortCol];
    if (typeof va === "string") return state.sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
    return state.sortAsc ? va - vb : vb - va;
  });

  const tbody = document.querySelector("#leaderboard-table tbody");
  tbody.innerHTML = rows
    .map((r) => {
      const col = MODEL_COLORS[r.name];
      const paramsStr = Object.entries(r.best_params)
        .map(([k, v]) => escapeHtml(`${k}=${v}`))
        .join(", ");
      return `
        <tr>
          <td class="model-name"><span class="dot" style="background: ${col};"></span>${r.name}</td>
          <td class="num">${(r.accuracy * 100).toFixed(2)}%</td>
          <td class="num">${(r.precision_macro * 100).toFixed(2)}%</td>
          <td class="num">${(r.recall_macro * 100).toFixed(2)}%</td>
          <td class="num strong">${(r.f1_macro * 100).toFixed(2)}%</td>
          <td class="num">${r.roc_auc_macro.toFixed(4)}</td>
          <td class="num">${r.log_loss.toFixed(4)}</td>
          <td class="num">${(r.cv_accuracy_mean * 100).toFixed(2)}% ± ${(r.cv_accuracy_std * 100).toFixed(2)}%</td>
          <td class="num">${r.single_latency_ms.toFixed(2)}</td>
          <td class="mono settings">${paramsStr}</td>
        </tr>`;
    })
    .join("");
}

function renderBenchmarkCharts() {
  if (typeof Plotly === "undefined" || !state.metrics) return;
  const models = state.metrics.models;

  const metricLabels = ["Accuracy", "Precision", "Recall", "Macro F1", "ROC-AUC"];
  const barTraces = MODEL_ORDER.map((name) => ({
    name,
    type: "bar",
    x: metricLabels,
    y: [
      models[name].accuracy * 100,
      models[name].precision_macro * 100,
      models[name].recall_macro * 100,
      models[name].f1_macro * 100,
      models[name].roc_auc_macro * 100,
    ].map((v) => Number(v.toFixed(2))),
    marker: { color: MODEL_COLORS[name] },
    hovertemplate: `<b>${name}</b><br>%{x}: %{y:.2f}%<extra></extra>`,
  }));
  Plotly.react(
    "plot-benchmark-bars",
    barTraces,
    plotlyThemeLayout({
      barmode: "group",
      yaxis: {
        title: "Score (%)",
        range: [Math.floor(Math.min(...MODEL_ORDER.map((n) => models[n].accuracy * 100)) - 4), 101],
      },
      legend: { orientation: "h", y: 1.14, x: 0 },
    }),
    PLOTLY_CONFIG
  );

  const rocTraces = MODEL_ORDER.map((name) => ({
    name: `${name} (${models[name].roc_auc_macro.toFixed(4)})`,
    type: "scatter",
    mode: "lines",
    x: models[name].roc_curve.fpr,
    y: models[name].roc_curve.tpr,
    line: { color: MODEL_COLORS[name], width: 2.6 },
    hovertemplate: `<b>${name}</b><br>FPR: %{x:.4f}<br>TPR: %{y:.4f}<extra></extra>`,
  }));
  Plotly.react(
    "plot-roc-curves",
    rocTraces,
    plotlyThemeLayout({
      xaxis: { title: "False Positive Rate", range: [-0.02, 1.02] },
      yaxis: { title: "True Positive Rate", range: [0.0, 1.02] },
      legend: { x: 0.42, y: 0.08 },
    }),
    PLOTLY_CONFIG
  );

  renderTrainingCurves(state.curveProgress);
  renderTimingChart();
  renderSplitAudit();
}

/* `progress` (0..1) draws only the first part of training, for the replay.
   kNN has no epochs: its 50 steps are the values k = 1 ... 50. */
function renderTrainingCurves(progress = 1) {
  const { xgboost: xgb, knn } = state.metrics.training_curves;
  const nR = Math.max(1, Math.round(xgb.val_mlogloss.length * progress));
  const nK = Math.max(1, Math.round(knn.k.length * progress));
  const upTo = (arr, n) => arr.slice(0, n);
  const index = (n) => Array.from({ length: n }, (_, i) => i + 1);
  const line = (name, x, y, color, extra = {}) => ({
    name, x, y, type: "scatter", mode: "lines", line: { color, width: 2.4 }, ...extra,
  });
  const top = (...arrays) => Math.max(...arrays.map((a) => Math.max(...a))) * 1.05;
  const pct = (arr) => arr.map((v) => +(v * 100).toFixed(2));
  const last = (arr, n) => arr[n - 1];
  const done = nK === knn.k.length;

  document.getElementById("knn-chart-status").textContent =
    `· k = ${knn.k[nK - 1]} · validation accuracy ${(last(knn.val_acc, nK) * 100).toFixed(2)}%`;
  document.getElementById("xgb-chart-status").textContent =
    `· round ${nR} of ${xgb.val_mlogloss.length} · validation log loss ${last(xgb.val_mlogloss, nR).toFixed(3)}`;
  document.getElementById("replay-desc").textContent =
    `kNN: ${knn.k.length} steps, k = ${knn.k[0]} to ${knn.k.at(-1)} (${knn.weights} weights, ${knn.metric} distance). ` +
    `XGBoost: ${xgb.val_mlogloss.length} boosting rounds.`;

  const accAll = [...pct(knn.cv_acc), ...pct(knn.val_acc)];
  const traces = [
    line("Cross-validation accuracy", upTo(knn.k, nK), upTo(pct(knn.cv_acc), nK), palette.info),
    line("Validation accuracy", upTo(knn.k, nK), upTo(pct(knn.val_acc), nK), palette.warn, { line: { color: palette.warn, width: 2.2, dash: "dot" } }),
  ];
  const layout = {
    hovermode: "x unified",
    margin: { l: 50, r: 22, t: 30, b: 42 },
    xaxis: { title: "k (neighbours)", range: [0, knn.k.length + 1] },
    yaxis: { title: "Accuracy (%)", range: [Math.floor(Math.min(...accAll)) - 1, 100.5] },
    legend: { orientation: "h", y: 1.14, x: 0 },
  };
  if (done) {
    // The best k is only known after all 50 steps have been scored.
    const bestAcc = knn.cv_acc[knn.best_k - 1] * 100;
    traces.push({
      name: `Chosen k = ${knn.best_k}`, x: [knn.best_k], y: [+bestAcc.toFixed(2)], type: "scatter", mode: "markers",
      marker: { color: palette.good, size: 11, symbol: "diamond", line: { color: palette.text, width: 1 } },
      hovertemplate: `Chosen k = ${knn.best_k}<br>CV accuracy %{y:.2f}%<extra></extra>`,
    });
    layout.shapes = [{ type: "line", x0: knn.best_k, x1: knn.best_k, yref: "paper", y0: 0, y1: 1, line: { color: palette.good, width: 1.4, dash: "dash" } }];
  }
  Plotly.react("plot-knn-curve", traces, plotlyThemeLayout(layout), PLOTLY_CONFIG);

  Plotly.react(
    "plot-xgb-curve",
    [
      line("Train log loss", index(nR), upTo(xgb.train_mlogloss, nR), palette.good),
      line("Validation log loss", index(nR), upTo(xgb.val_mlogloss, nR), palette.warn),
    ],
    plotlyThemeLayout({
      hovermode: "x unified",
      margin: { l: 50, r: 22, t: 30, b: 42 },
      xaxis: { title: "Boosting round", range: [0, xgb.val_mlogloss.length + 5] },
      yaxis: { title: "Log loss", range: [0, top(xgb.train_mlogloss, xgb.val_mlogloss)] },
      legend: { orientation: "h", y: 1.14, x: 0 },
    }),
    PLOTLY_CONFIG
  );
}

const TIMING_LABELS = {
  dataset_scan: "Scan the images",
  feature_extraction: "Feature extraction",
  duplicate_grouping: "Group duplicate photos",
  xgb_tuning: "XGBoost tuning",
  xgb_cross_validation: "XGBoost 5-fold CV",
  xgb_final_fit: "XGBoost final fit",
  knn_grid_search: "kNN grid search",
  knn_sweep: "kNN 50-step sweep",
  random_split_audit: "Leakage audit",
};
const formatDuration = (sec) =>
  sec >= 60 ? `${Math.floor(sec / 60)} min ${Math.round(sec % 60)} s` : `${sec.toFixed(1)} s`;

function renderTimingChart() {
  const t = state.metrics.timings_sec;
  const m = state.metrics.machine;
  const keys = Object.keys(t).filter((k) => k !== "total").reverse();
  document.getElementById("timing-desc").textContent =
    `Whole run: ${formatDuration(t.total)} on ${m.cpu}, ${m.threads} threads, ${m.ram_gb} GB RAM, no GPU`;
  Plotly.react(
    "plot-timings",
    [{
      type: "bar",
      orientation: "h",
      y: keys.map((k) => TIMING_LABELS[k] || k),
      x: keys.map((k) => t[k]),
      text: keys.map((k) => formatDuration(t[k])),
      textposition: "auto",
      marker: { color: keys.map((k) => (k.startsWith("knn") ? MODEL_COLORS.kNN : k.startsWith("xgb") ? MODEL_COLORS.XGBoost : palette.neutral)) },
      hovertemplate: "%{y}: %{x:.1f} s<extra></extra>",
    }],
    plotlyThemeLayout({ margin: { l: 140, r: 16, t: 10, b: 38 }, xaxis: { title: "Seconds" } }),
    PLOTLY_CONFIG
  );
}

function renderSplitAudit() {
  const a = state.metrics.split_audit;
  const names = Object.keys(a.random_split_accuracy);
  document.getElementById("audit-callout").textContent =
    `A random split puts a copy of ${a.leaked_test_images_random_split} of its ${a.test_size} test images into training or validation. ` +
    "All headline scores on this page use the grouped split.";
  const trace = (label, source, color) => ({
    name: label,
    type: "bar",
    x: names,
    y: names.map((n) => +(source[n] * 100).toFixed(2)),
    text: names.map((n) => `${(source[n] * 100).toFixed(2)}%`),
    textposition: "outside",
    marker: { color },
  });
  const all = [...Object.values(a.random_split_accuracy), ...Object.values(a.grouped_split_accuracy)];
  Plotly.react(
    "plot-audit",
    [
      trace("Random split", a.random_split_accuracy, palette.warn),
      trace("Grouped split", a.grouped_split_accuracy, palette.good),
    ],
    plotlyThemeLayout({
      barmode: "group",
      margin: { l: 46, r: 12, t: 36, b: 30 },
      yaxis: { title: "Test accuracy (%)", range: [Math.floor(Math.min(...all) * 100) - 3, 101.5] },
      legend: { orientation: "h", y: 1.2, x: 0 },
    }),
    PLOTLY_CONFIG
  );
}

/* ---------------- Tab 3: Interactive Confusion Matrix & Drill-Down ---------------- */
function initConfusionTab() {
  const switcher = document.getElementById("cm-model-switcher");
  switcher.innerHTML = MODEL_ORDER.map(
    (name) =>
      `<button type="button" class="seg-btn${name === state.cmModel ? " active" : ""}" data-model="${name}">${name}</button>`
  ).join("");

  switcher.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.cmModel = btn.dataset.model;
      switcher.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderConfusionMatrixAndTable();
    });
  });

  document.querySelectorAll("#cm-norm-switcher .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.cmNorm = btn.dataset.norm;
      document.querySelectorAll("#cm-norm-switcher .seg-btn").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      renderConfusionMatrixAndTable();
    });
  });

  renderConfusionMatrixAndTable();
}

function renderConfusionMatrixAndTable() {
  const classes = state.metrics.dataset.classes;
  const m = state.metrics.models[state.cmModel];
  const cm = m.confusion_matrix;
  const maxVal = Math.max(...cm.flat(), 1);

  let html = `<table class="cm-table"><thead><tr><th>Actual \\ Pred</th>`;
  classes.forEach((c) => {
    html += `<th>${c.split(" ")[0]}</th>`;
  });
  html += `</tr></thead><tbody>`;

  cm.forEach((row, rIdx) => {
    const rowSum = row.reduce((a, b) => a + b, 0) || 1;
    html += `<tr><th class="cm-row-name">${classes[rIdx]}</th>`;
    row.forEach((val, cIdx) => {
      const intensity = val / maxVal;
      const isSelected = state.selectedCmCell[0] === rIdx && state.selectedCmCell[1] === cIdx;
      const bg =
        rIdx === cIdx
          ? `rgba(${palette.goodRgb}, ${0.12 + intensity * 0.38})`
          : val > 0
          ? `rgba(${palette.badRgb}, ${0.18 + Math.min(intensity * 2.5, 0.3)})`
          : `rgba(128, 150, 138, 0.06)`;
      const displayVal =
        state.cmNorm === "percent" ? `${((val / rowSum) * 100).toFixed(0)}%` : `${val}`;
      html += `<td class="cm-cell num${isSelected ? " selected" : ""}" data-r="${rIdx}" data-c="${cIdx}" style="background: ${bg};" title="Actual: ${classes[rIdx]} → Predicted: ${classes[cIdx]} (${val})">${displayVal}</td>`;
    });
    html += `</tr>`;
  });
  html += `</tbody></table>`;

  const box = document.getElementById("cm-matrix-box");
  box.innerHTML = html;
  box.querySelectorAll(".cm-cell").forEach((cell) => {
    cell.addEventListener("click", () => {
      state.selectedCmCell = [Number(cell.dataset.r), Number(cell.dataset.c)];
      renderConfusionMatrixAndTable();
    });
  });

  renderCmDrilldown();

  document.getElementById("per-class-desc").textContent =
    `${state.cmModel} · test accuracy ${(m.accuracy * 100).toFixed(2)}% · macro F1 ${(m.f1_macro * 100).toFixed(2)}%`;

  const tbody = document.querySelector("#per-class-table tbody");
  tbody.innerHTML = classes
    .map((cls) => {
      const pc = m.per_class[cls];
      return `
        <tr>
          <td class="strong">${cls}</td>
          <td class="num">${(pc.precision * 100).toFixed(2)}%</td>
          <td class="num">${(pc.recall * 100).toFixed(2)}%</td>
          <td class="num strong">${(pc.f1 * 100).toFixed(2)}%</td>
          <td style="min-width: 120px;">
            <div class="prob-bar"><div class="prob-fill" style="width: ${(pc.f1 * 100).toFixed(1)}%; background: var(--emerald);"></div></div>
          </td>
          <td class="num">${pc.support}</td>
          <td>
            <button type="button" class="icon-btn" data-launch-cls="${cls}">Test leaf</button>
          </td>
        </tr>`;
    })
    .join("");

  tbody.querySelectorAll("[data-launch-cls]").forEach((btn) => {
    btn.addEventListener("click", () => launchClassSampleInDiagnosis(btn.dataset.launchCls));
  });
}

function renderCmDrilldown() {
  const classes = state.metrics.dataset.classes;
  const m = state.metrics.models[state.cmModel];
  const [r, c] = state.selectedCmCell;
  const actualCls = classes[r];
  const predCls = classes[c];
  const count = m.confusion_matrix[r][c];
  const rowTotal = m.confusion_matrix[r].reduce((a, b) => a + b, 0);
  const pc = m.per_class[actualCls];

  const isDiag = r === c;
  const other = MODEL_ORDER.find((n) => n !== state.cmModel);
  const otherCm = state.metrics.models[other].confusion_matrix;
  const otherCount = otherCm[r][c];
  const otherTotal = otherCm[r].reduce((a, b) => a + b, 0);
  document.getElementById("cm-drilldown-card").innerHTML = `
    <div class="drill-kind ${isDiag ? "good" : "bad"}">
      ${isDiag ? "Correct predictions" : "Mistakes"}
    </div>
    <h4 class="drill-title">
      ${actualCls} → ${predCls}
    </h4>
    <div class="drill-count num">
      ${count} <span>of ${rowTotal} test leaves (${((count / rowTotal) * 100).toFixed(1)}%)</span>
    </div>
    <p class="drill-text">
      For <strong>${actualCls}</strong>, ${state.cmModel} achieves <strong>${(pc.precision * 100).toFixed(2)}%</strong> precision and <strong>${(pc.recall * 100).toFixed(2)}%</strong> recall on unseen leaves.
    </p>
    <p class="drill-text">
      For comparison, ${other} puts <strong>${otherCount}</strong> of ${otherTotal} ${escapeHtml(actualCls)} leaves in this cell.
    </p>
    <button type="button" class="btn-primary wide" id="drilldown-test-btn">
      Diagnose a ${actualCls} leaf
    </button>
  `;

  document.getElementById("drilldown-test-btn").addEventListener("click", () => {
    launchClassSampleInDiagnosis(actualCls);
  });
}

function launchClassSampleInDiagnosis(clsName) {
  const sample = state.demoImages.find((d) => d.true_label === clsName);
  if (!sample) return;
  state.activeDriver = state.cmModel;
  syncDriverButtons();
  switchTab("diagnosis");
  runDemoPrediction(sample, true);
}

/* ---------------- Tab 4: 3D PCA Explorer & Feature Importance ---------------- */
function initExplorerControls() {
  document.querySelectorAll("#pca-dim-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.pcaDim = btn.dataset.dim;
      document.querySelectorAll("#pca-dim-group .seg-btn").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      renderPcaPlot();
    });
  });

  document.querySelectorAll("#pca-color-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.pcaColor = btn.dataset.color;
      document.querySelectorAll("#pca-color-group .seg-btn").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      renderPcaPlot();
    });
  });

  document.getElementById("feat-filter-select").addEventListener("change", (e) => {
    setFeatFilter(e.target.value);
  });

  document.getElementById("disease-search").addEventListener("input", (e) => {
    renderDiseaseCards(e.target.value.trim().toLowerCase());
  });
}

function renderExplorerCharts() {
  renderPcaPlot();
  renderFeatureImportancePlot();
}

function renderPcaPlot() {
  if (typeof Plotly === "undefined" || !state.embeddings?.points?.length) return;
  const pts = state.embeddings.points;
  const ev = state.embeddings.explained_variance;
  const classes = state.metrics.dataset.classes;
  const is3d = state.pcaDim === "3d";
  const errorKey = state.pcaColor === "class" ? null : state.pcaColor; // "xgb_pred" or "knn_pred"
  const errorModel = errorKey === "knn_pred" ? "kNN" : "XGBoost";

  let traces = [];
  if (state.pcaColor === "class") {
    traces = classes.map((cls, i) => {
      const sub = pts.filter((p) => p.label === cls);
      return {
        name: cls,
        type: is3d ? "scatter3d" : "scatter",
        mode: "markers",
        x: sub.map((p) => p.x),
        y: sub.map((p) => p.y),
        ...(is3d ? { z: sub.map((p) => p.z) } : {}),
        text: sub.map((p) => `${p.filename}<br>XGBoost: ${p.xgb_pred}<br>kNN: ${p.knn_pred}<br>Excess green: ${p.exg}`),
        marker: { size: is3d ? 4.2 : 7, color: CLASS_PALETTE[i % CLASS_PALETTE.length], opacity: 0.86 },
        hovertemplate: `<b>${cls}</b><br>%{text}<extra></extra>`,
      };
    });
  } else {
    const ok = pts.filter((p) => p.label === p[errorKey]);
    const err = pts.filter((p) => p.label !== p[errorKey]);
    traces = [
      {
        name: `Correct (${ok.length})`,
        type: is3d ? "scatter3d" : "scatter",
        mode: "markers",
        x: ok.map((p) => p.x),
        y: ok.map((p) => p.y),
        ...(is3d ? { z: ok.map((p) => p.z) } : {}),
        text: ok.map((p) => `Truth: ${p.label}`),
        marker: { size: is3d ? 3.8 : 6.5, color: palette.good, opacity: 0.65 },
        hovertemplate: `<b>Correct</b><br>%{text}<extra></extra>`,
      },
      {
        name: `${errorModel} wrong (${err.length})`,
        type: is3d ? "scatter3d" : "scatter",
        mode: "markers",
        x: err.map((p) => p.x),
        y: err.map((p) => p.y),
        ...(is3d ? { z: err.map((p) => p.z) } : {}),
        text: err.map((p) => `Truth: ${p.label} → Pred: ${p[errorKey]}`),
        marker: { size: is3d ? 7 : 11, color: palette.bad, symbol: "diamond" },
        hovertemplate: `<b>${errorModel} error</b><br>%{text}<extra></extra>`,
      },
    ];
  }

  const gridCol = palette.grid;
  const layout = is3d
    ? plotlyThemeLayout({
        margin: { l: 0, r: 0, t: 10, b: 10 },
        scene: {
          xaxis: { title: `PC1 (${ev[0]}%)`, gridcolor: gridCol, backgroundcolor: "rgba(0,0,0,0)" },
          yaxis: { title: `PC2 (${ev[1]}%)`, gridcolor: gridCol, backgroundcolor: "rgba(0,0,0,0)" },
          zaxis: { title: `PC3 (${ev[2]}%)`, gridcolor: gridCol, backgroundcolor: "rgba(0,0,0,0)" },
        },
        legend: { orientation: "h", x: 0, y: -0.02 },
      })
    : plotlyThemeLayout({
        xaxis: { title: `PC1 (${ev[0]}% variance)` },
        yaxis: { title: `PC2 (${ev[1]}% variance)` },
        legend: { orientation: "h", y: 1.14, x: 0 },
      });

  Plotly.react("plot-pca-space", traces, layout, PLOTLY_CONFIG);
}

function setFeatFilter(group) {
  state.featFilter = group;
  document.getElementById("feat-filter-select").value = group;
  renderFeatureImportancePlot();
}

/* Groups come from the metrics file, so the filter always matches what the model reports. */
function renderFeatureImportancePlot() {
  if (typeof Plotly === "undefined" || !state.metrics) return;
  const fi = state.metrics.feature_importance;
  const sizes = state.metrics.features?.groups || {};
  const share = Object.entries(fi.group_share_pct).sort((a, b) => b[1] - a[1]);
  const inTop = (g) => fi.top_20.filter((f) => f.group === g).length;
  const max = Math.max(...share.map(([, v]) => v), 1);

  document.getElementById("feat-share-desc").textContent =
    `Share of split gain by feature group. Click a group to filter the top ${fi.top_20.length}`;

  const select = document.getElementById("feat-filter-select");
  select.innerHTML =
    `<option value="all">All groups (top ${fi.top_20.length})</option>` +
    share.map(([g]) => `<option value="${g}">${groupLabel(g)} (${inTop(g)} in top ${fi.top_20.length})</option>`).join("");
  if (state.featFilter !== "all" && !(state.featFilter in fi.group_share_pct)) state.featFilter = "all";
  select.value = state.featFilter;

  const box = document.getElementById("group-share");
  box.innerHTML = share
    .map(
      ([g, pct]) => `
      <button type="button" class="share-row${state.featFilter === g ? " active" : ""}" data-group="${g}" aria-pressed="${state.featFilter === g}">
        <span class="share-name">${groupLabel(g)}<span class="muted"> ${sizes[g] ?? ""}</span></span>
        <span class="share-track"><span class="share-fill" style="width: ${((pct / max) * 100).toFixed(1)}%"></span></span>
        <span class="num share-pct">${pct.toFixed(1)}%</span>
      </button>`
    )
    .join("");
  box.querySelectorAll(".share-row").forEach((row) =>
    row.addEventListener("click", () => setFeatFilter(state.featFilter === row.dataset.group ? "all" : row.dataset.group))
  );

  const items = state.featFilter === "all" ? fi.top_20 : fi.top_20.filter((f) => f.group === state.featFilter);
  const slots = fi.top_20.length;
  const place = items.map((_, i) => slots - 1 - i); // best feature at the top; a short list keeps normal bar height
  const empty = !items.length;

  Plotly.react(
    "plot-feat-importance",
    [
      {
        type: "bar",
        orientation: "h",
        x: items.map((f) => f.importance),
        y: place,
        marker: { color: palette.good },
        customdata: items.map((f) => [f.feature, groupLabel(f.group)]),
        hovertemplate: "<b>%{customdata[0]}</b> (%{customdata[1]})<br>Normalized gain: %{x:.5f}<extra></extra>",
      },
    ],
    plotlyThemeLayout({
      margin: { l: 135, r: 22, t: 10, b: 46 },
      xaxis: { title: "Normalized XGBoost split gain", rangemode: "tozero" },
      yaxis: { tickvals: place, ticktext: items.map((f) => f.feature), range: [-0.5, slots - 0.5], tickfont: { size: 11 }, showgrid: false },
      annotations: empty
        ? [{ text: `No feature from this group is in the top ${slots}`, showarrow: false, xref: "paper", yref: "paper", x: 0.5, y: 0.5, font: { color: palette.text } }]
        : [],
    }),
    PLOTLY_CONFIG
  );
}

function renderDiseaseCards(query = "") {
  const entries = Object.entries(state.diseases).filter(([name, info]) => {
    if (!query) return true;
    const hay = `${name} ${info.scientific_agent} ${info.symptoms} ${info.treatment}`.toLowerCase();
    return hay.includes(query);
  });

  const container = document.getElementById("disease-cards");
  container.innerHTML = entries
    .map(
      ([name, info]) => `
      <div class="disease-card">
        <div>
          <div class="disease-head">
            <strong>${name}</strong>
            <span class="badge ${name === "Healthy" ? "badge-emerald" : "badge-amber"}">${info.severity}</span>
          </div>
          <div class="disease-agent">${info.scientific_agent}</div>
          <p><strong>Symptoms:</strong> ${info.symptoms}</p>
          <p><strong>Treatment:</strong> ${info.treatment}</p>
        </div>
        <button type="button" class="btn-secondary wide" data-test-disease="${name}">
          Test ${name} leaf live
        </button>
      </div>`
    )
    .join("");

  container.querySelectorAll("[data-test-disease]").forEach((btn) => {
    btn.addEventListener("click", () => launchClassSampleInDiagnosis(btn.dataset.testDisease));
  });
}
