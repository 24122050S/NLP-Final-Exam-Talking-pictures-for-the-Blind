(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const ICONS = {
    info: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/></svg>`,
    busy: `<span class="spinner" aria-hidden="true"></span>`,
    ok: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="m8.5 12.5 2.3 2.3 4.7-5.3"/></svg>`,
    err: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M15 9l-6 6M9 9l6 6"/></svg>`,
    play: `<svg class="icon" viewBox="0 0 24 24" fill="currentColor" stroke="none" aria-hidden="true"><path d="M8 5.5v13l10-6.5L8 5.5z"/></svg>`,
    pause: `<svg class="icon" viewBox="0 0 24 24" fill="currentColor" stroke="none" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>`,
    speaker: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M18.8 5.2a9.5 9.5 0 0 1 0 13.6"/></svg>`,
  };

  const MODE_LABELS = { concise: "Ngắn gọn", medium: "Trung bình", detailed: "Chi tiết" };
  const ENGINE_LABELS = {
    mock: "Chế độ: Mock (CPU)",
    gemini: "Chế độ: Gemini Vision",
    real: "Chế độ: 4 Plugin thật",
    hybrid: "Chế độ: Hybrid",
  };
  const FONT_SCALES = [0.96, 1.08, 1.24, 1.42];
  const SPEED_PRESETS = [0.9, 1.0, 1.2];
  let fontIdx = 1;

  const el = {
    // Nav & Views
    navTabs: Array.from(document.querySelectorAll(".nav-tab[data-view]")),
    views: {
      studio: $("view-studio"),
      history: $("view-history"),
      pipeline: $("view-pipeline"),
    },
    historyCount: $("history-count"),
    historyEmpty: $("history-empty"),
    historyList: $("history-list"),
    clearHistory: $("clear-history-btn"),

    // Header
    engineBadge: $("engine-badge"),
    engineLabel: $("engine-label"),
    pipelineModePill: $("pipeline-mode-pill"),
    contrast: $("contrast-btn"),
    helpBtn: $("help-btn"),
    help: $("help-dialog"),
    helpClose: $("help-close"),

    // Left Dark Stage
    dz: $("dropzone"),
    file: $("file-input"),
    previewWrap: $("preview-wrap"),
    artworkViewport: $("artwork-viewport"),
    preview: $("preview"),
    scannerHud: $("scanner-hud"),
    scannerBadge: $("scanner-badge"),
    scanLine: $("scan-line"),
    fileName: $("file-name"),
    fileDims: $("file-dims"),
    stageTools: $("stage-tools"),
    zoomBtn: $("zoom-btn"),
    zoomLabel: $("zoom-label"),
    expandBtn: $("expand-btn"),
    changeFile: $("change-file-btn"),
    clearFile: $("clear-file-btn"),
    samplesSection: $("samples-section"),
    samplesGrid: $("samples-grid"),
    samplesCount: $("samples-count"),
    contextToggle: $("context-toggle"),
    contextPanel: $("context-panel"),
    contextDot: $("context-dot"),
    contextClear: $("context-clear"),
    pageContext: $("page-context"),
    read: $("read-btn"),
    readIcon: $("read-btn-icon"),
    readLabel: $("read-btn-label"),

    // Right Folio
    stepperProgress: $("stepper-progress"),
    readProgressFill: $("read-progress-fill"),
    status: $("status"),
    statusIcon: $("status-icon"),
    statusText: $("status-text"),
    uncertain: $("uncertain"),
    rejected: $("rejected"),
    rejectedText: $("rejected-text"),
    force: $("force-btn"),
    spokenEmpty: $("spoken-empty"),
    spokenLoading: $("spoken-loading"),
    loadingVisual: $("loading-visual"),
    loadingStage: $("loading-stage"),
    loadingSub: $("loading-sub"),
    loadingPctPill: $("loading-pct-pill"),
    loadingElapsed: $("loading-elapsed"),
    loadingMilestones: $("loading-milestones"),
    cancelBtn: $("cancel-btn"),
    spoken: $("spoken"),
    entityChips: $("entity-chips"),
    spokenTip: $("spoken-tip"),

    // Lightbox
    lightbox: $("lightbox-dialog"),
    lightboxTitle: $("lightbox-title"),
    lightboxDims: $("lightbox-dims"),
    lightboxImg: $("lightbox-img"),
    lightboxCanvas: $("lightbox-canvas"),
    lightboxZoom: $("lightbox-zoom"),
    lightboxClose: $("lightbox-close"),
    resultMeta: $("result-meta"),
    ocr: $("ocr"),
    copyOcr: $("copy-ocr-btn"),
    hint: $("hint"),
    fontDec: $("font-dec"),
    fontInc: $("font-inc"),
    copy: $("copy-btn"),
    copyLabel: $("copy-label"),
    download: $("download-btn"),

    // Bottom Docked Player
    deck: $("audio-deck"),
    playerThumb: $("player-thumb"),
    playerThumbPh: $("player-thumb-ph"),
    playerTitle: $("player-title"),
    play: $("play-btn"),
    replay: $("replay-btn"),
    stop: $("stop-btn"),
    audioStateLabel: $("audio-state-label"),
    audioSubSep: $("audio-sub-sep"),
    audioEngineLabel: $("audio-engine-label"),
    audioSeek: $("audio-seek"),
    audioTimeCur: $("audio-time-cur"),
    audioTimeDur: $("audio-time-dur"),
    downloadAudio: $("download-audio-btn"),
    rate: $("rate"),
    rateVal: $("rate-val"),
  };

  const state = {
    source: null,          // { file, title, previewUrl, sampleId? }
    busy: false,
    abortCtrl: null,
    activeJobId: null,
    activeStep: null,
    stepStartMs: 0,
    elapsedTimer: null,
    runStartMs: 0,
    liveStages: { quality: 0, ocr: 0, vlm: 0, tts: 0 },
    ocrHydrated: false,
    objectUrl: null,
    lastResult: null,
    resultReadyForCurrent: false,
    samples: [],
    history: [],           // session reading archive
    sentences: [],
    sentenceBounds: [],    // normalized [0..1] start/end bounds for MP3 sync
    audioBase64: null,
    audioMime: null,
    zoomed: false,
    copyTimer: null,
    copyOcrTimer: null,
    lastFocus: null,
  };

  const STAGE_TITLES = {
    quality: ["Đang kiểm định chất lượng ảnh…", "Kiểm tra độ nét, độ sáng và độ phân giải trên CPU"],
    ocr: ["Đang trích xuất chữ tiếng Việt (OCR & XY-Cut)…", "Nhận dạng chữ có dấu và sắp xếp đúng thứ tự cột"],
    vlm: ["Đang tạo mô tả lịch sử bằng VLM…", "Mô hình ngôn ngữ thị giác đang phân tích ảnh và viết từng câu"],
    tts: ["Đang tổng hợp giọng đọc tiếng Việt…", "Chuẩn hóa thuật ngữ lịch sử và tạo tệp âm thanh Edge-TTS"],
  };

  const SCANNER_LABELS = {
    quality: "Tầng 1/4 · Kiểm định chất lượng",
    ocr: "Tầng 2/4 · Quét chữ OCR & XY-Cut",
    vlm: "Tầng 3/4 · Suy luận mô tả VLM",
    tts: "Tầng 4/4 · Tổng hợp giọng đọc",
  };

  const STAGE_VISUALS = {
    quality: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="2"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/></svg>`,
    ocr: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7V5a1 1 0 0 1 1-1h2M17 4h2a1 1 0 0 1 1 1v2M20 17v2a1 1 0 0 1-1 1h-2M7 20H5a1 1 0 0 1-1-1v-2"/><path d="M7 10h10M7 14h7"/></svg>`,
    vlm: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.8 4.2L18 9l-4.2 1.8L12 15l-1.8-4.2L6 9l4.2-1.8L12 3z"/><path d="M19 15l.9 2.1L22 18l-2.1.9L19 21l-.9-2.1L16 18l2.1-.9L19 15z"/></svg>`,
    tts: `<div class="tts-bars"><span></span><span></span><span></span></div>`,
  };

  const STEP_LABEL_IDS = { quality: "st-q", ocr: "st-o", vlm: "st-c", tts: "st-t" };

  function setStepperProgress(pct) {
    const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
    if (el.stepperProgress) el.stepperProgress.style.width = `${clamped.toFixed(1)}%`;
    if (el.loadingPctPill) el.loadingPctPill.textContent = `${Math.round(clamped)}%`;
  }

  function setMilestoneState(step, st, timeLabel) {
    if (!el.loadingMilestones) return;
    const item = el.loadingMilestones.querySelector(`li[data-mstep="${step}"]`);
    if (!item) return;
    if (st) item.dataset.state = st;
    if (timeLabel !== undefined) {
      const t = item.querySelector(".m-time");
      if (t) t.textContent = timeLabel;
    }
  }

  function resetMilestones() {
    setMilestoneState("quality", "idle", "Chờ");
    setMilestoneState("ocr", "idle", "Chờ");
    setMilestoneState("vlm", "idle", "Chờ");
    setMilestoneState("tts", "idle", "Chờ");
  }

  /* ---------- Utilities ---------- */
  function setStatus(msg, kind = "info") {
    el.status.className = `status status-${kind}`;
    el.statusIcon.innerHTML = ICONS[kind] || ICONS.info;
    el.statusText.textContent = msg;
  }

  const getMode = () => (document.querySelector('input[name="mode"]:checked') || {}).value || "medium";
  const getRate = () => parseFloat(el.rate.value) || 1;

  function formatDuration(v) {
    const n = Number(v ?? 0);
    if (!Number.isFinite(n) || n <= 0) return "0 ms";
    if (n < 1000) return `${n.toFixed(1)} ms`;
    const s = n / 1000;
    if (s < 60) return `${s.toFixed(1)} s`;
    const mins = Math.floor(s / 60);
    const rem = Math.round(s % 60);
    return rem === 60 ? `${mins + 1}p 0s` : `${mins}p ${rem}s`;
  }

  const ms = formatDuration;

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function countWords(text) {
    const clean = (text || "").trim();
    return clean ? clean.split(/\s+/).length : 0;
  }

  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "0:00";
    const s = Math.floor(sec);
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  }

  function splitSentences(text) {
    const parts = (text || "").match(/[^.!?。\n]+[.!?。]?/g) || [];
    const out = [];
    parts.forEach((p) => {
      let s = p.trim();
      while (s.length > 180) {
        let cut = s.lastIndexOf(",", 180);
        if (cut < 60) cut = s.lastIndexOf(" ", 180);
        if (cut < 1) cut = 180;
        out.push(s.slice(0, cut + 1).trim());
        s = s.slice(cut + 1).trim();
      }
      if (s) out.push(s);
    });
    return out;
  }

  function setBusyUI(isBusy) {
    el.readIcon.innerHTML = isBusy ? ICONS.busy : ICONS.speaker;
    el.readLabel.textContent = isBusy ? "Đang phân tích…" : "Phân tích & Đọc mô tả";
    el.read.classList.remove("is-reanalyze");
    el.read.disabled = isBusy || !state.source;
    if (el.scannerHud) el.scannerHud.classList.toggle("hidden", !isBusy);
    el.spokenLoading.classList.toggle("hidden", !isBusy);
    // Avoid duplicating the exact same running status text above the loading panel
    el.status.classList.toggle("hidden", isBusy);

    if (isBusy) {
      el.spokenEmpty.classList.add("hidden");
      el.spoken.classList.add("hidden");
      el.entityChips.classList.add("hidden");
      el.spokenTip.classList.add("hidden");

      state.runStartMs = Date.now();
      state.stepStartMs = state.runStartMs;
      state.activeStep = "quality";
      el.loadingElapsed.textContent = "00:00";
      if (state.elapsedTimer) clearInterval(state.elapsedTimer);
      state.elapsedTimer = setInterval(() => {
        const now = Date.now();
        const sec = Math.floor((now - state.runStartMs) / 1000);
        const mm = String(Math.floor(sec / 60)).padStart(2, "0");
        const ss = String(sec % 60).padStart(2, "0");
        el.loadingElapsed.textContent = `${mm}:${ss}`;
        if (state.activeStep && STEP_LABEL_IDS[state.activeStep]) {
          const stepSec = Math.max(0, (now - state.stepStartMs) / 1000);
          const secStr = stepSec < 60 ? `${stepSec.toFixed(1)} s` : formatDuration(stepSec * 1000);
          const lbl = $(STEP_LABEL_IDS[state.activeStep]);
          const stepNode = document.querySelector(`.p-step[data-step="${state.activeStep}"]`);
          if (lbl && stepNode && stepNode.dataset.state === "running") {
            lbl.textContent = secStr;
            setMilestoneState(state.activeStep, "running", secStr);
          }
        }
      }, 200);
    } else {
      state.activeStep = null;
      if (state.elapsedTimer) {
        clearInterval(state.elapsedTimer);
        state.elapsedTimer = null;
      }
      const hasText = state.sentences.length > 0;
      el.spokenEmpty.classList.toggle("hidden", hasText);
      el.spoken.classList.toggle("hidden", !hasText);
      el.entityChips.classList.toggle("hidden", !hasText || !el.entityChips.childElementCount);
      el.spokenTip.classList.toggle("hidden", !hasText);
    }
  }

  function prepareForNewRun() {
    // Clear stale metadata, OCR, chips, and latency values from any previous image
    el.resultMeta.innerHTML = "";
    el.entityChips.innerHTML = "";
    el.entityChips.classList.add("hidden");
    if (el.readProgressFill) el.readProgressFill.style.width = "0%";
    el.ocr.textContent = "Đang chờ tầng OCR & XY-Cut…";
    el.ocr.classList.add("is-empty");
    el.copyOcr.disabled = true;
    el.hint.textContent = "";
    el.hint.classList.add("hidden");
    state.liveStages = { quality: 0, ocr: 0, vlm: 0, tts: 0 };
    state.ocrHydrated = false;
    resetMilestones();
    resetLatency();
    setStepperProgress(6);
  }

  function updateLiveLatencyBars() {
    const q = state.liveStages.quality || 0;
    const o = state.liveStages.ocr || 0;
    const c = state.liveStages.vlm || 0;
    const t = state.liveStages.tts || 0;
    const sum = q + o + c + t;
    if (sum <= 0) return;
    const denom = Math.max(sum, 0.001);
    const upd = (valId, barId, v) => {
      if (v <= 0) return;
      const node = $(valId);
      node.textContent = formatDuration(v);
      node.title = `${Number(v).toFixed(1)} ms`;
      $(barId).style.width = `${Math.max(6, Math.min(100, (v / denom) * 100)).toFixed(1)}%`;
    };
    upd("l-q", "bar-q", q);
    upd("l-o", "bar-o", o);
    upd("l-c", "bar-c", c);
    upd("l-t", "bar-t", t);
    const totalEl = $("l-all");
    totalEl.textContent = formatDuration(sum);
    totalEl.title = `${sum.toFixed(1)} ms`;
  }

  function hideBanners() {
    el.uncertain.classList.add("hidden");
    el.rejected.classList.add("hidden");
  }

  function setStepperState(states) {
    Object.entries(states).forEach(([key, cfg]) => {
      const node = document.querySelector(`.p-step[data-step="${key}"]`);
      if (node && cfg.state) node.dataset.state = cfg.state;
      const lblId = STEP_LABEL_IDS[key];
      if (lblId && cfg.label !== undefined) {
        const labelEl = $(lblId);
        labelEl.textContent = cfg.label;
        if (cfg.title !== undefined) labelEl.title = cfg.title;
      }
    });
  }

  function resetStepper() {
    setStepperState({
      quality: { state: "idle", label: "Chờ", title: "" },
      ocr: { state: "idle", label: "Chờ", title: "" },
      vlm: { state: "idle", label: "Chờ", title: "" },
      tts: { state: "idle", label: "Chờ", title: "" },
    });
    setStepperProgress(0);
  }

  let _lastActiveSentence = -1;
  function highlightSentence(activeIdx) {
    if (activeIdx === _lastActiveSentence) return;
    _lastActiveSentence = activeIdx;
    let activeSpan = null;
    el.spoken.querySelectorAll(".spoken-sentence").forEach((span) => {
      const isAct = Number(span.dataset.idx) === activeIdx;
      span.classList.toggle("is-active", isAct);
      if (isAct) activeSpan = span;
    });
    if (activeSpan) {
      activeSpan.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }

  function computeSentenceBounds(sentences) {
    const weights = sentences.map((s) => Math.max(8, s.length + (/[.!?。]$/.test(s) ? 10 : 4)));
    const total = weights.reduce((a, b) => a + b, 0) || 1;
    let acc = 0;
    return weights.map((w) => {
      const start = acc / total;
      acc += w;
      return { start, end: acc / total };
    });
  }

  function renderSpokenSentences(text, animate = false) {
    state.sentences = splitSentences(text);
    state.sentenceBounds = computeSentenceBounds(state.sentences);
    _lastActiveSentence = -1;
    el.spoken.innerHTML = "";
    state.sentences.forEach((sentence, i) => {
      const span = document.createElement("span");
      span.className = animate ? "spoken-sentence is-entering" : "spoken-sentence";
      if (animate) span.style.animationDelay = `${Math.min(i * 35, 240)}ms`;
      span.dataset.idx = String(i);
      span.textContent = sentence + (i < state.sentences.length - 1 ? " " : "");
      span.title = "Nhấn để đọc từ câu này";
      span.addEventListener("click", () => Speaker.startFrom(i));
      el.spoken.appendChild(span);
    });
    const hasText = state.sentences.length > 0;
    el.spokenEmpty.classList.toggle("hidden", hasText || state.busy);
    el.spoken.classList.toggle("hidden", !hasText || state.busy);
    el.spokenTip.classList.toggle("hidden", !hasText || state.busy);
    el.copy.disabled = !hasText;
    el.download.disabled = !hasText;
  }

  function syncRateUI() {
    const val = getRate();
    el.rateVal.textContent = `${val.toFixed(1)}×`;
  }

  function applyFontScale(idx) {
    fontIdx = Math.max(0, Math.min(FONT_SCALES.length - 1, idx));
    document.documentElement.style.setProperty("--read-scale", String(FONT_SCALES[fontIdx]));
    el.fontDec.disabled = fontIdx === 0;
    el.fontInc.disabled = fontIdx === FONT_SCALES.length - 1;
    try { localStorage.setItem("tp_read_scale_idx", String(fontIdx)); } catch (_) {}
  }

  function updateContextDot() {
    const hasVal = !!el.pageContext.value.trim();
    el.contextDot.classList.toggle("hidden", !hasVal);
    if (el.contextClear) el.contextClear.classList.toggle("hidden", !hasVal);
  }

  /* ---------- View Navigation ---------- */
  function switchView(viewName) {
    Object.entries(el.views).forEach(([k, node]) => {
      node.classList.toggle("hidden", k !== viewName);
    });
    el.navTabs.forEach((tab) => {
      const active = tab.dataset.view === viewName;
      tab.classList.toggle("is-active", active);
      if (active) tab.setAttribute("aria-current", "page");
      else tab.removeAttribute("aria-current");
    });
  }

  el.navTabs.forEach((tab) => tab.addEventListener("click", () => switchView(tab.dataset.view)));
  document.querySelectorAll("[data-goto]").forEach((btn) =>
    btn.addEventListener("click", () => switchView(btn.dataset.goto))
  );

  /* ---------- Speaker Engine (MP3 + Web Speech with Sentence Sync) ---------- */
  const Speaker = (() => {
    let engine = null; // "audio" | "speech"
    let audio = null;
    let chunks = [];
    let idx = 0;
    let state_ = "idle";
    let text = "";
    let startTimer = null;
    let keepAliveTimer = null;
    let token = 0;
    const synth = "speechSynthesis" in window ? window.speechSynthesis : null;
    let viVoice = null;

    function pickVoice() {
      if (!synth) return;
      const vs = synth.getVoices();
      viVoice =
        vs.find((v) => /^vi/i.test(v.lang) && v.localService) ||
        vs.find((v) => /^vi/i.test(v.lang)) ||
        null;
    }
    if (synth) {
      pickVoice();
      synth.addEventListener?.("voiceschanged", pickVoice);
    }

    function clearTimers() {
      if (startTimer) { clearTimeout(startTimer); startTimer = null; }
      if (keepAliveTimer) { clearInterval(keepAliveTimer); keepAliveTimer = null; }
    }

    function setProgress(pct, curLabel, durLabel) {
      const clamped = Math.max(0, Math.min(100, pct));
      el.audioSeek.value = String(clamped.toFixed(1));
      el.audioSeek.style.setProperty("--seek-pct", `${clamped.toFixed(1)}%`);
      if (el.readProgressFill) el.readProgressFill.style.width = `${clamped.toFixed(1)}%`;
      if (curLabel !== undefined) el.audioTimeCur.textContent = curLabel;
      if (durLabel !== undefined) el.audioTimeDur.textContent = durLabel;
    }

    function setState(s) {
      state_ = s;
      el.deck.dataset.state = s;
      const isPlaying = s === "playing";
      const isPaused = s === "paused";
      el.play.innerHTML = isPlaying ? ICONS.pause : ICONS.play;
      el.play.setAttribute("aria-label", isPlaying ? "Tạm dừng giọng đọc" : isPaused ? "Tiếp tục giọng đọc" : "Phát giọng đọc");
      const hasEngine = !!(engine && text);
      el.audioStateLabel.textContent = isPlaying
        ? "Đang phát"
        : isPaused
          ? "Tạm dừng"
          : hasEngine
            ? "Sẵn sàng"
            : "Chọn tư liệu để tạo giọng đọc";
      el.audioSubSep.classList.toggle("hidden", !hasEngine);
      el.audioEngineLabel.classList.toggle("hidden", !hasEngine);
      el.stop.disabled = s === "idle";
      if (!isPlaying && keepAliveTimer) {
        clearInterval(keepAliveTimer);
        keepAliveTimer = null;
      }
      if (s === "idle") highlightSentence(-1);
    }

    function updateEngineLabel() {
      if (engine === "audio") el.audioEngineLabel.textContent = "Edge-TTS (MP3)";
      else if (engine === "speech") el.audioEngineLabel.textContent = viVoice ? "Web Speech (VI)" : "Web Speech API";
      else el.audioEngineLabel.textContent = "";
    }

    function speakNext(myToken, retryCount = 0) {
      if (myToken !== token) return;
      if (idx >= chunks.length) {
        setProgress(100, `${chunks.length}`, `${chunks.length} câu`);
        setState("idle");
        return;
      }
      highlightSentence(idx);
      setProgress(((idx + 0.25) / Math.max(1, chunks.length)) * 100, `Câu ${idx + 1}`, `${chunks.length} câu`);

      const u = new SpeechSynthesisUtterance(chunks[idx]);
      u.lang = "vi-VN";
      if (viVoice && retryCount === 0) u.voice = viVoice;
      u.rate = getRate();
      u.onend = () => {
        if (myToken !== token) return;
        idx += 1;
        speakNext(myToken, 0);
      };
      u.onerror = (e) => {
        if (myToken !== token) return;
        const code = e && e.error;
        if (code === "canceled" || code === "interrupted") return;
        if (code === "not-allowed") {
          setState("idle");
          setStatus("Nhấn nút Phát hoặc phím P trên thanh dưới để nghe giọng đọc.", "info");
          return;
        }
        if (retryCount < 1) {
          startTimer = setTimeout(() => speakNext(myToken, retryCount + 1), 150);
          return;
        }
        setState("idle");
        setStatus("Giọng đọc bị gián đoạn. Nhấn Phát hoặc Đọc lại để thử lại.", "info");
      };
      synth.speak(u);
    }

    function stopAll() {
      token += 1;
      clearTimers();
      if (audio) {
        audio.pause();
        audio.currentTime = 0;
      }
      if (synth) synth.cancel();
      setState("idle");
      if (engine === "speech") setProgress(0, "Câu 0", `${chunks.length || state.sentences.length} câu`);
      else if (engine === "audio" && audio) setProgress(0, "0:00", formatTime(audio.duration || 0));
    }

    function reset() {
      stopAll();
      engine = null;
      audio = null;
      text = "";
      chunks = [];
      state.audioBase64 = null;
      state.audioMime = null;
      el.play.disabled = true;
      el.replay.disabled = true;
      el.stop.disabled = true;
      el.audioSeek.disabled = true;
      el.downloadAudio.disabled = true;
      setProgress(0, "0:00", "0:00");
      updateEngineLabel();
      setState("idle");
    }

    function load(result) {
      stopAll();
      text = (result.speech && result.speech.spoken_text) || "";
      chunks = splitSentences(text);
      const b64 = result.speech && result.speech.audio_base64;
      const mime = result.audio_mime_type || "audio/mpeg";
      const realTts = !!(b64 && mime === "audio/mpeg");
      state.audioBase64 = realTts ? b64 : null;
      state.audioMime = realTts ? mime : null;
      el.downloadAudio.disabled = !realTts;

      if (realTts) {
        engine = "audio";
        audio = new Audio(`data:${mime};base64,${b64}`);
        audio.onloadedmetadata = () => {
          setProgress(0, "0:00", formatTime(audio.duration || 0));
        };
        audio.ontimeupdate = () => {
          if (!audio.duration) return;
          const ratio = Math.max(0, Math.min(1, audio.currentTime / audio.duration));
          setProgress(ratio * 100, formatTime(audio.currentTime), formatTime(audio.duration));
          if (state_ === "playing" && state.sentenceBounds.length > 0) {
            const sIdx = state.sentenceBounds.findIndex((b) => ratio >= b.start && ratio < b.end);
            highlightSentence(sIdx >= 0 ? sIdx : state.sentenceBounds.length - 1);
          }
        };
        audio.onended = () => {
          setProgress(100, formatTime(audio.duration || 0), formatTime(audio.duration || 0));
          setState("idle");
        };
        setProgress(0, "0:00", "0:00");
      } else if (synth && text) {
        engine = "speech";
        audio = null;
        setProgress(0, "Câu 0", `${chunks.length} câu`);
      } else {
        engine = null;
        audio = null;
        setProgress(0, "0:00", "0:00");
      }

      const ok = !!engine && !!text;
      el.play.disabled = !ok;
      el.replay.disabled = !ok;
      el.audioSeek.disabled = !ok;
      updateEngineLabel();
      setState("idle");
    }

    function seekToPercent(pct) {
      if (!engine || !text) return;
      const ratio = Math.max(0, Math.min(1, pct / 100));
      if (engine === "audio" && audio && audio.duration) {
        audio.currentTime = ratio * audio.duration;
        setProgress(pct, formatTime(audio.currentTime), formatTime(audio.duration));
        if (state.sentenceBounds.length > 0) {
          const sIdx = state.sentenceBounds.findIndex((b) => ratio >= b.start && ratio < b.end);
          highlightSentence(sIdx >= 0 ? sIdx : state.sentenceBounds.length - 1);
        }
      } else if (engine === "speech" && chunks.length > 0) {
        const targetIdx = Math.min(chunks.length - 1, Math.floor(ratio * chunks.length));
        startFrom(targetIdx);
      }
    }

    function startFrom(sentenceIdx = 0) {
      if (!engine || !text) return;
      stopAll();
      if (engine === "audio") {
        audio.playbackRate = getRate();
        const bound = state.sentenceBounds[sentenceIdx];
        if (audio.duration && bound && sentenceIdx > 0) {
          audio.currentTime = bound.start * audio.duration;
        }
        audio
          .play()
          .then(() => {
            setState("playing");
            highlightSentence(sentenceIdx);
          })
          .catch(() => setStatus("Nhấn nút Phát hoặc phím P để nghe giọng đọc.", "info"));
      } else {
        chunks = splitSentences(text);
        idx = Math.max(0, Math.min(chunks.length - 1, sentenceIdx));
        token += 1;
        const myToken = token;
        setState("playing");
        startTimer = setTimeout(() => {
          speakNext(myToken, 0);
          keepAliveTimer = setInterval(() => {
            if (state_ === "playing" && synth.speaking && !synth.paused) synth.resume();
          }, 8000);
        }, 80);
      }
    }

    function toggle() {
      if (!engine) return;
      if (state_ === "idle") return startFrom(0);
      if (state_ === "playing") {
        engine === "audio" ? audio.pause() : synth.pause();
        setState("paused");
      } else {
        engine === "audio" ? audio.play() : synth.resume();
        setState("playing");
      }
    }

    return {
      load,
      start: () => startFrom(0),
      startFrom,
      seekToPercent,
      toggle,
      stop: stopAll,
      reset,
      get state() { return state_; },
    };
  })();

  /* ---------- Source & Artwork Gallery ---------- */
  function highlightSampleCard(sampleId) {
    el.samplesGrid.querySelectorAll(".sample-card").forEach((card) => {
      card.classList.toggle("is-selected", sampleId && card.dataset.sampleId === sampleId);
    });
  }

  function applySource(file, previewUrl, title, sampleId = null) {
    state.source = { file, title, previewUrl, sampleId };
    state.resultReadyForCurrent = false;
    state.zoomed = false;
    el.artworkViewport.classList.remove("is-zoomed");
    el.zoomBtn.setAttribute("aria-pressed", "false");
    el.zoomLabel.textContent = "1.0×";

    el.preview.src = previewUrl;
    el.dz.classList.add("hidden");
    el.previewWrap.classList.remove("hidden");
    el.stageTools.classList.remove("hidden");
    el.fileName.textContent = title;
    el.fileDims.textContent = formatBytes(file.size) || "Tư liệu kho dữ liệu";

    el.playerThumb.src = previewUrl;
    el.playerThumb.classList.remove("hidden");
    el.playerThumbPh.classList.add("hidden");
    el.playerTitle.textContent = title;

    highlightSampleCard(sampleId);
    el.read.disabled = false;
    el.readLabel.textContent = "Phân tích & Đọc mô tả";
    el.read.classList.remove("is-reanalyze");
    hideBanners();
    resetStepper();
    setStatus(`Đã nạp “${title}”. Nhấn “Phân tích & Đọc mô tả” hoặc phím D để nghe.`, "info");
  }

  function clearSource() {
    Speaker.reset();
    if (state.objectUrl) {
      URL.revokeObjectURL(state.objectUrl);
      state.objectUrl = null;
    }
    state.source = null;
    state.lastResult = null;
    state.resultReadyForCurrent = false;
    state.zoomed = false;

    el.preview.removeAttribute("src");
    el.previewWrap.classList.add("hidden");
    el.dz.classList.remove("hidden");
    el.stageTools.classList.add("hidden");
    el.fileName.textContent = "Chưa chọn tư liệu";
    el.fileDims.textContent = "Hỗ trợ PNG · JPG · WEBP";

    el.playerThumb.removeAttribute("src");
    el.playerThumb.classList.add("hidden");
    el.playerThumbPh.classList.remove("hidden");
    el.playerTitle.textContent = "Chưa có bản đọc";

    highlightSampleCard(null);
    el.read.disabled = true;
    el.readLabel.textContent = "Phân tích & Đọc mô tả";
    el.read.classList.remove("is-reanalyze");
    el.copy.disabled = true;
    el.download.disabled = true;
    el.resultMeta.innerHTML = "";
    el.spoken.innerHTML = "";
    el.spoken.classList.add("hidden");
    el.entityChips.innerHTML = "";
    el.entityChips.classList.add("hidden");
    if (el.readProgressFill) el.readProgressFill.style.width = "0%";
    el.spokenTip.classList.add("hidden");
    el.spokenEmpty.classList.remove("hidden");
    el.ocr.textContent = "Chưa có dữ liệu nhận diện chữ.";
    el.ocr.classList.add("is-empty");
    el.copyOcr.disabled = true;
    el.hint.textContent = "";
    el.hint.classList.add("hidden");
    resetLatency();
    resetStepper();
    hideBanners();
    setStatus("Chọn một tư liệu mẫu ở cột trái hoặc tải ảnh riêng để bắt đầu nghe mô tả.", "info");
  }

  function pickFile(file) {
    if (!file) return;
    if (!/^image\/(png|jpe?g|webp)$/i.test(file.type)) {
      setStatus("Tệp không phải ảnh PNG, JPG hoặc WEBP. Vui lòng chọn lại.", "err");
      return;
    }
    if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
    state.objectUrl = URL.createObjectURL(file);
    applySource(file, state.objectUrl, file.name, null);
  }

  async function selectCuratedSample(sample) {
    setStatus(`Đang tải tư liệu “${sample.title}”…`, "busy");
    try {
      const resp = await fetch(sample.image_url);
      if (!resp.ok) throw new Error("Không tải được ảnh mẫu.");
      const blob = await resp.blob();
      const ext = blob.type.includes("jpeg") ? "jpg" : "png";
      const file = new File([blob], `${sample.id}.${ext}`, { type: blob.type || "image/png" });
      if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
      state.objectUrl = URL.createObjectURL(blob);
      el.pageContext.value = sample.page_context || "";
      updateContextDot();
      applySource(file, state.objectUrl, sample.title, sample.id);
    } catch (err) {
      setStatus(`Lỗi tải tư liệu mẫu: ${err.message}`, "err");
    }
  }

  el.preview.addEventListener("load", () => {
    if (!state.source) return;
    const sizeText = formatBytes(state.source.file.size);
    const dims = `${el.preview.naturalWidth} × ${el.preview.naturalHeight} px`;
    el.fileDims.textContent = sizeText ? `${dims} · ${sizeText}` : dims;
  });

  el.zoomBtn.addEventListener("click", () => {
    state.zoomed = !state.zoomed;
    el.artworkViewport.classList.toggle("is-zoomed", state.zoomed);
    el.zoomBtn.setAttribute("aria-pressed", String(state.zoomed));
    el.zoomLabel.textContent = state.zoomed ? "1.6×" : "1.0×";
  });

  el.dz.addEventListener("click", () => el.file.click());
  el.dz.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      el.file.click();
    }
  });
  el.changeFile.addEventListener("click", () => el.file.click());
  el.clearFile.addEventListener("click", clearSource);
  el.file.addEventListener("change", () => {
    pickFile(el.file.files[0]);
    el.file.value = "";
  });

  ["dragenter", "dragover"].forEach((t) =>
    el.dz.addEventListener(t, (e) => {
      e.preventDefault();
      el.dz.classList.add("drag");
    })
  );
  ["dragleave", "drop"].forEach((t) =>
    el.dz.addEventListener(t, (e) => {
      e.preventDefault();
      el.dz.classList.remove("drag");
    })
  );
  el.dz.addEventListener("drop", (e) => pickFile(e.dataTransfer.files[0]));

  /* ---------- Latency & Pipeline Inspector ---------- */
  function resetLatency() {
    ["l-q", "l-o", "l-c", "l-t", "l-all"].forEach((id) => { $(id).textContent = "—"; });
    ["bar-q", "bar-o", "bar-c", "bar-t"].forEach((id) => { $(id).style.width = "0%"; });
  }

  function renderLatency(lat) {
    const q = Number(lat.quality_ms || 0);
    const o = Number(lat.ocr_ms || 0);
    const c = Number(lat.caption_ms || 0);
    const t = Number(lat.tts_ms || 0);
    const all = Number(lat.total_e2e_ms || q + o + c + t);
    const denom = Math.max(all, q + o + c + t, 0.001);

    const setVal = (id, val) => {
      const node = $(id);
      node.textContent = formatDuration(val);
      node.title = `${Number(val).toFixed(1)} ms`;
    };
    setVal("l-q", q);
    setVal("l-o", o);
    setVal("l-c", c);
    setVal("l-t", t);
    setVal("l-all", all);

    // Sync to Pipeline Inspector tab too
    setVal("pm-lat-q", q);
    setVal("pm-lat-o", o);
    setVal("pm-lat-c", c);
    setVal("pm-lat-t", t);

    const setBar = (id, val) => {
      const pct = val > 0 ? Math.max(5, Math.min(100, (val / denom) * 100)) : 0;
      $(id).style.width = `${pct.toFixed(1)}%`;
    };
    setBar("bar-q", q);
    setBar("bar-o", o);
    setBar("bar-c", c);
    setBar("bar-t", t);
  }

  /* ---------- Session History ---------- */
  function renderHistory() {
    const n = state.history.length;
    el.historyCount.textContent = String(n);
    el.historyCount.classList.toggle("hidden", n === 0);
    el.clearHistory.disabled = n === 0;
    el.historyEmpty.classList.toggle("hidden", n > 0);
    el.historyList.innerHTML = "";

    state.history.forEach((entry) => {
      const card = document.createElement("article");
      card.className = "history-card";
      const pct = typeof entry.confidence === "number" ? ` · Tin cậy ${Math.round(entry.confidence * 100)}%` : "";
      card.innerHTML = `
        <img class="history-thumb" src="${entry.thumbUrl}" alt="${entry.title}" />
        <div class="history-body">
          <strong>${entry.title}</strong>
          <div class="history-meta mono">${entry.timestamp} · ${MODE_LABELS[entry.mode] || entry.mode}${pct}</div>
          <p class="history-excerpt">${entry.spokenText}</p>
          <button type="button" class="btn-folio">Mở lại trong Phòng đọc</button>
        </div>
      `;
      card.querySelector("button").addEventListener("click", () => {
        render(entry.data, false, false);
        el.playerTitle.textContent = entry.title;
        switchView("studio");
      });
      el.historyList.appendChild(card);
    });
  }

  function recordHistory(data) {
    if (!state.source || data.status !== "ok") return;
    const spokenText = (data.speech && data.speech.spoken_text) || "";
    if (!spokenText) return;
    const now = new Date();
    const timestamp = `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`;
    // Build a persistent thumbnail via canvas so revoking objectUrl won't break history cards
    let thumbUrl = state.source.previewUrl;
    if (el.preview.naturalWidth > 0) {
      try {
        const c = document.createElement("canvas");
        const scale = Math.min(1, 320 / el.preview.naturalWidth);
        c.width = Math.max(1, Math.round(el.preview.naturalWidth * scale));
        c.height = Math.max(1, Math.round(el.preview.naturalHeight * scale));
        c.getContext("2d").drawImage(el.preview, 0, 0, c.width, c.height);
        thumbUrl = c.toDataURL("image/jpeg", 0.78);
      } catch (_) {}
    }
    state.history.unshift({
      title: state.source.title,
      thumbUrl,
      mode: getMode(),
      timestamp,
      confidence: data.caption ? data.caption.confidence : null,
      spokenText,
      data,
    });
    if (state.history.length > 20) state.history.pop();
    renderHistory();
  }

  el.clearHistory.addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });

  /* ---------- API Call (Cloudflare-Proof Async Job Polling + SSE Fallback + Cancel) ---------- */
  function setActiveStageVisuals(step) {
    if (!step) return;
    if (state.activeStep !== step) {
      state.activeStep = step;
      state.stepStartMs = Date.now();
    }
    el.spokenLoading.dataset.stage = step;
    if (el.loadingVisual && STAGE_VISUALS[step]) {
      el.loadingVisual.innerHTML = STAGE_VISUALS[step];
    }
    if (el.scannerBadge && SCANNER_LABELS[step]) {
      el.scannerBadge.textContent = SCANNER_LABELS[step];
    }
    const info = STAGE_TITLES[step];
    if (info) {
      el.loadingStage.textContent = info[0];
      el.loadingSub.textContent = info[1];
    }
  }

  function hydrateLiveOcr(ocrText, spatialHint) {
    if (state.ocrHydrated) return;
    state.ocrHydrated = true;
    const clean = (ocrText || "").trim();
    el.ocr.textContent = clean || "Không phát hiện chữ trong hình minh họa này.";
    el.ocr.classList.toggle("is-empty", !clean);
    el.copyOcr.disabled = !clean;
    if (spatialHint && spatialHint.trim()) {
      el.hint.textContent = `Bố cục không gian: ${spatialHint.trim()}`;
      el.hint.classList.remove("hidden");
    }
  }

  function handleStageEvent(ev) {
    const step = ev.step;
    const st = ev.state;
    const progressMap = {
      quality: { running: 10, done: 25, rejected: 50 },
      ocr: { running: 34, done: 50 },
      vlm: { running: 58, done: 86 },
      tts: { running: 92, done: 100 },
    };
    if (st === "running") {
      setStepperState({ [step]: { state: "running", label: "0.0 s" } });
      setMilestoneState(step, "running", "0.0 s");
      setActiveStageVisuals(step);
      if (progressMap[step]?.running) setStepperProgress(progressMap[step].running);
    } else if (st === "done" || st === "rejected") {
      const dur = ev.ms !== undefined && ev.ms !== null ? formatDuration(ev.ms) : "Xong";
      setStepperState({
        [step]: {
          state: st,
          label: dur,
          title: ev.ms !== undefined && ev.ms !== null ? `${Number(ev.ms).toFixed(1)} ms` : "",
        },
      });
      setMilestoneState(step, st, dur);
      if (ev.ms !== undefined && ev.ms !== null && step in state.liveStages) {
        state.liveStages[step] = Number(ev.ms);
        updateLiveLatencyBars();
      }
      if (step === "ocr") hydrateLiveOcr(ev.ocr_text || ev.ocr_preview || "", ev.spatial_hint || "");
      if (progressMap[step]?.[st]) setStepperProgress(progressMap[step][st]);
    }
  }

  function applyJobSnapshot(snap) {
    const stages = snap.stages || {};
    ["quality", "ocr", "vlm", "tts"].forEach((k) => {
      const info = stages[k];
      if (!info) return;
      if (info.state === "done" || info.state === "rejected") {
        const dur = info.ms !== undefined && info.ms !== null ? formatDuration(info.ms) : "Xong";
        setStepperState({
          [k]: {
            state: info.state,
            label: dur,
            title: info.ms !== undefined && info.ms !== null ? `${Number(info.ms).toFixed(1)} ms` : "",
          },
        });
        setMilestoneState(k, info.state, dur);
        if (info.ms !== undefined && info.ms !== null) {
          state.liveStages[k] = Number(info.ms);
        }
      } else if (info.state === "running") {
        const stepEl = document.querySelector(`.p-step[data-step="${k}"]`);
        const curState = stepEl ? stepEl.dataset.state : "idle";
        if (curState !== "running") {
          setStepperState({ [k]: { state: "running", label: "0.0 s" } });
          setMilestoneState(k, "running", "0.0 s");
        }
      }
    });
    updateLiveLatencyBars();

    if (stages.ocr && stages.ocr.state === "done") {
      hydrateLiveOcr(snap.ocr_text || snap.ocr_preview || "", snap.spatial_hint || "");
    }

    const cur = snap.current_step;
    if (cur && snap.status === "running") {
      setActiveStageVisuals(cur);
    }

    // Smooth continuous progress rail (driven by GPU telemetry without showing raw draft text)
    let pct = 10;
    if (stages.tts?.state === "done") pct = 100;
    else if (stages.tts?.state === "running") pct = 92;
    else if (stages.vlm?.state === "done") pct = 86;
    else if (stages.vlm?.state === "running") {
      const targetWords = getMode() === "concise" ? 38 : getMode() === "detailed" ? 180 : 90;
      const wordRatio = Math.min(1, (snap.partial_words || 0) / targetWords);
      pct = 54 + wordRatio * 30;
    } else if (stages.ocr?.state === "done") pct = 50;
    else if (stages.ocr?.state === "running") pct = 34;
    else if (stages.quality?.state === "done") pct = 25;
    setStepperProgress(pct);
  }

  function sleepWithSignal(msWait, signal) {
    return new Promise((resolve, reject) => {
      if (signal && signal.aborted) {
        const err = new Error("Aborted");
        err.name = "AbortError";
        return reject(err);
      }
      const tid = setTimeout(() => {
        if (signal) signal.removeEventListener("abort", onAbort);
        resolve();
      }, msWait);
      function onAbort() {
        clearTimeout(tid);
        const err = new Error("Aborted");
        err.name = "AbortError";
        reject(err);
      }
      if (signal) signal.addEventListener("abort", onAbort, { once: true });
    });
  }

  async function runAsyncJob(fd, signal) {
    const startRes = await fetch("/api/jobs", { method: "POST", body: fd, signal });
    if (startRes.status === 404 || startRes.status === 405) return null; // fallback to SSE/classic
    if (!startRes.ok) {
      let detail = startRes.statusText;
      try { detail = (await startRes.json()).detail || detail; } catch (_) {}
      throw new Error(detail);
    }
    const created = await startRes.json();
    const jobId = created.job_id;
    state.activeJobId = jobId;

    let transientFailures = 0;
    while (true) {
      if (signal && signal.aborted) {
        const err = new Error("Aborted");
        err.name = "AbortError";
        throw err;
      }
      try {
        const pollRes = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, {
          cache: "no-store",
          signal,
        });
        if (!pollRes.ok) {
          throw new Error(`HTTP ${pollRes.status}`);
        }
        transientFailures = 0;
        const snap = await pollRes.json();
        applyJobSnapshot(snap);

        if (snap.status === "done" && snap.result) {
          setStepperProgress(100);
          return snap.result;
        }
        if (snap.status === "cancelled") {
          const err = new Error("Cancelled");
          err.name = "AbortError";
          throw err;
        }
        if (snap.status === "error") {
          throw new Error(snap.error || "Lỗi xử lý pipeline trên máy chủ.");
        }
      } catch (err) {
        if (err && err.name === "AbortError") throw err;
        transientFailures += 1;
        if (transientFailures > 4) throw err;
      }
      await sleepWithSignal(350, signal);
    }
  }

  async function runStream(fd, signal) {
    const res = await fetch("/api/describe-stream", { method: "POST", body: fd, signal });
    if (res.status === 404 || res.status === 405) return null; // trigger fallback
    if (!res.ok) {
      let detail = res.statusText;
      try { detail = (await res.json()).detail || detail; } catch (_) {}
      throw new Error(detail);
    }
    if (!res.body || !res.body.getReader) return null;

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let finalResult = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let sepIdx;
      while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, sepIdx);
        buffer = buffer.slice(sepIdx + 2);
        let evName = "message";
        const dataLines = [];
        block.split("\n").forEach((line) => {
          if (line.startsWith("event:")) evName = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
        });
        if (!dataLines.length) continue;
        const payload = JSON.parse(dataLines.join("\n"));
        if (evName === "stage") handleStageEvent(payload);
        else if (evName === "result") finalResult = payload;
        else if (evName === "error") throw new Error(payload.detail || "Lỗi xử lý pipeline.");
      }
    }
    return finalResult;
  }

  async function run(force = false, autoSpeak = true) {
    if (state.busy || !state.source) return;
    state.busy = true;
    state.activeJobId = null;
    state.abortCtrl = new AbortController();
    Speaker.stop();
    hideBanners();
    resetStepper();
    prepareForNewRun();
    setBusyUI(true);
    handleStageEvent({ step: "quality", state: "running" });

    const fd = new FormData();
    fd.append("mode", getMode());
    fd.append("speech_rate", String(getRate()));
    fd.append("lang", "vi");
    fd.append("page_context", el.pageContext.value.trim());
    fd.append("bypass_quality_gate", force ? "true" : "false");
    fd.append("file", state.source.file);

    try {
      let data = await runAsyncJob(fd, state.abortCtrl.signal);
      if (data === null) {
        data = await runStream(fd, state.abortCtrl.signal);
      }
      if (data === null) {
        const res = await fetch("/api/describe", { method: "POST", body: fd, signal: state.abortCtrl.signal });
        if (!res.ok) {
          let detail = res.statusText;
          try { detail = (await res.json()).detail || detail; } catch (_) {}
          throw new Error(detail);
        }
        data = await res.json();
      }
      state.busy = false;
      setBusyUI(false);
      render(data, autoSpeak, true);
    } catch (err) {
      state.busy = false;
      setBusyUI(false);
      resetStepper();
      if (err && err.name === "AbortError") {
        setStatus("Đã hủy phân tích. Bạn có thể đổi ảnh hoặc chạy lại bất kỳ lúc nào.", "info");
      } else {
        setStatus(`Lỗi: ${err.message}. Hãy kiểm tra server còn hoạt động không.`, "err");
      }
    } finally {
      state.abortCtrl = null;
      state.activeJobId = null;
    }
  }

  function renderResultMeta(d, spokenText) {
    const pills = [];
    const words = countWords(spokenText);
    if (words > 0) {
      pills.push(`<span class="meta-pill">${words} từ</span>`);
      const estSec = Math.max(5, Math.round((words / 2.6) / getRate()));
      pills.push(`<span class="meta-pill">~${estSec}s đọc</span>`);
    }
    pills.push(`<span class="meta-pill">${MODE_LABELS[getMode()] || getMode()}</span>`);
    if (d.caption && typeof d.caption.confidence === "number") {
      const pct = Math.round(d.caption.confidence * 100);
      const cls = d.caption.is_uncertain ? "meta-pill meta-pill-warn" : "meta-pill meta-pill-ok";
      pills.push(`<span class="${cls}">Tin cậy ${pct}%</span>`);
    }
    el.resultMeta.innerHTML = pills.join("");
  }

  function renderEntityChips(text) {
    if (!el.entityChips) return;
    el.entityChips.innerHTML = "";
    const src = (text || "").trim();
    if (!src) {
      el.entityChips.classList.add("hidden");
      return;
    }
    const items = [];
    const seen = new Set();
    const push = (label, isYear) => {
      const key = label.toLowerCase();
      if (!label || seen.has(key) || items.length >= 6) return;
      seen.add(key);
      items.push({ label, isYear });
    };

    // 1. Historical eras & years (e.g. năm 40, 1077, thế kỉ X)
    const yearMatches = src.match(/(?:năm\s+\d{2,4}(?:\s*(?:TCN|SCN|sau Công nguyên|trước Công nguyên))?|thế\s+k[ỉỷ]\s+[IVX\d]+|\b1[0-9]{3}\b|\b20[0-2][0-9]\b)/gi) || [];
    yearMatches.slice(0, 3).forEach((m) => push(m.trim(), true));

    // 2. Vietnamese multi-word capitalized historical names & places (full Unicode boundary aware)
    const stopStarts = /^(Hình|Bản|Khu|Các|Đây|Phía|Trên|Một|Trong|Người|Bối|Ánh|Trang|Màu|Ở|Khi|Với|Những|Sau|Trước|Nhấn|Từ|Còn|Và)(?:\s|$)/;
    const properRe = /(?<![.!?]\s)(?<![\p{L}\p{N}])(\p{Lu}\p{Ll}+(?:\s+\p{Lu}\p{Ll}+){1,3})(?![\p{L}\p{N}])/gu;
    let m;
    while ((m = properRe.exec(src)) !== null && items.length < 6) {
      const cand = m[1].trim();
      if (cand.length >= 5 && !stopStarts.test(cand)) push(cand, false);
    }

    if (!items.length) {
      el.entityChips.classList.add("hidden");
      return;
    }
    items.forEach(({ label, isYear }) => {
      const span = document.createElement("span");
      span.className = isYear ? "entity-chip entity-chip-year mono" : "entity-chip";
      span.textContent = label;
      el.entityChips.appendChild(span);
    });
    el.entityChips.classList.remove("hidden");
  }

  function markNeedsReanalyze() {
    state.resultReadyForCurrent = false;
    if (state.lastResult && state.source && !state.busy) {
      const modeName = MODE_LABELS[getMode()] || getMode();
      el.readLabel.textContent = `Phân tích lại (${modeName})`;
      el.read.classList.add("is-reanalyze");
    }
  }

  function render(d, autoSpeak = false, saveToHistory = true) {
    state.lastResult = d;
    state.resultReadyForCurrent = true;
    el.readLabel.textContent = "Phân tích & Đọc mô tả";
    el.read.classList.remove("is-reanalyze");
    const lat = d.latency || {};
    renderLatency(lat);

    const spokenText = (d.speech && d.speech.spoken_text) || "";
    renderSpokenSentences(spokenText, saveToHistory);
    renderEntityChips(spokenText);
    renderResultMeta(d, spokenText);

    const ocrText = d.ocr && d.ocr.ocr_text ? d.ocr.ocr_text : "";
    el.ocr.textContent = ocrText || "Không phát hiện chữ trong hình minh họa này.";
    el.ocr.classList.toggle("is-empty", !ocrText);
    el.copyOcr.disabled = !ocrText;
    if (d.ocr && d.ocr.spatial_hint) {
      el.hint.textContent = `Bố cục không gian: ${d.ocr.spatial_hint}`;
      el.hint.classList.remove("hidden");
    } else {
      el.hint.textContent = "";
      el.hint.classList.add("hidden");
    }

    if (d.status === "quality_rejected") {
      setStepperState({
        quality: { state: "rejected", label: formatDuration(lat.quality_ms) },
        ocr: { state: "idle", label: "Bỏ qua" },
        vlm: { state: "idle", label: "Bỏ qua" },
        tts: { state: "done", label: formatDuration(lat.tts_ms) },
      });
      setStepperProgress(100);
      el.rejectedText.textContent = (d.quality && d.quality.guidance_text) || "Ảnh chưa đạt chất lượng.";
      el.rejected.classList.remove("hidden");
      setStatus("Ảnh chưa đạt chuẩn chất lượng. Bạn có thể đổi ảnh hoặc chọn “Vẫn tiếp tục”.", "err");
    } else {
      setStepperState({
        quality: { state: "done", label: formatDuration(lat.quality_ms), title: `${Number(lat.quality_ms || 0).toFixed(1)} ms` },
        ocr: { state: "done", label: formatDuration(lat.ocr_ms), title: `${Number(lat.ocr_ms || 0).toFixed(1)} ms` },
        vlm: { state: "done", label: formatDuration(lat.caption_ms), title: `${Number(lat.caption_ms || 0).toFixed(1)} ms` },
        tts: { state: "done", label: formatDuration(lat.tts_ms), title: `${Number(lat.tts_ms || 0).toFixed(1)} ms` },
      });
      setStepperProgress(100);
      if (d.caption && d.caption.is_uncertain) el.uncertain.classList.remove("hidden");
      setStatus(
        autoSpeak
          ? `Hoàn tất trong ${formatDuration(lat.total_e2e_ms)}. Đang phát giọng đọc…`
          : `Hoàn tất trong ${formatDuration(lat.total_e2e_ms)}. Nhấn nút Phát hoặc phím P để nghe.`,
        "ok"
      );
      if (saveToHistory) recordHistory(d);
    }

    Speaker.load(d);
    if (autoSpeak) Speaker.start();
  }

  /* ---------- Controls ---------- */
  el.read.addEventListener("click", () => {
    if (state.resultReadyForCurrent && state.lastResult) {
      Speaker.start();
      setStatus("Đang phát mô tả…", "ok");
    } else {
      run(false, true);
    }
  });

  el.force.addEventListener("click", () => run(true, true));
  el.cancelBtn.addEventListener("click", () => {
    if (state.activeJobId) {
      fetch(`/api/jobs/${encodeURIComponent(state.activeJobId)}/cancel`, { method: "POST" }).catch(() => {});
    }
    if (state.abortCtrl) state.abortCtrl.abort();
  });
  el.engineBadge.addEventListener("click", () => switchView("pipeline"));
  el.play.addEventListener("click", () => Speaker.toggle());
  el.replay.addEventListener("click", () => Speaker.start());
  el.stop.addEventListener("click", () => {
    Speaker.stop();
    setStatus("Đã dừng giọng đọc.", "info");
  });
  el.audioSeek.addEventListener("input", () => {
    Speaker.seekToPercent(parseFloat(el.audioSeek.value) || 0);
  });

  el.downloadAudio.addEventListener("click", () => {
    if (!state.audioBase64) return;
    const title = state.source ? state.source.title : "mo-ta-lich-su";
    const a = document.createElement("a");
    a.href = `data:${state.audioMime || "audio/mpeg"};base64,${state.audioBase64}`;
    a.download = `${title.toLowerCase().replace(/[^a-z0-9]+/gi, "-")}.mp3`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  });

  document.querySelectorAll(".ctx-chip[data-preset]").forEach((chip) => {
    chip.addEventListener("click", () => {
      el.pageContext.value = chip.dataset.preset || "";
      markNeedsReanalyze();
      updateContextDot();
      el.pageContext.focus();
    });
  });

  if (el.contextClear) {
    el.contextClear.addEventListener("click", () => {
      el.pageContext.value = "";
      markNeedsReanalyze();
      updateContextDot();
    });
  }

  el.copyOcr.addEventListener("click", async () => {
    if (el.ocr.classList.contains("is-empty")) return;
    const text = el.ocr.textContent.trim();
    if (!text) return;
    let ok = false;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      try { await navigator.clipboard.writeText(text); ok = true; } catch (_) {}
    }
    if (state.copyOcrTimer) clearTimeout(state.copyOcrTimer);
    el.copyOcr.textContent = ok ? "Đã chép" : "Lỗi";
    state.copyOcrTimer = setTimeout(() => { el.copyOcr.textContent = "Chép OCR"; }, 1600);
  });

  el.contextToggle.addEventListener("click", () => {
    const expanded = el.contextToggle.getAttribute("aria-expanded") === "true";
    el.contextToggle.setAttribute("aria-expanded", String(!expanded));
    el.contextPanel.classList.toggle("hidden", expanded);
    if (!expanded) el.pageContext.focus();
  });

  el.pageContext.addEventListener("input", () => {
    markNeedsReanalyze();
    updateContextDot();
  });

  document.querySelectorAll('input[name="mode"]').forEach((r) =>
    r.addEventListener("change", () => {
      markNeedsReanalyze();
    })
  );

  /* ---------- Full-Screen Archival Lightbox ---------- */
  function openLightbox() {
    if (!state.source || !el.lightbox || el.lightbox.open) return;
    el.lightboxTitle.textContent = state.source.title || "Tư liệu lịch sử";
    el.lightboxDims.textContent = el.fileDims.textContent || "";
    el.lightboxImg.src = state.source.previewUrl;
    el.lightboxCanvas.classList.remove("is-zoomed");
    el.lightboxZoom.setAttribute("aria-pressed", "false");
    el.lightboxZoom.textContent = "Phóng to 1.8×";
    if (el.lightbox.showModal) el.lightbox.showModal();
    else el.lightbox.setAttribute("open", "");
  }

  function closeLightbox() {
    if (!el.lightbox || !el.lightbox.open) return;
    if (el.lightbox.close) el.lightbox.close();
    else el.lightbox.removeAttribute("open");
  }

  if (el.expandBtn) el.expandBtn.addEventListener("click", openLightbox);
  if (el.preview) el.preview.addEventListener("click", () => { if (!state.busy) openLightbox(); });
  if (el.lightboxClose) el.lightboxClose.addEventListener("click", closeLightbox);
  if (el.lightboxZoom) {
    el.lightboxZoom.addEventListener("click", () => {
      const z = el.lightboxCanvas.classList.toggle("is-zoomed");
      el.lightboxZoom.setAttribute("aria-pressed", String(z));
      el.lightboxZoom.textContent = z ? "Thu gọn 1.0×" : "Phóng to 1.8×";
    });
  }
  if (el.lightbox) {
    el.lightbox.addEventListener("click", (e) => {
      if (e.target === el.lightbox) closeLightbox();
    });
  }

  el.rate.addEventListener("input", syncRateUI);
  el.rate.addEventListener("change", () => {
    if (Speaker.state === "playing") Speaker.start();
  });

  el.rateVal.addEventListener("click", () => {
    const cur = getRate();
    const nextIdx = (SPEED_PRESETS.findIndex((p) => Math.abs(p - cur) < 0.05) + 1) % SPEED_PRESETS.length;
    el.rate.value = String(SPEED_PRESETS[nextIdx]);
    syncRateUI();
    if (Speaker.state === "playing") Speaker.start();
  });

  el.fontDec.addEventListener("click", () => applyFontScale(fontIdx - 1));
  el.fontInc.addEventListener("click", () => applyFontScale(fontIdx + 1));

  el.copy.addEventListener("click", async () => {
    const text = state.sentences.join(" ").trim();
    if (!text) return;
    let ok = false;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      try { await navigator.clipboard.writeText(text); ok = true; } catch (_) {}
    }
    if (!ok) {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try { ok = document.execCommand("copy"); } catch (_) {}
      document.body.removeChild(ta);
    }
    if (state.copyTimer) clearTimeout(state.copyTimer);
    el.copyLabel.textContent = ok ? "Đã chép" : "Lỗi";
    state.copyTimer = setTimeout(() => { el.copyLabel.textContent = "Sao chép"; }, 1800);
  });

  el.download.addEventListener("click", () => {
    const text = state.sentences.join(" ").trim();
    if (!text) return;
    const title = state.source ? state.source.title : "mo-ta-lich-su";
    const ocrText = el.ocr.classList.contains("is-empty") ? "" : el.ocr.textContent;
    const body = `${title}\n${"=".repeat(40)}\n\n${text}${ocrText ? `\n\nOCR:\n${ocrText}` : ""}\n`;
    const blob = new Blob([body], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${title.toLowerCase().replace(/[^a-z0-9]+/gi, "-")}.txt`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  });

  /* ---------- High-Contrast & Shortcuts Dialog ---------- */
  function toggleContrast() {
    const on = document.body.classList.toggle("hc");
    el.contrast.setAttribute("aria-pressed", String(on));
    try { localStorage.setItem("hc", on ? "1" : "0"); } catch (_) {}
  }

  el.contrast.addEventListener("click", toggleContrast);
  try {
    if (localStorage.getItem("hc") === "1") toggleContrast();
    const savedScale = parseInt(localStorage.getItem("tp_read_scale_idx"), 10);
    if (!Number.isNaN(savedScale)) fontIdx = savedScale;
  } catch (_) {}
  applyFontScale(fontIdx);
  syncRateUI();

  function openHelp() {
    if (el.help.open) return;
    state.lastFocus = document.activeElement;
    if (el.help.showModal) el.help.showModal();
    else el.help.setAttribute("open", "");
  }

  function closeHelp() {
    if (!el.help.open) return;
    if (el.help.close) el.help.close();
    else el.help.removeAttribute("open");
    if (state.lastFocus && typeof state.lastFocus.focus === "function") state.lastFocus.focus();
  }

  el.helpBtn.addEventListener("click", openHelp);
  el.helpClose.addEventListener("click", closeHelp);
  el.help.addEventListener("close", () => {
    if (state.lastFocus && typeof state.lastFocus.focus === "function") state.lastFocus.focus();
  });
  el.help.addEventListener("click", (e) => {
    if (e.target === el.help) closeHelp();
  });

  document.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.altKey || e.metaKey) return;
    const t = e.target;
    const typing =
      t &&
      (t.tagName === "TEXTAREA" ||
        (t.tagName === "INPUT" && (t.type === "text" || t.type === "password" || t.type === "search")));
    if (typing || el.help.open) return;

    const k = e.key.toLowerCase();
    const act = {
      u: () => el.file.click(),
      d: () => !el.read.disabled && el.read.click(),
      p: () => !el.play.disabled && Speaker.toggle(),
      s: () => !el.stop.disabled && (Speaker.stop(), setStatus("Đã dừng giọng đọc.", "info")),
      r: () => !el.replay.disabled && Speaker.start(),
      c: toggleContrast,
      "?": openHelp,
      "1": () => pickMode("concise"),
      "2": () => pickMode("medium"),
      "3": () => pickMode("detailed"),
    }[k];
    if (act) {
      e.preventDefault();
      act();
    }
  });

  function pickMode(v) {
    const r = document.querySelector(`input[name="mode"][value="${v}"]`);
    if (r && !r.checked) {
      r.checked = true;
      r.dispatchEvent(new Event("change", { bubbles: true }));
    }
  }

  /* ---------- Bootstrap: Health + Curated Samples ---------- */
  fetch("/api/health")
    .then((r) => {
      if (!r.ok) throw new Error("Health check failed");
      return r.json();
    })
    .then((h) => {
      const mode = h.plugin_mode || "mock";
      const adapterShort = h.adapter_name
        ? (h.adapter_name.startsWith("e2_") ? "E2-3B" : h.adapter_name.startsWith("e3_") ? "E3-2B" : h.adapter_name)
        : "";
      const baseLabel = ENGINE_LABELS[mode] || `Chế độ: ${mode}`;
      const label = adapterShort ? `${baseLabel} · ${adapterShort}` : baseLabel;
      el.engineBadge.dataset.mode = mode;
      el.engineLabel.textContent = label;
      el.pipelineModePill.dataset.mode = mode;
      el.pipelineModePill.textContent = label;

      if (h.active_plugins) {
        const p = h.active_plugins;
        $("pm-quality").textContent = p.quality_gate || "mock";
        $("pm-ocr").textContent = p.ocr_safety || "mock";
        $("pm-vlm").textContent = p.caption_vlm || "mock";
        $("pm-tts").textContent = p.tts || "mock";
        el.engineBadge.title = Object.entries(p).map(([k, v]) => `${k}: ${v}`).join(" | ");
      }
    })
    .catch(() => {
      el.engineBadge.dataset.mode = "error";
      el.engineLabel.textContent = "Mất kết nối API";
      el.pipelineModePill.dataset.mode = "error";
      el.pipelineModePill.textContent = "Mất kết nối API";
      setStatus("Không kết nối được server backend.", "err");
    });

  fetch("/api/samples")
    .then((r) => (r.ok ? r.json() : { samples: [] }))
    .then((data) => {
      const samples = Array.isArray(data.samples) ? data.samples : [];
      state.samples = samples;
      if (!samples.length) return;
      el.samplesCount.textContent = `${samples.length} tư liệu`;
      el.samplesGrid.innerHTML = "";
      samples.forEach((s) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-card";
        btn.dataset.sampleId = s.id;
        btn.setAttribute("role", "listitem");
        btn.innerHTML = `
          <img class="sample-thumb" src="${s.image_url}" alt="${s.title}" loading="lazy" />
          <div class="sample-meta">
            <strong>${s.title}</strong>
            <span>${s.subtitle}</span>
          </div>
        `;
        btn.addEventListener("click", () => selectCuratedSample(s));
        el.samplesGrid.appendChild(btn);
      });
      el.samplesSection.classList.remove("hidden");
    })
    .catch(() => {});

  window.addEventListener("beforeunload", () => Speaker.stop());
})();
