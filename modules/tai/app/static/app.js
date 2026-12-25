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
    scanLine: $("scan-line"),
    fileName: $("file-name"),
    fileDims: $("file-dims"),
    stageTools: $("stage-tools"),
    zoomBtn: $("zoom-btn"),
    zoomLabel: $("zoom-label"),
    changeFile: $("change-file-btn"),
    clearFile: $("clear-file-btn"),
    samplesSection: $("samples-section"),
    samplesGrid: $("samples-grid"),
    samplesCount: $("samples-count"),
    contextToggle: $("context-toggle"),
    contextPanel: $("context-panel"),
    contextDot: $("context-dot"),
    pageContext: $("page-context"),
    read: $("read-btn"),
    readIcon: $("read-btn-icon"),
    readLabel: $("read-btn-label"),

    // Right Folio
    status: $("status"),
    statusIcon: $("status-icon"),
    statusText: $("status-text"),
    uncertain: $("uncertain"),
    rejected: $("rejected"),
    rejectedText: $("rejected-text"),
    force: $("force-btn"),
    spokenEmpty: $("spoken-empty"),
    spoken: $("spoken"),
    spokenTip: $("spoken-tip"),
    resultMeta: $("result-meta"),
    ocr: $("ocr"),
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
    audioEngineLabel: $("audio-engine-label"),
    progressFill: $("audio-progress-fill"),
    progressText: $("audio-progress-text"),
    rate: $("rate"),
    rateVal: $("rate-val"),
  };

  const state = {
    source: null,          // { file, title, previewUrl, sampleId? }
    busy: false,
    objectUrl: null,
    lastResult: null,
    resultReadyForCurrent: false,
    samples: [],
    history: [],           // session reading archive
    sentences: [],
    zoomed: false,
    copyTimer: null,
    lastFocus: null,
  };

  /* ---------- Utilities ---------- */
  function setStatus(msg, kind = "info") {
    el.status.className = `status status-${kind}`;
    el.statusIcon.innerHTML = ICONS[kind] || ICONS.info;
    el.statusText.textContent = msg;
  }

  const getMode = () => (document.querySelector('input[name="mode"]:checked') || {}).value || "medium";
  const getRate = () => parseFloat(el.rate.value) || 1;
  const ms = (v) => `${Number(v ?? 0).toFixed(1)} ms`;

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
    el.read.disabled = isBusy || !state.source;
    el.scanLine.classList.toggle("hidden", !isBusy);
  }

  function hideBanners() {
    el.uncertain.classList.add("hidden");
    el.rejected.classList.add("hidden");
  }

  function setStepperState(states) {
    const map = { quality: "st-q", ocr: "st-o", vlm: "st-c", tts: "st-t" };
    Object.entries(states).forEach(([key, cfg]) => {
      const node = document.querySelector(`.p-step[data-step="${key}"]`);
      if (node && cfg.state) node.dataset.state = cfg.state;
      if (map[key] && cfg.label !== undefined) $(map[key]).textContent = cfg.label;
    });
  }

  function resetStepper() {
    setStepperState({
      quality: { state: "idle", label: "Chờ" },
      ocr: { state: "idle", label: "Chờ" },
      vlm: { state: "idle", label: "Chờ" },
      tts: { state: "idle", label: "Chờ" },
    });
  }

  function highlightSentence(activeIdx) {
    el.spoken.querySelectorAll(".spoken-sentence").forEach((span) => {
      span.classList.toggle("is-active", Number(span.dataset.idx) === activeIdx);
    });
  }

  function renderSpokenSentences(text) {
    state.sentences = splitSentences(text);
    el.spoken.innerHTML = "";
    state.sentences.forEach((sentence, i) => {
      const span = document.createElement("span");
      span.className = "spoken-sentence";
      span.dataset.idx = String(i);
      span.textContent = sentence + (i < state.sentences.length - 1 ? " " : "");
      span.title = "Nhấn để đọc từ câu này";
      span.addEventListener("click", () => Speaker.startFrom(i));
      el.spoken.appendChild(span);
    });
    const hasText = state.sentences.length > 0;
    el.spokenEmpty.classList.toggle("hidden", hasText);
    el.spoken.classList.toggle("hidden", !hasText);
    el.spokenTip.classList.toggle("hidden", !hasText);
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
    el.contextDot.classList.toggle("hidden", !el.pageContext.value.trim());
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

    function setProgress(pct, label) {
      el.progressFill.style.width = `${Math.max(0, Math.min(100, pct)).toFixed(1)}%`;
      el.progressText.textContent = label;
    }

    function setState(s) {
      state_ = s;
      el.deck.dataset.state = s;
      const isPlaying = s === "playing";
      const isPaused = s === "paused";
      el.play.innerHTML = isPlaying ? ICONS.pause : ICONS.play;
      el.play.setAttribute("aria-label", isPlaying ? "Tạm dừng giọng đọc" : isPaused ? "Tiếp tục giọng đọc" : "Phát giọng đọc");
      el.audioStateLabel.textContent = isPlaying
        ? "Đang phát"
        : isPaused
          ? "Tạm dừng"
          : engine && text
            ? "Sẵn sàng"
            : "Chưa có âm thanh";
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
      else el.audioEngineLabel.textContent = "Chưa nạp âm thanh";
    }

    function speakNext(myToken, retryCount = 0) {
      if (myToken !== token) return;
      if (idx >= chunks.length) {
        setProgress(100, `${chunks.length}/${chunks.length}`);
        setState("idle");
        return;
      }
      highlightSentence(idx);
      setProgress(((idx + 0.25) / Math.max(1, chunks.length)) * 100, `${idx + 1}/${chunks.length}`);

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
      if (engine === "speech") setProgress(0, `0/${chunks.length || state.sentences.length}`);
      else if (engine === "audio" && audio) setProgress(0, `0:00`);
    }

    function reset() {
      stopAll();
      engine = null;
      audio = null;
      text = "";
      chunks = [];
      el.play.disabled = true;
      el.replay.disabled = true;
      el.stop.disabled = true;
      setProgress(0, "0/0");
      updateEngineLabel();
      setState("idle");
    }

    function load(result) {
      stopAll();
      text = (result.speech && result.speech.spoken_text) || "";
      chunks = splitSentences(text);
      const b64 = result.speech && result.speech.audio_base64;
      const mime = result.audio_mime_type || "audio/mpeg";
      const realTts = b64 && mime === "audio/mpeg";

      if (realTts) {
        engine = "audio";
        audio = new Audio(`data:${mime};base64,${b64}`);
        audio.ontimeupdate = () => {
          if (!audio.duration) return;
          setProgress((audio.currentTime / audio.duration) * 100, formatTime(audio.currentTime));
        };
        audio.onended = () => {
          setProgress(100, formatTime(audio.duration || 0));
          setState("idle");
        };
        setProgress(0, "0:00");
      } else if (synth && text) {
        engine = "speech";
        audio = null;
        setProgress(0, `0/${chunks.length}`);
      } else {
        engine = null;
        audio = null;
        setProgress(0, "0/0");
      }

      const ok = !!engine && !!text;
      el.play.disabled = !ok;
      el.replay.disabled = !ok;
      updateEngineLabel();
      setState("idle");
    }

    function startFrom(sentenceIdx = 0) {
      if (!engine || !text) return;
      stopAll();
      if (engine === "audio") {
        audio.playbackRate = getRate();
        if (audio.duration && state.sentences.length > 0 && sentenceIdx > 0) {
          audio.currentTime = (sentenceIdx / state.sentences.length) * audio.duration;
        }
        audio
          .play()
          .then(() => setState("playing"))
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
    el.copy.disabled = true;
    el.download.disabled = true;
    el.resultMeta.innerHTML = "";
    el.spoken.innerHTML = "";
    el.spoken.classList.add("hidden");
    el.spokenTip.classList.add("hidden");
    el.spokenEmpty.classList.remove("hidden");
    el.ocr.textContent = "Chưa có dữ liệu nhận diện chữ.";
    el.ocr.classList.add("is-empty");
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

    $("l-q").textContent = ms(q);
    $("l-o").textContent = ms(o);
    $("l-c").textContent = ms(c);
    $("l-t").textContent = ms(t);
    $("l-all").textContent = ms(all);

    // Sync to Pipeline Inspector tab too
    $("pm-lat-q").textContent = ms(q);
    $("pm-lat-o").textContent = ms(o);
    $("pm-lat-c").textContent = ms(c);
    $("pm-lat-t").textContent = ms(t);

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

  /* ---------- API Call ---------- */
  async function run(force = false, autoSpeak = true) {
    if (state.busy || !state.source) return;
    state.busy = true;
    setBusyUI(true);
    Speaker.stop();
    hideBanners();
    setStepperState({
      quality: { state: "running", label: "Đang chạy…" },
      ocr: { state: "running", label: "Đang chạy…" },
      vlm: { state: "running", label: "Đang chạy…" },
      tts: { state: "running", label: "Đang chạy…" },
    });
    setStatus("Đang kiểm định chất lượng, nhận diện chữ OCR và tạo mô tả tiếng Việt…", "busy");

    const fd = new FormData();
    fd.append("mode", getMode());
    fd.append("speech_rate", String(getRate()));
    fd.append("lang", "vi");
    fd.append("page_context", el.pageContext.value.trim());
    fd.append("bypass_quality_gate", force ? "true" : "false");
    fd.append("file", state.source.file);

    try {
      const res = await fetch("/api/describe", { method: "POST", body: fd });
      if (!res.ok) {
        let detail = res.statusText;
        try { detail = (await res.json()).detail || detail; } catch (_) {}
        throw new Error(detail);
      }
      render(await res.json(), autoSpeak, true);
    } catch (err) {
      resetStepper();
      setStatus(`Lỗi: ${err.message}. Hãy kiểm tra server còn hoạt động không.`, "err");
    } finally {
      state.busy = false;
      setBusyUI(false);
    }
  }

  function renderResultMeta(d, spokenText) {
    const pills = [];
    const words = countWords(spokenText);
    if (words > 0) pills.push(`<span class="meta-pill">${words} từ</span>`);
    pills.push(`<span class="meta-pill">${MODE_LABELS[getMode()] || getMode()}</span>`);
    if (d.caption && typeof d.caption.confidence === "number") {
      const pct = Math.round(d.caption.confidence * 100);
      const cls = d.caption.is_uncertain ? "meta-pill meta-pill-warn" : "meta-pill meta-pill-ok";
      pills.push(`<span class="${cls}">Tin cậy ${pct}%</span>`);
    }
    el.resultMeta.innerHTML = pills.join("");
  }

  function render(d, autoSpeak = false, saveToHistory = true) {
    state.lastResult = d;
    state.resultReadyForCurrent = true;
    const lat = d.latency || {};
    renderLatency(lat);

    const spokenText = (d.speech && d.speech.spoken_text) || "";
    renderSpokenSentences(spokenText);
    renderResultMeta(d, spokenText);

    const ocrText = d.ocr && d.ocr.ocr_text ? d.ocr.ocr_text : "";
    el.ocr.textContent = ocrText || "Không phát hiện chữ trong hình minh họa này.";
    el.ocr.classList.toggle("is-empty", !ocrText);
    if (d.ocr && d.ocr.spatial_hint) {
      el.hint.textContent = `Bố cục không gian: ${d.ocr.spatial_hint}`;
      el.hint.classList.remove("hidden");
    } else {
      el.hint.textContent = "";
      el.hint.classList.add("hidden");
    }

    if (d.status === "quality_rejected") {
      setStepperState({
        quality: { state: "rejected", label: ms(lat.quality_ms) },
        ocr: { state: "idle", label: "Bỏ qua" },
        vlm: { state: "idle", label: "Bỏ qua" },
        tts: { state: "done", label: ms(lat.tts_ms) },
      });
      el.rejectedText.textContent = (d.quality && d.quality.guidance_text) || "Ảnh chưa đạt chất lượng.";
      el.rejected.classList.remove("hidden");
      setStatus("Ảnh chưa đạt chuẩn chất lượng. Bạn có thể đổi ảnh hoặc chọn “Vẫn tiếp tục”.", "err");
    } else {
      setStepperState({
        quality: { state: "done", label: ms(lat.quality_ms) },
        ocr: { state: "done", label: ms(lat.ocr_ms) },
        vlm: { state: "done", label: ms(lat.caption_ms) },
        tts: { state: "done", label: ms(lat.tts_ms) },
      });
      if (d.caption && d.caption.is_uncertain) el.uncertain.classList.remove("hidden");
      setStatus(
        autoSpeak
          ? `Hoàn tất trong ${ms(lat.total_e2e_ms)}. Đang phát giọng đọc…`
          : `Hoàn tất trong ${ms(lat.total_e2e_ms)}. Nhấn nút Phát hoặc phím P để nghe.`,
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
  el.play.addEventListener("click", () => Speaker.toggle());
  el.replay.addEventListener("click", () => Speaker.start());
  el.stop.addEventListener("click", () => {
    Speaker.stop();
    setStatus("Đã dừng giọng đọc.", "info");
  });

  el.contextToggle.addEventListener("click", () => {
    const expanded = el.contextToggle.getAttribute("aria-expanded") === "true";
    el.contextToggle.setAttribute("aria-expanded", String(!expanded));
    el.contextPanel.classList.toggle("hidden", expanded);
    if (!expanded) el.pageContext.focus();
  });

  el.pageContext.addEventListener("input", () => {
    state.resultReadyForCurrent = false;
    updateContextDot();
  });

  document.querySelectorAll('input[name="mode"]').forEach((r) =>
    r.addEventListener("change", () => {
      state.resultReadyForCurrent = false;
      if (state.lastResult && state.source) run(false, false);
    })
  );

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
      const label = ENGINE_LABELS[mode] || `Chế độ: ${mode}`;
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
