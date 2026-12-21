(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const el = {
    dz: $("dropzone"), dzEmpty: $("dz-empty"), preview: $("preview"), file: $("file-input"),
    status: $("status"), read: $("read-btn"),
    rate: $("rate"), rateVal: $("rate-val"),
    play: $("play-btn"), replay: $("replay-btn"),
    spoken: $("spoken"), ocr: $("ocr"), hint: $("hint"),
    uncertain: $("uncertain"), rejected: $("rejected"), rejectedText: $("rejected-text"), force: $("force-btn"),
    contrast: $("contrast-btn"), helpBtn: $("help-btn"), help: $("help-dialog"), helpClose: $("help-close"),
  };

  const state = { source: null, busy: false, objectUrl: null, lastResult: null, resultReadyForCurrent: false };

  /* ---------- tiện ích ---------- */
  function setStatus(msg, kind = "info") {
    el.status.textContent = msg;
    el.status.className = `status status-${kind}`;
  }
  const getMode = () => (document.querySelector('input[name="mode"]:checked') || {}).value || "medium";
  const getRate = () => parseFloat(el.rate.value) || 1;
  const ms = (v) => `${Number(v ?? 0).toFixed(1)} ms`;

  /* ---------- Giọng đọc (hợp nhất <audio> và Web Speech) ---------- */
  const Speaker = (() => {
    let engine = null;         // "audio" | "speech"
    let audio = null;
    let chunks = [], idx = 0, state_ = "idle", text = "";
    let activeUtterance = null;
    let startTimer = null;
    let keepAliveTimer = null;
    const synth = "speechSynthesis" in window ? window.speechSynthesis : null;
    let viVoice = null;

    function pickVoice() {
      if (!synth) return;
      const vs = synth.getVoices();
      // Prefer local/non-network Vietnamese voice if available, otherwise any vi voice
      viVoice = vs.find((v) => /^vi/i.test(v.lang) && v.localService)
        || vs.find((v) => /^vi/i.test(v.lang))
        || null;
    }
    if (synth) { pickVoice(); synth.addEventListener?.("voiceschanged", pickVoice); }

    function splitText(t) {
      const parts = t.match(/[^.!?。\n]+[.!?。]?/g) || [t];
      const out = [];
      parts.forEach((p) => {
        p = p.trim();
        while (p.length > 160) {
          let cut = p.lastIndexOf(",", 160); if (cut < 50) cut = p.lastIndexOf(" ", 160);
          if (cut < 1) cut = 160;
          out.push(p.slice(0, cut + 1).trim()); p = p.slice(cut + 1).trim();
        }
        if (p) out.push(p);
      });
      return out;
    }

    function clearTimers() {
      if (startTimer) { clearTimeout(startTimer); startTimer = null; }
      if (keepAliveTimer) { clearInterval(keepAliveTimer); keepAliveTimer = null; }
    }

    function setState(s) {
      state_ = s;
      el.play.textContent = s === "playing" ? "⏸ Tạm dừng" : s === "paused" ? "▶ Tiếp tục" : "▶ Phát";
      if (s !== "playing" && keepAliveTimer) {
        clearInterval(keepAliveTimer);
        keepAliveTimer = null;
      }
    }

    function speakNext(myToken, retryCount = 0) {
      if (myToken !== token) return;
      if (idx >= chunks.length) { activeUtterance = null; setState("idle"); return; }
      const u = new SpeechSynthesisUtterance(chunks[idx]);
      u.lang = "vi-VN";
      if (viVoice && retryCount === 0) u.voice = viVoice;
      u.rate = getRate();
      activeUtterance = u;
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
          setStatus("Nhấn nút “▶ Phát” để nghe giọng đọc.", "info");
          return;
        }
        // Retry once with default voice after brief pause (fixes transient Chrome/Edge online voice hiccups)
        if (retryCount < 1) {
          startTimer = setTimeout(() => speakNext(myToken, retryCount + 1), 150);
          return;
        }
        setState("idle");
        setStatus("Giọng đọc bị gián đoạn. Nhấn “▶ Phát” hoặc “↺ Đọc lại” để thử lại.", "info");
      };
      synth.speak(u);
    }

    let token = 0;
    function stopAll() {
      token += 1;
      clearTimers();
      activeUtterance = null;
      if (audio) { audio.pause(); audio.currentTime = 0; }
      if (synth) synth.cancel();
      setState("idle");
    }

    function load(result) {
      stopAll();
      text = (result.speech && result.speech.spoken_text) || "";
      const b64 = result.speech && result.speech.audio_base64;
      const mime = result.audio_mime_type || "audio/mpeg";
      const realTts = b64 && mime === "audio/mpeg";   // Edge-TTS thật
      if (realTts) {
        engine = "audio";
        audio = new Audio(`data:${mime};base64,${b64}`);
        audio.onended = () => setState("idle");
      } else if (synth && text) {
        engine = "speech"; audio = null;
      } else {
        engine = null;
      }
      const ok = !!engine && !!text;
      el.play.disabled = el.replay.disabled = !ok;
      setState("idle");
    }

    function start() {
      if (!engine) return;
      stopAll();
      if (engine === "audio") {
        audio.playbackRate = getRate();
        audio.play().then(() => setState("playing")).catch(() => setStatus("Nhấn nút “▶ Phát” để nghe.", "info"));
      } else {
        chunks = splitText(text); idx = 0; token += 1;
        const myToken = token;
        setState("playing");
        // Small delay after synth.cancel() avoids Chromium immediate synthesis-failed race
        startTimer = setTimeout(() => {
          speakNext(myToken, 0);
          // Prevent Chrome/Edge 15-second long-utterance stall
          keepAliveTimer = setInterval(() => {
            if (state_ === "playing" && synth.speaking && !synth.paused) {
              synth.resume();
            }
          }, 8000);
        }, 80);
      }
    }
    function toggle() {
      if (!engine) return;
      if (state_ === "idle") return start();
      if (state_ === "playing") {
        engine === "audio" ? audio.pause() : synth.pause(); setState("paused");
      } else {
        engine === "audio" ? audio.play() : synth.resume(); setState("playing");
      }
    }
    return { load, start, toggle, stop: stopAll, get state() { return state_; } };
  })();

  /* ---------- Chọn nguồn ảnh ---------- */
  function showPreview(url) {
    el.preview.src = url;
    el.preview.classList.remove("hidden");
    el.dzEmpty.classList.add("hidden");
  }
  function setSource(src, previewUrl, label) {
    state.source = src;
    state.resultReadyForCurrent = false;
    showPreview(previewUrl);
    el.read.disabled = false;
    hideBanners();
    setStatus(`Đã chọn: ${label}. Nhấn “Đọc mô tả”.`, "info");
  }
  function hideBanners() {
    el.uncertain.classList.add("hidden");
    el.rejected.classList.add("hidden");
  }
  function pickFile(file) {
    if (!file) return;
    if (!/^image\/(png|jpe?g|webp)$/i.test(file.type)) {
      setStatus("Tệp không phải ảnh PNG/JPG/WEBP. Vui lòng chọn lại.", "err"); return;
    }
    if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
    state.objectUrl = URL.createObjectURL(file);
    setSource({ type: "file", file }, state.objectUrl, file.name);
  }

  el.dz.addEventListener("click", () => el.file.click());
  el.dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); el.file.click(); } });
  el.file.addEventListener("change", () => { pickFile(el.file.files[0]); el.file.value = ""; });
  ["dragenter", "dragover"].forEach((t) => el.dz.addEventListener(t, (e) => { e.preventDefault(); el.dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((t) => el.dz.addEventListener(t, (e) => { e.preventDefault(); el.dz.classList.remove("drag"); }));
  el.dz.addEventListener("drop", (e) => pickFile(e.dataTransfer.files[0]));

  /* ---------- Gọi API ---------- */
  async function run(force = false, autoSpeak = true) {
    if (state.busy || !state.source) return;
    state.busy = true;
    el.read.disabled = true;
    Speaker.stop();
    hideBanners();
    setStatus("Đang phân tích ảnh, nhận diện chữ và tạo mô tả…", "busy");

    const fd = new FormData();
    fd.append("mode", getMode());
    fd.append("speech_rate", String(getRate()));
    fd.append("lang", "vi");
    fd.append("bypass_quality_gate", force ? "true" : "false");
    fd.append("file", state.source.file);

    try {
      const res = await fetch("/api/describe", { method: "POST", body: fd });
      if (!res.ok) {
        let detail = res.statusText;
        try { detail = (await res.json()).detail || detail; } catch (_) {}
        throw new Error(detail);
      }
      render(await res.json(), autoSpeak);
    } catch (err) {
      setStatus(`Lỗi: ${err.message}. Kiểm tra server còn chạy không.`, "err");
    } finally {
      state.busy = false;
      el.read.disabled = !state.source;
    }
  }

  function render(d, autoSpeak = false) {
    state.lastResult = d;
    state.resultReadyForCurrent = true;
    const lat = d.latency || {};
    $("l-q").textContent = ms(lat.quality_ms); $("l-o").textContent = ms(lat.ocr_ms);
    $("l-c").textContent = ms(lat.caption_ms); $("l-t").textContent = ms(lat.tts_ms);
    $("l-all").textContent = ms(lat.total_e2e_ms);

    el.spoken.textContent = (d.speech && d.speech.spoken_text) || "—";
    el.ocr.textContent = d.ocr && d.ocr.ocr_text ? d.ocr.ocr_text : "Không có chữ trong hình.";
    el.hint.textContent = d.ocr && d.ocr.spatial_hint ? `Bố cục: ${d.ocr.spatial_hint}` : "";

    if (d.status === "quality_rejected") {
      el.rejectedText.textContent = d.quality.guidance_text;
      el.rejected.classList.remove("hidden");
      setStatus("Ảnh chưa đạt chất lượng. Bạn có thể chụp lại hoặc chọn “Vẫn tiếp tục”.", "err");
    } else {
      if (d.caption && d.caption.is_uncertain) el.uncertain.classList.remove("hidden");
      setStatus(
        autoSpeak
          ? `Xong trong ${ms(lat.total_e2e_ms)}. Đang đọc…`
          : `Xong trong ${ms(lat.total_e2e_ms)}. Nhấn “Đọc mô tả” để nghe.`,
        "ok"
      );
    }
    Speaker.load(d);
    if (autoSpeak) Speaker.start();
  }

  /* ---------- Nút & điều khiển ---------- */
  el.read.addEventListener("click", () => {
    if (state.resultReadyForCurrent && state.lastResult) {
      Speaker.start();
      setStatus("Đang đọc mô tả…", "ok");
    } else {
      run(false, true);
    }
  });
  el.force.addEventListener("click", () => run(true, true));
  el.play.addEventListener("click", () => Speaker.toggle());
  el.replay.addEventListener("click", () => Speaker.start());

  el.rate.addEventListener("input", () => {
    el.rateVal.textContent = `${getRate().toFixed(1)}×`;
  });
  // đổi tốc độ → áp dụng ở lần đọc kế tiếp (đọc lại ngay nếu đang đọc)
  el.rate.addEventListener("change", () => { if (Speaker.state === "playing") Speaker.start(); });

  // đổi mức độ chi tiết → tự mô tả lại ảnh hiện tại nếu đã có kết quả
  document.querySelectorAll('input[name="mode"]').forEach((r) =>
    r.addEventListener("change", () => { if (state.lastResult && state.source) run(false, false); })
  );

  /* ---------- Tương phản cao & Trợ giúp ---------- */
  function toggleContrast() {
    const on = document.body.classList.toggle("hc");
    el.contrast.setAttribute("aria-pressed", String(on));
    try { localStorage.setItem("hc", on ? "1" : "0"); } catch (_) {}
  }
  el.contrast.addEventListener("click", toggleContrast);
  try { if (localStorage.getItem("hc") === "1") toggleContrast(); } catch (_) {}

  const openHelp = () => { if (!el.help.open) (el.help.showModal ? el.help.showModal() : el.help.setAttribute("open", "")); };
  const closeHelp = () => { el.help.close ? el.help.close() : el.help.removeAttribute("open"); };
  el.helpBtn.addEventListener("click", openHelp);
  el.helpClose.addEventListener("click", closeHelp);

  /* ---------- Phím tắt (không dùng Alt để khỏi đụng trình duyệt) ---------- */
  document.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.altKey || e.metaKey) return;
    const t = e.target;
    const typing = t && (t.tagName === "TEXTAREA" || (t.tagName === "INPUT" && (t.type === "text" || t.type === "password")));
    if (typing || el.help.open) return;
    const k = e.key.toLowerCase();
    const act = {
      u: () => el.file.click(),
      d: () => !el.read.disabled && el.read.click(),
      p: () => !el.play.disabled && Speaker.toggle(),
      r: () => !el.replay.disabled && Speaker.start(),
      c: toggleContrast,
      "?": openHelp,
      "1": () => pickMode("concise"), "2": () => pickMode("medium"), "3": () => pickMode("detailed"),
    }[k];
    if (act) { e.preventDefault(); act(); }
  });
  function pickMode(v) {
    const r = document.querySelector(`input[name="mode"][value="${v}"]`);
    if (r && !r.checked) { r.checked = true; r.dispatchEvent(new Event("change", { bubbles: true })); }
  }

  /* ---------- Khởi động ---------- */
  fetch("/api/health").catch(() => { setStatus("Không kết nối được server.", "err"); });
  window.addEventListener("beforeunload", () => Speaker.stop());
})();
