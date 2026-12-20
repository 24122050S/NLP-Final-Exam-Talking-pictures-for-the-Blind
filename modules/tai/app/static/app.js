(() => {
  const form = document.getElementById("describe-form");
  const fileInput = document.getElementById("image-input");
  const previewWrap = document.getElementById("preview-wrap");
  const previewImg = document.getElementById("image-preview");
  const rateSlider = document.getElementById("speech-rate");
  const rateDisplay = document.getElementById("rate-display");
  const pageContextInput = document.getElementById("page-context");
  const submitBtn = document.getElementById("submit-btn");
  const playBtn = document.getElementById("play-btn");
  const replayBtn = document.getElementById("replay-btn");
  const browserTtsBtn = document.getElementById("browser-tts-btn");
  const contrastToggle = document.getElementById("contrast-toggle");
  const pluginBadge = document.getElementById("plugin-badge");
  const srAnnouncer = document.getElementById("sr-announcer");
  const statusBanner = document.getElementById("status-banner");
  const uncertaintyBanner = document.getElementById("uncertainty-banner");
  const audioPlayer = document.getElementById("audio-player");
  const spokenTextEl = document.getElementById("spoken-text");
  const ocrTextEl = document.getElementById("ocr-text");
  const spatialHintEl = document.getElementById("spatial-hint");

  let lastSpokenText = "";

  function announce(msg) {
    srAnnouncer.textContent = "";
    window.setTimeout(() => {
      srAnnouncer.textContent = msg;
    }, 30);
  }

  function setStatus(msg, variant = "info") {
    statusBanner.textContent = msg;
    statusBanner.className = `banner banner-${variant}`;
    announce(msg);
  }

  function selectedMode() {
    const checked = document.querySelector('input[name="mode"]:checked');
    return checked ? checked.value : "medium";
  }

  function speakWithBrowserFallback(text) {
    if (!("speechSynthesis" in window) || !text) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = "vi-VN";
    utter.rate = parseFloat(rateSlider.value) || 1.0;
    window.speechSynthesis.speak(utter);
  }

  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      pluginBadge.textContent = `Plugin Mode: ${data.plugin_mode.toUpperCase()}`;
    } catch {
      pluginBadge.textContent = "Mất kết nối API";
    }
  }

  function renderResult(data) {
    const speech = data.speech || {};
    const ocr = data.ocr || null;
    const caption = data.caption || null;
    const latency = data.latency || {};

    lastSpokenText = speech.spoken_text || "";
    spokenTextEl.textContent = lastSpokenText || "—";
    ocrTextEl.textContent = ocr && ocr.ocr_text ? ocr.ocr_text : "Không phát hiện chữ trong hình.";
    spatialHintEl.textContent =
      ocr && ocr.spatial_hint ? `Bố cục: ${ocr.spatial_hint}` : "";

    if (data.status === "quality_rejected") {
      setStatus(`Ảnh chưa đạt chuẩn: ${data.quality.guidance_text}`, "error");
      uncertaintyBanner.classList.add("hidden");
    } else {
      setStatus(
        `Hoàn tất mô tả (${data.plugin_mode.toUpperCase()}) trong ${latency.total_e2e_ms ?? 0} ms.`,
        "info"
      );
      if (caption && caption.is_uncertain) {
        uncertaintyBanner.classList.remove("hidden");
      } else {
        uncertaintyBanner.classList.add("hidden");
      }
    }

    document.getElementById("lat-qg").textContent = `${latency.quality_ms ?? 0} ms`;
    document.getElementById("lat-ocr").textContent = `${latency.ocr_ms ?? 0} ms`;
    document.getElementById("lat-vlm").textContent = `${latency.caption_ms ?? 0} ms`;
    document.getElementById("lat-tts").textContent = `${latency.tts_ms ?? 0} ms`;
    document.getElementById("lat-total").textContent = `${latency.total_e2e_ms ?? 0} ms`;

    if (speech.audio_base64) {
      const mime = data.audio_mime_type || "audio/mpeg";
      audioPlayer.src = `data:${mime};base64,${speech.audio_base64}`;
      audioPlayer.playbackRate = parseFloat(rateSlider.value) || 1.0;
      playBtn.disabled = false;
      replayBtn.disabled = false;
      audioPlayer.play().catch(() => {});
    }

    if ("speechSynthesis" in window && lastSpokenText) {
      browserTtsBtn.classList.remove("hidden");
    }

    // Announce spoken text for screen readers
    if (lastSpokenText) {
      announce(lastSpokenText);
    }
  }

  fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];
    if (!file) {
      previewWrap.classList.add("hidden");
      return;
    }
    const url = URL.createObjectURL(file);
    previewImg.src = url;
    previewWrap.classList.remove("hidden");
    setStatus(`Đã chọn tệp ${file.name}. Nhấn Alt+Enter để phân tích.`);
  });

  rateSlider.addEventListener("input", () => {
    const val = parseFloat(rateSlider.value).toFixed(1);
    rateDisplay.textContent = `${val}x`;
    rateSlider.setAttribute("aria-valuenow", val);
    audioPlayer.playbackRate = parseFloat(val);
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = fileInput.files[0];
    if (!file) {
      setStatus("Vui lòng chọn một tệp ảnh minh họa hoặc nhấn vào nút ảnh mẫu.", "error");
      fileInput.focus();
      return;
    }

    const fd = new FormData();
    fd.append("file", file);
    fd.append("mode", selectedMode());
    fd.append("speech_rate", rateSlider.value);
    fd.append("lang", "vi");
    fd.append("page_context", pageContextInput.value.trim());

    submitBtn.disabled = true;
    setStatus("Đang phân tích chất lượng ảnh, nhận diện chữ và tạo mô tả...");
    try {
      const res = await fetch("/api/describe", { method: "POST", body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Lỗi máy chủ");
      }
      renderResult(await res.json());
    } catch (err) {
      setStatus(`Lỗi xử lý: ${err.message}`, "error");
    } finally {
      submitBtn.disabled = false;
    }
  });

  document.querySelectorAll(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const sampleId = btn.dataset.sample;
      const fd = new FormData();
      fd.append("mode", selectedMode());
      fd.append("speech_rate", rateSlider.value);
      fd.append("lang", "vi");

      submitBtn.disabled = true;
      setStatus("Đang chạy thử nghiệm trên mẫu sách Lịch sử Việt Nam...");
      try {
        const res = await fetch(`/api/describe-sample/${sampleId}`, {
          method: "POST",
          body: fd,
        });
        if (!res.ok) throw new Error(res.statusText);
        renderResult(await res.json());
      } catch (err) {
        setStatus(`Lỗi chạy mẫu: ${err.message}`, "error");
      } finally {
        submitBtn.disabled = false;
      }
    });
  });

  playBtn.addEventListener("click", () => {
    if (audioPlayer.paused) {
      audioPlayer.play().catch(() => {});
    } else {
      audioPlayer.pause();
    }
  });

  replayBtn.addEventListener("click", () => {
    audioPlayer.currentTime = 0;
    audioPlayer.play().catch(() => {});
  });

  browserTtsBtn.addEventListener("click", () => {
    speakWithBrowserFallback(lastSpokenText);
  });

  contrastToggle.addEventListener("click", () => {
    const enabled = document.body.classList.toggle("high-contrast");
    contrastToggle.setAttribute("aria-pressed", String(enabled));
    announce(enabled ? "Đã bật chế độ tương phản cao" : "Đã tắt chế độ tương phản cao");
  });

  // Global keyboard shortcuts for blind & low-vision users
  document.addEventListener("keydown", (e) => {
    if (!e.altKey) return;
    const key = e.key.toLowerCase();
    if (key === "u") {
      e.preventDefault();
      fileInput.click();
    } else if (key === "enter") {
      e.preventDefault();
      form.requestSubmit();
    } else if (key === "p" && !playBtn.disabled) {
      e.preventDefault();
      playBtn.click();
    } else if (key === "r" && !replayBtn.disabled) {
      e.preventDefault();
      replayBtn.click();
    } else if (key === "c") {
      e.preventDefault();
      contrastToggle.click();
    } else if (key === "1" || key === "2" || key === "3") {
      e.preventDefault();
      const map = { "1": "concise", "2": "medium", "3": "detailed" };
      const radio = document.querySelector(`input[name="mode"][value="${map[key]}"]`);
      if (radio) {
        radio.checked = true;
        announce(`Đã chọn chế độ nghe ${map[key]}`);
      }
    }
  });

  checkHealth();
})();
