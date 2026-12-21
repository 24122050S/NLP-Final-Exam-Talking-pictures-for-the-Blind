# Track D (Tài) — End-to-End Pipeline Latency Benchmark

- **Plugin Mode:** `gemini`
- **Active Plugins:** `{'quality_gate': 'mock', 'ocr_safety': 'mock', 'caption_vlm': 'mock', 'tts': 'mock'}`
- **Runs per Verbosity Mode:** `3` (after 1 warm-up run)

| Mode | QualityGate p50 (ms) | OCR p50 (ms) | VLM p50 (ms) | TTS p50 (ms) | Total E2E p50 (ms) | Total E2E p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `concise` | 5.68 | 544.28 | 1632.83 | 4.39 | **2188.93** | 5734.26 |
| `medium` | 5.90 | 930.74 | 2792.20 | 4.73 | **3734.48** | 3747.10 |
| `detailed` | 5.81 | 468.25 | 1404.76 | 4.43 | **1883.91** | 5825.86 |
