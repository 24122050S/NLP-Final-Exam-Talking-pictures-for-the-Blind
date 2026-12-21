# Track D (Tài) — End-to-End Pipeline Latency Benchmark

- **Plugin Mode:** `mock`
- **Active Plugins:** `{'quality_gate': 'mock', 'ocr_safety': 'mock', 'caption_vlm': 'mock', 'tts': 'mock'}`
- **Runs per Verbosity Mode:** `15` (after 1 warm-up run)

| Mode | QualityGate p50 (ms) | OCR p50 (ms) | VLM p50 (ms) | TTS p50 (ms) | Total E2E p50 (ms) | Total E2E p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `concise` | 6.11 | 0.07 | 0.07 | 2.42 | **8.68** | 14.93 |
| `medium` | 7.00 | 0.09 | 0.10 | 3.36 | **10.55** | 16.12 |
| `detailed` | 5.34 | 0.05 | 0.05 | 2.26 | **7.73** | 9.59 |
