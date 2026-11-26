# Third-party notices

| Component | Use | Licence |
|---|---|---|
| faster-whisper / CTranslate2 | local ASR runtime | MIT |
| OpenAI Whisper models (`large-v3`, `large-v3-turbo`) | ASR | MIT |
| `vasista22/whisper-tamil-medium`, `vasista22/whisper-tamil-small` | Tamil ASR | check model card |
| `vasista22/whisper-hindi-medium`, `vasista22/whisper-hindi-small` | Hindi ASR | Apache-2.0 (per model card) |
| Silero VAD | voice activity detection | MIT |
| PyAV / FFmpeg libraries | decoding | BSD / LGPL |
| Jinja2 | report templating | BSD-3-Clause |
| Playwright / Chromium | PDF rendering | Apache-2.0 / BSD-style |
| Gradio | local UI | Apache-2.0 |
| Noto fonts (Tamil, Devanagari, Arabic, CJK) | text shaping (if bundled) | SIL OFL 1.1 |

Note: model licences are checked per checkpoint at download time and recorded here. If a
checkpoint's licence is unclear, do not ship it — use the base Whisper model instead.
