# InferenceRouter2

OpenAI-style HTTP API for **chat**, **completions**, **embeddings**, **speech (ASR/TTS)**, and **OCR**. Backends mix **llama-cpp-python** (CPU GGUF), **vLLM** (GPU in-process), **SGLang** (HTTP proxy), and catalog entries for **remote** OpenAI-compatible servers. Configuration is **ASP.NET-style JSON** plus optional `.env`, validated with **Pydantic**.

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Liveness |
| GET | `/v1/models` | Lists chat/embed/TTS/ASR/OCR entries from `Models.Items` (and legacy remotes) |
| POST | `/v1/chat/completions` | Chat (stream or JSON) |
| POST | `/v1/completions` | Text completion (stream or JSON) |
| POST | `/v1/embeddings` | Embeddings (llama.cpp / vLLM / SGLang proxy) |
| POST | `/v1/audio/transcriptions` | ASR (local Qwen3-ASR via **transformers** / vLLM / HTTP proxy) |
| GET | `/v1/audio/tts/list_spks` | CosyVoice SFT speaker ids for `speaker` |
| POST | `/v1/audio/tts` | CosyVoice TTS: JSON (default returns **URL** to a file under `static/tmp`) or inline audio |
| POST | `/v1/audio/tts/clone` | Register zero-shot voice; returns `voice_id` for TTS |
| POST | `/v1/vision/ocr` | PaddleOCR (image via JSON `url` / multipart `file`; **PDF** = all pages up to `OCR_PDF_MAX_PAGES`, default 100, needs `pymupdf`) |
| GET | `/static/...` | Serves `static/` (e.g. generated TTS files under `static/tmp/`) |

**Auth:** When `Server.ApiKey` is set (or `API_KEY` / `INFERENCE_ROUTER2_API_KEY`), send `Authorization: Bearer <key>` on API routes. Static files under `/static` are not gated by that middleware.

## LLM routing (`Inference.Backend`)

- **auto** — CUDA + `SGLANG_BASE_URL` → SGLang proxy; else CUDA + vLLM available → in-process vLLM; else **llama-cpp-python** (optional multi-process).
- **vllm** — In-process vLLM (GPU); checkpoints from `Models.Items` (`Provider=Vllm`) or legacy `Vllm` paths.
- **sglang** — HTTP proxy; `Sglang.BaseUrl` (and optional `EmbeddingBaseUrl`).
- **llamacpp** — CPU GGUF; paths from `Models.Items` (`Provider=LlamaCpp`) or legacy `LlamaCpp` section.

Chat/completion **model** ids resolve against the merged catalog (local + `Provider=Http` remotes). Use **ktransformers** is not part of this stack.

## ASR (Qwen3-ASR)

Prefer **`Models.Items`** with `Kind=asr`:

- **`Provider=Transformers`** + `LocalPath` → local Qwen checkpoint (Hugging Face layout; uses **`qwen-asr`** and PyTorch).
- **`Provider=Http`** + `BaseUrl` → proxy OpenAI-style transcription upstream.

Legacy env vars (e.g. `QWEN_ASR_MODEL_DIR`, `ASR_BASE_URL`) still work when merged from appsettings / environment.

## TTS (CosyVoice)

1. **Models:** enable `Provider=CosyVoice`, `Kind=tts`, `LocalPath` = model directory (e.g. CosyVoice-300M-SFT root with `cosyvoice.yaml`). `UpstreamModel` = default SFT **speaker** id.
2. **Code import:** clone [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice) with submodules (`third_party/Matcha-TTS`). The upstream repo has **no** `pip install -e .`; set **`COSYVOICE_REPO`** to the clone root so `import cosyvoice` works. Optional: `pip install -r requirements.txt` inside the clone for extra deps (many overlap with this project’s requirements).
3. **`POST /v1/audio/tts`:**
   - JSON default **`return`** mode → writes a file under **`static/tmp/`** and returns **`url`**, **`path`**, **`sample_rate`**, **`format`**.
   - **`"return": "audio"`** → response body is audio (`audio/wav` or `audio/mpeg`).
   - **SFT:** set **`speaker`** from `GET /v1/audio/tts/list_spks`; omit **`voice_id`**.
   - **Clone:** set **`voice_id`** from `POST /v1/audio/tts/clone`.
   - **Format:** **`format`** or **`audio_format`**: `wav` | `mp3`. Defaults: **URL mode → `mp3`** (smaller; requires **ffmpeg** with **libmp3lame** on `PATH`); **inline → `wav`**. Override with `"format": "wav"` if ffmpeg is unavailable.
   - **Bitrate (MP3):** `TTS_MP3_BITRATE` or `COSYVOICE_TTS_MP3_BITRATE` (default `128`, clamped 64–320).

## OCR (PaddleOCR)

Uses **OpenCV** (`opencv-python-headless`) and **PaddleOCR** / **PaddlePaddle**. Install **Paddle CPU wheels** from the mirror in a **separate** requirements step (see below) so **uv** does not lock `pydantic` / `paddleocr` to the wrong index.

If multiple enabled `Provider=Local`, `Kind=ocr` entries exist, pass **`model`** (catalog `Id`) on `/v1/vision/ocr`.

## Requirements files

| File | Role |
|------|------|
| `requirements-cpu.txt` | Router + PyTorch **CPU** + Qwen ASR + CosyVoice stack + `paddleocr` (PyPI) + OpenCV. **Not** Python 3.13 (torch 2.3.1 pins). |
| `requirements-cpu-paddle.txt` | **paddlepaddle** only (FlyPaddle CPU index). Install **before** or **after** CPU file per comments inside; recommended: **paddle first**, then `requirements-cpu.txt`. |
| `requirements-gpu.txt` | Router + CUDA **cu121** PyTorch + CosyVoice-oriented GPU deps (platform markers for some packages). |

There is **no** root `requirements.txt` in-repo; **`Dockerfile`** currently references `requirements.txt` — point it at `requirements-cpu.txt` (or generate a pin file) before building if you need a fixed Docker build.

## Install (CPU example, **Python 3.12**)

```bash
cd InferenceRouter2
uv venv --python 3.12 .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

uv pip install -r requirements-cpu-paddle.txt
uv pip install -r requirements-cpu.txt

# Optional: ffmpeg for default MP3 TTS URLs (apt install ffmpeg, winget install ffmpeg, …)
export COSYVOICE_REPO=/path/to/CosyVoice   # after git submodule update --init --recursive
```

If **uv** resolves **torch** only from the PyTorch index and fails, try once:  
`uv pip install -r requirements-cpu.txt --index-strategy unsafe-best-match` (only if you trust every index you pass).

## Configure (`appsettings.json` + `.env`)

Layers (each merged over the previous):

1. `appsettings.json` next to `config.py`
2. `appsettings.{Environment}.json` if `APPSETTINGS_ENVIRONMENT` or `ASPNETCORE_ENVIRONMENT` is set
3. Optional `APPSETTINGS` (or `ROUTER_CONFIG`) path for a final overlay  
   Optional `.env` is loaded early (`API_KEY`, `INFERENCE_ROUTER2_API_KEY`, `HOST`, `LOG_LEVEL`, etc.).

Copy **`appsettings.cpu.template`** or **`appsettings.gpu.template`** to `appsettings.json` and edit.

**Main sections (PascalCase in JSON):**

| Section | Role |
|--------|------|
| `Server` | `Port`, `ApiKey`, `RequestTimeoutSeconds`, `LogRequests` |
| `Inference` | `Backend`, `MaxNewTokens`, `ModelName`, `EmbeddingMaxConcurrency` |
| `LlamaCpp` | GGUF defaults: `ModelPaths`, `NCtx`, `EmbeddingNCtx`, `NThreads`, `NumProcesses`, `EnableEmbedding`, `EmbeddingModelPaths` |
| `Vllm` | Global vLLM SDK options; per-model weights live in `Models.Items` |
| `Sglang` | `BaseUrl`, `ApiKey`, `EmbeddingBaseUrl` |
| `RemoteModels` | Legacy list or `{ "Items": [...] }`; prefer `Models.Items` with `Provider=Http` |
| `Models` | **`Items`**: `Id`, `Enabled`, `Provider`, `Kind` (`text` \| `multimodal` \| `tts` \| `asr` \| `ocr`), `LocalPath`, HTTP fields, optional `Vllm` overrides |
| `Asr` | Optional legacy overrides (`QwenModelDir`, `BaseUrl`, …) |
| `Ocr` | `PaddleLang`, `PaddleModelDir` |

## Run

```bash
python serve.py
# optional:  python serve.py --reload --host 0.0.0.0
```

Default bind host comes from `HOST` (see `serve.py`); port from **`Server.Port`** in settings.

## Docker / Compose

Image and compose files expect the app on **`0.0.0.0`** and port aligned with **`Server.Port`** (and compose port mapping).

1. Point model paths in `appsettings.json` at **container paths** (e.g. `/models`), not Windows host paths for Linux containers.
2. Mount model volumes and set `API_KEY` via `.env` if needed.
3. For **TTS MP3** inside the container, install **ffmpeg** in the image (the default `python:3.12-slim` Dockerfile snippet does not include it) or use `"format": "wav"` only.

```bash
docker compose up --build -d
docker compose logs -f
```

## Notes

- **Embeddings:** Uses embedding-specific paths when configured; SGLang can use a dedicated `EmbeddingBaseUrl`.
- **Static TTS files** land in `static/tmp/` (ignored by `.gitignore`); prune periodically if disk matters.
- **httpYac / VS Code:** For binary WAV responses, use `# @no-response-view` or prefer JSON **`return`** mode and open the returned **`url`** in a browser/player.
