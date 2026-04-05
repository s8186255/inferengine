# InferenceRouter2

OpenAI-compatible HTTP API: **GPU** (vLLM in-process or SGLang proxy) and **CPU** (llama-cpp-python, optional multi-process). No ktransformers/transformers. Standalone ASR (Qwen) and OCR (PaddleOCR) unchanged.

## What you get

- `GET /health`
- `GET /v1/models`
- `POST /v1/embeddings` — OpenAI-compatible embeddings (llama-cpp / vLLM in-process, or SGLang proxy)
- `POST /v1/chat/completions` (stream + non-stream)
- `POST /v1/completions` (prompt → text; stream + non-stream)
- `POST /v1/audio/transcriptions` — ASR (Qwen ASR: transformers / vLLM / proxy)
- `POST /v1/vision/ocr` — OCR (PaddleOCR, direct)

## LLM backends

- **auto**: CUDA + `SGLANG_BASE_URL` → **SGLang proxy**; CUDA + vLLM → **vLLM in-process**; else **llama-cpp-python** (CPU, optional multi-process).
- **vllm**: in-process vLLM (GPU). Needs `VLLM_MODEL_PATH`, `pip install vllm`.
- **sglang**: proxy to an external SGLang server. Needs `SGLANG_BASE_URL`.
- **llamacpp**: CPU, llama-cpp-python (GGUF). Needs `LAMACPP_MODEL_PATH`. Optional `LAMACPP_NUM_PROCESSES` for multi-process.

No ktransformers or transformers.

## Install

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional:

```bash
# GPU in-process
pip install vllm

# Qwen ASR (local)
pip install qwen-asr torch

# PaddleOCR
pip install paddleocr paddlepaddle
```

## Configure (appsettings.json + optional .env)

ASP.NET–style layering (validated with **Pydantic**):

1. `appsettings.json` next to `config.py`
2. `appsettings.{Environment}.json` if **`APPSETTINGS_ENVIRONMENT`** or **`ASPNETCORE_ENVIRONMENT`** is set (deep merge on top)
3. Optional **`APPSETTINGS=/abs/path/to/extra.json`** (or legacy **`ROUTER_CONFIG`**) merged last

Copy a starter file: **`appsettings.cpu.template`** or **`appsettings.gpu.template`** → `appsettings.json`, then edit.

**Sections (PascalCase in JSON → validated models):**

| Section | Role |
|--------|------|
| `Server` | `Port`, `ApiKey`, `RequestTimeoutSeconds`, `LogRequests` |
| `Inference` | `Backend` (`auto` / `vllm` / `sglang` / `llamacpp`), `MaxNewTokens`, `ModelName`, `EmbeddingMaxConcurrency` |
| `LlamaCpp` | Local GGUF: `ModelPaths`, `NCtx`, `NThreads`, `NumProcesses`, `EnableEmbedding`, `EmbeddingModelPaths` |
| `Vllm` | Local HF: `ModelPaths`, `EmbeddingModelPaths`, `GpuMemoryUtilization` |
| `Sglang` | Proxy: `BaseUrl`, `ApiKey`, `EmbeddingBaseUrl` |
| `RemoteModels` | Legacy HTTP list (or `{ \"Items\": [...] }`); merged when **`Models`** is empty |
| `Models` | **`Items`**: `Id`, `Enabled`, `Provider`, `Kind` (`text` / `multimodal` / `tts` / `asr` / `ocr`), paths & HTTP fields |
| ASR / OCR | Not in JSON: use **`ASR_*` / `PADDLEOCR_*` env vars** (same names as legacy env-only mode); defaults apply if unset |

**`RemoteModels`** array entries:

- `Id` — exposed in `GET /v1/models` and client `model`
- `BaseUrl` — upstream base (`https://api.openai.com/v1` or `http://host:30000`, etc.)
- `UpstreamModel` — optional body `model` sent upstream (default: same as `Id`)
- `Capabilities` — `chat` and/or `embed` (default `["chat"]`)
- `ApiKey` or `ApiKeyEnv` — inline secret or env var **name**

**Optional `.env`:** loaded first — `API_KEY` / `INFERENCE_ROUTER2_API_KEY` (overrides `Server.ApiKey`), `APPSETTINGS_ENVIRONMENT`, `APPSETTINGS`, `HOST`, `LOG_LEVEL`. If **no `appsettings.json`** and **no `APPSETTINGS` file**, configuration falls back to **legacy env-only** (`PORT`, `BACKEND`, `LAMACPP_*`, `VLLM_*`, `SGLANG_*`, …).

## Run

```bash
python serve.py --reload
```

## Docker

镜像内监听地址为 `0.0.0.0`，端口来自 **`appsettings.json` → `Server.Port`**。若 `docker-compose.yml` 使用 `${PORT:-8089}`，请与 `Server.Port` 对齐，或在 `.env` 中设置 `PORT`。

1. 编辑 **`appsettings.json`**（随镜像复制进容器）：`LlamaCpp.ModelPaths` 等使用**容器内路径**（例如 `["/models"]`）。不要把 Windows 宿主机路径写进给 Linux 容器用的 JSON。
2. 指定宿主机模型目录（任选其一）：
   - 在 shell 中：`export LAMACPP_HOST_MODELS=/path/on/host/with/ggufs`
   - 或在项目根与 `docker-compose.yml` 并列放置 `models/`，使用默认 `./models`。
3. 构建并启动：

```bash
docker compose up --build -d
```

查看日志：`docker compose logs -f`

仅使用 Docker 构建/运行（不用 compose）时：

```bash
docker build -t inferencerouter2:local .
docker run --rm -p 8089:8089 --env-file .env -v /path/on/host/models:/models:ro inferencerouter2:local
```

（请保证 `LlamaCpp.ModelPaths` 含 `/models` 且 `Server.Port` 与 `-p` 一致；可用 `.env` 设置 `API_KEY`。）

## Notes

- **Remote models** (`RemoteModels`) appear in `GET /v1/models` beside local backends; chat/completions and embeddings honor `Capabilities` and proxy to the upstream OpenAI-compatible API.
- **CPU**: llama-cpp-python only; no ktransformers. Use GGUF and optionally `LAMACPP_NUM_PROCESSES` for multi-process.
- **Embeddings**: `POST /v1/embeddings` uses **embedding-specific env paths** when set (`LAMACPP_EMBEDDING_MODEL_PATHS`, `VLLM_EMBEDDING_MODEL_PATHS`), else falls back to chat model paths. **SGLang** → `SGLANG_EMBEDDING_BASE_URL` or `SGLANG_BASE_URL` + `/v1/embeddings`; **vLLM** → `LLM(..., task="embed")`; **llamacpp** → `create_embedding` with concurrent `to_thread` (see `EMBEDDING_MAX_CONCURRENCY`).
- **GPU**: vLLM in-process or SGLang proxy; transformers support removed.
- Qwen ASR and PaddleOCR are unchanged (independent of LLM backend).
