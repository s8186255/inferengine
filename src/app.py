from __future__ import annotations

import asyncio
import json
import os
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from config import Settings, get_remote_models, get_settings, remote_model_by_id, RemoteModelEntry
from llm_backend import KTBackend, new_request_id, openai_now
from openai_schemas import ChatCompletionRequest, CompletionRequest, EmbeddingRequest, OpenAIError
from asr_backend import get_asr_backend, transcribe as asr_transcribe
from ocr_service import run_ocr as paddle_ocr_run
from tts_service import list_speakers, register_voice_clone, synthesize_sft, synthesize_zero_shot

_SRC_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _SRC_DIR.parent
_STATIC_ROOT = _PROJECT_DIR / "static"
_TTS_TMP_DIR = _STATIC_ROOT / "tmp"

app = FastAPI(title="InferenceRouter2", version="0.1.0")


def _tts_return_mode(raw: Any, *, json_body: bool) -> str:
    """
    ``url`` — write WAV under ``static/tmp`` and respond with JSON ``url`` / ``path``.
    ``audio`` — inline ``audio/wav`` body (legacy).
    JSON requests default to ``url``; form requests default to ``audio``.
    """
    if raw is not None:
        s = str(raw).strip().lower()
        if s in ("url", "json", "file", "link"):
            return "url"
        if s in ("audio", "binary", "wav", "stream"):
            return "audio"
    return "url" if json_body else "audio"


def _ensure_tts_tmp_dir() -> Path:
    _TTS_TMP_DIR.mkdir(parents=True, exist_ok=True)
    return _TTS_TMP_DIR


def _coerce_tts_format(raw: Any, return_mode: str) -> str:
    """
    ``wav`` | ``mp3``. When omitted: link mode defaults to ``mp3`` (smaller), inline mode to ``wav``.
    """
    if raw is not None:
        s = str(raw).strip().lower()
        if s in ("mp3", "mpeg", "audio/mpeg"):
            return "mp3"
        if s in ("wav", "wave", "pcm", "audio/wav"):
            return "wav"
        raise ValueError(f"Unsupported audio format {raw!r}; use wav or mp3")
    return "mp3" if return_mode == "url" else "wav"


def _tts_mp3_bitrate_k() -> int:
    for key in ("TTS_MP3_BITRATE", "COSYVOICE_TTS_MP3_BITRATE"):
        v = (os.environ.get(key) or "").strip()
        if v.isdigit():
            return max(64, min(320, int(v)))
    return 128


def _wav_bytes_to_mp3_sync(wav_bytes: bytes, bitrate_k: int) -> bytes:
    """Encode WAV bytes to MP3 via ffmpeg (``libmp3lame``). Requires ffmpeg on ``PATH``."""
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-vn",
                "-codec:a",
                "libmp3lame",
                "-b:a",
                f"{bitrate_k}k",
                "-f",
                "mp3",
                "pipe:1",
            ],
            input=wav_bytes,
            capture_output=True,
            timeout=300,
            check=False,
        )
    except FileNotFoundError as e:
        raise RuntimeError(
            "MP3 output requires ffmpeg on PATH (with libmp3lame). "
            "Install ffmpeg or use \"format\": \"wav\"."
        ) from e
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", errors="replace")[:800]
        raise RuntimeError(f"ffmpeg MP3 encode failed (exit {proc.returncode}): {err}")
    out = proc.stdout or b""
    if not out:
        raise RuntimeError("ffmpeg produced empty MP3 output")
    return out


async def _tts_encode_payload(
    wav_bytes: bytes, fmt: str, bitrate_k: int
) -> Tuple[bytes, str, str]:
    """Returns (body, media_type, file_extension)."""
    if fmt == "wav":
        return wav_bytes, "audio/wav", "wav"
    mp3 = await asyncio.to_thread(_wav_bytes_to_mp3_sync, wav_bytes, bitrate_k)
    return mp3, "audio/mpeg", "mp3"


def get_backend(settings: Settings = Depends(get_settings)) -> KTBackend:
    # One backend instance per-request is fine; interface itself caches heavy state in KTBackend instance.
    # But FastAPI will rebuild KTBackend every call; keep a module-level singleton keyed by settings.
    # For now, keep it simple: create singleton on app.state.
    if not hasattr(app.state, "backend"):
        app.state.backend = KTBackend(settings)
        app.state.settings = settings
    return app.state.backend


def _is_context_length_error(exc: BaseException) -> bool:
    """Detect context overflow: native llama.cpp errors and llamacpp_backend pre-check ValueError."""
    e: Optional[BaseException] = exc
    while e is not None:
        s = str(e).lower()
        if (
            "context window" in s
            or "exceed context" in s
            or "requested tokens" in s
            or "exceeds available context" in s
            or "estimated prompt" in s
        ):
            return True
        e = e.__cause__
    return False


def _innermost_exception(exc: BaseException) -> BaseException:
    e = exc
    while e.__cause__ is not None:
        e = e.__cause__
    return e


async def verify_api_key(
    settings: Settings = Depends(get_settings),
    authorization: Optional[str] = Header(None),
) -> None:
    if not settings.api_key:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing Authorization header")
    token = authorization.removeprefix("Bearer ").strip()
    if token != settings.api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")


@app.get("/health")
async def health(backend: KTBackend = Depends(get_backend)) -> Dict[str, Any]:
    info = backend.info()
    return {"status": "ok", "backend": info.backend_type, "model": info.default_model_id}


@app.get("/v1/models")
async def list_models(
    backend: KTBackend = Depends(get_backend),
    settings: Settings = Depends(get_settings),
) -> Dict[str, Any]:
    # sglang: try proxying /v1/models from upstream
    if backend.selected_backend() == "sglang" and settings.sglang_base_url:
        upstream = f"{settings.sglang_base_url.rstrip('/')}/v1/models"
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.get(upstream)
            try:
                body = resp.json()
            except Exception:
                body = {}
            if settings.enabled_model_catalog:
                body = _merge_model_catalog_into_models_payload(
                    body, list(settings.enabled_model_catalog)
                )
            else:
                body = _merge_remote_into_models_payload(body)
            return JSONResponse(status_code=resp.status_code, content=body)

    if settings.enabled_model_catalog:
        return {
            "object": "list",
            "data": [
                {"id": mid, "object": "model", "kind": k}
                for mid, k in settings.enabled_model_catalog
            ],
        }

    merged: list[str] = []
    seen: set[str] = set()
    for mid in backend.list_models():
        if mid not in seen:
            seen.add(mid)
            merged.append(mid)
    for e in get_remote_models():
        if e.id not in seen:
            seen.add(e.id)
            merged.append(e.id)
    remote_kinds = {e.id: e.kind for e in get_remote_models()}
    return {
        "object": "list",
        "data": [
            {"id": mid, "object": "model", "kind": remote_kinds.get(mid, "text")}
            for mid in merged
        ],
    }


def _normalize_embedding_inputs(inp: Any) -> List[str]:
    """OpenAI embeddings: input is string or list of strings (token-id lists not supported)."""
    if isinstance(inp, str):
        return [inp]
    if isinstance(inp, list):
        if not inp:
            raise HTTPException(status_code=400, detail="input cannot be empty")
        if all(isinstance(x, str) for x in inp):
            return list(inp)
        if all(isinstance(x, int) for x in inp):
            raise HTTPException(
                status_code=400,
                detail="input as list[int] (token ids) is not supported; use string or list[str]",
            )
        raise HTTPException(status_code=400, detail="input must be a string or list of strings")
    raise HTTPException(status_code=400, detail="invalid input type for embeddings")


@app.post("/v1/embeddings")
async def create_embeddings(
    req: EmbeddingRequest,
    request: Request,
    _: None = Depends(verify_api_key),
    backend: KTBackend = Depends(get_backend),
    settings: Settings = Depends(get_settings),
) -> Any:
    if not req.model:
        return JSONResponse(status_code=400, content=OpenAIError(message="model is required").model_dump())

    if req.encoding_format == "base64":
        return JSONResponse(
            status_code=400,
            content=OpenAIError(
                message="encoding_format=base64 is not supported",
                code=400,
            ).model_dump(),
        )

    texts = _normalize_embedding_inputs(req.input)

    # SGLang: proxy to upstream OpenAI-compatible /v1/embeddings
    if backend.selected_backend() == "sglang":
        embed_base = (settings.sglang_embedding_base_url or settings.sglang_base_url or "").strip()
        if not embed_base:
            return JSONResponse(
                status_code=500,
                content=OpenAIError(
                    message="SGLANG_EMBEDDING_BASE_URL or SGLANG_BASE_URL is required for sglang embeddings",
                    code=500,
                    type="ServerError",
                ).model_dump(),
            )
        upstream = f"{embed_base.rstrip('/')}/v1/embeddings"
        body = req.model_dump(exclude_none=True)
        headers = _proxy_headers(request, settings)
        return await _proxy_json(upstream, body=body, headers=headers, settings=settings)

    rentry = remote_model_by_id(req.model)
    if rentry is not None and rentry.allows_embed():
        upstream = f"{_openai_v1_base(rentry.base_url)}/embeddings"
        body = req.model_dump(exclude_none=True)
        body["model"] = rentry.effective_upstream()
        headers = _remote_proxy_headers(request, rentry)
        return await _proxy_json(upstream, body=body, headers=headers, settings=settings)

    if not backend.embedding_model_is_allowed(req.model):
        raise HTTPException(status_code=400, detail=f"Unknown embedding model: {req.model}")

    try:
        vectors = await backend.create_embeddings(req.model, texts)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding failed: {e}") from e

    return {
        "object": "list",
        "data": [
            {"object": "embedding", "embedding": vec, "index": i}
            for i, vec in enumerate(vectors)
        ],
        "model": req.model,
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }


def _sse(data: Any, event: Optional[str] = None) -> str:
    # OpenAI-compatible SSE: "data: <json>\n\n", final "data: [DONE]\n\n"
    lines = []
    if event:
        lines.append(f"event: {event}\n")
    if isinstance(data, str):
        payload = data
    else:
        payload = json.dumps(data, ensure_ascii=False)
    lines.append(f"data: {payload}\n\n")
    return "".join(lines)

async def _get_http_client(settings: Settings) -> httpx.AsyncClient:
    timeout = httpx.Timeout(connect=10.0, read=settings.request_timeout_s, write=30.0, pool=10.0)
    return httpx.AsyncClient(timeout=timeout)

def _proxy_headers(req: Request, settings: Settings) -> Dict[str, str]:
    headers: Dict[str, str] = {}
    # Prefer explicit upstream key, else forward client auth header.
    if settings.sglang_api_key:
        headers["authorization"] = f"Bearer {settings.sglang_api_key}"
    else:
        auth = req.headers.get("authorization")
        if auth:
            headers["authorization"] = auth
    return headers


def _openai_v1_base(base_url: str) -> str:
    """Normalize root to .../v1 for OpenAI-compatible paths."""
    b = (base_url or "").strip().rstrip("/")
    if not b:
        return b
    if b.endswith("/v1"):
        return b
    return f"{b}/v1"


def _remote_proxy_headers(request: Request, entry: RemoteModelEntry) -> Dict[str, str]:
    headers: Dict[str, str] = {}
    if entry.api_key:
        headers["authorization"] = f"Bearer {entry.api_key}"
    else:
        auth = request.headers.get("authorization")
        if auth:
            headers["authorization"] = auth
    return headers


def _merge_model_catalog_into_models_payload(
    payload: Any, rows: List[tuple[str, str]]
) -> Any:
    """Merge (id, kind) rows into OpenAI-style GET /v1/models JSON."""
    if not rows or not isinstance(payload, dict):
        return payload
    data = payload.get("data")
    if not isinstance(data, list):
        return payload
    existing: Dict[str, Any] = {
        str(x.get("id")): x for x in data if isinstance(x, dict) and x.get("id")
    }
    for mid, kind in rows:
        if not mid:
            continue
        if mid not in existing:
            row = {"id": mid, "object": "model", "kind": kind}
            data.append(row)
            existing[mid] = row
        elif isinstance(existing[mid], dict):
            existing[mid]["kind"] = kind
    return payload


def _merge_remote_into_models_payload(payload: Any) -> Any:
    """Insert remote model ids (with kind) into GET /v1/models JSON when upstream returned a list."""
    rows = [(e.id, e.kind) for e in get_remote_models()]
    return _merge_model_catalog_into_models_payload(payload, rows)

async def _proxy_json(
    upstream_url: str,
    *,
    body: Dict[str, Any],
    headers: Dict[str, str],
    settings: Settings,
) -> Any:
    async with await _get_http_client(settings) as client:
        resp = await client.post(upstream_url, json=body, headers=headers)
        # SGLang should return OpenAI-compatible payload; just forward.
        return JSONResponse(status_code=resp.status_code, content=resp.json())

async def _proxy_sse(
    upstream_url: str,
    *,
    body: Dict[str, Any],
    headers: Dict[str, str],
    settings: Settings,
) -> StreamingResponse:
    async def gen() -> AsyncIterator[bytes]:
        async with await _get_http_client(settings) as client:
            async with client.stream("POST", upstream_url, json=body, headers=headers) as resp:
                # Keep status code consistent by emitting an initial error chunk only if non-200.
                if resp.status_code >= 400:
                    try:
                        err = await resp.aread()
                        yield err
                    except Exception:
                        yield b""
                    return
                async for chunk in resp.aiter_bytes():
                    if chunk:
                        yield chunk

    return StreamingResponse(gen(), media_type="text/event-stream")


# ---------- ASR / OCR helpers ----------
ASR_LANGUAGE_CODE_TO_NAME: Dict[str, str] = {
    "zh": "Chinese", "zh-cn": "Chinese", "en": "English", "yue": "Cantonese", "zh-tw": "Cantonese",
    "ar": "Arabic", "de": "German", "fr": "French", "es": "Spanish", "pt": "Portuguese",
    "id": "Indonesian", "it": "Italian", "ko": "Korean", "ru": "Russian", "th": "Thai",
    "vi": "Vietnamese", "ja": "Japanese", "tr": "Turkish", "hi": "Hindi", "ms": "Malay",
    "nl": "Dutch", "sv": "Swedish", "da": "Danish", "fi": "Finnish", "pl": "Polish",
    "cs": "Czech", "fil": "Filipino", "tl": "Filipino", "fa": "Persian", "el": "Greek",
    "ro": "Romanian", "hu": "Hungarian", "mk": "Macedonian",
}


def _parse_language(form_or_dict: Any) -> Optional[str]:
    raw = form_or_dict.get("language") if hasattr(form_or_dict, "get") else None
    if raw is None:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    raw = (str(raw).strip() or None) if raw else None
    if not raw:
        return None
    return ASR_LANGUAGE_CODE_TO_NAME.get(raw.lower(), raw)


async def _download_audio_url(client: httpx.AsyncClient, url: str) -> tuple[str, str]:
    r = await client.get(url, timeout=60.0)
    r.raise_for_status()
    content = r.content
    suffix = ".wav"
    path_part = url.split("?")[0]
    if "." in path_part:
        ext = path_part.rsplit(".", 1)[-1].lower()
        if ext in ("wav", "mp3", "m4a", "ogg", "flac", "webm"):
            suffix = f".{ext}"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(content)
    tmp.close()
    return tmp.name, suffix


async def _download_image_url(client: httpx.AsyncClient, url: str) -> str:
    r = await client.get(url, timeout=60.0)
    r.raise_for_status()
    content = r.content
    suffix = ".jpg"
    path_part = url.split("?")[0]
    if "." in path_part:
        ext = path_part.rsplit(".", 1)[-1].lower()
        if ext in ("jpg", "jpeg", "png", "webp", "bmp"):
            suffix = f".{ext}"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(content)
    tmp.close()
    return tmp.name


@app.post("/v1/audio/transcriptions")
async def audio_transcriptions(
    request: Request,
    _: None = Depends(verify_api_key),
    settings: Settings = Depends(get_settings),
) -> JSONResponse:
    """
    ASR: form 'file' or 'url'/'audio_url'; optional 'language'.
    Backend: proxy (ASR_BASE_URL), or local Qwen ASR (transformers / vLLM).
    """
    content_type = (request.headers.get("content-type") or "").lower()
    tmp_path: Optional[str] = None
    suffix = ".wav"
    lang: Optional[str] = None

    async with httpx.AsyncClient(timeout=60.0) as client:
        if "application/json" in content_type:
            body = await request.json()
            url_str = (body.get("url") or body.get("audio_url") or "").strip()
            lang = _parse_language(body)
            if not url_str:
                raise HTTPException(status_code=400, detail="JSON body must contain 'url' or 'audio_url'")
            tmp_path, suffix = await _download_audio_url(client, url_str)
        else:
            form = await request.form()
            upload = form.get("file")
            url_raw = form.get("url") or form.get("audio_url")
            if isinstance(url_raw, bytes):
                url_raw = url_raw.decode("utf-8", errors="replace")
            url_str = (url_raw or "").strip() if url_raw else ""
            lang = _parse_language(form)
            if upload and getattr(upload, "read", None):
                suffix = os.path.splitext(getattr(upload, "filename", "") or "")[1] or ".wav"
                content = await upload.read()
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                tmp.write(content)
                tmp.close()
                tmp_path = tmp.name
            elif url_str:
                tmp_path, suffix = await _download_audio_url(client, url_str)
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Provide 'file' (multipart) or 'url'/'audio_url'",
                )

    try:
        asr_backend = get_asr_backend(settings)
        if asr_backend == "proxy":
            if not settings.asr_base_url:
                raise HTTPException(
                    status_code=500,
                    detail="ASR_BASE_URL is required when ASR_BACKEND=proxy",
                )
            async with httpx.AsyncClient(timeout=60.0) as client:
                with open(tmp_path, "rb") as f:
                    files = {"file": (f"audio{suffix}", f, "application/octet-stream")}
                    data: Dict[str, Any] = {}
                    if lang:
                        data["language"] = lang
                    upstream = f"{settings.asr_base_url.rstrip('/')}/v1/audio/transcriptions"
                    headers = {}
                    if request.headers.get("authorization"):
                        headers["authorization"] = request.headers["authorization"]
                    resp = await client.post(upstream, data=data, files=files, headers=headers)
                return JSONResponse(status_code=resp.status_code, content=resp.json())
        result = await asr_transcribe(tmp_path, lang, settings)
        return JSONResponse(content=result)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ASR failed: {e}") from e
    finally:
        if tmp_path and os.path.isfile(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@app.get("/v1/audio/tts/list_spks")
async def audio_tts_list_spks(
    _: None = Depends(verify_api_key),
    settings: Settings = Depends(get_settings),
) -> JSONResponse:
    """
    CosyVoice SFT 预置说话人列表（``POST /v1/audio/tts`` 的 ``speaker`` 字段取值空间）。

    返回 ``speakers``、``sample_rate``、``default_speaker``（配置中的 UpstreamModel，未配置则为列表首项）。
    """
    try:
        payload = await list_speakers(settings)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"list_spks failed: {e}") from e
    return JSONResponse(content=payload)


@app.post("/v1/audio/tts")
async def audio_tts(
    request: Request,
    _: None = Depends(verify_api_key),
    settings: Settings = Depends(get_settings),
) -> Response:
    """
    CosyVoice TTS.

    - **JSON** (default): writes ``static/tmp/tts_<uuid>.mp3`` (smaller; needs **ffmpeg** on ``PATH``)
      and returns JSON ``url`` / ``path`` / ``sample_rate`` / ``format``. Override with ``"format": "wav"``.
      Set ``"return": "audio"`` for inline body (defaults to **WAV**; use ``"format": "mp3"`` + ffmpeg for MPEG).
    - **Form** (multipart): inline defaults to **WAV**; ``return=url`` defaults file to **MP3**. Field ``format`` / ``audio_format``.
    - **Body**: ``text`` (required); ``voice_id`` (clone); else ``speaker`` (SFT list).
    - **MP3**: env ``TTS_MP3_BITRATE`` or ``COSYVOICE_TTS_MP3_BITRATE`` (default ``128`` kbps).
    """
    content_type = (request.headers.get("content-type") or "").lower()
    text_raw: str = ""
    voice_id_raw: Optional[str] = None
    speaker_raw: Optional[str] = None
    return_mode: str = "audio"
    format_raw: Optional[Any] = None

    if "application/json" in content_type:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object")
        text_raw = str(body.get("text") or body.get("input") or "").strip()
        v = body.get("voice_id")
        voice_id_raw = str(v).strip() if v is not None and str(v).strip() else None
        s = body.get("speaker")
        speaker_raw = str(s).strip() if s is not None and str(s).strip() else None
        return_mode = _tts_return_mode(body.get("return"), json_body=True)
        format_raw = body.get("format")
        if format_raw is None:
            format_raw = body.get("audio_format")
    else:
        form = await request.form()
        t = form.get("text")
        if isinstance(t, bytes):
            t = t.decode("utf-8", errors="replace")
        text_raw = (str(t).strip() if t is not None else "") or ""
        v = form.get("voice_id")
        if v is not None:
            if isinstance(v, bytes):
                v = v.decode("utf-8", errors="replace")
            voice_id_raw = str(v).strip() or None
        s = form.get("speaker")
        if s is not None:
            if isinstance(s, bytes):
                s = s.decode("utf-8", errors="replace")
            speaker_raw = str(s).strip() or None
        r = form.get("return")
        if r is not None and isinstance(r, bytes):
            r = r.decode("utf-8", errors="replace")
        return_mode = _tts_return_mode(r, json_body=False)
        fmt_f = form.get("format")
        if fmt_f is None:
            fmt_f = form.get("audio_format")
        if fmt_f is not None and isinstance(fmt_f, bytes):
            fmt_f = fmt_f.decode("utf-8", errors="replace")
        format_raw = fmt_f

    if not text_raw:
        raise HTTPException(status_code=400, detail="text is required")

    try:
        fmt = _coerce_tts_format(format_raw, return_mode)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        if voice_id_raw:
            data_wav, sr = await synthesize_zero_shot(text_raw, voice_id_raw, settings)
        else:
            data_wav, sr = await synthesize_sft(text_raw, speaker_raw or "", settings)
    except ValueError as e:
        msg = str(e)
        if msg.startswith("Unknown voice_id:"):
            raise HTTPException(status_code=404, detail=msg) from e
        raise HTTPException(status_code=400, detail=msg) from e
    except HTTPException:
        raise
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS failed: {e}") from e

    bitrate_k = _tts_mp3_bitrate_k()
    try:
        payload, media_type, ext = await _tts_encode_payload(data_wav, fmt, bitrate_k)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e

    if return_mode == "url":
        _ensure_tts_tmp_dir()
        name = f"tts_{uuid.uuid4().hex}.{ext}"
        path = _TTS_TMP_DIR / name
        path.write_bytes(payload)
        base = str(request.base_url).rstrip("/")
        rel = f"/static/tmp/{name}"
        body_out: Dict[str, Any] = {
            "object": "tts.file",
            "url": f"{base}{rel}",
            "path": rel,
            "sample_rate": sr,
            "format": fmt,
        }
        if fmt == "mp3":
            body_out["bitrate_kbps"] = bitrate_k
        return JSONResponse(content=body_out)

    fname = "speech.mp3" if fmt == "mp3" else "speech.wav"
    return Response(
        content=payload,
        media_type=media_type,
        headers={
            "Content-Disposition": f'inline; filename="{fname}"',
            "X-Sample-Rate": str(sr),
            "X-Audio-Format": fmt,
        },
    )


@app.post("/v1/audio/tts/clone")
async def audio_tts_clone(
    request: Request,
    _: None = Depends(verify_api_key),
    settings: Settings = Depends(get_settings),
) -> JSONResponse:
    """
    Upload reference speech (multipart **file**) and **prompt_text** (exact transcript of that audio).
    Returns ``{ "voice_id", "sample_rate" }``; pass ``voice_id`` to ``POST /v1/audio/tts`` for cloning timbre.
    """
    form = await request.form()
    upload = form.get("file") if form.get("file") is not None else form.get("File")
    pt_raw = form.get("prompt_text")
    if pt_raw is None:
        pt_raw = form.get("promptText")
    if isinstance(pt_raw, bytes):
        pt_raw = pt_raw.decode("utf-8", errors="replace")
    prompt_text = (str(pt_raw).strip() if pt_raw is not None else "") or ""

    if not upload or not getattr(upload, "read", None):
        raise HTTPException(
            status_code=400,
            detail="Multipart field 'file' with reference audio is required",
        )
    if not prompt_text:
        raise HTTPException(
            status_code=400,
            detail="prompt_text is required (spoken content of the reference clip, for CosyVoice zero-shot)",
        )

    suffix = os.path.splitext(getattr(upload, "filename", "") or "")[1] or ".wav"
    content = await upload.read()
    if not content:
        raise HTTPException(status_code=400, detail="Reference audio file is empty")
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(content)
    tmp.close()
    tmp_path = tmp.name

    try:
        try:
            voice_id, sr = await register_voice_clone(tmp_path, prompt_text, settings)
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Voice clone registration failed: {e}") from e
        return JSONResponse({"voice_id": voice_id, "sample_rate": sr})
    finally:
        # File is registered in tts_service clone registry; do not delete here.
        pass


def _vision_ocr_bool_flag(raw: Any) -> bool:
    """Truth table / structure mode: JSON or form field ``table`` / ``structure``."""
    if raw is None:
        return False
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw) and raw != 0
    s = str(raw).strip().lower()
    return s in ("1", "true", "yes", "on", "y")


def _resolve_paddle_ocr_model(model: Optional[str], settings: Settings) -> Optional[str]:
    """
    When ``Models.Items`` lists enabled Local+ocr ids, require ``model`` unless exactly one is configured.
    Returns the effective catalog id for the response body, or None if gating is disabled.
    """
    allowed = settings.local_sdk_ocr_model_ids
    if not allowed:
        return None
    mid = (model or "").strip()
    if not mid:
        if len(allowed) == 1:
            return allowed[0]
        raise HTTPException(
            status_code=400,
            detail="model is required when multiple Local Kind=ocr entries are enabled (use Id from GET /v1/models)",
        )
    if mid not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown or disabled local OCR model: {mid}. Enable Provider=Local, Kind=ocr in Models.Items.",
        )
    return mid


@app.post("/v1/vision/ocr")
async def vision_ocr(
    request: Request,
    _: None = Depends(verify_api_key),
    settings: Settings = Depends(get_settings),
) -> JSONResponse:
    """
    OCR (PaddleOCR, direct).

    - **JSON** ``Content-Type: application/json``：body 里 ``url`` / ``image_url`` 为图片链接；服务端用 httpx 下载**完整二进制**再识别（所以「链接」一般稳定）。
    - **Multipart** ``Content-Type: multipart/form-data``：表单里上传文件，字段名 ``file``（推荐）、``File`` 或 ``image``；服务端 ``await upload.read()`` 得到什么就完全依赖客户端是否把**二进制**放进请求体。**光栅图**（jpg/png 等）走 OpenCV ``imdecode``；**PDF**（以 ``%PDF`` 开头）按**页**光栅化后逐页 OCR，正文用 ``--- Page N ---`` 分段（需 ``pymupdf``）；页数上限见环境变量 ``OCR_PDF_MAX_PAGES``（默认 ``100``）。IDE/httpYac 手写 multipart 时若路径未解析、boundary 不一致，会得到 0 字节或非法体，从而失败。

    可选 **table** 或 **structure**（JSON 布尔或表单 ``table=true``）：启用版面 + 表格结构识别。PaddleOCR 2.x 走 ``PPStructure``（``OCR_STRUCTURE_VERSION``，默认 ``PP-StructureV2``）；3.x 走 ``PPStructureV3``。响应在 ``text`` 之外增加 ``tables``（含 ``html`` 等）与 ``structure``。

    返回 ``{"text": "..."}``；若配置了可用的 Local+ocr 目录项，响应中会增加 ``model``（解析后的 Id）。

    可选字段 **model**：与 ``Models.Items`` 中 ``Provider=Local``、``Kind=ocr``、``Enabled=true`` 的 ``Id`` 一致；
    仅当存在多个此类条目时必填（单个时可省略，默认该 Id）。
    """
    content_type = (request.headers.get("content-type") or "").lower()
    tmp_path: Optional[str] = None
    model_arg: Optional[str] = None
    table_mode = False

    async with httpx.AsyncClient(timeout=60.0) as client:
        if "application/json" in content_type:
            body = await request.json()
            if not isinstance(body, dict):
                raise HTTPException(status_code=400, detail="JSON body must be an object")
            raw_m = body.get("model")
            if raw_m is not None and not isinstance(raw_m, (str, int, float)):
                raise HTTPException(status_code=400, detail="model must be a string")
            model_arg = str(raw_m).strip() if raw_m is not None else None
            tv = body.get("table")
            if tv is None:
                tv = body.get("structure")
            table_mode = _vision_ocr_bool_flag(tv)
            url_str = (body.get("url") or body.get("image_url") or "").strip()
            if not url_str:
                raise HTTPException(status_code=400, detail="JSON body must contain 'url' or 'image_url'")
            tmp_path = await _download_image_url(client, url_str)
        else:
            form = await request.form()
            # 常见字段名：file（OpenAI/curl -F）| File（ASP.NET）| image（部分前端）
            upload = (
                form.get("file")
                if form.get("file") is not None
                else form.get("File")
                if form.get("File") is not None
                else form.get("image")
            )
            url_raw = form.get("url") or form.get("image_url")
            if isinstance(url_raw, bytes):
                url_raw = url_raw.decode("utf-8", errors="replace")
            url_str = (url_raw or "").strip() if url_raw else ""
            raw_m = form.get("model")
            if raw_m is not None and isinstance(raw_m, str):
                model_arg = raw_m.strip() or None
            elif raw_m is not None:
                model_arg = str(raw_m).strip() or None
            tr = form.get("table")
            if tr is None:
                tr = form.get("structure")
            if tr is not None and isinstance(tr, bytes):
                tr = tr.decode("utf-8", errors="replace")
            table_mode = _vision_ocr_bool_flag(tr)
            if upload and getattr(upload, "read", None):
                suffix = os.path.splitext(getattr(upload, "filename", "") or "")[1] or ".jpg"
                content = await upload.read()
                if not content:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "Multipart file field 'file' is empty. Clients often fail to load the body when using "
                            "an absolute path with httpYac/REST Client: put the image next to the .http file and "
                            "use a relative path after a single blank line (e.g. `< ./ocr_test.jpg`), with a proper "
                            "`--boundary--` terminator matching the Content-Type boundary."
                        ),
                    )
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                tmp.write(content)
                tmp.close()
                tmp_path = tmp.name
            elif url_str:
                tmp_path = await _download_image_url(client, url_str)
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Provide 'file' (multipart) or 'url'/'image_url'",
                )

    try:
        resolved_model = _resolve_paddle_ocr_model(model_arg, settings)
        result = await paddle_ocr_run(tmp_path, lang=settings.paddleocr_lang, table=table_mode)
        if resolved_model:
            out = dict(result)
            out["model"] = resolved_model
            return JSONResponse(content=out)
        return JSONResponse(content=result)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR failed: {e}") from e
    finally:
        if tmp_path and os.path.isfile(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@app.post("/v1/chat/completions")
async def chat_completions(
    req: ChatCompletionRequest,
    request: Request,
    _: None = Depends(verify_api_key),
    backend: KTBackend = Depends(get_backend),
    settings: Settings = Depends(get_settings),
) -> Any:
    if not req.model:
        return JSONResponse(status_code=400, content=OpenAIError(message="model is required").model_dump())
    if not req.messages:
        return JSONResponse(status_code=400, content=OpenAIError(message="messages is required").model_dump())

    # If auto-selected / configured to use SGLang, proxy to upstream OpenAI-compatible endpoint.
    if backend.selected_backend() == "sglang":
        if not settings.sglang_base_url:
            return JSONResponse(status_code=500, content=OpenAIError(message="SGLANG_BASE_URL is required for sglang backend", code=500, type="ServerError").model_dump())
        upstream = f"{settings.sglang_base_url.rstrip('/')}/v1/chat/completions"
        body = req.model_dump()
        # Ensure upstream gets stream flag; we will forward SSE as-is.
        headers = _proxy_headers(request, settings)
        if req.stream:
            return await _proxy_sse(upstream, body=body, headers=headers, settings=settings)
        return await _proxy_json(upstream, body=body, headers=headers, settings=settings)

    rmod = remote_model_by_id(req.model)
    if rmod is not None and rmod.allows_chat():
        upstream = f"{_openai_v1_base(rmod.base_url)}/chat/completions"
        body = req.model_dump()
        body["model"] = rmod.effective_upstream()
        headers = _remote_proxy_headers(request, rmod)
        if req.stream:
            return await _proxy_sse(upstream, body=body, headers=headers, settings=settings)
        return await _proxy_json(upstream, body=body, headers=headers, settings=settings)

    # Local (vllm / llamacpp): validate requested model id.
    if req.model not in backend.list_llm_models():
        raise HTTPException(status_code=400, detail=f"Unknown model: {req.model}")

    request_id = new_request_id("chatcmpl")
    created = openai_now()
    model_name = req.model

    if req.stream:
        async def gen() -> AsyncIterator[str]:
            try:
                # Initial role chunk (OpenAI style)
                yield _sse(
                    {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                )

                async for token, finish_reason in backend.chat_inference(
                    req.model,
                    req.messages,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    max_tokens=req.max_tokens,
                    max_completion_tokens=req.max_completion_tokens,
                    request_id=request_id,
                ):
                    if token:
                        yield _sse(
                            {
                                "id": request_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
                            }
                        )
                    if finish_reason is not None:
                        yield _sse(
                            {
                                "id": request_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason or "stop"}],
                            }
                        )
                        break

                yield _sse("[DONE]")
            except Exception as e:
                if _is_context_length_error(e):
                    inner = _innermost_exception(e)
                    err_body = OpenAIError(
                        message=str(inner),
                        code=400,
                        type="invalid_request_error",
                    ).model_dump()
                    yield f"data: {json.dumps(err_body)}\n\n"
                    return
                raise

        return StreamingResponse(gen(), media_type="text/event-stream")

    # Non-stream: accumulate
    out = ""
    finish_reason: Optional[str] = None
    try:
        async for token, fr in backend.chat_inference(
            req.model,
            req.messages,
            temperature=req.temperature,
            top_p=req.top_p,
            max_tokens=req.max_tokens,
            max_completion_tokens=req.max_completion_tokens,
            request_id=request_id,
        ):
            out += token
            if fr is not None:
                finish_reason = fr
                break
    except Exception as e:
        if _is_context_length_error(e):
            inner = _innermost_exception(e)
            return JSONResponse(
                status_code=400,
                content=OpenAIError(
                    message=str(inner),
                    code=400,
                    type="invalid_request_error",
                ).model_dump(),
            )
        raise

    return {
        "id": request_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": out},
                "finish_reason": finish_reason or "stop",
            }
        ],
        "usage": None,
    }


@app.post("/v1/completions")
async def completions(
    req: CompletionRequest,
    request: Request,
    _: None = Depends(verify_api_key),
    backend: KTBackend = Depends(get_backend),
    settings: Settings = Depends(get_settings),
) -> Any:
    if not req.model:
        return JSONResponse(status_code=400, content=OpenAIError(message="model is required").model_dump())

    # OpenAI allows list prompts; we support first item for now.
    prompt = req.prompt[0] if isinstance(req.prompt, list) else req.prompt
    if not prompt:
        return JSONResponse(status_code=400, content=OpenAIError(message="prompt is required").model_dump())

    if backend.selected_backend() == "sglang":
        if not settings.sglang_base_url:
            return JSONResponse(status_code=500, content=OpenAIError(message="SGLANG_BASE_URL is required for sglang backend", code=500, type="ServerError").model_dump())
        upstream = f"{settings.sglang_base_url.rstrip('/')}/v1/completions"
        body = req.model_dump()
        headers = _proxy_headers(request, settings)
        if req.stream:
            return await _proxy_sse(upstream, body=body, headers=headers, settings=settings)
        return await _proxy_json(upstream, body=body, headers=headers, settings=settings)

    rmod = remote_model_by_id(req.model)
    if rmod is not None and rmod.allows_chat():
        upstream = f"{_openai_v1_base(rmod.base_url)}/completions"
        body = req.model_dump()
        body["model"] = rmod.effective_upstream()
        headers = _remote_proxy_headers(request, rmod)
        if req.stream:
            return await _proxy_sse(upstream, body=body, headers=headers, settings=settings)
        return await _proxy_json(upstream, body=body, headers=headers, settings=settings)

    if req.model not in backend.list_llm_models():
        raise HTTPException(status_code=400, detail=f"Unknown model: {req.model}")

    request_id = new_request_id("cmpl")
    created = openai_now()
    model_name = req.model

    if req.stream:
        async def gen() -> AsyncIterator[str]:
            async for token, finish_reason in backend.completion_inference(
                req.model,
                prompt,
                temperature=req.temperature,
                top_p=req.top_p,
                max_tokens=req.max_tokens,
                max_completion_tokens=req.max_completion_tokens,
                request_id=request_id,
            ):
                if token:
                    yield _sse(
                        {
                            "id": request_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "text": token, "finish_reason": None}],
                        }
                    )
                if finish_reason is not None:
                    yield _sse(
                        {
                            "id": request_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "text": "", "finish_reason": finish_reason or "stop"}],
                        }
                    )
                    break
            yield _sse("[DONE]")

        return StreamingResponse(gen(), media_type="text/event-stream")

    out = ""
    finish_reason: Optional[str] = None
    async for token, fr in backend.completion_inference(
        req.model,
        prompt,
        temperature=req.temperature,
        top_p=req.top_p,
        max_tokens=req.max_tokens,
        max_completion_tokens=req.max_completion_tokens,
        request_id=request_id,
    ):
        out += token
        if fr is not None:
            finish_reason = fr
            break

    return {
        "id": request_id,
        "object": "text_completion",
        "created": created,
        "model": model_name,
        "choices": [{"index": 0, "text": out, "finish_reason": finish_reason or "stop"}],
        "usage": None,
    }


_STATIC_ROOT.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(_STATIC_ROOT)), name="static")

