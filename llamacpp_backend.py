"""
llama-cpp-python backend for CPU (GGUF), per-request.model routed.

Supports:
- in-process single model (LAMACPP_NUM_PROCESSES=1)
- multi-process pool (LAMACPP_NUM_PROCESSES>1) per model interface

Each interface instance is bound to ONE model_entry (gguf file path or a directory containing gguf).
"""

from __future__ import annotations

import asyncio
import os
import glob
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from config import Settings


_worker_llama: Any = None


def llamacpp_available() -> bool:
    try:
        _import_llama()
        return True
    except Exception:
        return False


def _import_llama() -> Any:
    """
    llama-cpp-python 生态里，可能存在不同的分发包/模块名。
    先尝试标准模块名 `llama_cpp`，再尝试 `llama_cpp_python`。
    """
    try:
        from llama_cpp import Llama  # type: ignore

        return Llama
    except Exception:
        pass

    from llama_cpp_python import Llama  # type: ignore

    return Llama


def _estimate_chat_prompt_tokens(messages: List[Dict[str, str]]) -> int:
    """
    Conservative estimate of prompt tokens (chat template + content).
    Prefer overestimating text tokens so max_new_tokens is capped safely.
    """
    overhead = 128 + len(messages) * 24
    total_chars = sum(len(m.get("content") or "") for m in messages)
    # ~2 chars/token is a reasonable upper bound for mixed CJK/Latin in many stacks.
    est_text_tokens = (total_chars + 1) // 2
    return overhead + est_text_tokens


def _cap_max_tokens_for_ctx(n_ctx: int, messages: List[Dict[str, str]], requested_max: int) -> int:
    """Ensure prompt + max_new_tokens (+ small margin) fits in n_ctx."""
    est_in = _estimate_chat_prompt_tokens(messages)
    reserve = 16
    room = n_ctx - est_in - reserve
    if room < 1:
        raise ValueError(
            f"Estimated prompt (~{est_in} tokens) exceeds available context ({n_ctx}). "
            "Shorten the system prompt / messages (e.g. nullclaw agent), reduce MAX_NEW_TOKENS, "
            "or increase LAMACPP_N_CTX."
        )
    return min(requested_max, room)


def expand_model_entry(entry: str) -> str:
    """Expand env/user in a configured model entry (path or directory) before hitting the filesystem."""
    e = (entry or "").strip()
    if not e:
        return e
    return os.path.normpath(os.path.expanduser(os.path.expandvars(e)))


def _resolve_model_path(entry: str) -> str:
    raw_cfg = (entry or "").strip()
    entry = expand_model_entry(entry)
    if not entry:
        raise RuntimeError("Empty llamacpp model entry")

    entry = entry.rstrip("/\\")
    if os.path.isfile(entry):
        return entry

    if os.path.isdir(entry):
        ggufs = sorted(glob.glob(os.path.join(entry, "*.gguf")))
        if not ggufs:
            raise RuntimeError(f"No .gguf found under directory: {entry}")
        # If multiple ggufs exist, pick the first deterministically.
        return ggufs[0]

    raise RuntimeError(
        f"llamacpp model entry not found: {raw_cfg} (resolved: {entry}). "
        "Check Models.Items LocalPath exists on this host, or use ~/… paths."
    )


def _llama_worker_init(model_path: str, n_ctx: int, n_threads: int, embedding: bool) -> None:
    global _worker_llama
    Llama = _import_llama()
    _worker_llama = Llama(
        model_path=model_path,
        n_ctx=n_ctx,
        n_gpu_layers=0,
        n_threads=n_threads,
        embedding=embedding,
        verbose=False,
    )


def _llama_worker_chat(
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    if _worker_llama is None:
        raise RuntimeError("llama worker not initialized")
    r = _worker_llama.create_chat_completion(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    choices = r.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return (msg.get("content") or "").strip()


def _llama_worker_completion(
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    if _worker_llama is None:
        raise RuntimeError("llama worker not initialized")
    r = _worker_llama.create_completion(
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    choices = r.get("choices") or []
    if not choices:
        return ""
    return (choices[0].get("text") or "").strip()


class _LlamaCppInterface:
    """One model interface instance for one model_entry."""

    def __init__(
        self,
        settings: Settings,
        model_entry: str,
        *,
        n_ctx: Optional[int] = None,
        force_embedding: Optional[bool] = None,
    ):
        self._settings = settings
        self._model_entry = model_entry
        self._model_path = _resolve_model_path(model_entry)

        self._n_ctx = max(128, int(n_ctx if n_ctx is not None else settings.llamacpp_n_ctx))
        self._n_threads = settings.llamacpp_n_threads
        self._num_processes = max(1, settings.llamacpp_num_processes)
        if force_embedding is None:
            self._embedding_enabled = bool(settings.llamacpp_enable_embedding)
        else:
            self._embedding_enabled = bool(force_embedding)

        self._pool: Optional[ProcessPoolExecutor] = None
        self._llama: Any = None  # in-process model when num_processes == 1

        # Embeddings: llama.cpp / GGML is not safe when the same Llama handle is invoked from
        # different pthreads (asyncio.to_thread uses a shared pool → different workers per call).
        # Linux often survives the first call then segfaults on the second. Serialize all embed
        # work on one dedicated thread.
        self._embed_executor: Optional[ThreadPoolExecutor] = None
        self._embed_lock: Optional[asyncio.Lock] = None

    def _ensure_loaded(self) -> None:
        if self._num_processes > 1:
            if self._pool is None:
                self._pool = ProcessPoolExecutor(
                    max_workers=self._num_processes,
                    initializer=_llama_worker_init,
                    initargs=(
                        self._model_path,
                        self._n_ctx,
                        self._n_threads,
                        self._embedding_enabled,
                    ),
                )
            return

        if self._llama is None:
            Llama = _import_llama()
            self._llama = Llama(
                model_path=self._model_path,
                n_ctx=self._n_ctx,
                n_gpu_layers=0,
                n_threads=self._n_threads,
                embedding=self._embedding_enabled,
                verbose=False,
            )

    def _ensure_embed_executor(self) -> ThreadPoolExecutor:
        if self._embed_executor is None:
            self._embed_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="llamacpp_embed",
            )
        return self._embed_executor

    def _get_embed_lock(self) -> asyncio.Lock:
        if self._embed_lock is None:
            self._embed_lock = asyncio.Lock()
        return self._embed_lock

    @staticmethod
    def _normalize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = []
        for m in messages:
            role = (m.get("role") or "user").strip().lower()
            if role == "system":
                role = "user"
            content = m.get("content") or m.get("text") or ""
            if isinstance(content, list):
                parts = []
                for c in content:
                    if isinstance(c, dict) and c.get("type") == "text":
                        parts.append(c.get("text", ""))
                    elif isinstance(c, str):
                        parts.append(c)
                content = "\n".join(parts)
            out.append({"role": role, "content": str(content)})
        return out

    async def inference(
        self,
        local_messages: Any,
        thread_id: str,
        temperature: Optional[float],
        top_p: Optional[float],
        max_tokens: Optional[int],
        max_completion_tokens: Optional[int],
    ) -> AsyncIterator[Tuple[str, Optional[str]]]:
        self._ensure_loaded()

        max_tok = int(max_tokens or max_completion_tokens or self._settings.max_new_tokens)
        temp = float(temperature if temperature is not None else 0.7)
        top_p_val = float(top_p if top_p is not None else 0.95)

        if isinstance(local_messages, list):
            messages = self._normalize_messages(local_messages)
            max_tok = _cap_max_tokens_for_ctx(self._n_ctx, messages, max_tok)
            if self._num_processes > 1 and self._pool:
                text = await asyncio.get_event_loop().run_in_executor(
                    self._pool,
                    _llama_worker_chat,
                    messages,
                    max_tok,
                    temp,
                    top_p_val,
                )
            else:
                r = await asyncio.to_thread(
                    self._llama.create_chat_completion,
                    messages=messages,
                    max_tokens=max_tok,
                    temperature=temp,
                    top_p=top_p_val,
                )
                choices = (r or {}).get("choices") or []
                text = (choices[0].get("message") or {}).get("content", "") if choices else ""
        else:
            prompt = str(local_messages)
            if self._num_processes > 1 and self._pool:
                text = await asyncio.get_event_loop().run_in_executor(
                    self._pool,
                    _llama_worker_completion,
                    prompt,
                    max_tok,
                    temp,
                    top_p_val,
                )
            else:
                r = await asyncio.to_thread(
                    self._llama.create_completion,
                    prompt=prompt,
                    max_tokens=max_tok,
                    temperature=temp,
                    top_p=top_p_val,
                )
                choices = (r or {}).get("choices") or []
                text = (choices[0].get("text") or "") if choices else ""

        yield (text or "", "stop")

    def _embed_one_sync(self, text: str) -> List[float]:
        if self._llama is None:
            raise RuntimeError("llama model not loaded")
        if not self._embedding_enabled:
            raise RuntimeError(
                "This llama-cpp model was loaded without embedding support "
                "(enable LlamaCpp:EnableEmbedding or use a model listed under EmbeddingModelPaths)."
            )
        r = self._llama.create_embedding(text)
        data = (r or {}).get("data") or []
        if not data:
            return []
        emb = data[0].get("embedding")
        return [float(x) for x in emb] if emb is not None else []

    async def embed(self, texts: List[str]) -> List[List[float]]:
        """Return one embedding vector per input string (OpenAI order).

        All ``create_embedding`` calls run on a single dedicated worker thread and are serialized
        with an asyncio lock, so we never touch the same ``Llama`` instance from changing pthreads
        (which can segfault on Linux after the first request).
        """
        self._ensure_loaded()
        if self._num_processes > 1:
            raise RuntimeError(
                "llama-cpp embeddings require LAMACPP_NUM_PROCESSES=1 (multi-process pool not supported for embed)"
            )
        ex = self._ensure_embed_executor()
        loop = asyncio.get_running_loop()

        def _run_batch() -> List[List[float]]:
            return [self._embed_one_sync(t) for t in texts]

        async with self._get_embed_lock():
            return await loop.run_in_executor(ex, _run_batch)

