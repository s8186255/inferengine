"""
LLM backend orchestration: vLLM (`gpu_backend`), llama-cpp (`llamacpp_backend`),
SGLang / router (handled as stubs + HTTP proxy in `app.py`).

OpenAI requests select the model via `request.model`.
"""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from config import Settings

from gpu_backend import VllmEngine, vllm_available
from llamacpp_backend import expand_model_entry


@dataclass(frozen=True)
class BackendInfo:
    backend_type: str  # "sglang" | "vllm" | "llamacpp" | "router"
    default_model_id: str


def _llamacpp_model_id_from_entry(entry: str) -> str:
    entry = entry.rstrip("/\\")
    base = os.path.basename(entry)
    if base.lower().endswith(".gguf"):
        return base[: -len(".gguf")]
    return base or entry


def _strip_gguf_suffix(s: str) -> str:
    t = (s or "").strip()
    if len(t) > 5 and t.lower().endswith(".gguf"):
        return t[: -len(".gguf")]
    return t


def _resolve_llamacpp_map_key(model_id: str, table: Dict[str, str]) -> Optional[str]:
    """
    Map client ``request.model`` to the canonical key in ``llamacpp_*_model_map``
    (from ``Models.Items`` Id → LocalPath). Matches: exact id, case-insensitive id,
    id vs basename(.gguf), or model string equal to configured LocalPath (expanded).
    """
    if not model_id or not table:
        return None
    mid = model_id.strip()
    if mid in table:
        return mid
    ml = mid.lower()
    for k in table:
        if k.lower() == ml:
            return k
    mid_stem = _strip_gguf_suffix(mid).lower()
    for k in table:
        if _strip_gguf_suffix(k).lower() == mid_stem:
            return k
    mid_exp = os.path.normpath(os.path.expanduser(os.path.expandvars(mid)))
    for k, v in table.items():
        ve = os.path.normpath(os.path.expanduser(os.path.expandvars((v or "").strip())))
        if mid_exp == ve or mid == v.strip():
            return k
    return None


class KTBackend:
    """
    Lazy backend selector + model router.

    vLLM logic is delegated to `VllmEngine` in `gpu_backend.py`.
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._selected: Optional[str] = None
        self._backend_info: Optional[BackendInfo] = None

        self._vllm_engine: Optional[VllmEngine] = None

        self._llamacpp_model_map: Dict[str, str] = {}
        self._llamacpp_embedding_model_map: Dict[str, str] = {}

        self._llamacpp_ifaces: Dict[str, Any] = {}
        self._llamacpp_embedding_ifaces: Dict[str, Any] = {}

    @staticmethod
    def _has_cuda() -> bool:
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def _load_if_needed(self) -> None:
        if self._selected is not None:
            return

        desired = self._settings.backend
        if desired not in ("auto", "sglang", "vllm", "llamacpp", "router"):
            raise RuntimeError(f"Unsupported BACKEND: {desired}")

        if desired == "auto":
            if self._has_cuda() and self._settings.sglang_base_url:
                desired = "sglang"
            elif self._has_cuda() and (
                self._settings.vllm_model_paths
                or self._settings.vllm_chat_bindings
                or self._settings.vllm_embed_bindings
            ) and vllm_available():
                desired = "vllm"
            elif self._settings.llamacpp_model_paths:
                desired = "llamacpp"
            elif self._settings.remote_endpoint_count > 0:
                desired = "router"
            else:
                desired = "llamacpp"

        if desired == "router":
            if self._settings.remote_endpoint_count <= 0:
                raise RuntimeError("router backend requires at least one RemoteModels entry")
            default_id = self._settings.model_name or "router"
            self._selected = "router"
            self._backend_info = BackendInfo(backend_type="router", default_model_id=default_id)
            return

        if desired == "sglang":
            default_id = self._settings.model_name or "sglang"
            self._selected = "sglang"
            self._backend_info = BackendInfo(backend_type="sglang", default_model_id=default_id)
            return

        if desired == "vllm":
            self._vllm_engine = VllmEngine(self._settings)
            default_id = self._vllm_engine.load_model_maps()
            self._selected = "vllm"
            self._backend_info = BackendInfo(backend_type="vllm", default_model_id=default_id)
            return

        if desired == "llamacpp":
            from llamacpp_backend import llamacpp_available  # lazy import

            if not llamacpp_available():
                raise RuntimeError("llama-cpp-python not available. Install with: pip install llama-cpp-python")

            if self._settings.llamacpp_chat_bindings:
                for logical_id, entry in self._settings.llamacpp_chat_bindings:
                    if logical_id in self._llamacpp_model_map:
                        raise RuntimeError(f"Duplicate llama-cpp model id: {logical_id}")
                    self._llamacpp_model_map[logical_id] = expand_model_entry(entry)
            else:
                for entry in self._settings.llamacpp_model_paths:
                    e = expand_model_entry(entry)
                    mid = _llamacpp_model_id_from_entry(e)
                    if mid in self._llamacpp_model_map:
                        raise RuntimeError(f"Duplicate llama-cpp model id: {mid}")
                    self._llamacpp_model_map[mid] = e

            if self._settings.llamacpp_embed_bindings:
                for logical_id, entry in self._settings.llamacpp_embed_bindings:
                    if logical_id in self._llamacpp_embedding_model_map:
                        raise RuntimeError(f"Duplicate llama-cpp embedding model id: {logical_id}")
                    self._llamacpp_embedding_model_map[logical_id] = expand_model_entry(entry)
            else:
                for entry in self._settings.llamacpp_embedding_model_paths:
                    e = expand_model_entry(entry)
                    mid = _llamacpp_model_id_from_entry(e)
                    if mid in self._llamacpp_embedding_model_map:
                        raise RuntimeError(f"Duplicate llama-cpp embedding model id: {mid}")
                    self._llamacpp_embedding_model_map[mid] = e

            default_id = self._settings.model_name or (
                list(self._llamacpp_model_map.keys())[0] if self._llamacpp_model_map else "llamacpp"
            )
            self._selected = "llamacpp"
            self._backend_info = BackendInfo(backend_type="llamacpp", default_model_id=default_id)
            return

        raise RuntimeError(f"Unsupported backend: {desired}")

    def selected_backend(self) -> str:
        self._load_if_needed()
        assert self._selected is not None
        return self._selected

    def info(self) -> BackendInfo:
        self._load_if_needed()
        assert self._backend_info is not None
        return self._backend_info

    @staticmethod
    def _merge_unique_ids(*groups: List[str]) -> List[str]:
        seen: set[str] = set()
        out: List[str] = []
        for g in groups:
            for mid in g:
                if mid not in seen:
                    seen.add(mid)
                    out.append(mid)
        return out

    def list_llm_models(self) -> List[str]:
        self._load_if_needed()
        assert self._backend_info is not None
        if self._selected == "vllm":
            assert self._vllm_engine is not None
            return self._vllm_engine.list_llm_models()
        if self._selected == "llamacpp":
            return list(self._llamacpp_model_map.keys())
        if self._selected == "router":
            return []
        return [self._backend_info.default_model_id]

    def list_embedding_models(self) -> List[str]:
        self._load_if_needed()
        assert self._backend_info is not None
        if self._selected == "vllm":
            assert self._vllm_engine is not None
            return self._vllm_engine.list_embedding_models()
        if self._selected == "llamacpp":
            if self._llamacpp_embedding_model_map:
                return list(self._llamacpp_embedding_model_map.keys())
            return list(self._llamacpp_model_map.keys())
        if self._selected == "router":
            return []
        return [self._backend_info.default_model_id]

    def list_models(self) -> List[str]:
        self._load_if_needed()
        assert self._backend_info is not None
        if self._selected == "sglang":
            return [self._backend_info.default_model_id]
        if self._selected == "vllm":
            assert self._vllm_engine is not None
            return self._vllm_engine.list_models()
        if self._selected == "llamacpp":
            return self._merge_unique_ids(
                list(self._llamacpp_model_map.keys()),
                list(self._llamacpp_embedding_model_map.keys()),
            )
        if self._selected == "router":
            return []
        return [self._backend_info.default_model_id]

    def embedding_model_is_allowed(self, model_id: str) -> bool:
        """True if ``model_id`` resolves to a local embedding-capable model (incl. aliases / path form)."""
        self._load_if_needed()
        assert self._backend_info is not None
        if self._selected == "vllm":
            assert self._vllm_engine is not None
            return model_id.strip() in self._vllm_engine.list_embedding_models()
        if self._selected == "llamacpp":
            if model_id.strip() in self.list_embedding_models():
                return True
            return (
                _resolve_llamacpp_map_key(model_id, self._llamacpp_embedding_model_map) is not None
                or _resolve_llamacpp_map_key(model_id, self._llamacpp_model_map) is not None
            )
        return model_id.strip() in self.list_embedding_models()

    def _get_llamacpp_iface(self, model_id: str) -> Any:
        self._load_if_needed()
        assert self._selected == "llamacpp"

        key = _resolve_llamacpp_map_key(model_id, self._llamacpp_model_map)
        if key is None:
            raise ValueError(f"Unknown llama-cpp model id: {model_id}")
        if key not in self._llamacpp_ifaces:
            from llamacpp_backend import _LlamaCppInterface

            # Chat/completions must load with embedding=False so llama.cpp does not build the
            # embedding compute path on every token (slow + "embeddings required ... overriding" logs).
            # Use /v1/embeddings → _get_llamacpp_embedding_iface for embed (separate Llama when needed).
            self._llamacpp_ifaces[key] = _LlamaCppInterface(
                self._settings,
                self._llamacpp_model_map[key],
                force_embedding=False,
            )
        return self._llamacpp_ifaces[key]

    def _resolve_llamacpp_embedding_entry(self, model_id: str) -> str:
        k = _resolve_llamacpp_map_key(model_id, self._llamacpp_embedding_model_map)
        if k is not None:
            return self._llamacpp_embedding_model_map[k]
        k = _resolve_llamacpp_map_key(model_id, self._llamacpp_model_map)
        if k is not None:
            return self._llamacpp_model_map[k]
        raise ValueError(f"Unknown llama-cpp embedding model id: {model_id}")

    def _get_llamacpp_embedding_iface(self, model_id: str) -> Any:
        self._load_if_needed()
        assert self._selected == "llamacpp"
        entry = self._resolve_llamacpp_embedding_entry(model_id)
        k_emb = _resolve_llamacpp_map_key(model_id, self._llamacpp_embedding_model_map)
        k_chat = _resolve_llamacpp_map_key(model_id, self._llamacpp_model_map)
        cache_key = k_emb or k_chat
        assert cache_key is not None
        if cache_key not in self._llamacpp_embedding_ifaces:
            from llamacpp_backend import _LlamaCppInterface

            only_embed = (
                cache_key in self._llamacpp_embedding_model_map
                and cache_key not in self._llamacpp_model_map
            )
            n_ctx = (
                self._settings.llamacpp_embedding_n_ctx
                if only_embed
                else self._settings.llamacpp_n_ctx
            )
            iface = _LlamaCppInterface(
                self._settings,
                entry,
                n_ctx=n_ctx,
                force_embedding=True,
            )
            self._llamacpp_embedding_ifaces[cache_key] = iface
            # Do not replace _llamacpp_ifaces[cache_key]: chat uses embedding=False; embed uses this iface.
        return self._llamacpp_embedding_ifaces[cache_key]

    async def chat_inference(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        *,
        temperature: Optional[float],
        top_p: Optional[float],
        max_tokens: Optional[int],
        max_completion_tokens: Optional[int],
        request_id: str,
    ) -> AsyncIterator[Tuple[str, Optional[str]]]:
        backend = self.selected_backend()
        if backend == "sglang":
            raise RuntimeError("sglang chat is handled by proxy in app.py")

        if backend == "vllm":
            assert self._vllm_engine is not None
            async for item in self._vllm_engine.chat_inference(
                model,
                messages,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                max_completion_tokens=max_completion_tokens,
                request_id=request_id,
            ):
                yield item
            return

        if backend == "llamacpp":
            iface = self._get_llamacpp_iface(model)
            async for token, finish_reason in iface.inference(
                messages, request_id, temperature, top_p, max_tokens, max_completion_tokens
            ):
                yield token or "", finish_reason
            return

        if backend == "router":
            raise RuntimeError("router backend serves only RemoteModels; use HTTP proxy in app.py")

        raise RuntimeError(f"Unsupported backend: {backend}")

    async def completion_inference(
        self,
        model: str,
        prompt: str,
        *,
        temperature: Optional[float],
        top_p: Optional[float],
        max_tokens: Optional[int],
        max_completion_tokens: Optional[int],
        request_id: str,
    ) -> AsyncIterator[Tuple[str, Optional[str]]]:
        backend = self.selected_backend()
        if backend == "sglang":
            raise RuntimeError("sglang completions are handled by proxy in app.py")

        if backend == "vllm":
            assert self._vllm_engine is not None
            async for item in self._vllm_engine.completion_inference(
                model,
                prompt,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                max_completion_tokens=max_completion_tokens,
                request_id=request_id,
            ):
                yield item
            return

        if backend == "llamacpp":
            iface = self._get_llamacpp_iface(model)
            async for token, finish_reason in iface.inference(
                prompt, request_id, temperature, top_p, max_tokens, max_completion_tokens
            ):
                yield token or "", finish_reason
            return

        if backend == "router":
            raise RuntimeError("router backend serves only RemoteModels; use HTTP proxy in app.py")

        raise RuntimeError(f"Unsupported backend: {backend}")

    async def create_embeddings(self, model: str, texts: List[str]) -> List[List[float]]:
        backend = self.selected_backend()
        if backend == "sglang":
            raise RuntimeError("sglang embeddings are handled by proxy in app.py")
        if backend == "vllm":
            assert self._vllm_engine is not None
            return await self._vllm_engine.create_embeddings(model, texts)
        if backend == "llamacpp":
            iface = self._get_llamacpp_embedding_iface(model)
            return await iface.embed(texts)
        if backend == "router":
            raise RuntimeError("router backend serves only RemoteModels; use HTTP proxy in app.py")
        raise RuntimeError(f"Unsupported backend: {backend}")


def new_request_id(prefix: str = "chatcmpl") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:24]}"


def openai_now() -> int:
    return int(time.time())
