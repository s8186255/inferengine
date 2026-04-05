"""
In-process vLLM integration (GPU): multi-model, lazy-loaded engines per `request.model`.

This module handles only vLLM. Orchestration with other backends lives in `llm_backend.py`.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from config import Settings


def vllm_available() -> bool:
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        import vllm  # noqa: F401

        return True
    except Exception:
        return False


def vllm_model_id_from_dir(model_dir: str) -> str:
    return os.path.basename(model_dir.rstrip("/\\")) or model_dir


def _build_vllm_llm_kwargs(
    settings: Settings,
    model_path: str,
    model_id: str,
    *,
    task: Optional[str] = None,
) -> Dict[str, Any]:
    """Merge global Settings + optional per-model ``Models.Items[].Vllm`` overrides for ``vllm.LLM``."""
    kw: Dict[str, Any] = {
        "model": model_path,
        "trust_remote_code": settings.vllm_trust_remote_code,
        "gpu_memory_utilization": settings.vllm_gpu_memory_utilization,
        "tensor_parallel_size": settings.vllm_tensor_parallel_size,
        "swap_space": settings.vllm_swap_space,
    }
    if task:
        kw["task"] = task
    if (settings.vllm_dtype or "").strip():
        kw["dtype"] = settings.vllm_dtype.strip()
    if settings.vllm_max_model_len is not None:
        kw["max_model_len"] = int(settings.vllm_max_model_len)
    if settings.vllm_enforce_eager:
        kw["enforce_eager"] = True
    overrides = settings.vllm_per_model_options.get(model_id)
    if overrides is not None:
        for key, val in overrides.items():
            if val is not None:
                kw[key] = val
    return kw


class _VLLMInterface:
    """In-process vLLM engine for ONE model."""

    def __init__(self, settings: Settings, model_path: str, model_id: str):
        from vllm import LLM

        llm_kw = _build_vllm_llm_kwargs(settings, model_path, model_id, task=None)
        self._llm = LLM(**llm_kw)
        self._tokenizer = self._llm.get_tokenizer()
        self._settings = settings

    def _messages_to_prompt(self, messages: List[Dict[str, Any]]) -> str:
        if hasattr(self._tokenizer, "apply_chat_template"):
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        parts = []
        for m in messages:
            role = m.get("role", "user")
            content = (m.get("content") or m.get("text") or "")
            if role == "system":
                parts.append(f"System: {content}\n")
            elif role == "user":
                parts.append(f"User: {content}\n")
            elif role == "assistant":
                parts.append(f"Assistant: {content}\n")
        parts.append("Assistant: ")
        return "".join(parts)

    async def inference(
        self,
        local_messages: Any,
        thread_id: str,
        temperature: Optional[float],
        top_p: Optional[float],
        max_tokens: Optional[int],
        max_completion_tokens: Optional[int],
    ) -> AsyncIterator[Tuple[str, Optional[str]]]:
        if isinstance(local_messages, list):
            prompt = self._messages_to_prompt(local_messages)
        else:
            prompt = str(local_messages)

        max_tok = int(max_tokens or max_completion_tokens or self._settings.max_new_tokens)
        temp = float(temperature if temperature is not None else 0.7)
        top_p_val = float(top_p if top_p is not None else 1.0)

        def _run() -> str:
            from vllm import SamplingParams

            sp = SamplingParams(max_tokens=max_tok, temperature=temp, top_p=top_p_val)
            outs = self._llm.generate([prompt], sp)
            return outs[0].outputs[0].text or ""

        text = await asyncio.to_thread(_run)
        yield (text or "", "stop")


class _VLLMEmbedInterface:
    """In-process vLLM engine for embeddings (task=embed). Separate from chat LLM."""

    def __init__(self, settings: Settings, model_path: str, model_id: str):
        from vllm import LLM

        llm_kw = _build_vllm_llm_kwargs(settings, model_path, model_id, task="embed")
        self._llm = LLM(**llm_kw)
        self._settings = settings

    @staticmethod
    def _extract_vec(o: Any) -> List[float]:
        if hasattr(o, "outputs") and o.outputs is not None:
            emb = getattr(o.outputs, "embedding", None)
            if emb is not None:
                return [float(x) for x in emb]
        if isinstance(o, dict):
            emb = o.get("embedding")
            if emb is None:
                d0 = o.get("data")
                if isinstance(d0, list) and d0 and isinstance(d0[0], dict):
                    emb = d0[0].get("embedding")
            if emb is not None:
                return [float(x) for x in emb]
        return []

    def _embed_sync(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        outs = self._llm.embed(texts)
        result: List[List[float]] = []
        for o in outs:
            result.append(self._extract_vec(o))
        while len(result) < len(texts):
            result.append([])
        return result[: len(texts)]

    async def embed(self, texts: List[str]) -> List[List[float]]:
        return await asyncio.to_thread(self._embed_sync, texts)


class VllmEngine:
    """Registers model paths from settings and serves chat / completion / embeddings via vLLM."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._vllm_model_map: Dict[str, str] = {}
        self._vllm_embedding_model_map: Dict[str, str] = {}
        self._vllm_ifaces: Dict[str, _VLLMInterface] = {}
        self._vllm_embed_ifaces: Dict[str, _VLLMEmbedInterface] = {}

    @staticmethod
    def ensure_ready(settings: Settings) -> None:
        try:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("vLLM requires CUDA. Use llamacpp backend for CPU.")
        except RuntimeError:
            raise
        except Exception as e:
            raise RuntimeError(f"vLLM CUDA check failed: {e}") from e
        if not vllm_available():
            raise RuntimeError("vLLM not available. Install with: pip install vllm")

    def load_model_maps(self) -> str:
        self.ensure_ready(self._settings)
        self._vllm_model_map.clear()
        self._vllm_embedding_model_map.clear()

        if self._settings.vllm_chat_bindings:
            for logical_id, path in self._settings.vllm_chat_bindings:
                if logical_id in self._vllm_model_map:
                    raise RuntimeError(f"Duplicate vLLM model id: {logical_id}")
                self._vllm_model_map[logical_id] = path
        else:
            for p in self._settings.vllm_model_paths:
                mid = vllm_model_id_from_dir(p)
                if mid in self._vllm_model_map:
                    raise RuntimeError(f"Duplicate vLLM model id: {mid}")
                self._vllm_model_map[mid] = p

        if self._settings.vllm_embed_bindings:
            for logical_id, path in self._settings.vllm_embed_bindings:
                if logical_id in self._vllm_embedding_model_map:
                    raise RuntimeError(f"Duplicate vLLM embedding model id: {logical_id}")
                self._vllm_embedding_model_map[logical_id] = path
        else:
            for p in self._settings.vllm_embedding_model_paths:
                mid = vllm_model_id_from_dir(p)
                if mid in self._vllm_embedding_model_map:
                    raise RuntimeError(f"Duplicate vLLM embedding model id: {mid}")
                self._vllm_embedding_model_map[mid] = p

        return self._settings.model_name or (
            list(self._vllm_model_map.keys())[0] if self._vllm_model_map else "vllm"
        )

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
        return list(self._vllm_model_map.keys())

    def list_embedding_models(self) -> List[str]:
        if self._vllm_embedding_model_map:
            return list(self._vllm_embedding_model_map.keys())
        return list(self._vllm_model_map.keys())

    def list_models(self) -> List[str]:
        return self._merge_unique_ids(
            list(self._vllm_model_map.keys()),
            list(self._vllm_embedding_model_map.keys()),
        )

    def _get_iface(self, model_id: str) -> _VLLMInterface:
        if model_id not in self._vllm_model_map:
            raise ValueError(f"Unknown vLLM model id: {model_id}")
        if model_id not in self._vllm_ifaces:
            self._vllm_ifaces[model_id] = _VLLMInterface(
                self._settings, self._vllm_model_map[model_id], model_id
            )
        return self._vllm_ifaces[model_id]

    def _resolve_embedding_path(self, model_id: str) -> str:
        if model_id in self._vllm_embedding_model_map:
            return self._vllm_embedding_model_map[model_id]
        if model_id in self._vllm_model_map:
            return self._vllm_model_map[model_id]
        raise ValueError(f"Unknown vLLM embedding model id: {model_id}")

    def _get_embed_iface(self, model_id: str) -> _VLLMEmbedInterface:
        path = self._resolve_embedding_path(model_id)
        if model_id not in self._vllm_embed_ifaces:
            self._vllm_embed_ifaces[model_id] = _VLLMEmbedInterface(self._settings, path, model_id)
        return self._vllm_embed_ifaces[model_id]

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
        iface = self._get_iface(model)
        async for token, finish_reason in iface.inference(
            messages, request_id, temperature, top_p, max_tokens, max_completion_tokens
        ):
            yield token or "", finish_reason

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
        iface = self._get_iface(model)
        async for token, finish_reason in iface.inference(
            prompt, request_id, temperature, top_p, max_tokens, max_completion_tokens
        ):
            yield token or "", finish_reason

    async def create_embeddings(self, model: str, texts: List[str]) -> List[List[float]]:
        iface = self._get_embed_iface(model)
        return await iface.embed(texts)
