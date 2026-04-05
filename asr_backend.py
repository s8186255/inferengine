"""
Qwen ASR backend: transformers, vLLM, or proxy (SGLang/external).
Local loading: transformers (CPU/single GPU) or vLLM (Qwen3ASRModel.LLM on GPU).
"""
from __future__ import annotations

import asyncio
import logging
import os
import warnings
from typing import Any, Dict, Optional

from config import Settings

_asr_model: Any = None
_asr_use_vllm: bool = False
_asr_runtime_quiet_done: bool = False


def _configure_asr_runtime_quiet() -> None:
    """
    ASR pulls qwen-asr → transformers and optional nagisa; they log/ warn loudly on success paths.

    - nagisa: invalid ``\\(`` / ``\\)`` string literals → SyntaxWarning on Python 3.12+ (unfixed upstream).
    - transformers: generation flag hints, ``pad_token_id`` info — respect ``TRANSFORMERS_VERBOSITY`` when set.
    """
    global _asr_runtime_quiet_done
    if _asr_runtime_quiet_done:
        return
    _asr_runtime_quiet_done = True
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    warnings.filterwarnings(
        "ignore",
        message=r"invalid escape sequence",
        category=SyntaxWarning,
    )
    for name in (
        "transformers",
        "transformers.generation",
        "transformers.modeling_utils",
    ):
        logging.getLogger(name).setLevel(logging.ERROR)
    try:
        from transformers import logging as hf_logging  # type: ignore[import-untyped]

        hf_logging.set_verbosity_error()
    except Exception:
        pass


def _expand_path(p: str) -> str:
    s = (p or "").strip()
    if not s:
        return s
    return os.path.normpath(os.path.expanduser(os.path.expandvars(s)))


def _is_hf_checkpoint_dir(p: str) -> bool:
    return os.path.isdir(p) and os.path.isfile(os.path.join(p, "config.json"))


def _get_asr_model_paths(settings: Settings) -> tuple[str, str]:
    raw = (settings.qwen_asr_model_dir or "").strip()
    env_fallback = os.environ.get("LOCAL_LLM_MODEL_DIR", "/home/saq/models")

    # QwenModelDir = ASR 权重根目录（含 config.json），例如 ~/models/Qwen3-ASR-0.6B
    if raw:
        asr_cand = _expand_path(raw)
        if _is_hf_checkpoint_dir(asr_cand):
            parent = os.path.dirname(asr_cand)
            fa_local = os.path.join(parent, "Qwen3-ForcedAligner-0.6B")
            fa = fa_local if os.path.isdir(fa_local) else "Qwen/Qwen3-ForcedAligner-0.6B"
            return asr_cand, fa
        model_base = asr_cand
    else:
        model_base = _expand_path(env_fallback)

    if not model_base:
        model_base = _expand_path(env_fallback)

    asr = "Qwen/Qwen3-ASR-1.7B"
    for name in ("Qwen3-ASR-1.7B", "Qwen3-ASR-0.6B"):
        asr_local = os.path.join(model_base, name)
        if os.path.isdir(asr_local):
            asr = asr_local
            break
    fa_local = os.path.join(model_base, "Qwen3-ForcedAligner-0.6B")
    fa = fa_local if os.path.isdir(fa_local) else "Qwen/Qwen3-ForcedAligner-0.6B"
    return asr, fa


def _vllm_available() -> bool:
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        import vllm  # noqa: F401
        return True
    except Exception:
        return False


def _resolve_asr_backend(settings: Settings) -> str:
    desired = (settings.asr_backend or "auto").strip().lower()
    if desired == "proxy":
        return "proxy"
    if desired == "transformers":
        return "transformers"
    if desired == "vllm":
        return "vllm" if _vllm_available() else "transformers"
    # auto
    if settings.asr_base_url:
        return "proxy"
    if getattr(settings, "asr_force_transformers", False):
        return "transformers"
    if _vllm_available():
        return "vllm"
    return "transformers"


def _load_asr_model(settings: Settings) -> tuple[Any, bool]:
    global _asr_model, _asr_use_vllm
    if _asr_model is not None:
        return _asr_model, _asr_use_vllm
    _configure_asr_runtime_quiet()
    try:
        import torch
        from qwen_asr import Qwen3ASRModel
    except ImportError as e:
        raise RuntimeError("qwen-asr and torch required for local ASR; pip install qwen-asr torch") from e
    asr_path, fa_path = _get_asr_model_paths(settings)
    use_cuda = torch.cuda.is_available()
    gpu_util = float(os.environ.get("VLLM_GPU_MEMORY_UTILIZATION", "0.7"))
    if use_cuda and _vllm_available() and not getattr(settings, "asr_force_transformers", False):
        try:
            _asr_model = Qwen3ASRModel.LLM(
                model=asr_path,
                gpu_memory_utilization=gpu_util,
                max_inference_batch_size=128,
                max_new_tokens=4096,
                forced_aligner=fa_path,
                forced_aligner_kwargs=dict(dtype=torch.bfloat16, device_map="cuda:0"),
            )
            _asr_use_vllm = True
        except Exception:
            _asr_use_vllm = False
            _asr_model = Qwen3ASRModel.from_pretrained(
                asr_path,
                dtype=torch.float32,
                device_map="cpu",
                max_inference_batch_size=1,
                max_new_tokens=256,
            )
    else:
        _asr_model = Qwen3ASRModel.from_pretrained(
            asr_path,
            dtype=torch.float32,
            device_map="cpu",
            max_inference_batch_size=1,
            max_new_tokens=256,
        )
    return _asr_model, _asr_use_vllm


def _transcribe_sync(audio_path: str, language: Optional[str], settings: Settings) -> str:
    model, _ = _load_asr_model(settings)
    return_ts = _asr_use_vllm
    results = model.transcribe(
        audio=audio_path,
        language=language,
        return_time_stamps=return_ts,
    )
    if not results:
        return ""
    r = results[0]
    return (getattr(r, "text", None) or str(r)).strip()


async def transcribe(audio_path: str, language: Optional[str], settings: Settings) -> Dict[str, Any]:
    """Async transcribe; returns OpenAI-style {"text": "..."}."""
    text = await asyncio.to_thread(_transcribe_sync, audio_path, language, settings)
    return {"text": text}


def get_asr_backend(settings: Settings) -> str:
    return _resolve_asr_backend(settings)
