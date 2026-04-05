"""
CosyVoice TTS (local): SFT speakers and zero-shot voice slots from ``/v1/audio/tts/clone``.

Requires the FunAudioLLM CosyVoice package and its dependencies (torch, torchaudio, modelscope, …).
"""
from __future__ import annotations

import asyncio
import io
import os
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from config import Settings

_model_lock = threading.Lock()
_model: Any = None
_model_dir_loaded: str = ""

_MAX_CLONES = 64
_CLONE_LOCK = threading.Lock()
# voice_id -> slot (prompt wav kept on disk until evicted)
_clone_registry: Dict[str, "_CloneSlot"] = {}
_clone_insert_order: List[str] = []


@dataclass
class _CloneSlot:
    prompt_wav_path: str
    prompt_text: str
    created_mono: float


def _evict_oldest_clone() -> None:
    if not _clone_insert_order:
        return
    old_id = _clone_insert_order.pop(0)
    slot = _clone_registry.pop(old_id, None)
    if slot and os.path.isfile(slot.prompt_wav_path):
        try:
            os.unlink(slot.prompt_wav_path)
        except OSError:
            pass
    try:
        m = _model
        if m is not None and old_id in getattr(m.frontend, "spk2info", {}):
            del m.frontend.spk2info[old_id]
    except Exception:
        pass


def _ensure_cosyvoice_import_path() -> None:
    """Upstream CosyVoice has no ``pyproject.toml`` / ``setup.py``; use ``COSYVOICE_REPO`` so ``cosyvoice`` is on ``sys.path``."""
    repo = (
        os.environ.get("COSYVOICE_REPO")
        or os.environ.get("COSYVOICE_HOME")
        or ""
    ).strip()
    if not repo:
        return
    root = os.path.normpath(os.path.expanduser(os.path.expandvars(repo)))
    if not os.path.isdir(os.path.join(root, "cosyvoice")):
        return
    candidates = [
        root,
        os.path.join(root, "third_party", "Matcha-TTS"),
    ]
    for p in candidates:
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


def _require_cosyvoice(settings: Settings) -> str:
    d = (settings.cosyvoice_model_dir or "").strip()
    if not d:
        raise RuntimeError(
            "CosyVoice is not configured: add Models.Items with Provider=CosyVoice, Kind=tts, "
            "LocalPath pointing at the model directory (e.g. iic/CosyVoice-300M-SFT)."
        )
    return os.path.normpath(os.path.expanduser(os.path.expandvars(d)))


def _load_model(settings: Settings) -> Any:
    global _model, _model_dir_loaded
    model_dir = _require_cosyvoice(settings)
    if _model is not None and _model_dir_loaded == model_dir:
        return _model
    with _model_lock:
        if _model is not None and _model_dir_loaded == model_dir:
            return _model
        os.environ.setdefault("TQDM_DISABLE", "1")
        _ensure_cosyvoice_import_path()
        try:
            from cosyvoice.cli.cosyvoice import AutoModel
        except ImportError as e:
            raise RuntimeError(
                "Cannot import cosyvoice. Do one of: "
                "(A) Set env COSYVOICE_REPO to the FunAudioLLM/CosyVoice git clone root "
                "(must contain `cosyvoice/` and `third_party/Matcha-TTS` after "
                "`git submodule update --init --recursive`), then restart; "
                "(B) In that clone, same venv: install deps per upstream "
                "`pip install -r requirements.txt` — there is no `pip install -e .` "
                "(no pyproject/setup in the official repo). "
                "See https://github.com/FunAudioLLM/CosyVoice#install"
            ) from e
        _model = AutoModel(model_dir=model_dir)
        _model_dir_loaded = model_dir
        return _model


def _concat_speech_outputs(model: Any, outputs: List[Any]) -> bytes:
    import torch
    import torchaudio

    chunks = [o["tts_speech"] for o in outputs if o and "tts_speech" in o]
    if not chunks:
        return b""
    audio = torch.cat(chunks, dim=1)
    buf = io.BytesIO()
    torchaudio.save(buf, audio.cpu(), model.sample_rate, format="wav")
    return buf.getvalue()


def _ensure_default_speaker(model: Any, requested: str) -> str:
    spk = (requested or "").strip()
    if spk:
        return spk
    spks = model.list_available_spks()
    if not spks:
        raise RuntimeError("No SFT speakers in model spk2info; check CosyVoice-300M-SFT assets.")
    return spks[0]


def synthesize_sft_sync(text: str, speaker: str, settings: Settings) -> tuple[bytes, int]:
    text = (text or "").strip()
    if not text:
        raise ValueError("text is empty")
    model = _load_model(settings)
    spk = _ensure_default_speaker(model, speaker or (settings.tts_default_speaker or ""))
    outputs: List[Any] = []
    for _, out in enumerate(
        model.inference_sft(
            text,
            spk,
            stream=False,
            speed=float(os.environ.get("COSYVOICE_TTS_SPEED", "1") or "1"),
        )
    ):
        outputs.append(out)
    return _concat_speech_outputs(model, outputs), int(model.sample_rate)


def synthesize_zero_shot_sync(
    text: str,
    voice_id: str,
    settings: Settings,
) -> tuple[bytes, int]:
    text = (text or "").strip()
    if not text:
        raise ValueError("text is empty")
    vid = (voice_id or "").strip()
    if not vid:
        raise ValueError("voice_id is empty")
    with _CLONE_LOCK:
        slot = _clone_registry.get(vid)
        if slot is None:
            raise ValueError(
                f"Unknown voice_id: {vid}. Register reference audio with POST /v1/audio/tts/clone first."
            )
        prompt_text = slot.prompt_text
        prompt_wav = slot.prompt_wav_path
    model = _load_model(settings)
    outputs: List[Any] = []
    for _, out in enumerate(
        model.inference_zero_shot(
            text,
            prompt_text,
            prompt_wav,
            zero_shot_spk_id=vid,
            stream=False,
            speed=float(os.environ.get("COSYVOICE_TTS_SPEED", "1") or "1"),
        )
    ):
        outputs.append(out)
    return _concat_speech_outputs(model, outputs), int(model.sample_rate)


def register_voice_clone_sync(
    prompt_wav_path: str,
    prompt_text: str,
    settings: Settings,
) -> tuple[str, int]:
    """
    Registers reference audio with CosyVoice (``add_zero_shot_spk``) and returns (voice_id, sample_rate).
    ``prompt_text`` should be the transcript of what is spoken in ``prompt_wav_path``.
    """
    pt = (prompt_text or "").strip()
    if not pt:
        raise ValueError("prompt_text is required and should match the spoken content of the reference audio.")
    model = _load_model(settings)
    voice_id = uuid.uuid4().hex
    ok = model.add_zero_shot_spk(pt, prompt_wav_path, voice_id)
    if not ok:
        raise RuntimeError("add_zero_shot_spk failed")
    with _CLONE_LOCK:
        while len(_clone_registry) >= _MAX_CLONES and _clone_insert_order:
            _evict_oldest_clone()
        _clone_registry[voice_id] = _CloneSlot(
            prompt_wav_path=prompt_wav_path,
            prompt_text=pt,
            created_mono=time.monotonic(),
        )
        _clone_insert_order.append(voice_id)
    return voice_id, int(model.sample_rate)


async def synthesize_sft(text: str, speaker: str, settings: Settings) -> tuple[bytes, int]:
    return await asyncio.to_thread(synthesize_sft_sync, text, speaker, settings)


async def synthesize_zero_shot(text: str, voice_id: str, settings: Settings) -> tuple[bytes, int]:
    return await asyncio.to_thread(synthesize_zero_shot_sync, text, voice_id, settings)


async def register_voice_clone(prompt_wav_path: str, prompt_text: str, settings: Settings) -> tuple[str, int]:
    return await asyncio.to_thread(register_voice_clone_sync, prompt_wav_path, prompt_text, settings)


def list_speakers_sync(settings: Settings) -> Dict[str, Any]:
    """CosyVoice ``list_available_spks`` + output sample rate and configured default SFT id."""
    model = _load_model(settings)
    spks = list(model.list_available_spks())
    cfg = (settings.tts_default_speaker or "").strip()
    default = cfg if cfg else (spks[0] if spks else "")
    return {
        "object": "tts.speaker_list",
        "speakers": spks,
        "sample_rate": int(model.sample_rate),
        "default_speaker": default,
    }


async def list_speakers(settings: Settings) -> Dict[str, Any]:
    return await asyncio.to_thread(list_speakers_sync, settings)
