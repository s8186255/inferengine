"""
Appsettings-style JSON configuration (Pydantic), similar to ASP.NET Core.

Load order (each layer deep-merges over the previous):
  1) appsettings.json next to this module
  2) appsettings.{Environment}.json if APPSETTINGS_ENVIRONMENT or ASPNETCORE_ENVIRONMENT is set
  3) File path from APPSETTINGS or legacy ROUTER_CONFIG (final overlay)

Optional .env is loaded first for API_KEY, environment name, and path overrides.
If no appsettings*.json exists and no merged config, falls back to legacy env-only variables.

Local backends (LlamaCpp in-process, Vllm SDK in ``gpu_backend``, Sglang HTTP) and Http remotes can be mixed.
Checkpoint locations belong in ``Models.Items``; global vLLM SDK knobs live under ``Vllm``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional, Union

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_PACKAGE_DIR = Path(__file__).resolve().parent


# --- JSON sections (PascalCase in file; Python snake_case + alias) ---


class ServerSettings(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    port: int = Field(default=8089, alias="Port")
    api_key: str = Field(default="", alias="ApiKey")
    request_timeout_seconds: float = Field(default=300.0, alias="RequestTimeoutSeconds")
    log_requests: bool = Field(default=False, alias="LogRequests")


class InferenceSettings(BaseModel):
    model_config = ConfigDict(
        extra="ignore",
        populate_by_name=True,
        protected_namespaces=(),  # allow ModelName → model_name (OpenAI-style)
    )

    backend: str = Field(default="auto", alias="Backend")
    max_new_tokens: int = Field(default=2048, alias="MaxNewTokens")
    model_name: str = Field(default="", alias="ModelName")
    embedding_max_concurrency: int = Field(default=8, alias="EmbeddingMaxConcurrency")

    @field_validator("backend", mode="before")
    @classmethod
    def lower_backend(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v


class LlamaCppSettings(BaseModel):
    model_config = ConfigDict(
        extra="ignore",
        populate_by_name=True,
        protected_namespaces=(),
    )

    model_paths: list[str] = Field(default_factory=list, alias="ModelPaths")
    n_ctx: int = Field(default=2048, alias="NCtx")
    embedding_n_ctx: int = Field(
        default=512,
        alias="EmbeddingNCtx",
        description="Context for embedding-only GGUFs (often n_ctx_train) when not shared with chat.",
    )
    n_threads: int = Field(default=4, alias="NThreads")
    num_processes: int = Field(default=1, alias="NumProcesses")
    enable_embedding: bool = Field(default=True, alias="EnableEmbedding")
    embedding_model_paths: list[str] = Field(default_factory=list, alias="EmbeddingModelPaths")


class VllmSettings(BaseModel):
    """Global vLLM SDK options (passed to ``vllm.LLM``). Model checkpoints live in ``Models.Items`` with Provider=Vllm."""

    model_config = ConfigDict(
        extra="ignore",
        populate_by_name=True,
        protected_namespaces=(),
    )

    model_paths: list[str] = Field(default_factory=list, alias="ModelPaths")
    embedding_model_paths: list[str] = Field(default_factory=list, alias="EmbeddingModelPaths")
    gpu_memory_utilization: float = Field(default=0.9, alias="GpuMemoryUtilization")
    trust_remote_code: bool = Field(default=True, alias="TrustRemoteCode")
    tensor_parallel_size: int = Field(default=1, alias="TensorParallelSize")
    dtype: str = Field(default="", alias="Dtype")
    max_model_len: Optional[int] = Field(None, alias="MaxModelLen")
    enforce_eager: bool = Field(default=False, alias="EnforceEager")
    swap_space: float = Field(default=4.0, alias="SwapSpace")


class SglangSettings(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    base_url: str = Field(default="", alias="BaseUrl")
    api_key: str = Field(default="", alias="ApiKey")
    embedding_base_url: str = Field(default="", alias="EmbeddingBaseUrl")


_MODEL_KINDS = frozenset({"text", "multimodal", "tts", "asr", "ocr"})


def _norm_model_kind(raw: str) -> str:
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return "text"
    s = str(raw).strip().lower()
    if s in ("multiple", "multi", "vision"):
        return "multimodal"
    if s in _MODEL_KINDS:
        return s
    raise ValueError(
        f"Invalid Kind '{raw}': use text, multimodal, tts, asr, or ocr "
        "(aliases: multiple, multi, vision → multimodal)"
    )


class RemoteModelConfig(BaseModel):
    """Legacy: same shape asModels with Provider=Http."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: str = Field(alias="Id")
    base_url: str = Field(alias="BaseUrl")
    api_key: str = Field(default="", alias="ApiKey")
    api_key_env: str = Field(default="", alias="ApiKeyEnv")
    upstream_model: str = Field(default="", alias="UpstreamModel")
    capabilities: Union[list[str], str] = Field(default_factory=lambda: ["chat"], alias="Capabilities")
    kind: str = Field(default="text", alias="Kind")

    @field_validator("id", "base_url", "kind", mode="before")
    @classmethod
    def strip_str(cls, v: Any) -> Any:
        return v.strip() if isinstance(v, str) else v

    @field_validator("kind", mode="after")
    @classmethod
    def normalize_remote_kind(cls, v: str) -> str:
        return _norm_model_kind(v or "text")


class VllmItemOptions(BaseModel):
    """Per-model overrides for ``vllm.LLM`` (merged over global ``Vllm`` section). All fields optional."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    gpu_memory_utilization: Optional[float] = Field(None, alias="GpuMemoryUtilization")
    trust_remote_code: Optional[bool] = Field(None, alias="TrustRemoteCode")
    tensor_parallel_size: Optional[int] = Field(None, alias="TensorParallelSize")
    dtype: Optional[str] = Field(None, alias="Dtype")
    max_model_len: Optional[int] = Field(None, alias="MaxModelLen")
    enforce_eager: Optional[bool] = Field(None, alias="EnforceEager")
    swap_space: Optional[float] = Field(None, alias="SwapSpace")


class ModelItemConfig(BaseModel):
    """
    Unified catalog entry: logical Id (client / display name) maps to local path or HTTP upstream.
    SGLang CLI servers use Provider=Http with BaseUrl pointing at that server.
    Provider=Local + Kind ocr: LocalPath optional (in-process PaddleOCR via SDK; gate with Enabled / Id).
    Provider=Local + Kind asr|tts: LocalPath is the on-device model directory (catalog + routing docs).
    Provider=Transformers + Kind asr: LocalPath = Qwen3-ASR checkpoint dir (config.json); uses HuggingFace ``transformers`` (see ``asr_backend``), not vLLM.
    Provider=CosyVoice + Kind tts: LocalPath = CosyVoice model dir (e.g. iic/CosyVoice-300M-SFT); UpstreamModel = default SFT speaker id (e.g. 中文女).
    Provider=Vllm: LocalPath is HuggingFace id or local directory for in-process vLLM (``gpu_backend``).

    Kind: text | multimodal | tts | asr | ocr — exposed on GET /v1/models as \"kind\" for routing UIs.
    tts/asr/ocr may be catalog-only (Capabilities: []) until dedicated endpoints wire to them.
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: str = Field(alias="Id")
    enabled: bool = Field(default=True, alias="Enabled")
    provider: str = Field(alias="Provider")
    kind: str = Field(default="text", alias="Kind")
    local_path: str = Field(default="", alias="LocalPath")
    base_url: str = Field(default="", alias="BaseUrl")
    api_key: str = Field(default="", alias="ApiKey")
    api_key_env: str = Field(default="", alias="ApiKeyEnv")
    upstream_model: str = Field(default="", alias="UpstreamModel")
    capabilities: Optional[Union[list[str], str]] = Field(default=None, alias="Capabilities")
    vllm: Optional[VllmItemOptions] = Field(
        default=None,
        alias="Vllm",
        description="Optional vLLM SDK overrides for this model id.",
    )

    @field_validator("id", "provider", "local_path", "base_url", "upstream_model", "kind", mode="before")
    @classmethod
    def strip_fields(cls, v: Any) -> Any:
        return v.strip() if isinstance(v, str) else v

    @field_validator("kind", mode="after")
    @classmethod
    def normalize_kind(cls, v: str) -> str:
        return _norm_model_kind(v)


class AsrSettings(BaseModel):
    """
    Optional legacy / env overrides. Prefer ``Models.Items`` with ``Kind=asr``:
    ``Provider=Transformers`` (local Qwen3-ASR + ``LocalPath``) or ``Provider=Http`` (``BaseUrl`` proxy).
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    backend: str = Field(default="auto", alias="Backend")
    base_url: str = Field(default="", alias="BaseUrl")
    qwen_model_dir: str = Field(default="", alias="QwenModelDir")

    @field_validator("backend", mode="before")
    @classmethod
    def lower_b(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v


class OcrSettings(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    paddle_lang: str = Field(default="ch", alias="PaddleLang")
    paddle_model_dir: str = Field(default="", alias="PaddleModelDir")

    @field_validator("paddle_lang", mode="before")
    @classmethod
    def lower_lang(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v


class AppSettings(BaseModel):
    """Root document validated from merged JSON (dotnet-style appsettings)."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    server: ServerSettings = Field(default_factory=ServerSettings, alias="Server")
    inference: InferenceSettings = Field(default_factory=InferenceSettings, alias="Inference")
    llamacpp: LlamaCppSettings = Field(default_factory=LlamaCppSettings, alias="LlamaCpp")
    vllm: VllmSettings = Field(default_factory=VllmSettings, alias="Vllm")
    sglang: SglangSettings = Field(default_factory=SglangSettings, alias="Sglang")
    remote_models: list[RemoteModelConfig] = Field(default_factory=list, alias="RemoteModels")
    models: list[ModelItemConfig] = Field(default_factory=list, alias="Models")
    asr: AsrSettings = Field(default_factory=AsrSettings, alias="Asr")
    ocr: OcrSettings = Field(default_factory=OcrSettings, alias="Ocr")

    @field_validator("remote_models", mode="before")
    @classmethod
    def _coerce_remote_models(cls, v: Any) -> Any:
        """Allow RemoteModels as a JSON array or as { \"Items\": [...] } (with optional _Help alongside)."""
        if v is None:
            return []
        if isinstance(v, list):
            return v
        if isinstance(v, dict):
            items = v.get("Items")
            if items is None:
                items = v.get("items")
            return items if isinstance(items, list) else []
        return []

    @field_validator("models", mode="before")
    @classmethod
    def _coerce_models(cls, v: Any) -> Any:
        if v is None:
            return []
        if isinstance(v, list):
            return v
        if isinstance(v, dict):
            items = v.get("Items")
            if items is None:
                items = v.get("items")
            return items if isinstance(items, list) else []
        return []

    @model_validator(mode="after")
    def _unique_remote_ids(self) -> AppSettings:
        ids = [r.id for r in self.remote_models]
        if len(ids) != len(set(ids)):
            dup = [i for i in ids if ids.count(i) > 1]
            raise ValueError(f"Duplicate RemoteModels.Id values: {set(dup)}")
        return self


# --- Runtime types (unchanged for backends / FastAPI) ---


@dataclass(frozen=True)
class RemoteModelEntry:
    id: str
    base_url: str
    api_key: str = ""
    upstream_model: str = ""
    capabilities: frozenset[str] = frozenset({"chat"})
    kind: str = "text"

    def effective_upstream(self) -> str:
        u = (self.upstream_model or "").strip()
        return u if u else self.id

    def allows_chat(self) -> bool:
        return "chat" in self.capabilities

    def allows_embed(self) -> bool:
        return "embed" in self.capabilities


@dataclass(frozen=True)
class Settings:
    port: int = 8089
    api_key: str = ""
    backend: str = "auto"
    max_new_tokens: int = 2048
    model_name: str = ""
    request_timeout_s: float = 300.0
    llamacpp_model_paths: tuple[str, ...] = ()
    llamacpp_n_ctx: int = 2048
    llamacpp_embedding_n_ctx: int = 512
    llamacpp_n_threads: int = 4
    llamacpp_num_processes: int = 1
    llamacpp_enable_embedding: bool = True
    llamacpp_embedding_model_paths: tuple[str, ...] = ()
    vllm_model_paths: tuple[str, ...] = ()
    vllm_embedding_model_paths: tuple[str, ...] = ()
    vllm_gpu_memory_utilization: float = 0.9
    vllm_trust_remote_code: bool = True
    vllm_tensor_parallel_size: int = 1
    vllm_dtype: str = ""
    vllm_max_model_len: Optional[int] = None
    vllm_enforce_eager: bool = False
    vllm_swap_space: float = 4.0
    vllm_per_model_options: Mapping[str, Mapping[str, Any]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    sglang_base_url: str = ""
    sglang_api_key: str = ""
    sglang_embedding_base_url: str = ""
    embedding_max_concurrency: int = 8
    asr_backend: str = "auto"
    asr_base_url: str = ""
    qwen_asr_model_dir: str = ""
    # True when an enabled Models.Items row uses Provider=Transformers + Kind=asr (forces HF path, not vLLM).
    asr_force_transformers: bool = False
    paddleocr_lang: str = "ch"
    paddleocr_model_dir: str = ""
    log_requests: bool = False
    # Resolved RemoteModels count (for Backend=auto → router when no local engines).
    remote_endpoint_count: int = 0
    # Logical id → path for vLLM / LlamaCpp when using Models registry (ordered, unique ids).
    vllm_chat_bindings: tuple[tuple[str, str], ...] = ()
    vllm_embed_bindings: tuple[tuple[str, str], ...] = ()
    llamacpp_chat_bindings: tuple[tuple[str, str], ...] = ()
    llamacpp_embed_bindings: tuple[tuple[str, str], ...] = ()
    # Non-empty ⇒ GET /v1/models lists these enabled rows (id, kind) only (plus sglang merge rules).
    enabled_model_catalog: tuple[tuple[str, str], ...] = ()
    # Enabled Models.Items: Provider=Local, Kind=ocr — POST /v1/vision/ocr may require ``model`` when len>1.
    local_sdk_ocr_model_ids: tuple[str, ...] = ()
    # FunAudioLLM CosyVoice (Models.Items Provider=CosyVoice, Kind=tts).
    cosyvoice_model_dir: str = ""
    tts_default_speaker: str = ""


def _expand_local_model_path(raw: str) -> str:
    """Expand ``~``, environment variables, and normalize paths for ``Models.LocalPath``."""
    s = (raw or "").strip()
    if not s:
        return s
    return os.path.normpath(os.path.expanduser(os.path.expandvars(s)))


def _norm_path_tuple(paths: list[str]) -> tuple[str, ...]:
    return tuple(_expand_local_model_path(p) for p in paths if p and str(p).strip())


def _caps_from_config(cap: Union[list[str], str, None]) -> frozenset[str]:
    if cap is None:
        return frozenset({"chat"})
    if isinstance(cap, list):
        if len(cap) == 0:
            return frozenset()
        return frozenset(str(x).strip().lower() for x in cap if str(x).strip())
    if isinstance(cap, str):
        s = frozenset(x.strip().lower() for x in cap.split(",") if x.strip())
        return s if s else frozenset({"chat"})
    return frozenset({"chat"})


def _norm_provider(raw: str) -> str:
    s = (raw or "").strip().lower()
    if s in ("http", "https", "openai", "sglang", "remote"):
        return "http"
    if s in ("vllm", "gpu"):
        return "vllm"
    if s in ("llamacpp", "llama_cpp", "gguf", "cpu"):
        return "llamacpp"
    if s in ("local", "builtin", "native", "ondevice"):
        return "local"
    if s in ("transformers", "hf", "huggingface", "pytorch"):
        return "transformers"
    if s in ("cosyvoice", "cosy_voice", "funaudiollm-tts"):
        return "cosyvoice"
    return s


def _id_from_llamacpp_entry(entry: str) -> str:
    entry = entry.rstrip("/\\")
    base = os.path.basename(entry)
    if base.lower().endswith(".gguf"):
        return base[: -len(".gguf")]
    return base or entry


def _id_from_vllm_path(path: str) -> str:
    return os.path.basename(path.rstrip("/\\")) or path


def _legacy_model_items(app: AppSettings) -> list[ModelItemConfig]:
    """When Models is empty, synthesize entries from LlamaCpp / Vllm / RemoteModels sections."""
    items: list[ModelItemConfig] = []
    for r in app.remote_models:
        items.append(
            ModelItemConfig(
                id=r.id,
                enabled=True,
                provider="Http",
                kind=r.kind,
                base_url=r.base_url,
                api_key=r.api_key,
                api_key_env=r.api_key_env,
                upstream_model=r.upstream_model,
                capabilities=r.capabilities,
            )
        )
    for p in app.vllm.model_paths:
        p = str(p).strip()
        if not p:
            continue
        items.append(
            ModelItemConfig(
                id=_id_from_vllm_path(p),
                enabled=True,
                provider="Vllm",
                local_path=p,
                capabilities=["chat"],
            )
        )
    for p in app.vllm.embedding_model_paths:
        p = str(p).strip()
        if not p:
            continue
        items.append(
            ModelItemConfig(
                id=_id_from_vllm_path(p),
                enabled=True,
                provider="Vllm",
                local_path=p,
                capabilities=["embed"],
            )
        )
    for e in app.llamacpp.model_paths:
        e = str(e).strip()
        if not e:
            continue
        items.append(
            ModelItemConfig(
                id=_id_from_llamacpp_entry(e),
                enabled=True,
                provider="LlamaCpp",
                local_path=e,
                capabilities=["chat"],
            )
        )
    for e in app.llamacpp.embedding_model_paths:
        e = str(e).strip()
        if not e:
            continue
        items.append(
            ModelItemConfig(
                id=_id_from_llamacpp_entry(e),
                enabled=True,
                provider="LlamaCpp",
                local_path=e,
                capabilities=["embed"],
            )
        )
    return items


def _dedupe_registry_ids(items: list[ModelItemConfig]) -> list[ModelItemConfig]:
    seen: set[str] = set()
    out: list[ModelItemConfig] = []
    for it in items:
        if it.id in seen:
            raise ValueError(f"Duplicate Models.Id: {it.id}")
        seen.add(it.id)
        out.append(it)
    return out


def _discover_asr_from_model_items(items: list[ModelItemConfig]) -> tuple[str, str, bool]:
    """
    From enabled ``Kind=asr`` rows: (expanded_qwen_checkpoint_dir, http_base_url, force_transformers).

    ``Provider=Transformers`` supplies the local Qwen3-ASR path (``asr_force_transformers`` True).
    ``Provider=Http`` supplies ``asr_base_url`` for the proxy path (first non-empty ``BaseUrl``).
    """
    tf_dirs: list[str] = []
    http_bases: list[str] = []
    for it in items:
        if not it.enabled or it.kind != "asr":
            continue
        prov = _norm_provider(it.provider)
        if prov == "transformers":
            path = _expand_local_model_path(it.local_path or "")
            if not path:
                raise ValueError(
                    f"Models entry '{it.id}' (Provider=Transformers, Kind=asr): "
                    "LocalPath is required and must expand to a non-empty path."
                )
            tf_dirs.append(path)
        elif prov == "http":
            u = (it.base_url or "").strip().rstrip("/")
            if u:
                http_bases.append(u)
    uniq_tf = list(dict.fromkeys(tf_dirs))
    if len(uniq_tf) > 1:
        raise ValueError(
            "Models: multiple enabled Transformers ASR entries with different LocalPath; "
            "disable all but one."
        )
    qwen = uniq_tf[0] if uniq_tf else ""
    http_u = http_bases[0] if http_bases else ""
    return qwen, http_u, bool(qwen)


def _discover_cosyvoice_tts(items: list[ModelItemConfig]) -> tuple[str, str]:
    """(expanded model dir, default SFT speaker id from UpstreamModel)."""
    rows: list[tuple[str, str]] = []
    for it in items:
        if not it.enabled or it.kind != "tts":
            continue
        if _norm_provider(it.provider) != "cosyvoice":
            continue
        path = _expand_local_model_path(it.local_path or "")
        if not path:
            raise ValueError(
                f"Models entry '{it.id}' (Provider=CosyVoice, Kind=tts): "
                "LocalPath is required and must expand to a non-empty path."
            )
        spk = (it.upstream_model or "").strip()
        rows.append((path, spk))
    if not rows:
        return "", ""
    paths = [r[0] for r in rows]
    if len(set(paths)) > 1:
        raise ValueError(
            "Models: multiple enabled CosyVoice TTS entries with different LocalPath; disable all but one."
        )
    return rows[0][0], rows[0][1]


def _validate_model_item(it: ModelItemConfig) -> None:
    prov = _norm_provider(it.provider)
    if prov == "http":
        if not (it.base_url or "").strip():
            raise ValueError(f"Models entry '{it.id}': BaseUrl is required for Http / SGLang-style upstream")
    elif prov == "transformers":
        if it.kind != "asr":
            raise ValueError(
                f"Models entry '{it.id}': Provider=Transformers is only supported with Kind=asr (Qwen3-ASR)."
            )
        if not (it.local_path or "").strip():
            raise ValueError(
                f"Models entry '{it.id}': LocalPath is required for Transformers ASR "
                "(checkpoint directory with config.json on this machine)"
            )
    elif prov == "cosyvoice":
        if it.kind != "tts":
            raise ValueError(
                f"Models entry '{it.id}': Provider=CosyVoice is only supported with Kind=tts."
            )
        if not (it.local_path or "").strip():
            raise ValueError(
                f"Models entry '{it.id}': LocalPath is required for CosyVoice (model root with cosyvoice.yaml)."
            )
    elif prov in ("vllm", "llamacpp"):
        if not (it.local_path or "").strip():
            raise ValueError(
                f"Models entry '{it.id}': LocalPath is required for provider {it.provider} "
                "(directory or checkpoint path on this machine)"
            )
    elif prov == "local":
        if it.kind != "ocr" and not (it.local_path or "").strip():
            raise ValueError(
                f"Models entry '{it.id}': LocalPath is required for Local provider when Kind is not ocr "
                "(on-device model directory)"
            )
    else:
        raise ValueError(
            f"Models entry '{it.id}': unknown Provider '{it.provider}' "
            "(use Http, Vllm, LlamaCpp, Transformers, CosyVoice, or Local)"
        )


def _bindings_and_remotes_from_items(items: list[ModelItemConfig]) -> tuple[
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
    tuple[RemoteModelEntry, ...],
    tuple[tuple[str, str], ...],
]:
    vchat: list[tuple[str, str]] = []
    vembed: list[tuple[str, str]] = []
    lc_chat: list[tuple[str, str]] = []
    lc_embed: list[tuple[str, str]] = []
    remotes: list[RemoteModelEntry] = []
    catalog_rows: list[tuple[str, str]] = []
    seen_cat: set[str] = set()

    for it in items:
        if not it.enabled:
            continue
        _validate_model_item(it)
        kind = it.kind
        caps = _caps_from_config(it.capabilities)

        if kind in ("text", "multimodal"):
            if not caps.intersection({"chat", "embed", "completion"}):
                raise ValueError(
                    f"Models entry '{it.id}' (Kind={kind}): Capabilities must include chat and/or embed"
                )

        prov = _norm_provider(it.provider)
        if it.id not in seen_cat:
            seen_cat.add(it.id)
            catalog_rows.append((it.id, kind))

        routable = bool(caps.intersection({"chat", "embed", "completion"}))

        if prov == "http":
            if routable:
                key = (it.api_key or "").strip()
                if (it.api_key_env or "").strip():
                    key = (os.getenv(it.api_key_env.strip(), "") or "").strip()
                remotes.append(
                    RemoteModelEntry(
                        id=it.id,
                        base_url=(it.base_url or "").strip().rstrip("/"),
                        api_key=key,
                        upstream_model=(it.upstream_model or "").strip(),
                        capabilities=caps,
                        kind=kind,
                    )
                )
            continue

        # Local = on-device paths for ASR/TTS/OCR (catalog + docs); does not load into LlamaCpp/vLLM.
        if prov == "local":
            continue

        # Transformers = Qwen3-ASR via HuggingFace stack (see asr_backend); catalog only here.
        if prov == "transformers":
            continue

        # CosyVoice = local TTS (see tts_service); catalog only here.
        if prov == "cosyvoice":
            continue

        if not routable:
            continue

        path = _expand_local_model_path(it.local_path or "")
        if not path:
            raise ValueError(f"Models entry '{it.id}': LocalPath expands to empty after ~ / env expansion.")
        if caps.intersection({"chat", "completion"}):
            if prov == "vllm":
                vchat.append((it.id, path))
            else:
                lc_chat.append((it.id, path))
        if "embed" in caps:
            if prov == "vllm":
                vembed.append((it.id, path))
            else:
                lc_embed.append((it.id, path))

    return (
        tuple(vchat),
        tuple(vembed),
        tuple(lc_chat),
        tuple(lc_embed),
        tuple(remotes),
        tuple(catalog_rows),
    )


def _pairs_to_unique_paths(*groups: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for pairs in groups:
        for _, p in pairs:
            if p not in seen:
                seen.add(p)
                out.append(p)
    return tuple(out)


def _app_settings_to_runtime(app: AppSettings) -> tuple[Settings, tuple[RemoteModelEntry, ...]]:
    srv = app.server
    inf = app.inference
    lc = app.llamacpp
    vl = app.vllm
    sg = app.sglang
    asr = app.asr
    ocr = app.ocr

    items = list(app.models)
    if not items:
        items = _legacy_model_items(app)
    items = _dedupe_registry_ids(items)

    local_sdk_ocr_model_ids = tuple(
        it.id
        for it in items
        if it.enabled and _norm_provider(it.provider) == "local" and it.kind == "ocr"
    )

    asr_qwen_dir, asr_http_base, asr_force_tf = _discover_asr_from_model_items(items)
    legacy_qwen = (asr.qwen_model_dir or "").strip()
    legacy_http = (asr.base_url or "").strip().rstrip("/")
    effective_qwen = asr_qwen_dir or legacy_qwen
    effective_http = asr_http_base or legacy_http

    cv_dir, cv_speaker = _discover_cosyvoice_tts(items)
    if not cv_dir:
        cv_dir = (os.getenv("COSYVOICE_MODEL_DIR", "") or "").strip()
        cv_dir = os.path.normpath(os.path.expanduser(os.path.expandvars(cv_dir))) if cv_dir else ""
    if not cv_speaker:
        cv_speaker = (os.getenv("COSYVOICE_DEFAULT_SPEAKER", "") or "").strip()

    vch, vem, lch, lem, remotes, catalog = _bindings_and_remotes_from_items(items)
    vllm_paths = _pairs_to_unique_paths(vch, vem)
    vllm_embed_paths = _pairs_to_unique_paths(vem)
    lc_paths = _pairs_to_unique_paths(lch)
    lc_embed_paths = _pairs_to_unique_paths(lem)

    per_vllm_model: dict[str, dict[str, Any]] = {}
    for it in items:
        if _norm_provider(it.provider) != "vllm" or not it.enabled:
            continue
        if it.vllm is not None:
            dumped = it.vllm.model_dump(exclude_none=True)
            if dumped:
                per_vllm_model[it.id] = dumped
    vllm_per_model_proxy: Mapping[str, Mapping[str, Any]] = MappingProxyType(
        {mid: MappingProxyType(dict(opts)) for mid, opts in per_vllm_model.items()}
    )

    s = Settings(
        port=int(srv.port),
        api_key=(srv.api_key or "").strip(),
        backend=inf.backend,
        max_new_tokens=int(inf.max_new_tokens),
        model_name=(inf.model_name or "").strip(),
        request_timeout_s=float(srv.request_timeout_seconds),
        llamacpp_model_paths=lc_paths if (lch or lem) else _norm_path_tuple(lc.model_paths),
        llamacpp_n_ctx=int(lc.n_ctx),
        llamacpp_embedding_n_ctx=max(128, int(lc.embedding_n_ctx)),
        llamacpp_n_threads=int(lc.n_threads),
        llamacpp_num_processes=int(lc.num_processes),
        llamacpp_enable_embedding=bool(lc.enable_embedding),
        llamacpp_embedding_model_paths=(lc_embed_paths if (lch or lem) else _norm_path_tuple(lc.embedding_model_paths)),
        vllm_model_paths=vllm_paths if (vch or vem) else _norm_path_tuple(vl.model_paths),
        vllm_embedding_model_paths=(vllm_embed_paths if (vch or vem) else _norm_path_tuple(vl.embedding_model_paths)),
        vllm_gpu_memory_utilization=float(vl.gpu_memory_utilization),
        vllm_trust_remote_code=bool(vl.trust_remote_code),
        vllm_tensor_parallel_size=max(1, int(vl.tensor_parallel_size)),
        vllm_dtype=(vl.dtype or "").strip(),
        vllm_max_model_len=vl.max_model_len,
        vllm_enforce_eager=bool(vl.enforce_eager),
        vllm_swap_space=float(vl.swap_space),
        vllm_per_model_options=vllm_per_model_proxy,
        sglang_base_url=(sg.base_url or "").strip(),
        sglang_api_key=(sg.api_key or "").strip(),
        sglang_embedding_base_url=(sg.embedding_base_url or "").strip(),
        embedding_max_concurrency=max(1, int(inf.embedding_max_concurrency or 8)),
        asr_backend=asr.backend,
        asr_base_url=effective_http,
        qwen_asr_model_dir=effective_qwen,
        asr_force_transformers=asr_force_tf,
        paddleocr_lang=ocr.paddle_lang,
        paddleocr_model_dir=(ocr.paddle_model_dir or "").strip(),
        log_requests=bool(srv.log_requests),
        remote_endpoint_count=len(remotes),
        vllm_chat_bindings=vch,
        vllm_embed_bindings=vem,
        llamacpp_chat_bindings=lch,
        llamacpp_embed_bindings=lem,
        enabled_model_catalog=catalog,
        local_sdk_ocr_model_ids=local_sdk_ocr_model_ids,
        cosyvoice_model_dir=cv_dir,
        tts_default_speaker=cv_speaker,
    )
    return s, remotes


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in base.items():
        if str(k).startswith("_"):
            continue
        out[k] = v
    for k, v in overlay.items():
        if str(k).startswith("_"):
            continue
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _read_json_object(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a JSON object: {path}")
    return data


def _merged_appsettings_dict() -> Optional[dict[str, Any]]:
    merged: dict[str, Any] = {}
    loaded = False
    base = _PACKAGE_DIR / "appsettings.json"
    if base.is_file():
        merged = _read_json_object(base)
        loaded = True

    env_name = (
        (os.getenv("APPSETTINGS_ENVIRONMENT", "") or os.getenv("ASPNETCORE_ENVIRONMENT", "") or "")
        .strip()
    )
    if env_name:
        layered = _PACKAGE_DIR / f"appsettings.{env_name}.json"
        if layered.is_file():
            layer = _read_json_object(layered)
            merged = _deep_merge(merged, layer)
            loaded = True

    extra = (os.getenv("APPSETTINGS", "") or os.getenv("ROUTER_CONFIG", "") or "").strip()
    if extra:
        p = Path(extra)
        if not p.is_file():
            raise FileNotFoundError(f"APPSETTINGS / ROUTER_CONFIG file not found: {p}")
        layer = _read_json_object(p.resolve())
        merged = _deep_merge(merged, layer)
        loaded = True

    return merged if loaded else None


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "y", "on")


def _split_csv(value: str) -> tuple[str, ...]:
    parts: list[str] = []
    for p in (value or "").split(","):
        p = p.strip()
        if p:
            parts.append(p)
    return tuple(parts)


def _settings_from_env() -> tuple[Settings, tuple[RemoteModelEntry, ...]]:
    """Legacy: populate Settings from environment variables only."""
    _vllm_mml_raw = (os.getenv("VLLM_MAX_MODEL_LEN", "") or "").strip()
    _vllm_mml: Optional[int] = int(_vllm_mml_raw) if _vllm_mml_raw else None
    _cv_raw = (os.getenv("COSYVOICE_MODEL_DIR", "") or "").strip()
    _cv_expanded = (
        os.path.normpath(os.path.expanduser(os.path.expandvars(_cv_raw))) if _cv_raw else ""
    )
    s = Settings(
        port=int(os.getenv("PORT", "8089")),
        api_key=(os.getenv("API_KEY", "") or os.getenv("INFERENCE_ROUTER2_API_KEY", "") or "").strip(),
        backend=(os.getenv("BACKEND", "auto") or "auto").strip().lower(),
        max_new_tokens=int(os.getenv("MAX_NEW_TOKENS", "2048")),
        model_name=(os.getenv("MODEL_NAME", "") or "").strip(),
        request_timeout_s=float(os.getenv("REQUEST_TIMEOUT_S", "300")),
        llamacpp_model_paths=_split_csv(
            (os.getenv("LAMACPP_MODEL_PATHS", "") or os.getenv("LAMACPP_MODEL_PATH", "") or "").strip()
        ),
        llamacpp_n_ctx=int(os.getenv("LAMACPP_N_CTX", "2048")),
        llamacpp_embedding_n_ctx=max(
            128, int(os.getenv("LAMACPP_EMBEDDING_N_CTX", "512") or "512")
        ),
        llamacpp_n_threads=int(os.getenv("LAMACPP_N_THREADS", "4")),
        llamacpp_num_processes=int(os.getenv("LAMACPP_NUM_PROCESSES", "1")),
        llamacpp_enable_embedding=_env_bool("LAMACPP_ENABLE_EMBEDDING", default=True),
        llamacpp_embedding_model_paths=_split_csv(
            (
                os.getenv("LAMACPP_EMBEDDING_MODEL_PATHS", "")
                or os.getenv("LAMACPP_EMBEDDING_MODEL_PATH", "")
                or ""
            ).strip()
        ),
        vllm_model_paths=_split_csv(
            (os.getenv("VLLM_MODEL_PATHS", "") or os.getenv("VLLM_MODEL_PATH", "") or "").strip()
        ),
        vllm_embedding_model_paths=_split_csv(
            (
                os.getenv("VLLM_EMBEDDING_MODEL_PATHS", "")
                or os.getenv("VLLM_EMBEDDING_MODEL_PATH", "")
                or ""
            ).strip()
        ),
        vllm_gpu_memory_utilization=float(os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.9")),
        vllm_trust_remote_code=_env_bool("VLLM_TRUST_REMOTE_CODE", default=True),
        vllm_tensor_parallel_size=max(1, int(os.getenv("VLLM_TENSOR_PARALLEL_SIZE", "1") or "1")),
        vllm_dtype=(os.getenv("VLLM_DTYPE", "") or "").strip(),
        vllm_max_model_len=_vllm_mml,
        vllm_enforce_eager=_env_bool("VLLM_ENFORCE_EAGER", default=False),
        vllm_swap_space=float(os.getenv("VLLM_SWAP_SPACE", "4") or "4"),
        vllm_per_model_options=MappingProxyType({}),
        sglang_base_url=(os.getenv("SGLANG_BASE_URL", "") or "").strip(),
        sglang_api_key=(os.getenv("SGLANG_API_KEY", "") or "").strip(),
        sglang_embedding_base_url=(os.getenv("SGLANG_EMBEDDING_BASE_URL", "") or "").strip(),
        embedding_max_concurrency=max(1, int(os.getenv("EMBEDDING_MAX_CONCURRENCY", "8") or "8")),
        asr_backend=(os.getenv("ASR_BACKEND", "auto") or "auto").strip().lower(),
        asr_base_url=(os.getenv("ASR_BASE_URL", "") or "").strip(),
        qwen_asr_model_dir=(os.getenv("QWEN_ASR_MODEL_DIR", "") or "").strip(),
        asr_force_transformers=_env_bool("ASR_FORCE_TRANSFORMERS", default=False),
        paddleocr_lang=(os.getenv("PADDLEOCR_LANG", "ch") or "ch").strip().lower(),
        paddleocr_model_dir=(os.getenv("PADDLEOCR_MODEL_DIR", "") or "").strip(),
        log_requests=_env_bool("LOG_REQUESTS", default=False),
        remote_endpoint_count=0,
        vllm_chat_bindings=(),
        vllm_embed_bindings=(),
        llamacpp_chat_bindings=(),
        llamacpp_embed_bindings=(),
        enabled_model_catalog=(),
        local_sdk_ocr_model_ids=(),
        cosyvoice_model_dir=_cv_expanded,
        tts_default_speaker=(os.getenv("COSYVOICE_DEFAULT_SPEAKER", "") or "").strip(),
    )
    return s, ()


_CONFIG_CACHE: Optional[tuple[Settings, tuple[RemoteModelEntry, ...]]] = None


def get_settings_and_remotes() -> tuple[Settings, tuple[RemoteModelEntry, ...]]:
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None:
        return _CONFIG_CACHE

    load_dotenv()

    merged = _merged_appsettings_dict()
    if merged:
        app = AppSettings.model_validate(merged)
        s, remotes = _app_settings_to_runtime(app)
    else:
        s, remotes = _settings_from_env()

    env_api = (os.getenv("API_KEY", "") or os.getenv("INFERENCE_ROUTER2_API_KEY", "") or "").strip()
    if env_api:
        s = replace(s, api_key=env_api)

    _validate_settings(s, len(remotes))
    _CONFIG_CACHE = (s, remotes)
    return _CONFIG_CACHE


def get_settings() -> Settings:
    s, _ = get_settings_and_remotes()
    return s


def get_remote_models() -> tuple[RemoteModelEntry, ...]:
    _, r = get_settings_and_remotes()
    return r


def remote_model_by_id(model_id: str) -> Optional[RemoteModelEntry]:
    for e in get_remote_models():
        if e.id == model_id:
            return e
    return None


def _validate_settings(s: Settings, remote_count: int) -> None:
    has_vllm = bool(s.vllm_chat_bindings or s.vllm_embed_bindings or s.vllm_model_paths)
    has_llamacpp = bool(s.llamacpp_chat_bindings or s.llamacpp_embed_bindings or s.llamacpp_model_paths)

    if s.backend == "sglang":
        return
    if s.backend == "router":
        if remote_count < 1:
            raise RuntimeError(
                "Inference.Backend=router requires at least one enabled Models entry with Provider=Http "
                "(or legacy RemoteModels)."
            )
        return
    if s.backend == "llamacpp":
        if not has_llamacpp:
            raise RuntimeError(
                "LlamaCpp models are required when Inference.Backend=llamacpp "
                "(enable Models.Items with Provider=LlamaCpp, or legacy LlamaCpp.ModelPaths)."
            )
        return
    if s.backend == "vllm":
        if not has_vllm:
            raise RuntimeError(
                "vLLM models are required when Inference.Backend=vllm "
                "(enable Models.Items with Provider=Vllm, or legacy Vllm.ModelPaths)."
            )
        return
    if s.backend == "auto":
        has_sglang = bool(s.sglang_base_url)
        if not has_vllm and not has_llamacpp and not has_sglang and remote_count < 1:
            raise RuntimeError(
                "Inference.Backend=auto needs at least one of: enabled Models.Items (LlamaCpp/Vllm), "
                "legacy LlamaCpp/Vllm path sections, Sglang.BaseUrl, or one enabled Http model."
            )
        return
    raise RuntimeError(f"Unsupported Inference.Backend: {s.backend}")
