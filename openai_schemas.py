from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field


class OpenAIError(BaseModel):
    object: Literal["error"] = "error"
    message: str
    type: str = "BadRequestError"
    param: Optional[str] = None
    code: int = 400


class ModelInfo(BaseModel):
    id: str
    object: Literal["model"] = "model"


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: List[ModelInfo]


class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Dict[str, Any]]
    stream: bool = False

    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None

    # Accept extra OpenAI fields without rejecting the request.
    class Config:
        extra = "allow"


class CompletionRequest(BaseModel):
    model: str
    prompt: Union[str, List[str]]
    stream: bool = False

    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None

    class Config:
        extra = "allow"


class EmbeddingRequest(BaseModel):
    """OpenAI-compatible POST /v1/embeddings body."""

    model: str
    input: Union[str, List[str], List[int]]
    encoding_format: Optional[Literal["float", "base64"]] = None
    dimensions: Optional[int] = None

    class Config:
        extra = "allow"

