"""Shared contracts and helpers for benchmark model providers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, NoReturn, Protocol

JsonObject = dict[str, Any]


@dataclass(frozen=True)
class RunSettings:
    provider: str
    model: str
    endpoint: str
    google_project: str | None = None
    google_location: str | None = None
    structured_output: str = "schema"
    temperature: float | None = 0.0
    top_p: float | None = None
    reasoning_effort: str | None = "minimal"
    ollama_think: bool | None = None
    max_output_tokens: int = 4096
    num_context: int = 16384
    seed: int | None = 0
    timeout_seconds: float = 300.0
    retries: int = 3
    retry_backoff_seconds: float = 2.0
    concurrency: int = 1
    repetition: int = 1


@dataclass(frozen=True)
class ProviderResult:
    content: str
    raw_response: JsonObject
    usage: JsonObject


class ProviderRequestError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        transient: bool,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.transient = transient
        self.status_code = status_code


class ModelProvider(Protocol):
    def describe_model(self) -> JsonObject: ...

    def generate(
        self,
        system_message: JsonObject,
        user_message: JsonObject,
        response_schema: JsonObject,
    ) -> ProviderResult: ...


def settings_payload(settings: RunSettings) -> JsonObject:
    return {key: value for key, value in asdict(settings).items()}


def jsonable(value: Any) -> Any:
    """Convert SDK response models into JSON-serializable Python values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return jsonable(model_dump(mode="json"))
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return jsonable(to_dict())
    if hasattr(value, "__dict__"):
        return {
            str(key): jsonable(item)
            for key, item in vars(value).items()
            if not str(key).startswith("_")
        }
    return str(value)


def response_object(value: Any, provider: str) -> JsonObject:
    converted = jsonable(value)
    if not isinstance(converted, dict):
        raise ProviderRequestError(
            f"{provider} response must be a JSON object",
            transient=False,
        )
    return converted


def raise_provider_error(provider: str, exc: Exception) -> NoReturn:
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        response = getattr(exc, "response", None)
        response_status = getattr(response, "status_code", None)
        status = response_status if isinstance(response_status, int) else None
    name = type(exc).__name__.lower()
    transient = (
        status in {408, 409, 429}
        or (status is not None and status >= 500)
        or any(word in name for word in ("connection", "timeout"))
    )
    raise ProviderRequestError(
        f"{provider} request failed: {exc}",
        transient=transient,
        status_code=status,
    ) from exc
