"""Model-provider adapters and construction."""

from __future__ import annotations

import os
from collections.abc import Mapping

from .base import (
    JsonObject,
    ModelProvider,
    ProviderRequestError,
    ProviderResult,
    RunSettings,
    settings_payload,
)
from .ollama import OllamaProvider
from .openai import OpenAIProvider

PROVIDER_ENDPOINTS = {
    "ollama": "http://127.0.0.1:11434",
    "openai": "https://api.openai.com/v1",
}

PROVIDER_API_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
}


def provider_endpoint(provider: str) -> str:
    try:
        return PROVIDER_ENDPOINTS[provider]
    except KeyError as exc:
        raise ValueError(f"unsupported provider: {provider}") from exc


def create_provider(
    settings: RunSettings,
    *,
    environment: Mapping[str, str] | None = None,
) -> ModelProvider:
    if settings.provider == "ollama":
        return OllamaProvider(settings)
    environment = os.environ if environment is None else environment
    variable = PROVIDER_API_KEY_ENV.get(settings.provider)
    if variable is None:
        raise ValueError(f"unsupported provider: {settings.provider}")
    api_key = environment.get(variable)
    if not api_key:
        raise ValueError(
            f"{variable} is required for provider {settings.provider}; "
            "export it in the shell before running"
        )
    if settings.provider == "openai":
        return OpenAIProvider(settings, api_key=api_key)
    raise AssertionError("unreachable provider selection")


__all__ = [
    "JsonObject",
    "ModelProvider",
    "OllamaProvider",
    "PROVIDER_ENDPOINTS",
    "ProviderRequestError",
    "ProviderResult",
    "RunSettings",
    "create_provider",
    "provider_endpoint",
    "settings_payload",
]
