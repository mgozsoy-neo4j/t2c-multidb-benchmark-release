"""OpenAI Responses API provider."""

from __future__ import annotations

import json
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from .base import (
    JsonObject,
    ProviderRequestError,
    ProviderResult,
    RunSettings,
    raise_provider_error,
    response_object,
)

_DEFAULT_ENDPOINT = "https://api.openai.com/v1"


def _nullable(schema: JsonObject) -> JsonObject:
    schema_type = schema.get("type")
    if isinstance(schema_type, str):
        if schema_type != "null":
            schema["type"] = [schema_type, "null"]
    elif isinstance(schema_type, list):
        if "null" not in schema_type:
            schema["type"] = [*schema_type, "null"]
    else:
        schema = {"anyOf": [schema, {"type": "null"}]}
    return schema


def _openai_strict_schema(value: Any) -> Any:
    """Make optional object properties required-but-nullable for OpenAI."""
    if isinstance(value, list):
        return [_openai_strict_schema(item) for item in value]
    if not isinstance(value, dict):
        return value
    converted: JsonObject = {
        str(key): _openai_strict_schema(item) for key, item in value.items()
    }
    properties = converted.get("properties")
    if isinstance(properties, dict):
        originally_required = set(converted.get("required", []))
        converted["properties"] = {
            key: (
                property_schema
                if key in originally_required
                else _nullable(property_schema)
            )
            for key, property_schema in properties.items()
        }
        converted["required"] = list(properties)
        converted["additionalProperties"] = False
    return converted


def _drop_null_fields(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _drop_null_fields(item)
            for key, item in value.items()
            if item is not None
        }
    if isinstance(value, list):
        return [_drop_null_fields(item) for item in value]
    return value


class OpenAIProvider:
    def __init__(
        self,
        settings: RunSettings,
        *,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings
        resolved_client: Any = client
        if resolved_client is None:
            try:
                OpenAI = import_module("openai").OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "OpenAI support requires: uv sync --extra cloud"
                ) from exc
            kwargs: JsonObject = {
                "api_key": api_key,
                "timeout": settings.timeout_seconds,
                "max_retries": 0,
            }
            if settings.endpoint.rstrip("/") != _DEFAULT_ENDPOINT:
                kwargs["base_url"] = settings.endpoint
            resolved_client = OpenAI(**kwargs)
        self.client: Any = resolved_client

    def describe_model(self) -> JsonObject:
        try:
            sdk_version = version("openai")
        except PackageNotFoundError:
            sdk_version = "injected-test-client"
        return {
            "requested_model": self.settings.model,
            "provider": "openai",
            "sdk": "openai",
            "sdk_version": sdk_version,
            "structured_output": self.settings.structured_output,
            "omitted_parameters": [
                name
                for name, value in (
                    ("seed", self.settings.seed),
                    ("num_context", self.settings.num_context),
                )
                if value is not None
            ],
        }

    def generate(
        self,
        system_message: JsonObject,
        user_message: JsonObject,
        response_schema: JsonObject,
    ) -> ProviderResult:
        mode = self.settings.structured_output
        if mode not in {"schema", "json", "prompt"}:
            raise ValueError("structured_output must be one of: schema, json, prompt")
        request: JsonObject = {
            "model": self.settings.model,
            "input": [system_message, user_message],
            "max_output_tokens": self.settings.max_output_tokens,
            "store": False,
        }
        if self.settings.temperature is not None:
            request["temperature"] = self.settings.temperature
        if self.settings.top_p is not None:
            request["top_p"] = self.settings.top_p
        if self.settings.reasoning_effort is not None:
            request["reasoning"] = {"effort": self.settings.reasoning_effort}
        if mode == "schema":
            request["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "multidb_cypher_plan",
                    "strict": True,
                    "schema": _openai_strict_schema(response_schema),
                }
            }
        elif mode == "json":
            request["text"] = {"format": {"type": "json_object"}}
        try:
            response = self.client.responses.create(**request)
        except Exception as exc:  # noqa: BLE001 -- normalize SDK exceptions
            raise_provider_error("OpenAI", exc)
        raw = response_object(response, "OpenAI")
        if raw.get("status") == "incomplete":
            details = raw.get("incomplete_details")
            reason = (
                details.get("reason")
                if isinstance(details, dict)
                else "unknown reason"
            )
            raise ProviderRequestError(
                f"OpenAI response is incomplete: {reason}; "
                "increase --max-output-tokens",
                transient=False,
            )
        content = getattr(response, "output_text", None) or raw.get("output_text")
        if not isinstance(content, str) or not content:
            raise ProviderRequestError(
                "OpenAI response is missing output_text",
                transient=False,
            )
        if mode == "schema":
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError as exc:
                raise ProviderRequestError(
                    f"OpenAI structured output is invalid JSON: {exc}",
                    transient=False,
                ) from exc
            content = json.dumps(
                _drop_null_fields(parsed),
                ensure_ascii=False,
                separators=(",", ":"),
            )
        usage = raw.get("usage")
        return ProviderResult(
            content=content,
            raw_response=raw,
            usage=usage if isinstance(usage, dict) else {},
        )
