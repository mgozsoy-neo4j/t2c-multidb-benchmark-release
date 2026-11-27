"""Ollama model provider."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from .base import JsonObject, ProviderRequestError, ProviderResult, RunSettings


class OllamaProvider:
    """Minimal Ollama `/api/chat` adapter using only the standard library."""

    def __init__(self, settings: RunSettings) -> None:
        self.settings = settings
        self.endpoint = settings.endpoint.rstrip("/")

    def _request(
        self,
        path: str,
        *,
        payload: JsonObject | None = None,
        method: str = "POST",
    ) -> JsonObject:
        data = (
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if payload is not None
            else None
        )
        request = urllib.request.Request(
            f"{self.endpoint}{path}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(
                request,
                timeout=self.settings.timeout_seconds,
            ) as response:
                value = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            transient = exc.code == 429 or exc.code >= 500
            raise ProviderRequestError(
                f"Ollama HTTP {exc.code}: {body}",
                transient=transient,
                status_code=exc.code,
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise ProviderRequestError(
                f"Ollama connection failed: {exc}",
                transient=True,
            ) from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderRequestError(
                f"Ollama returned invalid JSON: {exc}",
                transient=False,
            ) from exc
        if not isinstance(value, dict):
            raise ProviderRequestError(
                "Ollama response must be a JSON object",
                transient=False,
            )
        return value

    def describe_model(self) -> JsonObject:
        response = self._request("/api/tags", method="GET")
        models = response.get("models")
        if not isinstance(models, list):
            return {
                "requested_model": self.settings.model,
                "omitted_parameters": (
                    ["reasoning_effort"]
                    if self.settings.reasoning_effort is not None
                    else []
                ),
            }
        for model in models:
            if not isinstance(model, dict):
                continue
            names = {str(model.get("name") or ""), str(model.get("model") or "")}
            if self.settings.model in names:
                return {
                    "requested_model": self.settings.model,
                    "resolved_name": model.get("name") or model.get("model"),
                    "digest": model.get("digest"),
                    "size": model.get("size"),
                    "modified_at": model.get("modified_at"),
                    "details": model.get("details"),
                    "omitted_parameters": (
                        ["reasoning_effort"]
                        if self.settings.reasoning_effort is not None
                        else []
                    ),
                }
        return {
            "requested_model": self.settings.model,
            "available": False,
            "omitted_parameters": (
                ["reasoning_effort"]
                if self.settings.reasoning_effort is not None
                else []
            ),
        }

    def generate(
        self,
        system_message: JsonObject,
        user_message: JsonObject,
        response_schema: JsonObject,
    ) -> ProviderResult:
        options: JsonObject = {
            "num_ctx": self.settings.num_context,
            "num_predict": self.settings.max_output_tokens,
        }
        if self.settings.temperature is not None:
            options["temperature"] = self.settings.temperature
        if self.settings.top_p is not None:
            options["top_p"] = self.settings.top_p
        if self.settings.seed is not None:
            options["seed"] = self.settings.seed
        payload: JsonObject = {
            "model": self.settings.model,
            "messages": [system_message, user_message],
            "stream": False,
            "options": options,
        }
        if self.settings.ollama_think is not None:
            payload["think"] = self.settings.ollama_think
        if self.settings.structured_output == "schema":
            payload["format"] = response_schema
        elif self.settings.structured_output == "json":
            payload["format"] = "json"
        elif self.settings.structured_output != "prompt":
            raise ValueError(
                "structured_output must be one of: schema, json, prompt"
            )
        response = self._request("/api/chat", payload=payload)
        message = response.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ProviderRequestError(
                "Ollama response is missing message.content",
                transient=False,
            )
        usage = {
            key: response[key]
            for key in (
                "prompt_eval_count",
                "eval_count",
                "total_duration",
                "load_duration",
                "prompt_eval_duration",
                "eval_duration",
            )
            if key in response
        }
        return ProviderResult(content=content, raw_response=response, usage=usage)
