"""Reusable OpenRouter Chat Completions client."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests

from app.config import Settings, get_settings


class OpenRouterError(RuntimeError):
    """Base error for OpenRouter client failures."""


class MissingAPIKeyError(OpenRouterError):
    """Raised when OPENROUTER_API_KEY is not configured."""


class InvalidOpenRouterResponseError(OpenRouterError):
    """Raised when OpenRouter returns an unexpected response shape."""


@dataclass
class OpenRouterClient:
    """Small wrapper around the OpenRouter Chat Completions API."""

    settings: Settings | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout: int = 60

    def __post_init__(self) -> None:
        if self.settings is None:
            self.settings = get_settings()

    @property
    def is_configured(self) -> bool:
        """Return whether an API key is available."""

        return bool(self.settings and self.settings.openrouter_api_key)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Call OpenRouter and return the assistant message content."""

        if not self.settings or not self.settings.openrouter_api_key:
            raise MissingAPIKeyError(
                "OPENROUTER_API_KEY is not configured. Add it to .env to enable LLM calls."
            )

        payload: dict[str, Any] = {
            "model": model or self.settings.openrouter_model,
            "messages": messages,
            "temperature": (
                self.settings.openrouter_temperature
                if temperature is None and self.temperature is None
                else self.temperature
                if temperature is None
                else temperature
            ),
            "max_tokens": (
                self.settings.openrouter_max_tokens
                if max_tokens is None and self.max_tokens is None
                else self.max_tokens
                if max_tokens is None
                else max_tokens
            ),
        }
        headers = {
            "Authorization": f"Bearer {self.settings.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost",
            "X-Title": "Financial Document Agents PoC",
        }

        try:
            response = requests.post(
                self.settings.openrouter_api_url,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise OpenRouterError(f"OpenRouter API request failed: {exc}") from exc

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise InvalidOpenRouterResponseError(
                f"OpenRouter returned an invalid response: {response.text[:500]}"
            ) from exc

        if not isinstance(content, str) or not content.strip():
            raise InvalidOpenRouterResponseError("OpenRouter returned an empty message.")
        return content.strip()
