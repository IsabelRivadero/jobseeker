# llm_client.py
"""
Cliente para OpenRouter usando el estándar compatible con OpenAI.

Lee toda su configuración de variables de entorno (nunca hardcodea claves):

    OPENROUTER_API_KEY      clave de API de OpenRouter (obligatoria)
    OPENROUTER_MODEL        modelo a usar (default: openrouter/openrouter/free)
    OPENROUTER_BASE_URL     base URL (default: https://openrouter.ai/api/v1)
    OPENROUTER_SITE_URL     HTTP-Referer opcional
    OPENROUTER_APP_NAME     X-Title opcional
    LLM_TIMEOUT_SECONDS     timeout en segundos (default: 60)

Uso:
    client = OpenRouterClient()
    data = client.chat_completion_json(system_prompt, user_prompt)
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

try:
    from openai import OpenAI  # type: ignore
    from openai._exceptions import OpenAIError  # type: ignore
    _OPENAI_AVAILABLE = True
except Exception:  # pragma: no cover - openai opcional en entornos sin el paquete
    OpenAI = Any  # type: ignore
    OpenAIError = Exception  # type: ignore
    _OPENAI_AVAILABLE = False


class QuotaExceededError(RuntimeError):
    """Se levanta cuando se agota la cuota diaria de llamadas a LLM."""


class OpenRouterClient:
    """Cliente ligero para OpenRouter (API compatible con OpenAI)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        site_url: Optional[str] = None,
        app_name: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
    ) -> None:
        if not _OPENAI_AVAILABLE:
            raise ImportError(
                "openai no está instalado. Instálalo con: pip install openai"
            )

        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        self.model = model or os.getenv("OPENROUTER_MODEL", "openrouter/openrouter/free")
        self.base_url = base_url or os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        self.site_url = site_url or os.getenv("OPENROUTER_SITE_URL", "")
        self.app_name = app_name or os.getenv("OPENROUTER_APP_NAME", "jobseeker")
        self.timeout_seconds = int(
            timeout_seconds if timeout_seconds is not None
            else os.getenv("LLM_TIMEOUT_SECONDS", "60")
        )

        self._client: Optional[Any] = None

    # ------------------------------------------------------------------ #
    # Cliente perezoso
    # ------------------------------------------------------------------ #
    def _get_client(self) -> Any:
        if self._client is None:
            extra_headers: Dict[str, str] = {}
            if self.site_url:
                extra_headers["HTTP-Referer"] = self.site_url
            if self.app_name:
                extra_headers["X-Title"] = self.app_name

            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                default_headers=extra_headers or None,
                timeout=self.timeout_seconds,
            )
        return self._client

    # ------------------------------------------------------------------ #
    # Llamada
    # ------------------------------------------------------------------ #
    def chat_completion_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """Envía un chat completion y devuelve el contenido parseado como JSON.

        Levanta QuotaExceededError si no hay API key configurada o si la llamada
        falla por autenticación/cuota de OpenRouter.
        """
        if not self.api_key:
            raise QuotaExceededError(
                "OPENROUTER_API_KEY no está configurada. No se puede llamar a OpenRouter."
            )

        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
            )
        except OpenAIError as exc:  # type: ignore[attr-defined]
            msg = str(exc).lower()
            if any(k in msg for k in ("quota", "rate limit", "insufficient", "429", "401", "403")):
                raise QuotaExceededError(f"OpenRouter rechazó la petición: {exc}") from exc
            raise

        content = response.choices[0].message.content
        if not content:
            raise QuotaExceededError("OpenRouter devolvió una respuesta vacía.")
        return json.loads(content)


def build_default_client() -> OpenRouterClient:
    """Construye un OpenRouterClient leyendo únicamente variables de entorno."""
    return OpenRouterClient()


__all__ = ["OpenRouterClient", "QuotaExceededError", "build_default_client"]
