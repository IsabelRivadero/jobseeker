# observability.py
"""
Trazabilidad opcional con Langfuse de forma segura y **no-bloqueante**.

Si LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY no están configuradas, si el paquete
`langfuse` no está disponible o si ocurre cualquier error de red/SDK al enviar
trazas, este módulo degrada en silencio y nunca hace fallar `worker_agent.py`
ni `cv_agent.py`.

Variables de entorno:
    LANGFUSE_PUBLIC_KEY   clave pública de Langfuse (opcional)
    LANGFUSE_SECRET_KEY   clave secreta de Langfuse (opcional)
    LANGFUSE_HOST         host de Langfuse (opcional, default: https://cloud.langfuse.com)
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

_LANGFUSE_AVAILABLE = False
try:
    from langfuse import Langfuse  # type: ignore
    _LANGFUSE_AVAILABLE = True
except Exception:  # pragma: no cover - langfuse es opcional
    Langfuse = None  # type: ignore


class LangfuseTracer:
    """Wrapper no-bloqueante de Langfuse. Todas las fallas se tragan internamente."""

    def __init__(self) -> None:
        self._enabled = False
        self._client: Optional[Any] = None
        self._init_client()

    def _init_client(self) -> None:
        try:
            public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
            secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
            host = os.getenv("LANGFUSE_HOST", "").strip() or None

            if not public_key or not secret_key:
                self._enabled = False
                return

            if not _LANGFUSE_AVAILABLE:
                self._enabled = False
                return

            kwargs: Dict[str, Any] = {"public_key": public_key, "secret_key": secret_key}
            if host:
                kwargs["host"] = host

            self._client = Langfuse(**kwargs)
            self._enabled = True
        except Exception:
            self._enabled = False
            self._client = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def trace_cv_generation(
        self,
        job_hash: str,
        job_title: str,
        job_company: str,
        dry_run: bool,
        referenced_block_ids: list,
        detected_gaps: list,
        mode: str,
    ) -> None:
        """Traza la generación de un CV adaptado. Nunca lanza excepciones."""
        if not self._enabled or self._client is None:
            return
        try:
            with self._client.start_span(
                name="jobseeker.cv_generation",
                input={
                    "job_hash": job_hash,
                    "job_title": job_title,
                    "job_company": job_company,
                    "dry_run": dry_run,
                    "mode": mode,
                },
                metadata={
                    "referenced_block_ids": list(referenced_block_ids or []),
                    "detected_gaps": list(detected_gaps or []),
                    "gaps_count": len(detected_gaps or []),
                    "referenced_blocks_count": len(referenced_block_ids or []),
                },
            ) as span:
                span.update(
                    output={
                        "referenced_block_ids_count": len(referenced_block_ids or []),
                        "detected_gaps_count": len(detected_gaps or []),
                        "status": "ok",
                    }
                )
        except Exception:
            pass

    def trace_evaluation(
        self,
        job_hash: str,
        job_title: str,
        job_company: str,
        score: int,
        is_match: bool,
        reason: str,
    ) -> None:
        """Traza la evaluación de una vacante. Nunca lanza excepciones."""
        if not self._enabled or self._client is None:
            return
        try:
            with self._client.start_span(
                name="jobseeker.job_evaluation",
                input={
                    "job_hash": job_hash,
                    "job_title": job_title,
                    "job_company": job_company,
                },
                metadata={
                    "score": int(score),
                    "is_match": bool(is_match),
                    "reason": str(reason),
                },
            ) as span:
                span.update(
                    output={
                        "is_match": bool(is_match),
                        "score": int(score),
                        "status": "ok",
                    }
                )
        except Exception:
            pass

    def flush(self) -> None:
        """Intenta flushear trazas sin bloquear."""
        if not self._enabled or self._client is None:
            return
        try:
            self._client.flush()
        except Exception:
            pass


# Instancia singleton opcional (se puede importar directamente: from observability import tracer)
tracer = LangfuseTracer()


__all__ = ["LangfuseTracer", "tracer"]
