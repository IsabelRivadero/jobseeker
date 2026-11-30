# quota_cache.py
"""
Caché por vacante y control de cuota diaria de llamadas a LLM.

Persistencia en disco (JSON) por defecto en ./data/cv_cache_and_quota.json,
configurable mediante la variable de entorno CV_STATE_FILE.

Variables de entorno:
    CV_STATE_FILE           ruta del archivo de estado (default: ./data/cv_cache_and_quota.json)
    MAX_DAILY_LLM_CALLS     cupo diario de llamadas a LLM (default: 2)
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import date
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_STATE_FILE = "./data/cv_cache_and_quota.json"


def _today() -> str:
    """Fecha actual en formato YYYY-MM-DD (zona horaria local del sistema)."""
    return date.today().isoformat()


class QuotaCache:
    """Gestiona caché de CVs adaptados y cuota diaria de llamadas a LLM."""

    def __init__(self, state_file: Optional[str] = None) -> None:
        self.state_file = state_file or os.getenv("CV_STATE_FILE", DEFAULT_STATE_FILE)
        self.path = Path(self.state_file)
        self.max_daily = int(os.getenv("MAX_DAILY_LLM_CALLS", "2"))
        self._data = self._load()

    # ------------------------------------------------------------------ #
    # Persistencia
    # ------------------------------------------------------------------ #
    def _load(self) -> Dict[str, Any]:
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                pass
        return {"cache": {}, "quota": {}}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)
        tmp.replace(self.path)

    # ------------------------------------------------------------------ #
    # Hash determinístico de vacante
    # ------------------------------------------------------------------ #
    @staticmethod
    def job_hash(job: Dict[str, Any]) -> str:
        """SHA-256 determinístico a partir de los campos normalizados de la vacante."""
        title = str(job.get("title", "") or "").strip().lower()
        company = str(job.get("company", "") or "").strip().lower()
        url = str(job.get("url", "") or "").strip().lower()
        description = str(job.get("description", "") or "").strip().lower()

        requirements = job.get("requirements", [])
        if isinstance(requirements, str):
            req_list = [requirements]
        else:
            req_list = [str(r).strip().lower() for r in requirements]
        req_sorted = sorted(req_list)

        payload = {
            "title": title,
            "company": company,
            "url": url,
            "description": description,
            "requirements": req_sorted,
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------ #
    # Caché por vacante
    # ------------------------------------------------------------------ #
    def get_cached_cv(self, job_hash: str) -> Optional[dict]:
        """Devuelve el TailoredCV cacheado (dict) para esa vacante, o None."""
        entry = self._data.get("cache", {}).get(job_hash)
        if entry is None:
            return None
        return entry.get("tailored_cv")

    def save_cached_cv(
        self,
        job_hash: str,
        tailored_cv_dict: dict,
        job_summary: Optional[str] = None,
    ) -> None:
        """Guarda un TailoredCV ya generado para evitar regenerarlo."""
        self._data.setdefault("cache", {})[job_hash] = {
            "job_summary": job_summary,
            "tailored_cv": tailored_cv_dict,
            "saved_at": _today(),
        }
        self._save()

    # ------------------------------------------------------------------ #
    # Cuota diaria de llamadas a LLM
    # ------------------------------------------------------------------ #
    def can_call_llm(self) -> bool:
        """True si aún quedan llamadas disponibles hoy."""
        today = _today()
        used = int(self._data.get("quota", {}).get(today, 0))
        return used < self.max_daily

    def remaining_llm_calls(self) -> int:
        """Llamadas restantes hoy (piso en 0)."""
        today = _today()
        used = int(self._data.get("quota", {}).get(today, 0))
        return max(0, self.max_daily - used)

    def record_llm_call(self) -> None:
        """Registra el consumo de una llamada a LLM para el día actual."""
        today = _today()
        self._data.setdefault("quota", {})[today] = (
            int(self._data.get("quota", {}).get(today, 0)) + 1
        )
        self._save()


__all__ = ["QuotaCache", "DEFAULT_STATE_FILE"]
