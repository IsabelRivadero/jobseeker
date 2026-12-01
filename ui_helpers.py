# ui_helpers.py
"""
Helpers puros de la interfaz de usuario (Paso 6B/6C).

Funciones sin dependencia de Streamlit, seguras de importar y testear
sin levantar un runtime activo de Streamlit.
"""

from __future__ import annotations

import re
from typing import List


def parse_requirements(raw: str) -> List[str]:
    """Parsea requisitos de una vacante.

    Acepta requisitos separados por comas, saltos de línea o una mezcla de ambos.
    Limpia espacios, elimina entradas vacías y elimina duplicados preservando el orden.

    Ejemplos:
        >>> parse_requirements("Python, XGBoost, Python, MLOps")
        ['Python', 'XGBoost', 'MLOps']
        >>> parse_requirements("Python\nXGBoost\nMLOps")
        ['Python', 'XGBoost', 'MLOps']
        >>> parse_requirements("Python, XGBoost , MLOps\nSQL")
        ['Python', 'XGBoost', 'MLOps', 'SQL']
        >>> parse_requirements("")
        []
    """
    if not raw:
        return []
    parts = re.split(r"[,\n\r]+", str(raw))
    cleaned: List[str] = []
    seen: set = set()
    for part in parts:
        token = part.strip()
        if not token:
            continue
        key = token.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(token)
    return cleaned


__all__ = ["parse_requirements"]
