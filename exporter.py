# exporter.py
"""
Exportador de CVs adaptados a disco.

Genera, por cada TailoredCV, al menos dos archivos en un directorio configurable
por CV_OUTPUT_DIR (default: ./outputs/cvs):

  * .json : TailoredCV serializado + metadatos de la vacante.
  * .md   : versión legible (resumen, skills, experiencia, brechas, trazabilidad).

Los nombres de archivo usan un slug seguro (empresa + rol + fecha + hash corto).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Union

from schemas import JobPosting, TailoredCV

DEFAULT_OUTPUT_DIR = "./outputs/cvs"


def _slugify(text: str, max_len: int = 40) -> str:
    """Convierte texto en un slug seguro para nombres de archivo."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
    return slug[:max_len] or "vacante"


def _short_hash(job: JobPosting) -> str:
    """Hash corto determinístico de la vacante para evitar colisiones de nombre."""
    payload = f"{job.title}|{job.company}|{job.url or ''}|{','.join(sorted(job.requirements))}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


def _filename_base(job: JobPosting) -> str:
    """Nombre base seguro para los archivos exportados."""
    now = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"{_slugify(job.company)}_{_slugify(job.target_role if hasattr(job, 'target_role') else job.title)}_{now}_{_short_hash(job)}"


def export_tailored_cv(
    tailored_cv: TailoredCV,
    job: JobPosting,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Path]:
    """Exporta un TailoredCV a disco como .json y .md.

    Devuelve un dict con las claves 'json' y 'md' apuntando a los Path generados.
    """
    out_dir = Path(output_dir or os_get_output_dir())
    out_dir.mkdir(parents=True, exist_ok=True)

    base = _filename_base(job)
    json_path = out_dir / f"{base}.json"
    md_path = out_dir / f"{base}.md"

    # --- .json ---
    exported_at = datetime.now(timezone.utc).isoformat()
    json_payload = {
        "tailored_cv": tailored_cv.model_dump(),
        "job": {
            "title": job.title,
            "company": job.company,
            "url": job.url,
            "requirements": job.requirements,
            "description": job.description,
        },
        "exported_at": exported_at,
        "source": "jobseeker",
    }
    json_path.write_text(
        json.dumps(json_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # --- .md ---
    md_lines: list[str] = []
    md_lines.append(f"# CV Adaptado — {tailored_cv.target_role}")
    md_lines.append(f"**Empresa objetivo:** {tailored_cv.target_company}")
    md_lines.append(f"**Exportado:** {exported_at}")
    md_lines.append("")
    md_lines.append("## Resumen ejecutivo")
    md_lines.append(tailored_cv.executive_summary)
    md_lines.append("")
    md_lines.append("## Skills priorizadas")
    if tailored_cv.highlighted_skills:
        for s in tailored_cv.highlighted_skills:
            md_lines.append(f"- {s}")
    else:
        md_lines.append("_No se especificaron skills prioritarias._")
    md_lines.append("")
    md_lines.append("## Experiencia seleccionada")
    if tailored_cv.experience:
        for item in tailored_cv.experience:
            md_lines.append(f"### {item.role} — {item.organization}")
            md_lines.append(f"*Periodo:* {item.period}")
            md_lines.append(f"*Bloques de origen:* {', '.join(item.source_ids)}")
            if item.selected_bullets:
                for b in item.selected_bullets:
                    md_lines.append(f"- {b}")
            md_lines.append("")
    else:
        md_lines.append("_No se seleccionó experiencia._")
    md_lines.append("")
    md_lines.append("## Brechas detectadas (requisitos no cubiertos por el MASTER_CV)")
    if tailored_cv.detected_gaps:
        for g in tailored_cv.detected_gaps:
            md_lines.append(f"- {g}")
    else:
        md_lines.append("_No se detectaron brechas relevantes._")
    md_lines.append("")
    md_lines.append("## Trazabilidad de bloques de MASTER_CV")
    if tailored_cv.referenced_block_ids:
        for bid in tailored_cv.referenced_block_ids:
            md_lines.append(f"- {bid}")
    else:
        md_lines.append("_Sin bloques referenciados._")
    md_lines.append("")

    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return {"json": json_path, "md": md_path}


def os_get_output_dir() -> str:
    """Lee CV_OUTPUT_DIR del entorno o devuelve el default."""
    return os.getenv("CV_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)


__all__ = ["export_tailored_cv", "DEFAULT_OUTPUT_DIR"]
