# cv_agent.py
"""
Flujo agentic acotado para adaptar el MASTER_CV a una vacante (JobPosting).

Herramientas (tools) acotadas sobre el MASTER_CV y ChromaDB, con un límite
estricto de pasos/iteraciones (MAX_AGENT_STEPS, default 3).

Modo DRY_RUN (default "true"):
  - Ejecuta realmente las tools sobre MasterCVDatabase / MASTER_CV.
  - Construye un TailoredCV simulado/mock válido según schemas.py.
  - Nunca llama a OpenRouter ni dispara record_llm_call().

Rama DRY_RUN=False (llama a OpenRouter real):
  - Verifica can_call_llm() antes de consumir cuota.
  - Llama al LLM con el sistema de prompts acotado (anti-alucinación).
  - Valida estrictamente con TailoredCV.model_validate().
  - Máximo 1 reintento si el JSON está mal formado o falla el esquema
    (siempre verificando cuota disponible antes de reintentar).
  - Sanitiza referenced_block_ids / source_ids filtrando IDs inexistentes
    en MASTER_CV (registra advertencia limpia).
  - Guarda en caché y exporta a disco (exporter.py).
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

from exporter import export_tailored_cv
from llm_client import OpenRouterClient, QuotaExceededError, build_default_client
from master_cv import MASTER_CV
from quota_cache import QuotaCache
from schemas import ExperienceSectionItem, JobPosting, TailoredCV
from vector_store import MasterCVDatabase

try:
    from observability import tracer as _obs_tracer
except Exception:  # pragma: no cover - observabilidad opcional, nunca rompe el flujo
    _obs_tracer = None  # type: ignore


logger = logging.getLogger("jobseeker.cv_agent")


def _default_max_steps() -> int:
    return int(os.getenv("MAX_AGENT_STEPS", "3"))


def _is_dry_run() -> bool:
    return os.getenv("DRY_RUN", "true").strip().lower() in ("1", "true", "yes", "y", "on")


class CVAgent:
    """Agente acotado que adapta el CV maestro a una vacante concreta."""

    def __init__(
        self,
        db: MasterCVDatabase,
        dry_run: Optional[bool] = None,
        max_steps: Optional[int] = None,
        llm_callable: Optional[Any] = None,
        quota_cache: Optional[QuotaCache] = None,
        llm_client: Optional[OpenRouterClient] = None,
        auto_export: bool = True,
    ) -> None:
        self.db = db
        self.dry_run = _is_dry_run() if dry_run is None else dry_run
        self.max_steps = _default_max_steps() if max_steps is None else max_steps
        self.llm_callable = llm_callable
        self.quota_cache = quota_cache
        self.llm_client = llm_client
        self.auto_export = auto_export
        self._steps_used = 0
        self._master_ids = {b["id"] for b in MASTER_CV}

    # ------------------------------------------------------------------ #
    # Tools acotadas
    # ------------------------------------------------------------------ #
    def buscar_experiencia_cv(
        self,
        query: str,
        top_k: int = 5,
        categories: Optional[List[str]] = None,
    ) -> List[dict]:
        """Tool: búsqueda semántica de bloques relevantes del MASTER_CV."""
        self._consume_step()
        return self.db.search_relevant_experience(query, top_k=top_k, categories=categories)

    def consultar_resumen_y_skills_base(self) -> dict:
        """Tool: resumen base y habilidades verificadas del MASTER_CV."""
        self._consume_step()
        skill_blocks = [b for b in MASTER_CV if b["category"] == "skill"]
        skills: List[str] = []
        for b in skill_blocks:
            skills.extend(b.get("skills", []))
        seen = set()
        uniq_skills: List[str] = []
        for s in skills:
            key = s.lower()
            if key not in seen:
                seen.add(key)
                uniq_skills.append(s)
        summary = (
            "Isabel Rivadero — Senior Data Scientist / ML Engineer / AI Engineer con 6+ años de experiencia. "
            "Especialización en Fraud Prevention, Financial Crime, Risk Analytics, NLP y Agentic Generative AI. "
            "Experiencia en MetLife, Naranja X, AB InBev, Esolutions y FaMAF-UNC. "
            "Certificaciones: ISO/IEC 42001:2023, IBM RAG & Agentic AI, MLOps, deeplearning.ai LLMOps."
        )
        return {
            "executive_summary_base": summary,
            "verified_skills": uniq_skills,
            "total_blocks": len(MASTER_CV),
        }

    # ------------------------------------------------------------------ #
    # Prompts para el LLM (anti-alucinación)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _system_prompt() -> str:
        return (
            "Eres un asistente experto en adaptar CVs a vacantes de empleo. "
            "Tu única fuente de verdad es el MASTER_CV de Isabel Rivadero y los bloques "
            "recuperados de ChromaDB (búsqueda semántica). Debes responder ÚNICAMENTE "
            "en formato JSON válido que cumpla estrictamente el esquema TailoredCV.\n\n"
            "REGLAS OBLIGATORIAS (anti-alucinación):\n"
            "1. Solo usa información respaldada explícitamente por los bloques del MASTER_CV "
            "recuperados. No inventes empresas, cargos, periodos, skills ni logros.\n"
            "2. referenced_block_ids y source_ids deben contener SOLO IDs de bloques reales del MASTER_CV.\n"
            "3. Si un requisito del puesto no está respaldado directamente en el MASTER_CV, "
            "colócalo en detected_gaps (no lo inventes como experiencia).\n"
            "4. No inventes experiencia, empresas ni fechas que no aparezcan en los bloques.\n"
            "5. El campo executive_summary debe resumir el perfil usando solo datos del MASTER_CV.\n"
            "6. Si no hay suficiente información para un campo, déjalo vacío o usa listas vacías.\n"
        )

    @staticmethod
    def _user_prompt(job: JobPosting, base: dict, results: List[dict]) -> str:
        blocks_summary = []
        for r in results:
            m = r.get("metadata", {})
            blocks_summary.append(
                f"- [{r['id']}] category={m.get('category')} org={m.get('organization')} "
                f"role={m.get('role_or_title')} period={m.get('period')} "
                f"score={r.get('score')} text={r.get('text', '')[:400]}"
            )

        return (
            f"Vacante objetivo:\n"
            f"  Título: {job.title}\n"
            f"  Empresa: {job.company}\n"
            f"  URL: {job.url or 'N/A'}\n"
            f"  Descripción: {job.description or 'N/A'}\n"
            f"  Requisitos: {', '.join(job.requirements) if job.requirements else 'N/A'}\n\n"
            f"Contexto base del MASTER_CV:\n"
            f"  Resumen: {base['executive_summary_base']}\n"
            f"  Skills verificadas: {', '.join(base['verified_skills'][:20])}\n"
            f"  Total bloques: {base['total_blocks']}\n\n"
            f"Bloques relevantes recuperados (ChromaDB, ordenados por relevancia):\n"
            + "\n".join(blocks_summary)
            + "\n\n"
            "Genera un JSON TailoredCV con: target_role, target_company, executive_summary, "
            "highlighted_skills, experience (lista con organization, role, period, selected_bullets, source_ids), "
            "detected_gaps, referenced_block_ids. Usa solo IDs reales de los bloques listados arriba "
            "para source_ids y referenced_block_ids. No inventes nada."
        )

    # ------------------------------------------------------------------ #
    # Punto de extensión DRY_RUN=False (llama a OpenRouter real)
    # ------------------------------------------------------------------ #
    def _invoke_remote_llm_or_raise(self, system_prompt: str, user_prompt: str) -> str:
        """Invoca al LLM remoto (OpenRouter) solo si DRY_RUN=False y hay cuota.

        Registra el consumo (record_llm_call) únicamente cuando se realiza una
        llamada real a OpenRouter.
        """
        if not self.quota_cache or not self.quota_cache.can_call_llm():
            raise QuotaExceededError(
                "Cuota diaria de LLM agotada o QuotaCache no configurada."
            )

        client = self.llm_client or self.llm_callable or build_default_client()
        # Si es un callable inyectable (tests), usarlo directamente.
        if callable(client) and not isinstance(client, OpenRouterClient):
            self.quota_cache.record_llm_call()
            return client(system_prompt + "\n\n" + user_prompt)

        # Cliente OpenRouter real.
        self.quota_cache.record_llm_call()
        data = client.chat_completion_json(system_prompt, user_prompt)
        return json.dumps(data, ensure_ascii=False)

    # ------------------------------------------------------------------ #
    # Validación y saneo de trazabilidad
    # ------------------------------------------------------------------ #
    def _sanitize_traceability(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Filtra referenced_block_ids y source_ids que no existan en MASTER_CV."""
        refs = data.get("referenced_block_ids", [])
        clean_refs = [bid for bid in refs if bid in self._master_ids]
        if len(clean_refs) != len(refs):
            logger.warning(
                "Se filtraron referenced_block_ids inexistentes en MASTER_CV: %s",
                set(refs) - set(clean_refs),
            )
        data["referenced_block_ids"] = clean_refs

        for item in data.get("experience", []):
            srcs = item.get("source_ids", [])
            clean_srcs = [sid for sid in srcs if sid in self._master_ids]
            if len(clean_srcs) != len(srcs):
                logger.warning(
                    "Se filtraron source_ids inexistentes en MASTER_CV para %s: %s",
                    item.get("organization"), set(srcs) - set(clean_srcs),
                )
            item["source_ids"] = clean_srcs
        return data

    def _validate_traceability(self, tailored: TailoredCV) -> None:
        missing_source = [
            sid for item in tailored.experience for sid in item.source_ids if sid not in self._master_ids
        ]
        missing_ref = [bid for bid in tailored.referenced_block_ids if bid not in self._master_ids]
        if missing_source or missing_ref:
            raise ValueError(
                "IDs no encontrados en MASTER_CV. "
                f"source_ids faltantes: {missing_source}, "
                f"referenced_block_ids faltantes: {missing_ref}"
            )

    # ------------------------------------------------------------------ #
    # Flujo DRY_RUN (mock, sin red)
    # ------------------------------------------------------------------ #
    def _build_tailored_cv(
        self, job: JobPosting, base: dict, results: List[dict]
    ) -> TailoredCV:
        master_by_id = {b["id"]: b for b in MASTER_CV}

        experience_items: List[ExperienceSectionItem] = []
        referenced_ids: List[str] = []
        seen_referenced: set = set()

        for r in results:
            bid = r["id"]
            if bid in seen_referenced:
                continue
            block = master_by_id.get(bid)
            if block is None:
                continue
            if block["category"] not in ("experience", "highlight"):
                continue
            seen_referenced.add(bid)
            referenced_ids.append(bid)
            experience_items.append(
                ExperienceSectionItem(
                    organization=str(block.get("organization", "")),
                    role=str(block.get("role_or_title", "")),
                    period=str(block.get("period", "")),
                    selected_bullets=[str(block.get("text", ""))[:300]],
                    source_ids=[bid],
                )
            )

        if not experience_items:
            for b in MASTER_CV:
                if b["category"] == "experience":
                    experience_items.append(
                        ExperienceSectionItem(
                            organization=b["organization"],
                            role=b["role_or_title"],
                            period=b["period"],
                            selected_bullets=[b["text"][:300]],
                            source_ids=[b["id"]],
                        )
                    )
                    referenced_ids.append(b["id"])
                    seen_referenced.add(b["id"])
                    break

        master_skills: set = set()
        for b in MASTER_CV:
            for s in b.get("skills", []):
                master_skills.add(str(s).lower())
        detected_gaps = [req for req in job.requirements if str(req).lower() not in master_skills]

        highlighted = list(base["verified_skills"])[:12]

        executive_summary = (
            f"CV adaptado para el puesto '{job.title}' en {job.company}. "
            f"Perfil base: {base['executive_summary_base']} "
            f"Bloques de MASTER_CV utilizados: {len(referenced_ids)}. "
            f"Habilidades destacadas: {', '.join(highlighted[:6])}."
        )

        return TailoredCV(
            target_role=job.title,
            target_company=job.company,
            executive_summary=executive_summary,
            highlighted_skills=highlighted,
            experience=experience_items,
            detected_gaps=detected_gaps,
            referenced_block_ids=referenced_ids,
        )

    def _run_agentic_loop(self, job: JobPosting) -> TailoredCV:
        self._steps_used = 0
        base = self.consultar_resumen_y_skills_base()
        query = " ".join(
            filter(None, [job.title, job.company, job.description or "", " ".join(job.requirements)])
        )
        results = self.buscar_experiencia_cv(query, top_k=8)
        tailored = self._build_tailored_cv(job, base, results)
        self._validate_traceability(tailored)
        return tailored

    # ------------------------------------------------------------------ #
    # Flujo LLM real (DRY_RUN=False) con retry y validación estricta
    # ------------------------------------------------------------------ #
    def _run_llm_flow(self, job: JobPosting) -> TailoredCV:
        self._steps_used = 0

        # Paso 1: resumen y skills base.
        base = self.consultar_resumen_y_skills_base()

        # Paso 2: búsqueda semántica de experiencia relevante.
        query = " ".join(
            filter(None, [job.title, job.company, job.description or "", " ".join(job.requirements)])
        )
        results = self.buscar_experiencia_cv(query, top_k=8)

        system = self._system_prompt()
        user = self._user_prompt(job, base, results)

        last_error: Optional[Exception] = None
        # Intento original + máximo 1 reintento = 2 llamadas como límite superior.
        for attempt in range(2):
            # Verificar cuota antes de cada intento (incluido el reintento).
            if not self.quota_cache or not self.quota_cache.can_call_llm():
                raise QuotaExceededError(
                    f"No hay cuota diaria disponible para el intento {attempt + 1}."
                )

            try:
                raw = self._invoke_remote_llm_or_raise(system, user)
                data = json.loads(raw) if isinstance(raw, str) else raw
                data = self._sanitize_traceability(data)
                tailored = TailoredCV.model_validate(data)
                self._validate_traceability(tailored)
                return tailored
            except (json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                logger.warning(
                    "Intento %d falló (JSON inválido o esquema no válido): %s",
                    attempt + 1, exc,
                )
                # Si es el último intento, no reintentar.
                if attempt == 0:
                    continue
                raise

        # No debería llegar aquí, pero por seguridad:
        if last_error:
            raise last_error
        raise RuntimeError("No se pudo generar un TailoredCV válido tras los reintentos.")

    # ------------------------------------------------------------------ #
    # Flujo principal
    # ------------------------------------------------------------------ #
    def process_job(self, job: JobPosting) -> TailoredCV:
        """Adapta el MASTER_CV a la vacante y devuelve un TailoredCV válido."""
        job_hash = QuotaCache.job_hash(job.model_dump())

        # 1. Caché por vacante: si ya existe, devolver sin verificar cuota ni llamar a OpenRouter.
        cached = self.quota_cache.get_cached_cv(job_hash) if self.quota_cache else None
        if cached is not None:
            return TailoredCV.model_validate(cached)

        # 2. Ejecutar flujo según modo.
        if self.dry_run:
            tailored = self._run_agentic_loop(job)
        else:
            tailored = self._run_llm_flow(job)

        # 3. Guardar en caché para futuras consultas de la misma vacante.
        if self.quota_cache:
            self.quota_cache.save_cached_cv(
                job_hash,
                tailored.model_dump(),
                job_summary=f"{job.title} @ {job.company}",
            )

        # 4. Exportar a disco si está habilitado.
        if self.auto_export:
            try:
                export_tailored_cv(tailored, job)
            except Exception as exc:  # no exportar nunca debe bloquear el flujo
                logger.warning("No se pudo exportar el CV a disco: %s", exc)

        # 5. Trazabilidad opcional con Langfuse (nunca bloqueante).
        if _obs_tracer and _obs_tracer.enabled:
            try:
                mode = "DRY_RUN" if self.dry_run else "LIVE"
                _obs_tracer.trace_cv_generation(
                    job_hash=job_hash,
                    job_title=job.title,
                    job_company=job.company,
                    dry_run=self.dry_run,
                    referenced_block_ids=list(tailored.referenced_block_ids),
                    detected_gaps=list(tailored.detected_gaps),
                    mode=mode,
                )
                _obs_tracer.flush()
            except Exception:
                pass

        return tailored

    # ------------------------------------------------------------------ #
    # Control de pasos
    # ------------------------------------------------------------------ #
    def _consume_step(self) -> None:
        self._steps_used += 1
        if self._steps_used > self.max_steps:
            raise RuntimeError(f"Se excedió el límite de {self.max_steps} pasos del agente.")


__all__ = ["CVAgent"]
