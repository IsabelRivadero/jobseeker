# ui_app.py
"""
Interfaz gráfica Streamlit para el pipeline jobseeker (Paso 6B).

Conecta schemas, vector_store, quota_cache, cv_agent, exporter y cv_renderer.
No toca worker_agent.py, candidate_profile.py, docker-compose.yml ni Dockerfile.worker.

Ejecutar localmente:
    streamlit run ui_app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from schemas import JobPosting, TailoredCV
from ui_helpers import parse_requirements
from master_cv import MASTER_CV
from vector_store import MasterCVDatabase, _KeywordStubEmbeddingFunction
from quota_cache import QuotaCache, DEFAULT_STATE_FILE
from cv_agent import CVAgent, QuotaExceededError
from exporter import export_tailored_cv, os_get_output_dir
from cv_renderer import (
    extract_role_skills,
    render_ats_markdown,
    render_ats_html,
    render_ats_pdf,
    export_ats_cv,
    DEFAULT_ATS_OUTPUT_DIR,
)
from observability import tracer as langfuse_tracer


# --------------------------------------------------------------------------- #
# Configuración de página
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Jobseeker — Adaptador de CV ATS",
    page_icon="📄",
    layout="wide",
)

# --------------------------------------------------------------------------- #
# Constantes de entorno
# --------------------------------------------------------------------------- #
DRY_RUN_ENV = os.getenv("DRY_RUN", "true").strip().lower() in ("1", "true", "yes", "y", "on")
ENABLE_DYNAMIC_CV_ENV = os.getenv("ENABLE_DYNAMIC_CV", "true").strip().lower() in (
    "1", "true", "yes", "y", "on",
)
MAX_DAILY_LLM_CALLS_ENV = int(os.getenv("MAX_DAILY_LLM_CALLS", "2"))
CHROMA_PERSIST_DIR_ENV = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
CHROMA_COLLECTION_NAME_ENV = os.getenv("CHROMA_COLLECTION_NAME", "master_cv_blocks")
EMBEDDING_MODEL_NAME_ENV = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
OPENROUTER_API_KEY_ENV = os.getenv("OPENROUTER_API_KEY", "")

# --------------------------------------------------------------------------- #
# Estado de sesión
# --------------------------------------------------------------------------- #
def _init_session_state() -> None:
    defaults = {
        "dry_run": DRY_RUN_ENV,
        "use_stub_embeddings": False,
        "db": None,
        "quota_cache": None,
        "chroma_indexed": False,
        "last_job_hash": None,
        "last_tailored_cv": None,
        "last_role_skills_result": None,
        "last_export_paths": None,
        "last_job": None,
        "processing": False,
        "error_message": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_session_state()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _get_db(use_stub: bool) -> MasterCVDatabase:
    """Obtiene (o crea) la instancia de MasterCVDatabase en sesión."""
    if st.session_state["db"] is None or st.session_state.get("_db_use_stub") != use_stub:
        embedding_fn = _KeywordStubEmbeddingFunction() if use_stub else None
        st.session_state["db"] = MasterCVDatabase(
            persist_dir=CHROMA_PERSIST_DIR_ENV,
            collection_name=CHROMA_COLLECTION_NAME_ENV,
            embedding_function=embedding_fn,
        )
        st.session_state["_db_use_stub"] = use_stub
        st.session_state["chroma_indexed"] = False
    return st.session_state["db"]


def _get_quota_cache() -> QuotaCache:
    if st.session_state["quota_cache"] is None:
        st.session_state["quota_cache"] = QuotaCache()
    return st.session_state["quota_cache"]


def _is_chroma_indexed(db: MasterCVDatabase) -> bool:
    try:
        return db.collection.count() > 0
    except Exception:
        return False


def _format_file_download(label: str, path: Optional[Path], mime: str, key_suffix: str = "") -> None:
    if path is None or not Path(path).exists():
        return
    try:
        data = Path(path).read_bytes()
        file_name = Path(path).name
        st.download_button(
            label=label,
            data=data,
            file_name=file_name,
            mime=mime,
            key=f"download_{key_suffix}_{file_name}",
        )
    except Exception as exc:
        st.warning(f"No se pudo preparar la descarga de {label}: {exc}")


# --------------------------------------------------------------------------- #
# Barra lateral: configuración y cuota
# --------------------------------------------------------------------------- #
def _render_sidebar() -> None:
    st.sidebar.title("⚙️ Configuración")

    st.sidebar.divider()
    st.sidebar.subheader("Modo de ejecución")
    dry_run = st.sidebar.toggle(
        "DRY_RUN (sin llamadas a OpenRouter)",
        value=st.session_state["dry_run"],
        help="Si está activo, nunca se llama a OpenRouter ni se consume cuota LLM.",
    )
    st.session_state["dry_run"] = dry_run

    use_stub = st.sidebar.toggle(
        "Usar embeddings stub (sin red / tests)",
        value=st.session_state["use_stub_embeddings"],
        help="Solo para entornos sin internet o pruebas rápidas. Desactívalo para usar "
             f"SentenceTransformer ({EMBEDDING_MODEL_NAME_ENV}) real.",
    )
    st.session_state["use_stub_embeddings"] = use_stub

    st.sidebar.divider()
    st.sidebar.subheader("Cuota diaria de LLM")
    try:
        quota_cache = _get_quota_cache()
        remaining = quota_cache.remaining_llm_calls()
        st.sidebar.metric(
            "Llamadas restantes hoy",
            remaining,
            delta=f"máx. {MAX_DAILY_LLM_CALLS_ENV}",
        )
        if remaining == 0:
            st.sidebar.error("⚠️ Cuota diaria de LLM agotada.")
        elif remaining <= 1:
            st.sidebar.warning("⚠️ Queda poca cuota diaria de LLM.")
    except Exception as exc:
        st.sidebar.error(f"No se pudo leer la cuota: {exc}")

    st.sidebar.divider()
    st.sidebar.subheader("Índice vectorial (ChromaDB)")
    st.sidebar.caption(f"Persistencia: `{CHROMA_PERSIST_DIR_ENV}`")
    st.sidebar.caption(f"Colección: `{CHROMA_COLLECTION_NAME_ENV}`")

    col_reindex, col_check = st.sidebar.columns(2)
    with col_reindex:
        if st.button("Reindexar CV", use_container_width=True, key="btn_reindex"):
            try:
                db = _get_db(use_stub)
                n = db.reindex_master_cv(MASTER_CV, clear_existing=True)
                st.session_state["chroma_indexed"] = True
                st.sidebar.success(f"✅ {n} bloques indexados.")
            except Exception as exc:
                st.sidebar.error(f"❌ Error al indexar: {exc}")
    with col_check:
        if st.button("Verificar índice", use_container_width=True, key="btn_check"):
            try:
                db = _get_db(use_stub)
                count = db.collection.count()
                st.session_state["chroma_indexed"] = count > 0
                if count > 0:
                    st.sidebar.success(f"✅ Índice con {count} documentos.")
                else:
                    st.sidebar.warning("⚠️ Índice vacío (sin documentos).")
            except Exception as exc:
                st.sidebar.error(f"❌ Error al verificar: {exc}")

    st.sidebar.divider()
    st.sidebar.subheader("Observabilidad (Langfuse)")
    if langfuse_tracer and langfuse_tracer.enabled:
        st.sidebar.success("✅ Langfuse habilitado")
    else:
        st.sidebar.info("ℹ️ Langfuse deshabilitado (sin claves o SDK no disponible)")

    st.sidebar.divider()
    st.sidebar.caption("jobseeker — Pipeline de adaptación de CV")


# --------------------------------------------------------------------------- #
# Formulario de entrada de vacante
# --------------------------------------------------------------------------- #
def _render_vacancy_form() -> Optional[JobPosting]:
    st.title("📄 Adaptador de CV — Vacante a TailoredCV (ATS)")

    with st.form("vacancy_form", clear_on_submit=False):
        col1, col2 = st.columns(2)
        with col1:
            title = st.text_input("Puesto (title) *", value="Senior Data Scientist")
            company = st.text_input("Empresa (company) *", value="ExampleCo")
            url = st.text_input("URL de la oferta (opcional)", value="")
        with col2:
            requirements_raw = st.text_area(
                "Requisitos (uno por línea o separados por comas)",
                value="Python, XGBoost, MLOps, Fraud Prevention, Kubernetes",
                height=120,
            )
        description = st.text_area(
            "Descripción completa del puesto (job description)",
            value="Buscamos Senior Data Scientist con experiencia en ML, fraude y MLOps.",
            height=200,
        )

        submitted = st.form_submit_button("Procesar vacante y generar CV", use_container_width=True)

    if not submitted:
        return None

    if not title.strip() or not company.strip():
        st.error("Título y empresa son obligatorios.")
        return None

    return JobPosting(
        title=title.strip(),
        company=company.strip(),
        url=url.strip() or None,
        requirements=parse_requirements(requirements_raw),
        description=description.strip() or None,
    )


# --------------------------------------------------------------------------- #
# Procesamiento de la vacante
# --------------------------------------------------------------------------- #
def _process_vacancy(job: JobPosting) -> None:
    st.session_state["error_message"] = None
    st.session_state["processing"] = True

    try:
        db = _get_db(st.session_state["use_stub_embeddings"])
        if not _is_chroma_indexed(db):
            st.warning(
                "⚠️ El índice de ChromaDB está vacío o no existe. "
                "Usa 'Reindexar MASTER_CV' en la barra lateral antes de continuar."
            )

        quota_cache = _get_quota_cache()
        job_hash = QuotaCache.job_hash(job.model_dump())

        # Verificar caché
        from_cache = quota_cache.get_cached_cv(job_hash) is not None
        if from_cache:
            st.info(f"💾 Se encontró entrada en caché para esta vacante (job_hash: {job_hash[:12]}...).")

        # Modo live: verificar cuota y API key antes de intentar LLM real
        if not st.session_state["dry_run"]:
            if not OPENROUTER_API_KEY_ENV:
                st.error(
                    "❌ OPENROUTER_API_KEY no está configurada. No se puede ejecutar en modo LIVE. "
                    "Activa DRY_RUN o configura la clave en el entorno."
                )
                st.session_state["processing"] = False
                return
            if not quota_cache.can_call_llm():
                st.error(
                    "❌ Cuota diaria de LLM agotada. No se puede generar CV en modo LIVE. "
                    "Activa DRY_RUN o espera a mañana."
                )
                st.session_state["processing"] = False
                return

        agent = CVAgent(
            db=db,
            dry_run=st.session_state["dry_run"],
            quota_cache=quota_cache,
            auto_export=True,
        )

        with st.spinner("Generando TailoredCV..."):
            tailored = agent.process_job(job)

        # Guardar en sesión
        st.session_state["last_job_hash"] = job_hash
        st.session_state["last_tailored_cv"] = tailored
        st.session_state["last_job"] = job

        # Skills relativas al puesto
        role_skills_result = extract_role_skills(tailored, job, MASTER_CV)
        st.session_state["last_role_skills_result"] = role_skills_result

        # Exportar ATS
        out_dir = os_get_output_dir()
        export_paths = export_ats_cv(
            tailored, job, MASTER_CV, output_dir=out_dir, render_pdf_flag=True
        )
        st.session_state["last_export_paths"] = export_paths

        # Trazabilidad Langfuse (no bloqueante)
        if langfuse_tracer and langfuse_tracer.enabled:
            try:
                mode = "CACHE" if from_cache else ("DRY_RUN" if agent.dry_run else "LIVE")
                langfuse_tracer.trace_cv_generation(
                    job_hash=job_hash,
                    job_title=job.title,
                    job_company=job.company,
                    dry_run=bool(agent.dry_run),
                    referenced_block_ids=list(tailored.referenced_block_ids),
                    detected_gaps=list(tailored.detected_gaps),
                    mode=mode,
                )
                langfuse_tracer.flush()
            except Exception:
                pass

        st.success("✅ CV adaptado generado correctamente.")

    except QuotaExceededError as exc:
        st.session_state["error_message"] = f"Cuota diaria de LLM agotada: {exc}"
        st.error(f"❌ {st.session_state['error_message']}")
    except Exception as exc:
        st.session_state["error_message"] = str(exc)
        st.error(f"❌ Error procesando la vacante: {exc}")
    finally:
        st.session_state["processing"] = False


# --------------------------------------------------------------------------- #
# Renderizado de resultados
# --------------------------------------------------------------------------- #
def _render_results() -> None:
    tailored: Optional[TailoredCV] = st.session_state["last_tailored_cv"]
    job: Optional[JobPosting] = st.session_state["last_job"]
    role_skills_result: Optional[Dict[str, Any]] = st.session_state["last_role_skills_result"]
    export_paths: Optional[Dict[str, Any]] = st.session_state["last_export_paths"]

    if tailored is None or job is None:
        return

    st.divider()
    st.subheader("📋 Resultado: CV Adaptado (TailoredCV)")

    col_info1, col_info2, col_info3 = st.columns(3)
    with col_info1:
        st.metric("Rol objetivo", tailored.target_role)
    with col_info2:
        st.metric("Empresa objetivo", tailored.target_company)
    with col_info3:
        mode_label = "DRY_RUN" if st.session_state["dry_run"] else "LIVE"
        from_cache = (
            st.session_state["last_job_hash"] is not None
            and _get_quota_cache().get_cached_cv(st.session_state["last_job_hash"]) is not None
        )
        if from_cache:
            mode_label = "CACHE"
        st.metric("Modo", mode_label)

    st.caption(f"Resumen ejecutivo: {tailored.executive_summary}")

    # --------------------------------------------------------------------- #
    # Skills relativas al puesto
    # --------------------------------------------------------------------- #
    st.divider()
    st.subheader("🎯 Skills relativas al puesto")

    if role_skills_result:
        role_skills = role_skills_result.get("role_skills", [])
        detected_gaps = role_skills_result.get("detected_gaps", [])

        col_skills, col_gaps = st.columns(2)

        with col_skills:
            st.markdown("#### Skills verificadas en MASTER_CV")
            if role_skills:
                for rs in role_skills:
                    match_badge = "✅ Match" if rs.get("matched_in_job") else "➖ No match en puesto"
                    cat_label = {
                        "technical_ai": "Technical & AI",
                        "domain_risk": "Domain & Risk",
                        "tools_cloud": "Tools & Cloud",
                        "language": "Languages",
                    }.get(rs["category"], rs["category"])
                    reason = rs.get("match_reason")
                    reason_txt = f" ({reason})" if reason and reason not in ("direct",) else ""
                    score = rs.get("similarity_score")
                    score_txt = f" — similitud {score:.2f}" if isinstance(score, (int, float)) else ""
                    with st.expander(
                        f"{rs['skill']} — {cat_label} — {match_badge}{reason_txt}",
                        expanded=False,
                    ):
                        st.write(f"**Categoría:** {cat_label}")
                        st.write(f"**Match en puesto:** {'Sí' if rs.get('matched_in_job') else 'No'}{reason_txt}{score_txt}")
                        st.write(
                            f"**Bloques de origen (MASTER_CV):** {', '.join(rs['source_block_ids']) if rs['source_block_ids'] else 'ninguno'}"
                        )
            else:
                st.info("No se identificaron skills respaldadas por el MASTER_CV para este puesto.")

            st.caption(
                f"Total: {role_skills_result.get('total_skills', 0)} | "
                f"Con match: {role_skills_result.get('matched_skills_count', 0)} | "
                f"Sin match: {role_skills_result.get('unmatched_skills_count', 0)}"
            )

        with col_gaps:
            st.markdown("#### Brechas detectadas (detected_gaps)")
            if detected_gaps:
                for g in detected_gaps:
                    st.write(f"• {g}")
            else:
                st.info("No se detectaron brechas relevantes.")

    # --------------------------------------------------------------------- #
    # CV ATS: vista previa y descargas
    # --------------------------------------------------------------------- #
    st.divider()
    st.subheader("🖨️ CV ATS — Vista previa y descargas")

    if export_paths:
        col_preview, col_downloads = st.columns([2, 1])

        with col_preview:
            st.markdown("#### Versión Markdown ATS")
            ats_md_path = export_paths.get("ats_md")
            if ats_md_path and Path(ats_md_path).exists():
                md_content = Path(ats_md_path).read_text(encoding="utf-8")
                st.markdown(md_content)
            else:
                st.info("Markdown ATS no disponible.")

            st.markdown("#### Versión HTML ATS")
            ats_html_path = export_paths.get("ats_html")
            if ats_html_path and Path(ats_html_path).exists():
                html_content = Path(ats_html_path).read_text(encoding="utf-8")
                st.components.v1.html(html_content, height=600, scrolling=True)
            else:
                st.info("HTML ATS no disponible.")

        with col_downloads:
            st.markdown("#### Descargar archivos")

            # JSON estructurado
            json_path = export_paths.get("json")
            _format_file_download(
                "📥 JSON estructurado",
                json_path,
                "application/json",
                key_suffix="json",
            )

            # Markdown base (exporter.py)
            md_path = export_paths.get("md")
            _format_file_download(
                "📥 Markdown base",
                md_path,
                "text/markdown",
                key_suffix="md_base",
            )

            # Markdown ATS
            ats_md_path = export_paths.get("ats_md")
            _format_file_download(
                "📥 Markdown ATS",
                ats_md_path,
                "text/markdown",
                key_suffix="ats_md",
            )

            # HTML ATS
            ats_html_path = export_paths.get("ats_html")
            _format_file_download(
                "📥 HTML ATS",
                ats_html_path,
                "text/html",
                key_suffix="ats_html",
            )

            # PDF ATS (opcional)
            ats_pdf_path = export_paths.get("ats_pdf")
            if ats_pdf_path and Path(ats_pdf_path).exists():
                _format_file_download(
                    "📥 PDF ATS",
                    ats_pdf_path,
                    "application/pdf",
                    key_suffix="ats_pdf",
                )
            else:
                st.info("PDF ATS no disponible (reportlab no instalado o error al generar).")

    # --------------------------------------------------------------------- #
    # JSON del TailoredCV (descarga directa desde sesión)
    # --------------------------------------------------------------------- #
    if tailored is not None:
        st.divider()
        st.subheader("📦 TailoredCV estructurado (JSON)")
        json_bytes = tailored.model_dump_json(indent=2, ensure_ascii=False).encode("utf-8")
        st.download_button(
            label="📥 Descargar TailoredCV.json",
            data=json_bytes,
            file_name=f"{st.session_state.get('last_job_hash', 'cv')[:12]}_tailored_cv.json",
            mime="application/json",
            key="download_tailored_json",
        )
        with st.expander("Ver JSON en pantalla", expanded=False):
            st.code(tailored.model_dump_json(indent=2, ensure_ascii=False), language="json")


# --------------------------------------------------------------------------- #
# Mensaje de error persistente
# --------------------------------------------------------------------------- #
def _render_error() -> None:
    if st.session_state.get("error_message"):
        st.error(st.session_state["error_message"])
        if st.button("Dismiss error", key="btn_dismiss_error"):
            st.session_state["error_message"] = None
            st.rerun()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    _render_sidebar()
    _render_error()

    job = _render_vacancy_form()

    if job is not None and not st.session_state["processing"]:
        _process_vacancy(job)

    _render_results()


if __name__ == "__main__":
    main()
