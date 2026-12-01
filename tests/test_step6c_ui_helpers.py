# tests/test_step6c_ui_helpers.py
"""
Tests del PASO 6C: helpers de UI y flujo end-to-end skills + renderizado ATS.

Usa tmp_path y monkeypatch. 0 llamadas reales a OpenRouter, sin red.
No importa `ui_app` directamente (evita depender del runtime de Streamlit).
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

# Helper puro de UI (seguro de importar sin contexto de Streamlit)
from ui_helpers import parse_requirements  # noqa: E402

from master_cv import MASTER_CV  # noqa: E402
from schemas import JobPosting, TailoredCV  # noqa: E402
from vector_store import MasterCVDatabase, _KeywordStubEmbeddingFunction  # noqa: E402
from quota_cache import QuotaCache  # noqa: E402
from cv_agent import CVAgent  # noqa: E402
from cv_renderer import extract_role_skills, export_ats_cv  # noqa: E402


# --------------------------------------------------------------------------- #
# Helpers de prueba
# --------------------------------------------------------------------------- #
def _example_job() -> JobPosting:
    return JobPosting(
        title="Senior Data Scientist",
        company="TestCo",
        url="https://example.com/job/1",
        description="Buscamos Senior Data Scientist con Python, XGBoost, MLOps y fraude.",
        requirements=["Python", "XGBoost", "MLOps", "Fraud Prevention", "Kubernetes"],
    )


def _master_ids() -> set:
    return {b["id"] for b in MASTER_CV}


# --------------------------------------------------------------------------- #
# 1. Parseo de requisitos (ui_helpers.parse_requirements)
# --------------------------------------------------------------------------- #
def test_parse_requirements_comas():
    assert parse_requirements("Python, XGBoost, MLOps") == ["Python", "XGBoost", "MLOps"]


def test_parse_requirements_saltos_linea():
    assert parse_requirements("Python\nXGBoost\nMLOps") == ["Python", "XGBoost", "MLOps"]


def test_parse_requirements_mezclado():
    assert parse_requirements("Python, XGBoost\nMLOps, SQL") == ["Python", "XGBoost", "MLOps", "SQL"]


def test_parse_requirements_elimina_vacios_y_duplicados():
    assert parse_requirements("Python, , XGBoost, Python, , MLOps") == [
        "Python", "XGBoost", "MLOps",
    ]


def test_parse_requirements_espacios_alrededor():
    assert parse_requirements("  Python  ,  XGBoost  ") == ["Python", "XGBoost"]


def test_parse_requirements_vacio():
    assert parse_requirements("") == []
    assert parse_requirements("   ") == []


def test_parse_requirements_none_no_crashea():
    # parse_requirements(None) convierte a str "None" y lo devuelve como un token;
    # el comportamiento clave es que no crashee.
    resultado = parse_requirements(None)
    assert isinstance(resultado, list)


# --------------------------------------------------------------------------- #
# 2. Flujo end-to-end dry_run: JobPosting -> process_job -> extract_role_skills -> export_ats_cv
# --------------------------------------------------------------------------- #
@pytest.fixture
def env_tmp(tmp_path, monkeypatch):
    """Aísla variables de entorno y directorios en tmp_path."""
    monkeypatch.setenv("DRY_RUN", "true")
    monkeypatch.setenv("ENABLE_DYNAMIC_CV", "true")
    monkeypatch.setenv("MAX_DAILY_LLM_CALLS", "2")
    monkeypatch.setenv("MAX_AGENT_STEPS", "3")
    monkeypatch.setenv("CV_STATE_FILE", str(tmp_path / "state.json"))
    monkeypatch.setenv("CV_OUTPUT_DIR", str(tmp_path / "outputs" / "cvs"))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma_db"))
    monkeypatch.setenv("CHROMA_COLLECTION_NAME", "test_master_cv_blocks")
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    return tmp_path


def _setup_indexed_db(tmp_path):
    """Crea y reindexa una MasterCVDatabase en tmp_path con stub."""
    db = MasterCVDatabase(
        persist_dir=str(tmp_path / "chroma_db"),
        collection_name="test_master_cv_blocks",
        embedding_function=_KeywordStubEmbeddingFunction(),
    )
    n = db.reindex_master_cv(MASTER_CV, clear_existing=True)
    assert n == len(MASTER_CV)
    assert db.collection.count() == len(MASTER_CV)
    return db


def test_end_to_end_dry_run_generates_cv_and_ats_files(env_tmp, tmp_path):
    """Flujo completo dry_run: JobPosting -> process_job -> extract_role_skills -> export_ats_cv."""
    db = _setup_indexed_db(tmp_path)
    monkeypatch = env_tmp  # tmp_path ya configurado vía fixture

    quota_cache = QuotaCache()
    remaining_antes = quota_cache.remaining_llm_calls()
    assert remaining_antes == 2

    job = _example_job()
    agent = CVAgent(db=db, dry_run=True, quota_cache=quota_cache, auto_export=True)

    # process_job en dry_run no debe consumir cuota.
    tailored = agent.process_job(job)
    assert isinstance(tailored, TailoredCV)
    assert quota_cache.remaining_llm_calls() == remaining_antes  # sin consumir cuota

    # Trazabilidad: referenced_block_ids y source_ids son válidos en MASTER_CV.
    master_ids = _master_ids()
    for bid in tailored.referenced_block_ids:
        assert bid in master_ids, f"referenced_block_id inválido: {bid}"
    for item in tailored.experience:
        for sid in item.source_ids:
            assert sid in master_ids, f"source_id inválido: {sid}"

    # extract_role_skills: solo skills de MASTER_CV.
    role_skills_result = extract_role_skills(tailored, job, MASTER_CV)
    master_skills = {str(s).lower() for b in MASTER_CV for s in b.get("skills", [])}
    for rs in role_skills_result["role_skills"]:
        assert rs["skill"].lower() in master_skills, f"Skill no en MASTER_CV: {rs['skill']}"
        for bid in rs["source_block_ids"]:
            assert bid in master_ids, f"source_block_id inválido: {bid}"

    # detected_gaps mantenidos por separado.
    assert set(role_skills_result["detected_gaps"]) == set(tailored.detected_gaps)

    # export_ats_cv: genera archivos ATS esperados.
    out_dir = str(tmp_path / "outputs" / "cvs")
    export_paths = export_ats_cv(tailored, job, MASTER_CV, output_dir=out_dir, render_pdf_flag=False)

    assert export_paths["json"] is not None and Path(export_paths["json"]).exists()
    assert export_paths["md"] is not None and Path(export_paths["md"]).exists()
    assert export_paths["ats_md"] is not None and Path(export_paths["ats_md"]).exists()
    assert export_paths["ats_html"] is not None and Path(export_paths["ats_html"]).exists()

    # Contenido coherente.
    ats_md_text = Path(export_paths["ats_md"]).read_text(encoding="utf-8")
    assert "## Core Skills for Role" in ats_md_text
    assert "## Experience" in ats_md_text
    assert tailored.target_role in ats_md_text

    # JSON estructurado válido.
    json_data = json.loads(Path(export_paths["json"]).read_text(encoding="utf-8"))
    assert json_data["tailored_cv"]["target_role"] == tailored.target_role
    assert json_data["job"]["company"] == job.company


def test_end_to_end_cache_segunda_vez_sin_regenerar(env_tmp, tmp_path):
    """La misma vacante por segunda vez usa caché y no vuelve a ejecutar el agente."""
    db = _setup_indexed_db(tmp_path)
    quota_cache = QuotaCache()

    job = _example_job()
    job_hash = QuotaCache.job_hash(job.model_dump())

    agent = CVAgent(db=db, dry_run=True, quota_cache=quota_cache, auto_export=True)
    cv1 = agent.process_job(job)
    cv2 = agent.process_job(job)

    assert cv1.model_dump() == cv2.model_dump()
    assert quota_cache.get_cached_cv(job_hash) is not None


def test_end_to_end_respects_cuota_no_rompen(env_tmp, tmp_path):
    """En dry_run la cuota no se consume; la caché no se corrompe."""
    db = _setup_indexed_db(tmp_path)
    quota_cache = QuotaCache()
    antes = quota_cache.remaining_llm_calls()

    job = _example_job()
    agent = CVAgent(db=db, dry_run=True, quota_cache=quota_cache, auto_export=True)
    agent.process_job(job)
    agent.process_job(job)

    assert quota_cache.remaining_llm_calls() == antes  # dry_run no consume cuota
    # Caché intacta: una sola entrada para el hash.
    job_hash = QuotaCache.job_hash(job.model_dump())
    entrada = quota_cache.get_cached_cv(job_hash)
    assert entrada is not None
    assert entrada["target_role"] == job.title


# --------------------------------------------------------------------------- #
# 3. JobPosting construction from raw inputs (simula formulario de UI)
# --------------------------------------------------------------------------- #
def test_job_posting_from_raw_inputs():
    """Simula los datos que llegaría a enviar el formulario de ui_app."""
    requirements = parse_requirements("Python, XGBoost, Python, MLOps, , Kubernetes")
    assert requirements == ["Python", "XGBoost", "MLOps", "Kubernetes"]

    job = JobPosting(
        title="Senior ML Engineer",
        company="AI Co",
        url="https://example.com/job/2",
        requirements=requirements,
        description="Necesitamos ML y MLOps.",
    )
    assert job.title == "Senior ML Engineer"
    assert job.company == "AI Co"
    assert job.url == "https://example.com/job/2"
    assert job.requirements == ["Python", "XGBoost", "MLOps", "Kubernetes"]
    assert job.description == "Necesitamos ML y MLOps."
