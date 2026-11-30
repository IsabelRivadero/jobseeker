# tests/test_step3_cv_agent.py
"""
Tests del PASO 3: Flujo agentic acotado, caché y modo DRY_RUN.

Usa tmp_path para el estado/caché y para MasterCVDatabase, con el embedding
stub del Paso 2 (rápido, sin descargas ni internet).

Las variables de entorno se aíslan por test con monkeypatch para evitar
filtración entre suites (Paso 3 usa DRY_RUN=true, Paso 4 usa false).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from cv_agent import CVAgent  # noqa: E402
from master_cv import MASTER_CV  # noqa: E402
from quota_cache import QuotaCache  # noqa: E402
from schemas import ExperienceSectionItem, JobPosting, TailoredCV  # noqa: E402
from vector_store import MasterCVDatabase, _KeywordStubEmbeddingFunction  # noqa: E402


@pytest.fixture
def db(tmp_path):
    persist_dir = str(tmp_path / "chroma_db")
    return MasterCVDatabase(
        persist_dir=persist_dir,
        collection_name="test_master_cv_blocks",
        embedding_function=_KeywordStubEmbeddingFunction(),
    )


@pytest.fixture(autouse=True)
def _env_dry_run_true(monkeypatch):
    """Aísla cada test del Paso 3: DRY_RUN=true y pasos limitados."""
    monkeypatch.setenv("DRY_RUN", "true")
    monkeypatch.setenv("MAX_AGENT_STEPS", "3")
    monkeypatch.setenv("MAX_DAILY_LLM_CALLS", "2")


def _example_job() -> JobPosting:
    return JobPosting(
        title="Senior Data Scientist",
        company="ExampleCo",
        url="https://example.com/job/1",
        description="Buscamos Senior Data Scientist con Python, XGBoost y MLOps.",
        requirements=["Python", "XGBoost", "MLOps", "Kubernetes"],
    )


def test_dry_run_flow_returns_valid_tailored_cv(db, qcache_fixture):
    """Flujo completo DRY_RUN=True -> TailoredCV válido con IDs trazables."""
    db.reindex_master_cv(MASTER_CV, clear_existing=True)
    agent = CVAgent(db=db, dry_run=True, max_steps=3, quota_cache=qcache_fixture)
    job = _example_job()

    cv = agent.process_job(job)

    assert isinstance(cv, TailoredCV)
    assert cv.target_role == "Senior Data Scientist"
    assert cv.target_company == "ExampleCo"
    assert cv.executive_summary
    assert cv.highlighted_skills
    assert len(cv.experience) >= 1

    master_ids = {b["id"] for b in MASTER_CV}
    for item in cv.experience:
        assert isinstance(item, ExperienceSectionItem)
        for sid in item.source_ids:
            assert sid in master_ids, f"source_id {sid} no existe en MASTER_CV"
    for bid in cv.referenced_block_ids:
        assert bid in master_ids, f"referenced_block_id {bid} no existe en MASTER_CV"


def test_cache_second_time_returns_same_without_regeneration(db, qcache_fixture):
    """La misma vacante por segunda vez se recupera desde caché."""
    db.reindex_master_cv(MASTER_CV, clear_existing=True)
    agent = CVAgent(db=db, dry_run=True, max_steps=3, quota_cache=qcache_fixture)
    job = _example_job()

    cv1 = agent.process_job(job)
    cv2 = agent.process_job(job)

    assert cv1.model_dump() == cv2.model_dump()
    job_hash = QuotaCache.job_hash(job.model_dump())
    assert qcache_fixture.get_cached_cv(job_hash) is not None


def test_quota_daily_limit(tmp_path, monkeypatch):
    """can_call_llm respeta MAX_DAILY_LLM_CALLS, decrementa y bloquea al agotarse."""
    monkeypatch.setenv("MAX_DAILY_LLM_CALLS", "2")
    qcache = QuotaCache(state_file=str(tmp_path / "quota.json"))

    assert qcache.can_call_llm() is True
    assert qcache.remaining_llm_calls() == 2

    qcache.record_llm_call()
    assert qcache.remaining_llm_calls() == 1
    assert qcache.can_call_llm() is True

    qcache.record_llm_call()
    assert qcache.remaining_llm_calls() == 0
    assert qcache.can_call_llm() is False


def test_no_network_calls(monkeypatch, db, qcache_fixture):
    """Confirmar que no hay llamadas de red/LLM durante el suite (DRY_RUN=True)."""
    calls = []

    def boom(*a, **k):
        calls.append(True)
        raise AssertionError("Se intentó hacer una llamada de red")

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", boom)

    db.reindex_master_cv(MASTER_CV, clear_existing=True)
    agent = CVAgent(db=db, dry_run=True, max_steps=3, quota_cache=qcache_fixture)
    cv = agent.process_job(_example_job())

    assert calls == []
    assert isinstance(cv, TailoredCV)
    assert qcache_fixture.remaining_llm_calls() == 2


def test_dry_run_false_requires_quota(tmp_path, monkeypatch, db):
    """DRY_RUN=False sin cuota bloquea antes de consumir (punto de extensión)."""
    monkeypatch.setenv("DRY_RUN", "false")
    monkeypatch.setenv("MAX_DAILY_LLM_CALLS", "0")
    qcache = QuotaCache(state_file=str(tmp_path / "q.json"))
    agent = CVAgent(db=db, dry_run=False, max_steps=3, quota_cache=qcache)

    with pytest.raises(RuntimeError, match="Cuota diaria de LLM agotada"):
        agent._invoke_remote_llm_or_raise("system prompt", "user prompt")


def test_agent_respects_max_steps(monkeypatch, db, qcache_fixture):
    """El agente no excede MAX_AGENT_STEPS."""
    monkeypatch.setenv("MAX_AGENT_STEPS", "1")
    db.reindex_master_cv(MASTER_CV, clear_existing=True)
    agent = CVAgent(db=db, dry_run=True, max_steps=1, quota_cache=qcache_fixture)

    with pytest.raises(RuntimeError, match="Se excedió el límite"):
        agent.consultar_resumen_y_skills_base()
        agent.buscar_experiencia_cv("python")


@pytest.fixture
def qcache_fixture(tmp_path):
    return QuotaCache(state_file=str(tmp_path / "state.json"))
