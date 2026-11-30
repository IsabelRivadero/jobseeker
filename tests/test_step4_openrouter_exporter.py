# tests/test_step4_openrouter_exporter.py
"""
Tests del PASO 4: Conexión real a OpenRouter y exportador de CVs.

Ningún test realiza llamadas reales a internet ni consume cuota de OpenRouter:
se inyecta un callable mock que simula el cliente LLM.

Las variables de entorno se aíslan por test con monkeypatch para evitar
filtración entre suites (Paso 3 usa DRY_RUN=true, Paso 4 usa false).
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from cv_agent import CVAgent  # noqa: E402
from exporter import export_tailored_cv  # noqa: E402
from master_cv import MASTER_CV  # noqa: E402
from quota_cache import QuotaCache  # noqa: E402
from schemas import JobPosting, TailoredCV  # noqa: E402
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
def _env_dry_run_false(monkeypatch):
    """Aísla cada test del Paso 4: DRY_RUN=false y cuota de 2."""
    monkeypatch.setenv("DRY_RUN", "false")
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


def _valid_llm_json() -> str:
    """Devuelve un JSON válido que cumple el esquema TailoredCV."""
    return json.dumps({
        "target_role": "Senior Data Scientist",
        "target_company": "ExampleCo",
        "executive_summary": "Perfil adaptado para ExampleCo usando MASTER_CV.",
        "highlighted_skills": ["Python", "XGBoost", "MLOps"],
        "experience": [
            {
                "organization": "MetLife",
                "role": "Data Scientist Sr / ML Engineer Sr",
                "period": "2026 – present",
                "selected_bullets": ["MLEngineer Copilot con Agentic AI"],
                "source_ids": ["EXP-METLIFE-01"],
            }
        ],
        "detected_gaps": ["Kubernetes"],
        "referenced_block_ids": ["EXP-METLIFE-01"],
    })


def _invalid_json() -> str:
    """JSON mal formado para forzar reintento."""
    return "{ no es json valido }"


class _CallCounter:
    """Contador de invocaciones al callable mock del LLM."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        if self.calls <= len(self.responses):
            return self.responses[self.calls - 1]
        raise AssertionError(f"Se invocó al LLM más veces de lo esperado ({self.calls})")


def test_dry_run_false_flow_calls_llm_once_and_caches(db, qcache_fixture):
    """DRY_RUN=False con mock: se llama al LLM 1 vez, se guarda en caché, y
    una segunda llamada para la misma vacante no vuelve a invocar el LLM."""
    db.reindex_master_cv(MASTER_CV, clear_existing=True)
    counter = _CallCounter([_valid_llm_json()])
    agent = CVAgent(db=db, dry_run=False, max_steps=3, quota_cache=qcache_fixture, llm_callable=counter)

    job = _example_job()
    cv1 = agent.process_job(job)

    assert isinstance(cv1, TailoredCV)
    assert cv1.target_role == "Senior Data Scientist"
    assert cv1.target_company == "ExampleCo"
    assert counter.calls == 1, f"Se esperaba 1 llamada al LLM, se hizo {counter.calls}"
    assert qcache_fixture.remaining_llm_calls() == 1  # se consumió 1 de 2

    # Segunda vez: desde caché, sin invocar al LLM.
    cv2 = agent.process_job(job)
    assert cv1.model_dump() == cv2.model_dump()
    assert counter.calls == 1, f"El LLM no debe volver a llamarse por caché. Calls: {counter.calls}"


def test_retry_on_invalid_json_then_valid(db, qcache_fixture):
    """Si el primer intento devuelve JSON inválido, se reintenta una vez (2 llamadas totales)."""
    db.reindex_master_cv(MASTER_CV, clear_existing=True)
    counter = _CallCounter([_invalid_json(), _valid_llm_json()])
    agent = CVAgent(db=db, dry_run=False, max_steps=3, quota_cache=qcache_fixture, llm_callable=counter)

    cv = agent.process_job(_example_job())
    assert isinstance(cv, TailoredCV)
    assert counter.calls == 2, f"Se esperaban 2 llamadas (retry), se hizo {counter.calls}"
    assert qcache_fixture.remaining_llm_calls() == 0  # se consumió el cupo de 2


def test_quota_blocked_no_llm_call(db, qcache_fixture):
    """Si can_call_llm() es False, no se invoca el callable ni se incrementa el contador."""
    db.reindex_master_cv(MASTER_CV, clear_existing=True)
    # Agotar cuota previamente.
    qcache_fixture.record_llm_call()
    qcache_fixture.record_llm_call()
    assert qcache_fixture.can_call_llm() is False

    counter = _CallCounter([_valid_llm_json()])
    agent = CVAgent(db=db, dry_run=False, max_steps=3, quota_cache=qcache_fixture, llm_callable=counter)

    with pytest.raises(Exception, match="cuota|Cuota"):
        agent.process_job(_example_job())

    assert counter.calls == 0, "El LLM no debe invocarse cuando no hay cuota."
    assert qcache_fixture.remaining_llm_calls() == 0


def test_sanitize_nonexistent_ids(db, qcache_fixture):
    """IDs inexistentes en referenced_block_ids / source_ids se filtran con advertencia."""
    db.reindex_master_cv(MASTER_CV, clear_existing=True)
    # Respuesta válida pero con un ID alucinado.
    bad_json = json.dumps({
        "target_role": "Senior Data Scientist",
        "target_company": "ExampleCo",
        "executive_summary": "Resumen.",
        "highlighted_skills": ["Python"],
        "experience": [
            {
                "organization": "MetLife",
                "role": "Data Scientist Sr",
                "period": "2026 – present",
                "selected_bullets": ["Bullet"],
                "source_ids": ["EXP-METLIFE-01", "ID-INE-XISTENTE"],
            }
        ],
        "detected_gaps": [],
        "referenced_block_ids": ["EXP-METLIFE-01", "ID-ALUCINADO"],
    })
    counter = _CallCounter([bad_json])
    agent = CVAgent(db=db, dry_run=False, max_steps=3, quota_cache=qcache_fixture, llm_callable=counter)

    cv = agent.process_job(_example_job())
    master_ids = {b["id"] for b in MASTER_CV}
    assert "ID-INE-XISTENTE" not in [s for i in cv.experience for s in i.source_ids]
    assert "ID-ALUCINADO" not in cv.referenced_block_ids
    assert all(s in master_ids for i in cv.experience for s in i.source_ids)
    assert all(b in master_ids for b in cv.referenced_block_ids)


def test_exporter_creates_json_and_md(tmp_path):
    """exporter.py crea archivos .json y .md con contenido coherente."""
    job = _example_job()
    cv = TailoredCV(
        target_role="Senior Data Scientist",
        target_company="ExampleCo",
        executive_summary="Resumen de prueba.",
        highlighted_skills=["Python", "XGBoost"],
        experience=[
            {
                "organization": "MetLife",
                "role": "Data Scientist Sr",
                "period": "2026 – present",
                "selected_bullets": ["Detección de fraude"],
                "source_ids": ["EXP-METLIFE-01"],
            }
        ],
        detected_gaps=["Kubernetes"],
        referenced_block_ids=["EXP-METLIFE-01"],
    )

    result = export_tailored_cv(cv, job, output_dir=str(tmp_path / "outputs"))

    assert set(result.keys()) == {"json", "md"}
    assert result["json"].exists()
    assert result["md"].exists()

    json_data = json.loads(result["json"].read_text(encoding="utf-8"))
    assert json_data["tailored_cv"]["target_role"] == "Senior Data Scientist"
    assert json_data["job"]["title"] == "Senior Data Scientist"
    assert json_data["job"]["company"] == "ExampleCo"
    assert "exported_at" in json_data

    md_content = result["md"].read_text(encoding="utf-8")
    assert "# CV Adaptado — Senior Data Scientist" in md_content
    assert "ExampleCo" in md_content
    assert "Resumen de prueba." in md_content
    assert "Python" in md_content
    assert "EXP-METLIFE-01" in md_content


@pytest.fixture
def qcache_fixture(tmp_path):
    return QuotaCache(state_file=str(tmp_path / "state.json"))
