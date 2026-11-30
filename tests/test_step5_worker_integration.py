# tests/test_step5_worker_integration.py
"""
Tests del PASO 5: Integración en worker_agent.py, observabilidad Langfuse y alertas enriquecidas de Telegram.

Usa tmp_path, monkeypatch y mocks/fakes. No depende de RabbitMQ real, Telegram real,
red ni Langfuse real. Las variables de entorno se aíslan por test.
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

import worker_agent  # noqa: E402
from master_cv import MASTER_CV  # noqa: E402
from schemas import JobPosting  # noqa: E402
from vector_store import MasterCVDatabase, _KeywordStubEmbeddingFunction  # noqa: E402
from quota_cache import QuotaCache  # noqa: E402
from cv_agent import CVAgent  # noqa: E402


# --------------------------------------------------------------------------- #
# Fixtures y helpers
# --------------------------------------------------------------------------- #
@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """Aísla variables de entorno y directorios para cada test del Paso 5."""
    monkeypatch.setenv("DRY_RUN", "true")
    monkeypatch.setenv("ENABLE_DYNAMIC_CV", "true")
    monkeypatch.setenv("MAX_DAILY_LLM_CALLS", "2")
    monkeypatch.setenv("MAX_AGENT_STEPS", "3")
    monkeypatch.setenv("CV_STATE_FILE", str(tmp_path / "state.json"))
    monkeypatch.setenv("CV_OUTPUT_DIR", str(tmp_path / "outputs" / "cvs"))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma_db"))
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    return tmp_path


def _match_job() -> dict:
    """Vacante que coincide (is_match=True) con CANDIDATE_PROFILE."""
    return {
        "title": "Senior Data Scientist",
        "company": "TestCo",
        "url": "https://example.com/job/1",
        "requirements": ["Python", "XGBoost", "MLOps"],
        "description": "Vacante de prueba para el worker.",
    }


def _no_match_job() -> dict:
    """Vacante que no coincide (is_match=False)."""
    return {
        "title": "Senior DevOps",
        "company": "InfraCo",
        "url": "https://example.com/job/2",
        "requirements": ["Kubernetes", "Terraform", "AWS"],
        "description": "Vacante de infraestructura.",
    }


class FakeCh:
    def __init__(self) -> None:
        self.acked = False

    def basic_ack(self, delivery_tag) -> None:
        self.acked = True


class FakeMethod:
    def __init__(self) -> None:
        self.delivery_tag = 1


def _capture_telegram(monkeypatch):
    """Reemplaza requests.post en worker_agent para capturar el payload sin red."""
    calls = []

    def fake_post(url, json=None, **kwargs):
        calls.append({"url": url, "json": json})
        resp = MagicMock()
        resp.status_code = 200
        resp.text = "ok"
        return resp

    monkeypatch.setattr(worker_agent.requests, "post", fake_post)
    # Asegurar que el worker intente enviar Telegram.
    monkeypatch.setattr(worker_agent, "TELEGRAM_BOT_TOKEN", "fake_token")
    monkeypatch.setattr(worker_agent, "TELEGRAM_CHAT_ID", "fake_chat")
    return calls


def _setup_dynamic_cv(monkeypatch, tmp_path):
    """Configura MasterCVDatabase, QuotaCache y export_tailored_cv para usar tmp_path."""
    # Base vectorial real en tmp_path, reindexada con MASTER_CV.
    db = MasterCVDatabase(
        persist_dir=str(tmp_path / "chroma_db"),
        collection_name="test_master_cv_blocks",
        embedding_function=_KeywordStubEmbeddingFunction(),
    )
    db.reindex_master_cv(MASTER_CV, clear_existing=True)

    # worker_agent.MasterCVDatabase() devolverá esta instancia reindexada.
    monkeypatch.setattr(worker_agent, "MasterCVDatabase", lambda *a, **k: db)

    # QuotaCache sigue siendo la clase real, pero CV_STATE_FILE apunta a tmp_path
    # (ya configurado en isolated_env). QuotaCache.job_hash sigue disponible.

    # Exportador falso que escribe en tmp_path y devuelve rutas.
    def fake_export(tailored_cv, job):
        out_dir = tmp_path / "outputs" / "cvs"
        out_dir.mkdir(parents=True, exist_ok=True)
        base = "testco_senior_data_scientist_20260101_abcd1234"
        jp = out_dir / f"{base}.json"
        mp = out_dir / f"{base}.md"
        jp.write_text(json.dumps({"ok": True}, ensure_ascii=False), encoding="utf-8")
        mp.write_text("# CV de prueba", encoding="utf-8")
        return {"json": jp, "md": mp}

    monkeypatch.setattr(worker_agent, "export_tailored_cv", fake_export)

    # Langfuse deshabilitado por defecto (sin claves).
    worker_agent.langfuse_tracer = None

    return db


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_is_match_true_dry_run_generates_cv_and_enriched_telegram(
    isolated_env, tmp_path, monkeypatch
):
    """a) is_match=True + DRY_RUN=true -> genera/exporta CV y alerta Telegram enriquecida."""
    calls = _capture_telegram(monkeypatch)
    _setup_dynamic_cv(monkeypatch, tmp_path)

    job = _match_job()
    ch = FakeCh()
    method = FakeMethod()

    worker_agent.callback_procesar_empleo(
        ch, method, properties=None, body=json.dumps(job).encode("utf-8")
    )

    # El mensaje debe ser acknowledged siempre.
    assert ch.acked is True

    # Telegram debe haberse intentado enviar.
    assert len(calls) == 1, f"Se esperaba 1 llamada a Telegram, se hizo {len(calls)}"
    payload = calls[0]["json"]
    texto = payload.get("text", "")

    # Formato base preservado.
    assert "¡NUEVA VACANTE ALINEADA A TU PERFIL!" in texto
    assert "Senior Data Scientist" in texto
    assert "TestCo" in texto
    assert "Match:" in texto
    assert "Análisis:" in texto
    assert "Ver Oferta en LinkedIn" in texto

    # Sección enriquecida del CV dinámico.
    assert "CV Dinámico:" in texto
    assert "Modo: DRY_RUN" in texto
    assert "Brechas:" in texto
    assert "Archivo:" in texto
    assert ".md" in texto  # ruta del archivo exportado


def test_is_match_false_descarta_sin_cv_ni_llm(isolated_env, tmp_path, monkeypatch):
    """b) is_match=False -> se descarta sin generar CV ni llamar al LLM."""
    calls = _capture_telegram(monkeypatch)
    _setup_dynamic_cv(monkeypatch, tmp_path)

    # Contador de instanciaciones de CVAgent (no debe llamarse).
    cv_agent_instantiated = [0]
    real_cv_agent = CVAgent

    class CountingCVAgent:
        def __init__(self, *a, **k):
            cv_agent_instantiated[0] += 1
            raise RuntimeError("CVAgent no debe instantiarse para is_match=False")

    monkeypatch.setattr(worker_agent, "CVAgent", CountingCVAgent)

    job = _no_match_job()
    ch = FakeCh()
    method = FakeMethod()

    worker_agent.callback_procesar_empleo(
        ch, method, properties=None, body=json.dumps(job).encode("utf-8")
    )

    assert ch.acked is True
    assert cv_agent_instantiated[0] == 0, "CVAgent no debe instantiarse cuando no hay match."
    assert len(calls) == 0, "No se debe enviar Telegram cuando no hay match."


def test_quota_exceeded_or_cv_failure_does_not_break_flow(
    isolated_env, tmp_path, monkeypatch
):
    """c) QuotaExceededError o falla en generación de CV: no rompe el flujo ni tira excepción."""
    calls = _capture_telegram(monkeypatch)
    _setup_dynamic_cv(monkeypatch, tmp_path)

    # Hacer que CVAgent.process_job lance QuotaExceededError.
    from llm_client import QuotaExceededError  # noqa: E402

    class FailingCVAgent:
        def __init__(self, *a, **k):
            pass

        def process_job(self, job_posting):
            raise QuotaExceededError("Cuota diaria agotada")

    monkeypatch.setattr(worker_agent, "CVAgent", FailingCVAgent)

    job = _match_job()
    ch = FakeCh()
    method = FakeMethod()

    # No debe lanzar excepción no controlada.
    worker_agent.callback_procesar_empleo(
        ch, method, properties=None, body=json.dumps(job).encode("utf-8")
    )

    assert ch.acked is True
    # Telegram base debe enviarse aunque falle el CV dinámico.
    assert len(calls) == 1
    texto = calls[0]["json"].get("text", "")
    assert "¡NUEVA VACANTE ALINEADA A TU PERFIL!" in texto
    # No debe haber sección de CV dinámico (o sí, pero sin ruta real porque falló).
    assert "CV Dinámico:" not in texto


def test_observability_degrades_silently_without_langfuse(
    isolated_env, tmp_path, monkeypatch
):
    """d) Langfuse no configurado -> degrada en silencio sin romper el flujo."""
    calls = _capture_telegram(monkeypatch)
    _setup_dynamic_cv(monkeypatch, tmp_path)

    # Asegurar que el tracer es None (sin claves).
    worker_agent.langfuse_tracer = None

    job = _match_job()
    ch = FakeCh()
    method = FakeMethod()

    worker_agent.callback_procesar_empleo(
        ch, method, properties=None, body=json.dumps(job).encode("utf-8")
    )

    assert ch.acked is True
    assert len(calls) == 1


def test_observability_degrades_silently_when_langfuse_raises(
    isolated_env, tmp_path, monkeypatch
):
    """d) Langfuse configurado pero lanza error -> degrada en silencio."""
    calls = _capture_telegram(monkeypatch)
    _setup_dynamic_cv(monkeypatch, tmp_path)

    # Simular tracer habilitado que falla al enviar trazas.
    fake_tracer = MagicMock()
    fake_tracer.enabled = True
    fake_tracer.trace_evaluation.side_effect = Exception("red/langfuse caído")
    fake_tracer.trace_cv_generation.side_effect = Exception("red/langfuse caído")
    fake_tracer.flush.side_effect = Exception("flush falló")
    worker_agent.langfuse_tracer = fake_tracer

    job = _match_job()
    ch = FakeCh()
    method = FakeMethod()

    # No debe lanzar excepción aunque Langfuse falle.
    worker_agent.callback_procesar_empleo(
        ch, method, properties=None, body=json.dumps(job).encode("utf-8")
    )

    assert ch.acked is True
    assert len(calls) == 1


def test_sanitize_markdown_breaks_telegram_parse_mode_fallback(
    isolated_env, tmp_path, monkeypatch
):
    """Telegram con caracteres Markdown en textos dinámicos no rompe el envío (fallback seguro)."""
    calls = _capture_telegram(monkeypatch)
    _setup_dynamic_cv(monkeypatch, tmp_path)

    # Forzar que el primer intento de Telegram falle (status != 200) para probar fallback.
    original_post = worker_agent.requests.post
    call_count = [0]

    def flaky_post(url, json=None, **kwargs):
        call_count[0] += 1
        resp = MagicMock()
        if call_count[0] == 1:
            resp.status_code = 400
            resp.text = "Bad Request"
        else:
            resp.status_code = 200
            resp.text = "ok"
        return resp

    monkeypatch.setattr(worker_agent.requests, "post", flaky_post)
    monkeypatch.setattr(worker_agent, "TELEGRAM_BOT_TOKEN", "fake_token")
    monkeypatch.setattr(worker_agent, "TELEGRAM_CHAT_ID", "fake_chat")

    # Título con caracteres Markdown problemáticos.
    job = {
        **_match_job(),
        "title": "Senior Data *Scientist_ [Test] (Python)",
    }
    ch = FakeCh()
    method = FakeMethod()

    worker_agent.callback_procesar_empleo(
        ch, method, properties=None, body=json.dumps(job).encode("utf-8")
    )

    assert ch.acked is True
    assert call_count[0] == 2, f"Se esperaba fallback (2 llamadas), se hizo {call_count[0]}"
