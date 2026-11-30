# tests/test_step2_vector_store.py
"""
Tests del PASO 2: Memoria Vectorial con ChromaDB + Sentence Transformers.

Usa tmp_path para no ensuciar ./data/chroma_db e inyecta un embedding stub
determinístico (_KeywordStubEmbeddingFunction) para no descargar modelos pesados
ni requerir internet.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from master_cv import MASTER_CV  # noqa: E402
from vector_store import (  # noqa: E402
    MasterCVDatabase,
    _KeywordStubEmbeddingFunction,
)


@pytest.fixture
def db(tmp_path):
    """Base vectorial en directorio temporal con embedding stub determinístico."""
    persist_dir = str(tmp_path / "chroma_db")
    return MasterCVDatabase(
        persist_dir=persist_dir,
        collection_name="test_master_cv_blocks",
        embedding_function=_KeywordStubEmbeddingFunction(),
    )


def test_reindex_idempotent_and_count(db):
    """Reindexación idempotente: cantidad de documentos == len(MASTER_CV)."""
    n1 = db.reindex_master_cv(MASTER_CV, clear_existing=True)
    assert n1 == len(MASTER_CV)

    # Reindexar de nuevo: debe seguir siendo la misma cantidad (idempotente)
    n2 = db.reindex_master_cv(MASTER_CV, clear_existing=True)
    assert n2 == len(MASTER_CV)

    count = db.collection.count()
    assert count == len(MASTER_CV)


def test_block_ids_used_as_chroma_ids(db):
    """Cada bloque se indexa con su block["id"] como ID en ChromaDB."""
    db.reindex_master_cv(MASTER_CV, clear_existing=True)
    stored_ids = set(db.collection.get(include=[])["ids"])
    expected_ids = {b["id"] for b in MASTER_CV}
    assert stored_ids == expected_ids


def test_search_llmops_agentic_mlops(db):
    """Búsqueda semántica LLMOps / Agentic AI / MLOps recupera bloques relevantes."""
    db.reindex_master_cv(MASTER_CV, clear_existing=True)
    results = db.search_relevant_experience(
        "LLMOps Agentic AI MLOps copilot orchestrator", top_k=5
    )
    assert len(results) > 0
    ids = [r["id"] for r in results]
    # Esperamos bloques de MetLife (MLEngineer Copilot Agentic AI) o skills de IA
    relevant = [i for i in ids if "METLIFE" in i or "SKILL" in i]
    assert len(relevant) > 0, f"Esperaba bloques de IA/Agentes, se obtuvo: {ids}"

    # Estructura de cada resultado
    for r in results:
        assert set(["id", "text", "metadata", "score", "distance"]).issubset(r.keys())
        assert isinstance(r["metadata"], dict)
        assert "category" in r["metadata"]


def test_search_fraud_risk_anomaly(db):
    """Búsqueda semántica Fraud Prevention / Risk Analytics / Anomaly Detection."""
    db.reindex_master_cv(MASTER_CV, clear_existing=True)
    results = db.search_relevant_experience(
        "Fraud Prevention Risk Analytics Anomaly Detection XGBoost Isolation Forest Autoencoders", top_k=5
    )
    assert len(results) > 0
    ids = [r["id"] for r in results]
    relevant = [i for i in ids if "NARANJAX" in i or "METLIFE" in i]
    assert len(relevant) > 0, f"Esperaba bloques de fraude/riesgo, se obtuvo: {ids}"


def test_filter_by_categories(db):
    """Filtrado opcional por categories (experience, highlight)."""
    db.reindex_master_cv(MASTER_CV, clear_existing=True)
    results = db.search_relevant_experience("fraud", top_k=10, categories=["experience", "highlight"])
    assert len(results) > 0
    for r in results:
        assert r["metadata"]["category"] in ("experience", "highlight")


def test_results_ordered_by_relevance(db):
    """Los resultados vienen ordenados por score descendente (distance ascendente)."""
    db.reindex_master_cv(MASTER_CV, clear_existing=True)
    results = db.search_relevant_experience("python fraud risk analytics", top_k=5)
    distances = [r["distance"] for r in results if r["distance"] is not None]
    assert distances == sorted(distances), "Los resultados deben venir ordenados por distancia ascendente"
    scores = [r["score"] for r in results if r["score"] is not None]
    assert scores == sorted(scores, reverse=True), "Los scores deben venir ordenados descendente"


def test_metadata_only_primitive_types(db):
    """La metadata guarda solo tipos primitivos (str, int, float, bool)."""
    db.reindex_master_cv(MASTER_CV, clear_existing=True)
    results = db.search_relevant_experience("python", top_k=3)
    assert len(results) == 3
    allowed = (str, int, float, bool)
    for r in results:
        for key, value in r["metadata"].items():
            assert isinstance(value, allowed), (
                f"Metadata {key}={value!r} no es tipo primitivo en bloque {r['id']}"
            )
        assert "domains_str" in r["metadata"]
        assert "skills_str" in r["metadata"]
        assert "verified" in r["metadata"]
