# tests/test_step6c_skills_matching.py
"""
Tests del Paso 6C: matching híbrido de skills relativas al puesto (cv_renderer).

Usa embed_fn stub/mock (sin red, sin descarga de modelos reales) para verificar:
  - Coincidencias semánticas / interlingüísticas o por n-gramas
    (ej. "Machine Learning" vs "ML" o "Fraud Prevention" vs "fraude").
  - Que términos no relacionados no marquen matched_in_job=True (sin falsos positivos).
  - Que habilidades ausentes en MASTER_CV no se filtren como skills verificadas.
  - Campos opcionales match_reason / similarity_score presentes sin romper claves existentes.
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from cv_renderer import (  # noqa: E402
    extract_role_skills,
    _cosine_similarity,
    _normalize_text,
    _direct_skill_match,
)
from master_cv import MASTER_CV  # noqa: E402
from schemas import JobPosting, TailoredCV  # noqa: E402


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _master_ids() -> set:
    return {b["id"] for b in MASTER_CV}


def _master_skills() -> set:
    skills = set()
    for b in MASTER_CV:
        for s in b.get("skills", []):
            skills.add(str(s).lower())
    return skills


def _example_tailored_cv() -> TailoredCV:
    return TailoredCV(
        target_role="Senior Data Scientist",
        target_company="TestCo",
        executive_summary="Perfil adaptado para TestCo usando MASTER_CV.",
        highlighted_skills=[
            "Python", "XGBoost", "MLOps", "Machine Learning", "Fraud Prevention", "NonExistentSkillXYZ",
        ],
        experience=[
            {
                "organization": "MetLife",
                "role": "Data Scientist Sr / ML Engineer Sr",
                "period": "2026 – present",
                "selected_bullets": ["MLEngineer Copilot con Agentic AI"],
                "source_ids": ["EXP-METLIFE-01"],
            }
        ],
        detected_gaps=["Kubernetes", "Terraform"],
        referenced_block_ids=["EXP-METLIFE-01"],
    )


def _example_job() -> JobPosting:
    return JobPosting(
        title="Senior Data Scientist",
        company="TestCo",
        url="https://example.com/job/1",
        description="Buscamos Senior Data Scientist con Machine Learning, fraude y MLOps.",
        requirements=["Python", "XGBoost", "MLOps", "Fraud Prevention", "Kubernetes"],
    )


# --------------------------------------------------------------------------- #
# Embedding function stub (determinística, sin red, sin modelos reales)
# --------------------------------------------------------------------------- #
class _ConceptEmbedFn:
    """Embedding mock que mapea conceptos relacionados al mismo vector.

    Permite probar similitud semántica sin red ni modelos reales.
    """

    def __init__(self):
        self._vectors = {
            "machine learning": [1.0, 0.0, 0.0],
            "ml": [1.0, 0.0, 0.0],
            "fraud prevention": [0.0, 1.0, 0.0],
            "fraude": [0.0, 1.0, 0.0],
            "python": [0.0, 0.0, 1.0],
            "xgboost": [0.0, 0.0, 1.0],
            "mlops": [0.0, 0.0, 1.0],
        }

    def __call__(self, input):
        vectors = []
        for text in input:
            key = str(text).strip().lower()
            vec = self._vectors.get(key, [0.0, 0.0, 0.0])
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


# --------------------------------------------------------------------------- #
# Tests de utilidades de normalización / coseno
# --------------------------------------------------------------------------- #
def test_normalize_text_accents_and_case():
    assert _normalize_text("Fraud Prevention") == "fraud prevention"
    assert _normalize_text("Machine Learning") == "machine learning"
    assert _normalize_text("Prevención de fraude") == "prevencion de fraude"


def test_cosine_similarity_identical_and_orthogonal():
    v1 = [1.0, 0.0, 0.0]
    v2 = [1.0, 0.0, 0.0]
    v3 = [0.0, 1.0, 0.0]
    assert _cosine_similarity(v1, v2) == 1.0
    assert _cosine_similarity(v1, v3) == 0.0


def test_direct_skill_match_ngram_and_short_token():
    job_norm = "senior data scientist with machine learning and fraud prevention"
    job_tokens = {"senior", "data", "scientist", "with", "machine", "learning", "and", "fraud", "prevention"}
    job_ngrams = {"machine learning", "learning and", "and fraud", "fraud prevention"}

    # Frase completa match directa.
    assert _direct_skill_match("Machine Learning", job_norm, job_tokens, job_ngrams) is True
    assert _direct_skill_match("Fraud Prevention", job_norm, job_tokens, job_ngrams) is True

    # Token corto no debe hacer match como substring.
    assert _direct_skill_match("ai", job_norm, job_tokens, job_ngrams) is False
    assert _direct_skill_match("go", job_norm, job_tokens, job_ngrams) is False

    # Skill no relacionada.
    assert _direct_skill_match("Kubernetes", job_norm, job_tokens, job_ngrams) is False


# --------------------------------------------------------------------------- #
# Tests de extract_role_skills con matching híbrido
# --------------------------------------------------------------------------- #
def test_extract_role_skills_only_from_master_cv():
    """Las skills devueltas deben existir en MASTER_CV (no alucinan)."""
    cv = _example_tailored_cv()
    job = _example_job()
    result = extract_role_skills(cv, job, MASTER_CV)

    master_skills = _master_skills()
    for rs in result["role_skills"]:
        assert rs["skill"].lower() in master_skills, f"Skill alucinada: {rs['skill']}"
    assert "nonexistentskillxyz" not in {rs["skill"].lower() for rs in result["role_skills"]}


def test_extract_role_skills_required_fields_preserved():
    """Claves existentes se mantienen; opcionales no disruptivos presentes."""
    cv = _example_tailored_cv()
    job = _example_job()
    result = extract_role_skills(cv, job, MASTER_CV)

    for rs in result["role_skills"]:
        assert set(["skill", "matched_in_job", "source_block_ids", "category"]).issubset(rs.keys())
        assert isinstance(rs["matched_in_job"], bool)
        assert isinstance(rs["source_block_ids"], list)
        assert rs["category"] in ("technical_ai", "domain_risk", "tools_cloud", "language")
        # Opcionales no disruptivos.
        assert "match_reason" in rs
        assert "similarity_score" in rs


def test_extract_role_skills_semantic_match_ml_vs_machine_learning():
    """'Machine Learning' (skill del CV) debe matchear puesto con 'ml' vía semántica.

    El puesto menciona 'ml' pero NO 'Machine Learning' literalmente, forzando
    la capa semántica.
    """
    cv = _example_tailored_cv()
    job = JobPosting(
        title="Senior Data Scientist",
        company="TestCo",
        url="https://example.com/job/1",
        description="Buscamos Senior Data Scientist con ml y MLOps.",
        requirements=["Python", "XGBoost", "MLOps", "ml", "Kubernetes"],
    )
    ef = _ConceptEmbedFn()
    result = extract_role_skills(cv, job, MASTER_CV, embed_fn=ef, use_semantic=True)

    skill_map = {rs["skill"]: rs for rs in result["role_skills"]}
    ml = skill_map.get("Machine Learning")
    assert ml is not None, f"Machine Learning debería estar en role_skills: {list(skill_map.keys())}"
    assert ml["matched_in_job"] is True
    assert ml["match_reason"] == "semantic"
    assert ml["similarity_score"] is not None and ml["similarity_score"] >= 0.58


def test_extract_role_skills_semantic_match_fraud_prevention_vs_fraude():
    """'Fraud Prevention' matchea puesto con 'fraude' vía semántica."""
    cv = _example_tailored_cv()
    job_fraude = JobPosting(
        title="Científico de Datos",
        company="TestCo",
        url=None,
        description="Buscamos perfil con experiencia en fraude y prevención de riesgos.",
        requirements=["Python", "fraude", "riesgo"],
    )
    ef = _ConceptEmbedFn()
    result = extract_role_skills(cv, job_fraude, MASTER_CV, embed_fn=ef, use_semantic=True)

    skill_map = {rs["skill"]: rs for rs in result["role_skills"]}
    fp = skill_map.get("Fraud Prevention")
    assert fp is not None
    assert fp["matched_in_job"] is True
    assert fp["match_reason"] == "semantic"


def test_extract_role_skills_no_false_positives_for_unrelated_terms():
    """Términos no relacionados del puesto no marcan skills como match."""
    cv = _example_tailored_cv()
    job_unrelated = JobPosting(
        title="Senior DevOps",
        company="InfraCo",
        url=None,
        description="Buscamos experto en Kubernetes, Terraform, AWS y redes.",
        requirements=["Kubernetes", "Terraform", "AWS", "Docker"],
    )
    ef = _ConceptEmbedFn()
    result = extract_role_skills(cv, job_unrelated, MASTER_CV, embed_fn=ef, use_semantic=True)

    skill_map = {rs["skill"]: rs for rs in result["role_skills"]}
    # XGBoost, Python, MLOps no deberían matchear semánticamente con AWS/Terraform/Kubernetes.
    for name in ("XGBoost", "Python", "MLOps", "Machine Learning"):
        if name in skill_map:
            assert skill_map[name]["matched_in_job"] is False, f"{name} no debería matchear"


def test_extract_role_skills_source_blocks_exist_in_master_cv():
    """source_block_ids deben ser IDs reales de MASTER_CV."""
    cv = _example_tailored_cv()
    job = _example_job()
    ef = _ConceptEmbedFn()
    result = extract_role_skills(cv, job, MASTER_CV, embed_fn=ef)

    master_ids = _master_ids()
    for rs in result["role_skills"]:
        for bid in rs["source_block_ids"]:
            assert bid in master_ids, f"source_block_id inválido: {bid}"


def test_extract_role_skills_detected_gaps_kept_separate():
    """detected_gaps se mantienen por separado y no se convierten en skills."""
    cv = _example_tailored_cv()
    job = _example_job()
    ef = _ConceptEmbedFn()
    result = extract_role_skills(cv, job, MASTER_CV, embed_fn=ef)

    skill_names = {rs["skill"] for rs in result["role_skills"]}
    for gap in cv.detected_gaps:
        assert gap not in skill_names, f"Gap {gap} no debe aparecer como skill."
    assert set(result["detected_gaps"]) == set(cv.detected_gaps)


def test_extract_role_skills_optional_fields_present():
    """match_reason y similarity_score presentes sin romper claves existentes."""
    cv = _example_tailored_cv()
    job = _example_job()
    ef = _ConceptEmbedFn()
    result = extract_role_skills(cv, job, MASTER_CV, embed_fn=ef, use_semantic=True)

    for rs in result["role_skills"]:
        assert rs["match_reason"] in ("direct", "semantic", "none")
        # similarity_score puede ser None si no hubo evaluación semántica.
        assert rs["similarity_score"] is None or isinstance(rs["similarity_score"], float)
