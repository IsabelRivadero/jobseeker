# tests/test_step1_schemas.py
"""
Validación del PASO 1: Contrato de datos (MASTER_CV granular + esquemas Pydantic).

Verifica:
  1. Integridad del MASTER_CV: IDs únicos, campos obligatorios, verified=True, categorías válidas.
  2. Instanciación válida de una TailoredCV (y sus modelos JobPosting / ExperienceSectionItem).
"""

import sys
from pathlib import Path

# Asegura que se importen master_cv y schemas desde la raíz del proyecto
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from master_cv import MASTER_CV  # noqa: E402
from schemas import (  # noqa: E402
    ExperienceSectionItem,
    JobPosting,
    TailoredCV,
)

REQUIRED_FIELDS = {
    "id",
    "category",
    "organization",
    "role_or_title",
    "period",
    "domains",
    "skills",
    "text",
    "verified",
}
VALID_CATEGORIES = {"experience", "highlight", "education", "certification", "skill"}


def test_master_cv_is_not_empty():
    assert MASTER_CV, "El MASTER_CV no debe estar vacío."
    assert len(MASTER_CV) >= 10, "Esperábamos al menos 10 bloques atómicos en el MASTER_CV."


def test_master_cv_blocks_have_required_fields():
    for block in MASTER_CV:
        missing = REQUIRED_FIELDS - block.keys()
        assert not missing, f"Faltan campos obligatorios en bloque {block.get('id')}: {missing}"
        assert isinstance(block["domains"], list), f"domains debe ser lista en {block['id']}"
        assert isinstance(block["skills"], list), f"skills debe ser lista en {block['id']}"
        assert isinstance(block["text"], str) and block["text"].strip(), f"text vacío en {block['id']}"
        assert block["verified"] is True, f"verified debe ser True en {block['id']}"


def test_master_cv_ids_unique():
    ids = [block["id"] for block in MASTER_CV]
    duplicates = {i for i in ids if ids.count(i) > 1}
    assert not duplicates, f"IDs duplicados en MASTER_CV: {duplicates}"
    assert all(isinstance(i, str) and i.strip() for i in ids), "Todos los IDs deben ser strings no vacíos."


def test_master_cv_categories_valid():
    for block in MASTER_CV:
        assert block["category"] in VALID_CATEGORIES, (
            f"Categoría inválida '{block['category']}' en bloque {block['id']}"
        )


def test_master_cv_has_expected_categories():
    present = {block["category"] for block in MASTER_CV}
    assert VALID_CATEGORIES.issubset(present), (
        f"Faltan categorías en MASTER_CV: {VALID_CATEGORIES - present}"
    )


def test_job_posting_optional_fields():
    job = JobPosting(title="Senior Data Scientist", company="ExampleCo")
    assert job.url is None
    assert job.requirements == []
    assert job.description is None

    job_full = JobPosting(
        title="Senior ML Engineer",
        company="Acme",
        url="https://example.com/job/1",
        requirements=["Python", "XGBoost", "MLOps"],
        description="We are looking for...",
    )
    assert job_full.url == "https://example.com/job/1"
    assert job_full.requirements == ["Python", "XGBoost", "MLOps"]


def test_tailoredcv_valid_instance():
    job = JobPosting(
        title="Senior Data Scientist",
        company="ExampleCo",
        requirements=["Python", "XGBoost", "MLOps", "Kubernetes"],
    )

    tailored = TailoredCV(
        target_role="Senior Data Scientist",
        target_company="ExampleCo",
        executive_summary=(
            "Senior Data Scientist con 6 años de experiencia en ML, prevención de fraude y risk analytics."
        ),
        highlighted_skills=["Python", "XGBoost", "MLOps"],
        experience=[
            ExperienceSectionItem(
                organization="MetLife",
                role="Data Scientist Sr / ML Engineer Sr",
                period="2026 – present",
                selected_bullets=[
                    "MLEngineer Copilot con Agentic AI",
                    "Detección de fraude con Autoencoders e Isolation Forest",
                ],
                source_ids=["EXP-METLIFE-01", "HIGHLIGHT-METLIFE-01", "HIGHLIGHT-METLIFE-02"],
            ),
            ExperienceSectionItem(
                organization="Naranja X",
                role="Fraud Prevention Data Scientist Sr",
                period="2024 – 2026",
                selected_bullets=["Stacking XGBoost / Isolation Forest / Autoencoders con PR-AUC y PSI"],
                source_ids=["EXP-NARANJAX-01", "HIGHLIGHT-NARANJAX-01"],
            ),
        ],
        detected_gaps=["Kubernetes"],
        referenced_block_ids=[
            "EXP-METLIFE-01",
            "HIGHLIGHT-METLIFE-01",
            "HIGHLIGHT-METLIFE-02",
            "EXP-NARANJAX-01",
            "HIGHLIGHT-NARANJAX-01",
        ],
    )

    assert tailored.target_role == "Senior Data Scientist"
    assert tailored.target_company == "ExampleCo"
    assert tailored.highlighted_skills == ["Python", "XGBoost", "MLOps"]
    assert len(tailored.experience) == 2
    assert tailored.detected_gaps == ["Kubernetes"]
    assert tailored.referenced_block_ids == [
        "EXP-METLIFE-01",
        "HIGHLIGHT-METLIFE-01",
        "HIGHLIGHT-METLIFE-02",
        "EXP-NARANJAX-01",
        "HIGHLIGHT-NARANJAX-01",
    ]


def test_tailoredcv_referenced_block_ids_must_be_strings():
    with pytest.raises(Exception):
        TailoredCV(
            target_role="Senior Data Scientist",
            target_company="ExampleCo",
            executive_summary="Resumen.",
            referenced_block_ids=[123],  # type: ignore[arg-type]
        )


def test_referenced_blocks_exist_in_master_cv():
    master_ids = {block["id"] for block in MASTER_CV}
    referenced = [
        "EXP-METLIFE-01",
        "EXP-NARANJAX-01",
        "EDU-FAMAF-01",
        "CERT-ISO-01",
        "SKILL-TECH-01",
    ]
    assert all(bid in master_ids for bid in referenced), (
        f"Algunos IDs referenciados no existen en MASTER_CV: {set(referenced) - master_ids}"
    )
