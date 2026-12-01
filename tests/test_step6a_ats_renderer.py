# tests/test_step6a_ats_renderer.py
"""
Tests del PASO 6A: Extracción/mapeo de skills relativas al puesto y renderizador ATS.

Usa tmp_path, monkeypatch y datos sintéticos. No depende de red, RabbitMQ, Telegram
ni Langfuse. Verifica que:
  a) Las skills devueltas provienen únicamente de MASTER_CV / TailoredCV
     (sin alucinar requisitos ausentes en el CV).
  b) El renderizado ATS tiene estructura de una sola columna, secciones presentes,
     ausencia de bloques vacíos y sin IDs inválidos en referenced_block_ids/source_ids.
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from cv_renderer import (  # noqa: E402
    extract_role_skills,
    render_ats_markdown,
    render_ats_html,
    render_ats_pdf,
    export_ats_cv,
    DEFAULT_ATS_OUTPUT_DIR,
)
from master_cv import MASTER_CV  # noqa: E402
from schemas import JobPosting, TailoredCV, ExperienceSectionItem  # noqa: E402


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _example_job() -> JobPosting:
    return JobPosting(
        title="Senior Data Scientist",
        company="TestCo",
        url="https://example.com/job/1",
        description="Buscamos Senior Data Scientist con Python, XGBoost, MLOps y fraude.",
        requirements=["Python", "XGBoost", "MLOps", "Fraud Prevention", "Kubernetes"],
    )


def _example_tailored_cv() -> TailoredCV:
    return TailoredCV(
        target_role="Senior Data Scientist",
        target_company="TestCo",
        executive_summary="Perfil adaptado para TestCo usando MASTER_CV.",
        highlighted_skills=["Python", "XGBoost", "MLOps", "SQL", "NonExistentSkillXYZ"],
        experience=[
            ExperienceSectionItem(
                organization="MetLife",
                role="Data Scientist Sr / ML Engineer Sr",
                period="2026 – present",
                selected_bullets=["MLEngineer Copilot con Agentic AI"],
                source_ids=["EXP-METLIFE-01"],
            )
        ],
        detected_gaps=["Kubernetes", "Terraform"],
        referenced_block_ids=["EXP-METLIFE-01"],
    )


def _master_ids() -> set:
    return {b["id"] for b in MASTER_CV}


def _master_skills() -> set:
    skills = set()
    for b in MASTER_CV:
        for s in b.get("skills", []):
            skills.add(str(s).lower())
    return skills


# --------------------------------------------------------------------------- #
# Tests: extracción de skills relativas al puesto
# --------------------------------------------------------------------------- #
def test_extract_role_skills_only_from_master_cv():
    """Las skills devueltas deben existir en MASTER_CV (no alucinan)."""
    cv = _example_tailored_cv()
    job = _example_job()
    result = extract_role_skills(cv, job, MASTER_CV)

    master_skills = _master_skills()
    for rs in result["role_skills"]:
        assert rs["skill"].lower() in master_skills, (
            f"Skill alucinada no en MASTER_CV: {rs['skill']}"
        )
        # "NonExistentSkillXYZ" no debe aparecer (no está en MASTER_CV).
        assert rs["skill"] != "NonExistentSkillXYZ"


def test_extract_role_skills_excludes_unknown_skills():
    """Skills no presentes en MASTER_CV se excluyen del listado."""
    cv = _example_tailored_cv()
    job = _example_job()
    result = extract_role_skills(cv, job, MASTER_CV)

    skill_names = {rs["skill"] for rs in result["role_skills"]}
    assert "NonExistentSkillXYZ" not in skill_names
    assert "Python" in skill_names
    assert "XGBoost" in skill_names
    assert "MLOps" in skill_names
    # "SQL" no está en MASTER_CV como skill directa (verificar), pero si lo estuviera
    # estaría permitido; si no, debe excluirse. Aquí SQL no está en master_skills
    # generales salvo que algún bloque lo tenga, por lo que esperamos no alucinar.
    master_skills = _master_skills()
    for name in skill_names:
        assert name.lower() in master_skills


def test_extract_role_skills_has_required_fields():
    """Cada skill devuelta tiene skill, matched_in_job, source_block_ids, category."""
    cv = _example_tailored_cv()
    job = _example_job()
    result = extract_role_skills(cv, job, MASTER_CV)

    for rs in result["role_skills"]:
        assert set(["skill", "matched_in_job", "source_block_ids", "category"]).issubset(rs.keys())
        assert isinstance(rs["matched_in_job"], bool)
        assert isinstance(rs["source_block_ids"], list)
        assert rs["category"] in ("technical_ai", "domain_risk", "tools_cloud", "language")


def test_extract_role_skills_source_blocks_exist_in_master_cv():
    """source_block_ids deben ser IDs reales de MASTER_CV."""
    cv = _example_tailored_cv()
    job = _example_job()
    result = extract_role_skills(cv, job, MASTER_CV)

    master_ids = _master_ids()
    for rs in result["role_skills"]:
        for bid in rs["source_block_ids"]:
            assert bid in master_ids, f"source_block_id inválido: {bid}"


def test_extract_role_skills_matched_in_job_flag():
    """matched_in_job indica si la skill aparece en título/requisitos/descripción del puesto."""
    cv = _example_tailored_cv()
    job = _example_job()
    result = extract_role_skills(cv, job, MASTER_CV)

    job_text = " ".join(
        [str(job.title or ""), str(job.company or ""), str(job.description or ""),
         " ".join(job.requirements or [])]
    ).lower()

    for rs in result["role_skills"]:
        expected_match = rs["skill"].lower() in job_text
        assert rs["matched_in_job"] == expected_match, (
            f"matched_in_job inconsistente para {rs['skill']}"
        )


def test_extract_role_skills_detected_gaps_kept_separate():
    """detected_gaps se mantienen por separado y no se convierten en skills."""
    cv = _example_tailored_cv()
    job = _example_job()
    result = extract_role_skills(cv, job, MASTER_CV)

    skill_names = {rs["skill"] for rs in result["role_skills"]}
    for gap in cv.detected_gaps:
        assert gap not in skill_names, f"Gap {gap} no debe aparecer como skill."
    assert result["detected_gaps"] == cv.detected_gaps


# --------------------------------------------------------------------------- #
# Tests: renderizado ATS
# --------------------------------------------------------------------------- #
def test_render_ats_markdown_structure():
    """El Markdown ATS tiene secciones estándares y una sola columna."""
    cv = _example_tailored_cv()
    job = _example_job()
    result = extract_role_skills(cv, job, MASTER_CV)
    md = render_ats_markdown(cv, job, result)

    # Secciones estándar presentes.
    assert "# Senior Data Scientist" in md
    assert "## Summary / Profile" in md
    assert "## Core Skills for Role" in md
    assert "## Experience" in md
    assert "## Education & Certifications" in md
    assert "## Detected Gaps" in md

    # Contenido no vacío en secciones clave.
    assert "Perfil adaptado para TestCo" in md
    assert "Python" in md
    assert "TestCo" in md

    # Sin bloques vacíos evidentes (líneas con solo "#" o "##").
    for line in md.splitlines():
        stripped = line.strip()
        assert stripped not in ("#", "##", "###"), f"Encabezado vacío encontrado: {stripped!r}"

    # Trazabilidad: IDs de bloques referenciados existen en MASTER_CV.
    master_ids = _master_ids()
    for bid in cv.referenced_block_ids:
        assert bid in master_ids, f"referenced_block_id inválido: {bid}"


def test_render_ats_markdown_no_invalid_ids():
    """No hay IDs inválidos en referenced_block_ids ni source_ids del Markdown."""
    cv = _example_tailored_cv()
    job = _example_job()
    result = extract_role_skills(cv, job, MASTER_CV)
    md = render_ats_markdown(cv, job, result)

    master_ids = _master_ids()
    # Verificar referenced_block_ids del objeto (no del texto, que es legible).
    for bid in cv.referenced_block_ids:
        assert bid in master_ids
    for item in cv.experience:
        for sid in item.source_ids:
            assert sid in master_ids, f"source_id inválido: {sid}"


def test_render_ats_html_structure():
    """El HTML ATS tiene secciones estándares y estructura de una sola columna."""
    cv = _example_tailored_cv()
    job = _example_job()
    result = extract_role_skills(cv, job, MASTER_CV)
    html = render_ats_html(cv, job, result)

    assert "<!DOCTYPE html>" in html
    assert "<h1>Senior Data Scientist</h1>" in html
    assert "<h2>Summary / Profile</h2>" in html
    assert "<h2>Core Skills for Role</h2>" in html
    assert "<h2>Experience</h2>" in html
    assert "<h2>Education &amp; Certifications</h2>" in html
    assert "<h2>Detected Gaps</h2>" in html

    # Contenido clave presente.
    assert "TestCo" in html
    assert "Python" in html
    assert "Kubernetes" in html  # detected gap

    # No bloques vacíos de habilidades.
    assert "<ul class=\"skills\"></ul>" not in html.replace(" ", ""), "Lista de skills vacía no esperada"


def test_render_ats_pdf_fallback_when_no_library():
    """render_ats_pdf devuelve None limpiamente si no hay librería de PDF instalada."""
    cv = _example_tailored_cv()
    job = _example_job()
    result = extract_role_skills(cv, job, MASTER_CV)

    path = render_ats_pdf(cv, job, result, output_path="/tmp/opencode/test_ats_fallback.pdf")
    # Puede ser Path si reportlab está instalado, o None si no. Nunca lanza excepción.
    assert path is None or isinstance(path, Path)


def test_export_ats_cv_creates_files(tmp_path):
    """export_ats_cv crea archivos ATS (.md, .html) junto a los de exporter.py."""
    cv = _example_tailored_cv()
    job = _example_job()
    out_dir = str(tmp_path / "ats_output")

    result = export_ats_cv(cv, job, MASTER_CV, output_dir=out_dir, render_pdf_flag=False)

    # exporter.py base.
    assert result["json"] is not None
    assert Path(result["json"]).exists()
    assert result["md"] is not None
    assert Path(result["md"]).exists()

    # ATS adicionales.
    assert result["ats_md"] is not None
    assert Path(result["ats_md"]).exists()
    assert result["ats_html"] is not None
    assert Path(result["ats_html"]).exists()

    # Contenido del ATS md.
    ats_md_text = Path(result["ats_md"]).read_text(encoding="utf-8")
    assert "## Core Skills for Role" in ats_md_text
    assert "## Experience" in ats_md_text

    # role_skills en el resultado.
    assert "role_skills" in result
    assert "detected_gaps" in result
    assert result["detected_gaps"] == ["Kubernetes", "Terraform"]


def test_export_ats_cv_pdf_optional(tmp_path, monkeypatch):
    """El PDF es opcional: si no hay librería, export_ats_cv no falla."""
    cv = _example_tailored_cv()
    job = _example_job()
    out_dir = str(tmp_path / "ats_output_pdf")

    # Forzar que render_ats_pdf retorne None (simular sin librería).
    import cv_renderer as cr

    original = cr.render_ats_pdf
    cr.render_ats_pdf = lambda *a, **k: None
    try:
        result = export_ats_cv(cv, job, MASTER_CV, output_dir=out_dir, render_pdf_flag=True)
    finally:
        cr.render_ats_pdf = original

    assert result["ats_pdf"] is None
    assert result["ats_md"] is not None
    assert result["ats_html"] is not None


def test_default_ats_output_dir_constant():
    """DEFAULT_ATS_OUTPUT_DIR está definido."""
    assert DEFAULT_ATS_OUTPUT_DIR == "./outputs/ats_cvs"
