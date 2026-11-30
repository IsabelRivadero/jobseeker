# schemas.py
"""
Modelos Pydantic (v2) para el contrato de datos del agente jobseeker.

- JobPosting: descripción de una vacante.
- ExperienceSectionItem: ítem de experiencia de un CV adaptado, con trazabilidad a bloques del MASTER_CV.
- TailoredCV: CV adaptado a una vacante, con detección de brechas y referencias a bloques del MASTER_CV.
"""

from typing import List, Optional

from pydantic import BaseModel, Field, model_validator


class JobPosting(BaseModel):
    """Vacante de empleo."""

    title: str = Field(..., description="Título del puesto.")
    company: str = Field(..., description="Empresa que ofrece el puesto.")
    url: Optional[str] = Field(None, description="URL opcional de la oferta.")
    requirements: List[str] = Field(default_factory=list, description="Requisitos del puesto.")
    description: Optional[str] = Field(None, description="Descripción completa del puesto.")


class ExperienceSectionItem(BaseModel):
    """Ítem de experiencia de una sección del CV adaptado."""

    organization: str = Field(..., description="Organización.")
    role: str = Field(..., description="Rol o título.")
    period: str = Field(..., description="Periodo.")
    selected_bullets: List[str] = Field(default_factory=list, description="Viñetas seleccionadas.")
    source_ids: List[str] = Field(default_factory=list, description="IDs de bloques del MASTER_CV de origen.")


class TailoredCV(BaseModel):
    """CV adaptado a una vacante objetivo, trazable al MASTER_CV."""

    target_role: str = Field(..., description="Rol objetivo.")
    target_company: str = Field(..., description="Empresa objetivo.")
    executive_summary: str = Field(..., description="Resumen ejecutivo.")
    highlighted_skills: List[str] = Field(default_factory=list, description="Skills resaltadas.")
    experience: List[ExperienceSectionItem] = Field(default_factory=list, description="Experiencia seleccionada.")
    detected_gaps: List[str] = Field(default_factory=list, description="Requisitos del puesto no respaldados directamente en el MASTER_CV.")
    referenced_block_ids: List[str] = Field(default_factory=list, description="IDs de bloques del MASTER_CV referenciados.")

    @model_validator(mode="after")
    def _check_referenced_blocks_are_strings(self) -> "TailoredCV":
        for bid in self.referenced_block_ids:
            if not isinstance(bid, str) or not bid.strip():
                raise ValueError(f"referenced_block_ids debe contener strings no vacíos, se recibió: {bid!r}")
        return self


__all__ = ["JobPosting", "ExperienceSectionItem", "TailoredCV"]
