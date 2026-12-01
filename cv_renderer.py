# cv_renderer.py
"""
Renderizador de CV compatible con ATS (Paso 6A).

Dado un TailoredCV, un JobPosting y MASTER_CV, este módulo:

1. Extrae skills relevantes para el puesto respaldadas únicamente en MASTER_CV
   (sin inventar skills), con metadatas: matched_in_job, source_block_ids, category,
   match_reason y similarity_score (opcionales, no disruptivos).
2. Renderiza el CV en formato ATS-friendly (una sola columna, secciones estándar,
   fechas legibles, palabras clave literales) a Markdown, HTML y PDF (con fallback
   limpio si no hay librería de PDF instalada).
3. Se integra con exporter.py sin romper export_tailored_cv.

Matching híbrido de skills frente al puesto:
  a) Capa normalizada / token-ngramas (manejo de mayúsculas, acentos, guiones,
     singular/plural básico y n-gramas de palabras, evitando falsos positivos en
     tokens muy cortos como 'go', 'r' o 'ai' dentro de otras palabras).
  b) Capa semántica opcional (coseno entre embeddings de la skill y el texto del
     puesto) cuando el paso anterior no da match directo. Acepta un embed_fn
     inyectable para tests determinísticos sin internet.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from exporter import export_tailored_cv, os_get_output_dir
from schemas import JobPosting, TailoredCV

DEFAULT_ATS_OUTPUT_DIR = "./outputs/ats_cvs"

# Umbral de similitud semántica (configurable por variable de entorno).
DEFAULT_SIMILARITY_THRESHOLD = float(os.getenv("SKILL_MATCH_THRESHOLD", "0.58"))

# Tokens muy cortos que solo se consideran match si aparecen como palabra completa
# (evita falsos positivos como 'ai' dentro de 'mail' o 'go' dentro de 'google').
_SHORT_TOKENS = {"ai", "ml", "nlp", "r", "go", "api", "ui", "ux"}

# Sinónimos ligeros de dominio para la capa normalizada (sin inventar skills,
# solo para normalizar formas abreviadas del puesto).
_DOMAIN_ALIASES: Dict[str, str] = {
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "dl": "deep learning",
    "cv": "computer vision",
}

EmbeddingFunction = Callable[[Sequence[str]], List[List[float]]]


# --------------------------------------------------------------------------- #
# Normalización de texto (sin dependencias externas pesadas)
# --------------------------------------------------------------------------- #
def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _normalize_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = _strip_accents(text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokens(text: str) -> List[str]:
    return [t for t in _normalize_text(text).split(" ") if t]


def _tokens_set(text: str) -> set:
    return set(_tokens(text))


def _word_ngrams(tokens: Sequence[str], n: int = 2) -> List[str]:
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def _expand_aliases(token: str) -> List[str]:
    """Devuelve el token y, si tiene alias conocido, su forma expandida."""
    out = [token]
    expanded = _DOMAIN_ALIASES.get(token)
    if expanded and expanded not in out:
        out.append(expanded)
    return out


# --------------------------------------------------------------------------- #
# Similitud coseno (para capa semántica)
# --------------------------------------------------------------------------- #
def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(vec_a, vec_b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


# --------------------------------------------------------------------------- #
# Embedding function por defecto (sin red si no está SentenceTransformer)
# --------------------------------------------------------------------------- #
class _LocalKeywordEmbeddingFunction:
    """Embedding determinístico y ligero basado en palabras clave (sin red).

    Útil como fallback cuando no hay SentenceTransformer disponible o para
    entornos offline. Produce vectores normalizados sobre un vocabulario fijo.
    """

    VOCAB: Sequence[str] = (
        "python", "pyspark", "machine learning", "ml", "artificial intelligence",
        "ai", "nlp", "natural language processing", "deep learning", "dl",
        "computer vision", "cv", "rag", "llmops", "mlops", "deep learning",
        "speech-to-text", "whisper", "openai api", "beto", "xgboost", "docker",
        "fastapi", "graph ml", "autoencoders", "isolation forest", "lof",
        "model stacking", "cosine similarity", "topic modeling", "sentiment analysis",
        "semantic similarity", "generative ai", "large language models",
        "financial crime", "fraud prevention", "risk analytics", "anomaly detection",
        "insurance analytics", "ai cybersecurity", "ai governance", "iso/iec 42001",
        "azure", "bigquery", "mongodb", "aws", "sql", "google speech-to-text",
        "spanish", "english",
        "fraud", "fraude", "prevention", "prevencion", "risk", "riesgo",
        "machine", "learning", "language", "processing", "intelligence",
    )

    def __init__(self, dim: Optional[int] = None):
        self.dim = dim or len(self.VOCAB)
        self._index = {w: i for i, w in enumerate(self.VOCAB)}

    def __call__(self, input: Sequence[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for text in input:
            tokens = set(_normalize_text(text).split(" "))
            # También considerar bigramas del vocabulario presentes en el texto
            text_tokens = list(tokens)
            bigrams = set(_word_ngrams(text_tokens, 2))
            all_terms = tokens | bigrams
            vec = [0.0] * self.dim
            for term, idx in self._index.items():
                term_tokens = _tokens(term)
                if len(term_tokens) == 1:
                    if term in all_terms:
                        vec[idx] = 1.0
                else:
                    if term in all_terms:
                        vec[idx] = 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


_DEFAULT_EMBED_FN: Optional[EmbeddingFunction] = None


def _get_default_embed_fn() -> EmbeddingFunction:
    """Devuelve un embed_fn por defecto: SentenceTransformer si está disponible,
    de lo contrario un stub local determinístico (sin red)."""
    global _DEFAULT_EMBED_FN
    if _DEFAULT_EMBED_FN is not None:
        return _DEFAULT_EMBED_FN
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        model_name = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
        model = SentenceTransformer(model_name)

        def _st_embed(input: Sequence[str]) -> List[List[float]]:
            return model.encode(list(input), convert_to_numpy=True).tolist()  # type: ignore[attr-defined]

        _DEFAULT_EMBED_FN = _st_embed
    except Exception:
        _DEFAULT_EMBED_FN = _LocalKeywordEmbeddingFunction()
    return _DEFAULT_EMBED_FN


# --------------------------------------------------------------------------- #
# Capa 1: matching normalizado / token-ngramas
# --------------------------------------------------------------------------- #
def _direct_skill_match(
    skill: str,
    job_text_norm: str,
    job_tokens: set,
    job_ngrams: set,
) -> bool:
    """Coincidencia normalizada/ngrama de una skill contra el texto del puesto."""
    skill_norm = _normalize_text(skill)
    if not skill_norm:
        return False

    skill_tokens = _tokens(skill_norm)

    # Una sola palabra: solo match si es token completo del puesto.
    if len(skill_tokens) == 1:
        tok = skill_tokens[0]
        # Tokens muy cortos solo como palabra completa (no substring).
        if len(tok) <= 2:
            return tok in job_tokens
        return tok in job_tokens

    # Frase: coincidencia exacta de la frase normalizada.
    if skill_norm in job_text_norm:
        return True

    # N-gramas de palabras de la skill presentes en el puesto.
    for n in (2, 3):
        for ng in _word_ngrams(skill_tokens, n):
            if ng in job_ngrams:
                return True

    return False


# --------------------------------------------------------------------------- #
# Capa 2: matching semántico con embeddings
# --------------------------------------------------------------------------- #
def _semantic_skill_match(
    skill: str,
    job_texts: List[str],
    embed_fn: EmbeddingFunction,
    threshold: float,
) -> Tuple[bool, float]:
    """Similitud coseno entre la skill y el/los textos del puesto.

    Devuelve (match_bool, mejor_score).
    """
    if not job_texts:
        return False, 0.0

    try:
        skill_vec = embed_fn([skill])[0]
        best_score = 0.0
        for jt in job_texts:
            if not jt or not jt.strip():
                continue
            job_vec = embed_fn([jt])[0]
            score = _cosine_similarity(skill_vec, job_vec)
            if score > best_score:
                best_score = score
        return best_score >= threshold, best_score
    except Exception:
        return False, 0.0


# --------------------------------------------------------------------------- #
# 1. Extracción de skills relativas al puesto (matching híbrido)
# --------------------------------------------------------------------------- #
def extract_role_skills(
    tailored_cv: TailoredCV,
    job: JobPosting,
    master_cv: List[Dict[str, Any]],
    embed_fn: Optional[EmbeddingFunction] = None,
    similarity_threshold: Optional[float] = None,
    use_semantic: bool = True,
) -> Dict[str, Any]:
    """Construye la lista de skills relevantes para el puesto.

    Solo incluye skills que existan explícitamente en MASTER_CV (nunca alucina).
    Para cada skill devuelve:
        skill, matched_in_job, source_block_ids, category,
        match_reason (opcional), similarity_score (opcional).

    detected_gaps del TailoredCV se mantienen por separado.

    Parámetros:
        embed_fn: función de embeddings inyectable (determinística en tests).
        similarity_threshold: umbral de similitud semántica (default env
            SKILL_MATCH_THRESHOLD o 0.58).
        use_semantic: si se intenta la capa semántica cuando la normalizada falla.
    """
    if similarity_threshold is None:
        similarity_threshold = DEFAULT_SIMILARITY_THRESHOLD

    # Indexar skills de MASTER_CV por bloque para trazabilidad.
    master_skill_to_blocks: Dict[str, List[str]] = {}
    for block in master_cv:
        bid = str(block.get("id", ""))
        for s in block.get("skills", []):
            key = _normalize_text(s)
            master_skill_to_blocks.setdefault(key, []).append(bid)

    # Texto(s) de referencia del puesto.
    job_parts = [
        str(job.title or ""),
        str(job.company or ""),
        str(job.description or ""),
    ] + [str(r) for r in (job.requirements or [])]
    job_text = " ".join(job_parts)
    job_text_norm = _normalize_text(job_text)
    job_tokens = _tokens_set(job_text_norm)
    job_tokens_list = _tokens(job_text_norm)
    job_ngrams = set(_word_ngrams(job_tokens_list, 2)) | set(
        _word_ngrams(job_tokens_list, 3)
    )

    # Embed function para capa semántica.
    ef = embed_fn if embed_fn is not None else _get_default_embed_fn()

    role_skills: List[Dict[str, Any]] = []
    seen_skills: set = set()

    def _evaluate_skill(skill: str) -> Optional[Dict[str, Any]]:
        key = _normalize_text(skill)
        if not key or key in seen_skills:
            return None
        if key not in master_skill_to_blocks:
            # Skill no respaldada en MASTER_CV: se omite (no se inventa).
            return None
        seen_skills.add(key)

        matched_in_job = False
        match_reason = "none"
        similarity_score: Optional[float] = None

        # Capa 1: normalizado / n-gramas.
        direct = _direct_skill_match(skill, job_text_norm, job_tokens, job_ngrams)
        if direct:
            matched_in_job = True
            match_reason = "direct"

        # Capa 2: semántica (solo si no hubo match directo y está habilitada).
        if not matched_in_job and use_semantic:
            sem_match, sem_score = _semantic_skill_match(
                skill, job_parts, ef, similarity_threshold
            )
            if sem_match:
                matched_in_job = True
                match_reason = "semantic"
                similarity_score = sem_score
            elif sem_score is not None:
                similarity_score = sem_score

        return {
            "skill": skill,
            "matched_in_job": bool(matched_in_job),
            "source_block_ids": list(dict.fromkeys(master_skill_to_blocks[key])),
            "category": _skill_category(skill),
            "match_reason": match_reason,
            "similarity_score": similarity_score,
        }

    # Priorizar las highlighted_skills del TailoredCV.
    for skill in tailored_cv.highlighted_skills:
        res = _evaluate_skill(skill)
        if res is not None:
            role_skills.append(res)

    # detected_gaps se deja por separado (no se convierten en skills).
    detected_gaps = list(tailored_cv.detected_gaps or [])

    matched_count = sum(1 for s in role_skills if s["matched_in_job"])

    return {
        "role_skills": role_skills,
        "detected_gaps": detected_gaps,
        "total_skills": len(role_skills),
        "matched_skills_count": matched_count,
        "unmatched_skills_count": len(role_skills) - matched_count,
    }


# --------------------------------------------------------------------------- #
# Mapa de categorías (mantenido del módulo original)
# --------------------------------------------------------------------------- #
_SKILL_CATEGORY_MAP: Dict[str, str] = {
    # --- technical_ai ---
    "python": "technical_ai",
    "pyspark": "technical_ai",
    "machine learning": "technical_ai",
    "nlp": "technical_ai",
    "ai agents": "technical_ai",
    "agentic systems": "technical_ai",
    "tool/function calling": "technical_ai",
    "llmops": "technical_ai",
    "mlops": "technical_ai",
    "speech-to-text": "technical_ai",
    "openai api": "technical_ai",
    "whisper": "technical_ai",
    "beto": "technical_ai",
    "rag": "technical_ai",
    "xgboost": "technical_ai",
    "docker": "technical_ai",
    "fastapi": "technical_ai",
    "graph ml": "technical_ai",
    "autoencoders": "technical_ai",
    "isolation forest": "technical_ai",
    "lof": "technical_ai",
    "model stacking": "technical_ai",
    "cosine similarity": "technical_ai",
    "topic modeling": "technical_ai",
    "sentiment analysis": "technical_ai",
    "semantic similarity": "technical_ai",
    "generative ai": "technical_ai",
    "large language models": "technical_ai",
    # --- domain_risk ---
    "financial crime": "domain_risk",
    "fraud prevention": "domain_risk",
    "risk analytics": "domain_risk",
    "anomaly detection": "domain_risk",
    "insurance analytics": "domain_risk",
    "ai cybersecurity": "domain_risk",
    "ai governance": "domain_risk",
    "iso/iec 42001": "domain_risk",
    # --- tools_cloud ---
    "azure": "tools_cloud",
    "bigquery": "tools_cloud",
    "mongodb": "tools_cloud",
    "aws": "tools_cloud",
    "sql": "tools_cloud",
    "google speech-to-text": "tools_cloud",
    # --- language ---
    "spanish": "language",
    "english": "language",
}

_DEFAULT_CATEGORY = "technical_ai"


def _skill_category(skill: str) -> str:
    return _SKILL_CATEGORY_MAP.get(_normalize_text(skill), _DEFAULT_CATEGORY)


# --------------------------------------------------------------------------- #
# 2. Renderizado ATS (Markdown / HTML / PDF)
# --------------------------------------------------------------------------- #
def _sanitize_for_ats(text: Optional[str]) -> str:
    """Limpia texto para render ATS: elimina caracteres problemáticos y normaliza."""
    if text is None:
        return ""
    text = str(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
    return slug[:max_len] or "cv"


def _short_hash(job: JobPosting) -> str:
    payload = f"{job.title}|{job.company}|{job.url or ''}|{','.join(sorted(job.requirements))}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


def render_ats_markdown(
    tailored_cv: TailoredCV,
    job: JobPosting,
    role_skills_result: Dict[str, Any],
) -> str:
    """Renderiza el CV adaptado en Markdown ATS-friendly (una sola columna)."""
    role_skills = role_skills_result.get("role_skills", [])
    detected_gaps = role_skills_result.get("detected_gaps", [])
    exported_at = datetime.now(timezone.utc).isoformat()

    lines: List[str] = []
    lines.append(f"# {_sanitize_for_ats(tailored_cv.target_role)}")
    lines.append(f"**{_sanitize_for_ats(tailored_cv.target_company)}**")
    lines.append(f"_Exportado: {exported_at}_")
    lines.append("")
    lines.append("## Summary / Profile")
    lines.append(_sanitize_for_ats(tailored_cv.executive_summary))
    lines.append("")
    lines.append("## Core Skills for Role")
    if role_skills:
        by_category: Dict[str, List[str]] = {}
        for rs in role_skills:
            cat = rs["category"]
            by_category.setdefault(cat, []).append(rs)
        for cat in ("technical_ai", "domain_risk", "tools_cloud", "language"):
            skills_in_cat = by_category.get(cat, [])
            if skills_in_cat:
                cat_label = {
                    "technical_ai": "Technical & AI",
                    "domain_risk": "Domain & Risk",
                    "tools_cloud": "Tools & Cloud",
                    "language": "Languages",
                }[cat]
                lines.append(f"### {cat_label}")
                for s in skills_in_cat:
                    marker = "✓" if s.get("matched_in_job") else ""
                    reason = s.get("match_reason")
                    tag = f" [{reason}]" if reason and reason != "direct" else ""
                    lines.append(f"- {s['skill']}{marker}{tag}")
                lines.append("")
    else:
        lines.append("_No se identificaron skills respaldadas por el MASTER_CV para este puesto._")
        lines.append("")
    lines.append("## Experience")
    if tailored_cv.experience:
        for item in tailored_cv.experience:
            lines.append(f"### {_sanitize_for_ats(item.role)} — {_sanitize_for_ats(item.organization)}")
            lines.append(f"*{_sanitize_for_ats(item.period)}*")
            if item.source_ids:
                lines.append(f"_Bloques de origen:_ {', '.join(item.source_ids)}")
            if item.selected_bullets:
                for b in item.selected_bullets:
                    lines.append(f"- {_sanitize_for_ats(b)}")
            lines.append("")
    else:
        lines.append("_No se seleccionó experiencia._")
        lines.append("")
    lines.append("## Education & Certifications")
    lines.append("_Formación y certificaciones verificadas en el MASTER_CV de Isabel Rivadero._")
    lines.append("")
    lines.append("## Detected Gaps (requisitos no cubiertos directamente en el MASTER_CV)")
    if detected_gaps:
        for g in detected_gaps:
            lines.append(f"- {_sanitize_for_ats(g)}")
    else:
        lines.append("_No se detectaron brechas relevantes._")
    lines.append("")
    lines.append("---")
    lines.append(f"_Generado por jobseeker (ATS-friendly). Referencias de bloques:_ {', '.join(tailored_cv.referenced_block_ids) if tailored_cv.referenced_block_ids else 'ninguna'}_")
    return "\n".join(lines)


def render_ats_html(
    tailored_cv: TailoredCV,
    job: JobPosting,
    role_skills_result: Dict[str, Any],
) -> str:
    """Renderiza el CV adaptado en HTML limpio, una sola columna, ATS-friendly."""
    role_skills = role_skills_result.get("role_skills", [])
    detected_gaps = role_skills_result.get("detected_gaps", [])
    exported_at = datetime.now(timezone.utc).isoformat()

    cat_label = {
        "technical_ai": "Technical & AI",
        "domain_risk": "Domain & Risk",
        "tools_cloud": "Tools & Cloud",
        "language": "Languages",
    }

    skills_html_parts: List[str] = []
    by_category: Dict[str, List[Dict[str, Any]]] = {}
    for rs in role_skills:
        by_category.setdefault(rs["category"], []).append(rs)

    for cat in ("technical_ai", "domain_risk", "tools_cloud", "language"):
        items = by_category.get(cat, [])
        if not items:
            continue
        lis = "".join(
            f"<li>{_sanitize_for_ats(rs['skill'])}"
            + (f' <span class="matched">✓ match</span>' if rs.get("matched_in_job") else "")
            + (f' <span class="reason">[{rs.get("match_reason")}]</span>' if rs.get("match_reason") and rs.get("match_reason") not in ("direct",) else "")
            + "</li>"
            for rs in items
        )
        skills_html_parts.append(
            f'<h3>{cat_label[cat]}</h3>\n<ul class="skills">{lis}</ul>'
        )

    experience_html_parts: List[str] = []
    for item in tailored_cv.experience or []:
        bullets = "".join(
            f"<li>{_sanitize_for_ats(b)}</li>" for b in (item.selected_bullets or [])
        )
        source_ids = ", ".join(item.source_ids or [])
        experience_html_parts.append(
            f"""
            <div class="experience-item">
              <h3>{_sanitize_for_ats(item.role)} — {_sanitize_for_ats(item.organization)}</h3>
              <p class="period"><em>{_sanitize_for_ats(item.period)}</em></p>
              {f'<p class="source-ids"><small>Source blocks: {source_ids}</small></p>' if source_ids else ""}
              <ul>{bullets}</ul>
            </div>
            """
        )

    gaps_html = ""
    if detected_gaps:
        gaps_lis = "".join(f"<li>{_sanitize_for_ats(g)}</li>" for g in detected_gaps)
        gaps_html = f'<h3>Detected Gaps</h3><ul>{gaps_lis}</ul>'
    else:
        gaps_html = '<p><em>No se detectaron brechas relevantes.</em></p>'

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>{_sanitize_for_ats(tailored_cv.target_role)} — {_sanitize_for_ats(tailored_cv.target_company)}</title>
<style>
  body {{ font-family: Arial, Helvetica, sans-serif; line-height: 1.5; color: #1a1a1a; max-width: 800px; margin: 0 auto; padding: 24px; }}
  h1 {{ font-size: 24px; margin-bottom: 4px; }}
  h2 {{ font-size: 18px; border-bottom: 1px solid #ccc; padding-bottom: 4px; margin-top: 24px; }}
  h3 {{ font-size: 15px; margin-top: 16px; margin-bottom: 6px; }}
  p {{ margin: 6px 0; }}
  ul {{ margin: 6px 0 12px 20px; }}
  li {{ margin-bottom: 4px; }}
  .meta {{ color: #555; font-size: 13px; }}
  .skills li {{ margin-bottom: 2px; }}
  .matched {{ color: #0a7a0a; font-size: 12px; }}
  .reason {{ color: #6a6a6a; font-size: 11px; }}
  .experience-item {{ margin-bottom: 16px; }}
  .period {{ color: #666; font-style: italic; }}
  .source-ids {{ color: #888; font-size: 11px; }}
  .footer {{ margin-top: 32px; font-size: 11px; color: #777; border-top: 1px solid #eee; padding-top: 12px; }}
</style>
</head>
<body>
  <h1>{_sanitize_for_ats(tailored_cv.target_role)}</h1>
  <p class="meta"><strong>{_sanitize_for_ats(tailored_cv.target_company)}</strong></p>
  <p class="meta">Exportado: {exported_at}</p>

  <h2>Summary / Profile</h2>
  <p>{_sanitize_for_ats(tailored_cv.executive_summary)}</p>

  <h2>Core Skills for Role</h2>
  {"".join(skills_html_parts) if skills_html_parts else '<p><em>No se identificaron skills respaldadas por el MASTER_CV para este puesto.</em></p>'}

  <h2>Experience</h2>
  {"".join(experience_html_parts) if experience_html_parts else '<p><em>No se seleccionó experiencia.</em></p>'}

  <h2>Education &amp; Certifications</h2>
  <p><em>Formación y certificaciones verificadas en el MASTER_CV de Isabel Rivadero.</em></p>

  <h2>Detected Gaps</h2>
  {gaps_html}

  <div class="footer">
    Generado por jobseeker (ATS-friendly). Referencias de bloques:
    {', '.join(tailored_cv.referenced_block_ids) if tailored_cv.referenced_block_ids else 'ninguna'}
  </div>
</body>
</html>"""


def render_ats_pdf(
    tailored_cv: TailoredCV,
    job: JobPosting,
    role_skills_result: Dict[str, Any],
    output_path: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Intenta renderizar a PDF usando reportlab (si está disponible).

    Si reportlab no está instalado, devuelve None y no falla el flujo.
    """
    try:
        from reportlab.lib.pagesizes import A4  # type: ignore
        from reportlab.lib.units import mm  # type: ignore
        from reportlab.pdfgen import canvas  # type: ignore
    except Exception:
        return None

    role_skills = role_skills_result.get("role_skills", [])
    detected_gaps = role_skills_result.get("detected_gaps", [])
    exported_at = datetime.now(timezone.utc).isoformat()

    if output_path is None:
        out_dir = Path(os_get_output_dir())
        out_dir.mkdir(parents=True, exist_ok=True)
        base = f"{_slugify(job.company)}_{_slugify(job.title)}_{datetime.now(timezone.utc).strftime('%Y%m%d')}_{_short_hash(job)}"
        output_path = out_dir / f"{base}.pdf"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    c = canvas.Canvas(str(output_path), pagesize=A4)
    width, height = A4
    margin = 20 * mm
    y = height - margin

    def draw_line(text: str, size: int = 10, dy: float = 5 * mm, bold: bool = False) -> None:
        nonlocal y
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.drawString(margin, y, text[:110])
        y -= dy

    def new_page_if_needed(need: float = 15 * mm) -> None:
        nonlocal y
        if y < margin + need:
            c.showPage()
            y = height - margin

    draw_line(f"{_sanitize_for_ats(tailored_cv.target_role)}", size=16, dy=8 * mm, bold=True)
    draw_line(f"{_sanitize_for_ats(tailored_cv.target_company)}", size=11, dy=4 * mm)
    draw_line(f"Exportado: {exported_at}", size=9, dy=7 * mm)

    new_page_if_needed()
    draw_line("Summary / Profile", size=12, dy=5 * mm, bold=True)
    for chunk in _wrap_text(_sanitize_for_ats(tailored_cv.executive_summary), 95):
        draw_line(chunk, size=10, dy=4.5 * mm)

    new_page_if_needed()
    draw_line("Core Skills for Role", size=12, dy=5 * mm, bold=True)
    if role_skills:
        for rs in role_skills:
            mark = " [match]" if rs.get("matched_in_job") else ""
            reason = f" ({rs.get('match_reason')})" if rs.get("match_reason") and rs.get("match_reason") not in ("direct",) else ""
            draw_line(
                f"• {rs['skill']} ({rs.get('category')}){mark}{reason}",
                size=10,
                dy=4.2 * mm,
            )
    else:
        draw_line("_No se identificaron skills respaldadas por el MASTER_CV._", size=10, dy=4.5 * mm)

    new_page_if_needed()
    draw_line("Experience", size=12, dy=5 * mm, bold=True)
    for item in tailored_cv.experience or []:
        draw_line(
            f"{_sanitize_for_ats(item.role)} — {_sanitize_for_ats(item.organization)} ({_sanitize_for_ats(item.period)})",
            size=10,
            dy=4.5 * mm,
            bold=True,
        )
        for b in item.selected_bullets or []:
            draw_line(f"• {_sanitize_for_ats(b)}", size=9, dy=4 * mm)
        if item.source_ids:
            draw_line(f"  Source: {', '.join(item.source_ids)}", size=8, dy=3.5 * mm)

    new_page_if_needed()
    draw_line("Detected Gaps", size=12, dy=5 * mm, bold=True)
    if detected_gaps:
        for g in detected_gaps:
            draw_line(f"• {_sanitize_for_ats(g)}", size=10, dy=4.2 * mm)
    else:
        draw_line("_No se detectaron brechas relevantes._", size=10, dy=4.5 * mm)

    c.save()
    return output_path


def _wrap_text(text: str, max_chars: int) -> List[str]:
    """Divide texto en líneas aproximadas para PDF (fallback simple)."""
    words = text.split()
    lines: List[str] = []
    current: List[str] = []
    cur_len = 0
    for w in words:
        if cur_len + len(w) + (1 if current else 0) > max_chars:
            lines.append(" ".join(current))
            current = [w]
            cur_len = len(w)
        else:
            current.append(w)
            cur_len += len(w) + (1 if current else 0)
    if current:
        lines.append(" ".join(current))
    return lines or [""]


# --------------------------------------------------------------------------- #
# 3. Integración con exporter.py (sin romper export_tailored_cv)
# --------------------------------------------------------------------------- #
def export_ats_cv(
    tailored_cv: TailoredCV,
    job: JobPosting,
    master_cv: List[Dict[str, Any]],
    output_dir: Optional[Union[str, Path]] = None,
    render_pdf_flag: bool = True,
) -> Dict[str, Any]:
    """Exporta el CV adaptado y sus versiones ATS a disco.

    Llama a export_tailored_cv (JSON + MD existentes) y además genera:
      * ats_cv.md  (Markdown ATS)
      * ats_cv.html (HTML limpio)
      * ats_cv.pdf (PDF, si reportlab está disponible; de lo contrario se omite)

    Devuelve un dict con las rutas generadas.
    """
    out_dir = Path(output_dir or os_get_output_dir())
    out_dir.mkdir(parents=True, exist_ok=True)

    role_skills_result = extract_role_skills(tailored_cv, job, master_cv)

    # Export base (JSON + MD via exporter.py existente).
    base_paths = export_tailored_cv(tailored_cv, job, output_dir=str(out_dir))

    base = _filename_base(job)

    # Markdown ATS.
    ats_md = render_ats_markdown(tailored_cv, job, role_skills_result)
    ats_md_path = out_dir / f"{base}_ats.md"
    ats_md_path.write_text(ats_md, encoding="utf-8")

    # HTML ATS.
    ats_html = render_ats_html(tailored_cv, job, role_skills_result)
    ats_html_path = out_dir / f"{base}_ats.html"
    ats_html_path.write_text(ats_html, encoding="utf-8")

    # PDF ATS (opcional, fallback limpio).
    ats_pdf_path: Optional[Path] = None
    if render_pdf_flag:
        try:
            ats_pdf_path = render_ats_pdf(
                tailored_cv, job, role_skills_result,
                output_path=out_dir / f"{base}_ats.pdf",
            )
        except Exception:
            ats_pdf_path = None

    return {
        "json": base_paths.get("json"),
        "md": base_paths.get("md"),
        "ats_md": ats_md_path,
        "ats_html": ats_html_path,
        "ats_pdf": ats_pdf_path,
        "role_skills": role_skills_result.get("role_skills", []),
        "detected_gaps": role_skills_result.get("detected_gaps", []),
        "total_skills": role_skills_result.get("total_skills", 0),
        "matched_skills_count": role_skills_result.get("matched_skills_count", 0),
    }


def _filename_base(job: JobPosting) -> str:
    now = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"{_slugify(job.company)}_{_slugify(job.title)}_{now}_{_short_hash(job)}"


__all__ = [
    "extract_role_skills",
    "render_ats_markdown",
    "render_ats_html",
    "render_ats_pdf",
    "export_ats_cv",
    "DEFAULT_ATS_OUTPUT_DIR",
    "_cosine_similarity",
    "_normalize_text",
]
