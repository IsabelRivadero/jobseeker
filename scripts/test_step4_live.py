#!/usr/bin/env python3
"""
Script manual de prueba en vivo contra OpenRouter (Paso 4).

Solo ejecutar cuando se quiera gastar 1 llamada real de la cuota de OpenRouter.
Requisitos:
  - DRY_RUN=false
  - OPENROUTER_API_KEY configurada en .env o entorno
  - Cuota diaria disponible (MAX_DAILY_LLM_CALLS)

Uso:
    DRY_RUN=false python scripts/test_step4_live.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv_agent import CVAgent  # noqa: E402
from llm_client import build_default_client  # noqa: E402
from master_cv import MASTER_CV  # noqa: E402
from quota_cache import QuotaCache  # noqa: E402
from schemas import JobPosting  # noqa: E402
from vector_store import MasterCVDatabase  # noqa: E402


def main() -> int:
    dry_run = os.getenv("DRY_RUN", "true").strip().lower()
    if dry_run not in ("false", "0", "no", "n", "off"):
        print("⚠️  Este script está pensado para ejecutarse con DRY_RUN=false.")
        print("   Ejecuta: DRY_RUN=false python scripts/test_step4_live.py")
        return 1

    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if not api_key:
        print("❌ OPENROUTER_API_KEY no está configurada.")
        print("   Configúrala en .env o export OPENROUTER_API_KEY=...")
        return 1

    print("🔗 Conectando a OpenRouter...")
    db = MasterCVDatabase()  # usa CHROMA_PERSIST_DIR y EMBEDDING_MODEL_NAME del entorno
    print("   Indexando MASTER_CV en ChromaDB...")
    n = db.reindex_master_cv(MASTER_CV, clear_existing=True)
    print(f"   ✅ {n} bloques indexados.")

    qcache = QuotaCache()  # usa CV_STATE_FILE y MAX_DAILY_LLM_CALLS del entorno
    print(f"   Cuota restante: {qcache.remaining_llm_calls()} de {qcache.max_daily}")

    client = build_default_client()
    agent = CVAgent(
        db=db,
        dry_run=False,
        quota_cache=qcache,
        llm_client=client,
        auto_export=True,
    )

    job = JobPosting(
        title="Senior Data Scientist",
        company="OpenRouter Test Co",
        url="https://example.com/job/live-1",
        description="Buscamos Senior Data Scientist con experiencia en ML, fraude y MLOps.",
        requirements=["Python", "XGBoost", "MLOps", "Agentic AI", "Kubernetes"],
    )

    print(f"\n📋 Procesando vacante: {job.title} @ {job.company}")
    print(f"   Requisitos: {', '.join(job.requirements)}")
    print(f"   Cuota antes: {qcache.remaining_llm_calls()}")

    try:
        cv = agent.process_job(job)
    except Exception as exc:
        print(f"\n❌ Error procesando la vacante: {exc}")
        return 1

    print(f"\n✅ Cuota después: {qcache.remaining_llm_calls()}")
    print(f"\n📄 TailoredCV generado:")
    print(f"   Rol: {cv.target_role}")
    print(f"   Empresa: {cv.target_company}")
    print(f"   Resumen: {cv.executive_summary[:200]}...")
    print(f"   Skills: {', '.join(cv.highlighted_skills)}")
    print(f"   Experiencia: {len(cv.experience)} ítems")
    print(f"   Brechas: {cv.detected_gaps}")
    print(f"   Bloques referenciados: {cv.referenced_block_ids}")

    # Mostrar rutas de exportación (usar el output_dir del entorno o default)
    from exporter import export_tailored_cv
    paths = export_tailored_cv(cv, job)
    print(f"\n💾 Archivos exportados:")
    print(f"   JSON: {paths['json']}")
    print(f"   MD:   {paths['md']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
