# worker_agent.py
"""
Worker consumidor de RabbitMQ que evalúa vacantes contra el perfil de Isabel Rivadero.

Lógica existente preservada:
  - evaluar_vacante_con_perfil
  - iniciar_worker
  - callback_procesar_empleo (firma y flujo de ack intactos)

Integración Paso 5 (opcional, no rompe la compatibilidad):
  - Cuando ENABLE_DYNAMIC_CV=true y is_match=True, genera/obtiene un TailoredCV
    dinámico vía cv_agent.py (respetando DRY_RUN, caché por job_hash y cuota diaria).
  - Observabilidad opcional con Langfuse (observability.py): degrada en silencio.
  - Alerta de Telegram enriquecida con modo (DRY_RUN / LIVE / CACHE), brechas
    detectadas y ruta del archivo exportado.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional

import requests
import pika
from candidate_profile import CANDIDATE_PROFILE

RABBITMQ_HOST = os.getenv("RABBITMQ_HOST", "localhost")
QUEUE_NAME = "raw_jobs"

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# --- Paso 5: configuración de CV dinámico y observabilidad ---
ENABLE_DYNAMIC_CV = os.getenv("ENABLE_DYNAMIC_CV", "true").strip().lower() in (
    "1", "true", "yes", "y", "on",
)


def _is_dry_run() -> bool:
    return os.getenv("DRY_RUN", "true").strip().lower() in ("1", "true", "yes", "y", "on")


# Importaciones opcionales del Paso 5 (si faltan módulos, el worker sigue funcionando).
try:
    from schemas import JobPosting, TailoredCV  # noqa: F401
    from cv_agent import CVAgent
    from vector_store import MasterCVDatabase
    from quota_cache import QuotaCache
    from observability import tracer as langfuse_tracer
    from llm_client import QuotaExceededError
    from exporter import export_tailored_cv  # noqa: F401
    _DYNAMIC_CV_AVAILABLE = True
except Exception:  # pragma: no cover - permite ejecutar worker sin los módulos nuevos
    _DYNAMIC_CV_AVAILABLE = False
    CVAgent = None  # type: ignore
    MasterCVDatabase = None  # type: ignore
    QuotaCache = None  # type: ignore
    langfuse_tracer = None  # type: ignore
    QuotaExceededError = Exception  # type: ignore


def _sanitize_markdown(text: Any) -> str:
    """Escapa caracteres especiales de Markdown para no romper parse_mode="Markdown".

    Solo se aplica a textos dinámicos (título, empresa, razón, rutas, etc.).
    Los enlaces estáticos se dejan intactos.
    """
    if text is None:
        return ""
    text = str(text)
    for ch in ["_", "*", "[", "]", "(", ")", "~", "`", ">", "#", "+", "-", "=", "|", "{", "}", ".", "!"]:
        text = text.replace(ch, "\\" + ch)
    return text


def enviar_telegram(
    job: Dict[str, Any],
    match_result: Dict[str, Any],
    cv_info: Optional[Dict[str, Any]] = None,
) -> None:
    """Envía la alerta de Telegram.

    Mantiene el formato base (Puesto, Empresa, Match, Análisis, Ver Oferta) y,
    si se generó o recuperó un CV dinámico, agrega una sección limpia con el modo
    (DRY_RUN / LIVE / CACHE), la cantidad de brechas detectadas y la ruta del
    archivo .md o .json generado.
    """
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("⚠️ [TELEGRAM] Credenciales no detectadas en variables de entorno.")
        return

    mensaje = (
        f"🚨 *¡NUEVA VACANTE ALINEADA A TU PERFIL!*\n\n"
        f"📌 *Puesto:* {_sanitize_markdown(str(job.get('title', '')))}\n"
        f"🏢 *Empresa:* {_sanitize_markdown(str(job.get('company', '')))}\n"
        f"🎯 *Match:* {match_result.get('score', 0)}%\n\n"
        f"💡 *Análisis:* {_sanitize_markdown(str(match_result.get('reason', '')))}\n\n"
        f"🔗 [Ver Oferta en LinkedIn]({str(job.get('url', ''))})"
    )

    if cv_info:
        mode = str(cv_info.get("mode", "?"))
        gaps = cv_info.get("detected_gaps_count", 0)
        file_path = cv_info.get("file_path", "")
        nombre_archivo = os.path.basename(str(file_path)) if file_path else ""
        mensaje += (
            f"\n\n📄 *CV Dinámico:*\n"
            f"   Modo: {mode}\n"
            f"   Brechas: {gaps}\n"
        )
        if nombre_archivo:
            mensaje += f"   Archivo: {_sanitize_markdown(nombre_archivo)}\n"

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": mensaje, "parse_mode": "Markdown"}

    try:
        res = requests.post(url, json=payload)
        if res.status_code == 200:
            print("📲 [TELEGRAM] Alerta enviada con éxito.")
        else:
            print(f"❌ [TELEGRAM] Error de envío: {res.text}")
            # Fallback seguro: reintentar sin parse_mode si Telegram rechaza el Markdown.
            try:
                payload_safe = {"chat_id": TELEGRAM_CHAT_ID, "text": mensaje}
                res2 = requests.post(url, json=payload_safe)
                if res2.status_code == 200:
                    print("📲 [TELEGRAM] Alerta enviada (fallback sin Markdown).")
                else:
                    print(f"❌ [TELEGRAM] Error de fallback: {res2.text}")
            except Exception as e2:
                print(f"❌ [TELEGRAM] Excepción en fallback: {e2}")
    except Exception as e:
        print(f"❌ [TELEGRAM] Excepción: {e}")


def evaluar_vacante_con_perfil(job_data):
    """
    Simula o invoca la evaluación del match de la vacante contra el CV de Isabel Rivadero.
    """
    reqs = [r.lower() for r in job_data.get("requirements", [])]
    skills_candidato = [s.lower() for s in CANDIDATE_PROFILE["core_skills"]]

    coincidencias = [r for r in reqs if any(s in r for s in skills_candidato)]
    score = int((len(coincidencias) / max(len(reqs), 1)) * 100)

    reason = (
        f"Coincide en {len(coincidencias)} de {len(reqs)} tecnologías requeridas "
        f"({', '.join(coincidencias)})."
    ) if coincidencias else "Poca alineación técnica con las tecnologías core."

    return {
        "score": score,
        "is_match": score >= CANDIDATE_PROFILE["min_match_score"],
        "reason": reason
    }


def _procesar_cv_dinamico(
    job: Dict[str, Any],
    tracer: Any,
) -> Optional[Dict[str, Any]]:
    """Genera u obtiene el TailoredCV dinámico para una vacante con match.

    Devuelve un dict con mode, detected_gaps_count, file_path, json_path
    o None si algo falla (sin lanzar excepciones al llamador).
    """
    if not _DYNAMIC_CV_AVAILABLE:
        print("⚠️ [CV] Módulos de CV dinámico no disponibles; se omite generación.")
        return None

    try:
        job_posting = JobPosting(
            title=str(job.get("title", "")),
            company=str(job.get("company", "")),
            url=str(job.get("url", "")) or None,
            requirements=list(job.get("requirements", [])),
            description=str(job.get("description", "")) or None,
        )
    except Exception as exc:
        print(f"⚠️ [CV] Error construyendo JobPosting: {exc}")
        return None

    job_hash = QuotaCache.job_hash(job_posting.model_dump())
    quota_cache = QuotaCache()
    from_cache = quota_cache.get_cached_cv(job_hash) is not None

    try:
        db = MasterCVDatabase()
    except Exception as exc:
        print(f"⚠️ [CV] No se pudo inicializar ChromaDB (índice faltante): {exc}")
        return None

    agent = CVAgent(
        db=db,
        dry_run=_is_dry_run(),
        quota_cache=quota_cache,
        auto_export=True,
    )

    try:
        tailored = agent.process_job(job_posting)
    except QuotaExceededError as exc:
        print(f"⚠️ [CV] Cuota diaria de LLM agotada: {exc}")
        return None
    except Exception as exc:
        print(f"⚠️ [CV] Error generando TailoredCV: {exc}")
        return None

    # Exportar a disco (.json y .md)
    file_path = ""
    json_path = ""
    try:
        exported = export_tailored_cv(tailored, job_posting)
        json_path = str(exported.get("json", "")) if exported.get("json") else ""
        file_path = str(exported.get("md", "") or exported.get("json", ""))
    except Exception as exc:
        print(f"⚠️ [CV] Error exportando CV a disco: {exc}")

    # Trazabilidad opcional con Langfuse (no bloqueante).
    if tracer and tracer.enabled:
        try:
            mode = "DRY_RUN" if agent.dry_run else "LIVE"
            tracer.trace_cv_generation(
                job_hash=job_hash,
                job_title=job_posting.title,
                job_company=job_posting.company,
                dry_run=bool(agent.dry_run),
                referenced_block_ids=list(tailored.referenced_block_ids),
                detected_gaps=list(tailored.detected_gaps),
                mode=("CACHE" if from_cache else mode),
            )
            tracer.flush()
        except Exception:
            pass

    mode_final = "CACHE" if from_cache else ("DRY_RUN" if agent.dry_run else "LIVE")
    return {
        "mode": mode_final,
        "detected_gaps_count": len(tailored.detected_gaps),
        "file_path": file_path,
        "json_path": json_path,
        "from_cache": from_cache,
    }


def callback_procesar_empleo(ch, method, properties, body):
    job = json.loads(body.decode('utf-8'))
    print(f"\n📥 [WORKER] Evento recibido: {job.get('title')} en {job.get('company')}")

    # 1. Evaluar vacante
    resultado = evaluar_vacante_con_perfil(job)
    print(f"📊 [EVALUACIÓN] Score: {resultado['score']}% | Match: {resultado['is_match']}")

    # Observabilidad: trazar evaluación (no bloqueante).
    if langfuse_tracer and langfuse_tracer.enabled:
        try:
            job_hash = QuotaCache.job_hash(job) if QuotaCache else ""
            langfuse_tracer.trace_evaluation(
                job_hash=job_hash,
                job_title=str(job.get("title", "")),
                job_company=str(job.get("company", "")),
                score=int(resultado.get("score", 0)),
                is_match=bool(resultado.get("is_match", False)),
                reason=str(resultado.get("reason", "")),
            )
            langfuse_tracer.flush()
        except Exception:
            pass

    cv_info = None
    if resultado['is_match'] and ENABLE_DYNAMIC_CV:
        try:
            cv_info = _procesar_cv_dinamico(job, langfuse_tracer)
        except QuotaExceededError as exc:
            print(f"⚠️ [CV] Cuota diaria agotada, se envía alerta base: {exc}")
        except Exception as exc:
            print(f"⚠️ [CV] Error inesperado generando CV dinámico: {exc}")

    # 2. Si hay match, notificar (con o sin CV dinámico).
    if resultado['is_match']:
        enviar_telegram(job, resultado, cv_info=cv_info)
    else:
        print("⏭️ Vacante descartada por bajo score.")

    ch.basic_ack(delivery_tag=method.delivery_tag)


def iniciar_worker():
    print(f"🚀 Conectando a RabbitMQ en host: '{RABBITMQ_HOST}'...")

    # Reintentos de conexión por si RabbitMQ tarda en arrancar
    connection = None
    for i in range(10):
        try:
            connection = pika.BlockingConnection(pika.ConnectionParameters(host=RABBITMQ_HOST))
            break
        except pika.exceptions.AMQPConnectionError:
            print("⏳ Esperando que RabbitMQ esté disponible...")
            time.sleep(3)

    if not connection:
        raise Exception("❌ No se pudo conectar a RabbitMQ.")

    channel = connection.channel()
    channel.queue_declare(queue=QUEUE_NAME, durable=True)
    channel.basic_qos(prefetch_count=1)
    channel.basic_consume(queue=QUEUE_NAME, on_message_callback=callback_procesar_empleo)

    print(f"✅ Worker escuchando activamente en la cola '{QUEUE_NAME}'...")
    channel.start_consuming()


if __name__ == "__main__":
    iniciar_worker()
