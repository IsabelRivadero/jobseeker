import os
import json
import time
import requests
import pika
from candidate_profile import CANDIDATE_PROFILE

RABBITMQ_HOST = os.getenv("RABBITMQ_HOST", "localhost")
QUEUE_NAME = "raw_jobs"

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

def enviar_telegram(job, match_result):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("⚠️ [TELEGRAM] Credenciales no detectadas en variables de entorno.")
        return

    mensaje = (
        f"🚨 *¡NUEVA VACANTE ALINEADA A TU PERFIL!*\n\n"
        f"📌 *Puesto:* {job['title']}\n"
        f"🏢 *Empresa:* {job['company']}\n"
        f"🎯 *Match:* {match_result['score']}%\n\n"
        f"💡 *Análisis:* {match_result['reason']}\n\n"
        f"🔗 [Ver Oferta en LinkedIn]({job['url']})"
    )
    
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": mensaje, "parse_mode": "Markdown"}
    
    try:
        res = requests.post(url, json=payload)
        if res.status_code == 200:
            print("📲 [TELEGRAM] Alerta enviada con éxito.")
        else:
            print(f"❌ [TELEGRAM] Error de envío: {res.text}")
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

def callback_procesar_empleo(ch, method, properties, body):
    job = json.loads(body.decode('utf-8'))
    print(f"\n📥 [WORKER] Evento recibido: {job.get('title')} en {job.get('company')}")
    
    # 1. Evaluar vacante
    resultado = evaluar_vacante_con_perfil(job)
    print(f"📊 [EVALUACIÓN] Score: {resultado['score']}% | Match: {resultado['is_match']}")
    
    # 2. Si hay match, notificar
    if resultado['is_match']:
        enviar_telegram(job, resultado)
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