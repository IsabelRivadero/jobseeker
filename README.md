JobSeeker — Evaluador de Vacantes y Generador de Currículums DinámicosSistema orientado a eventos para evaluar vacantes laborales contra un perfil base y generar currículums dinámicos adaptados a cada puesto, construido con prácticas de LLMOps, recuperación semántica (RAG), flujos agentic acotados, control estricto de cuota y trazabilidad opcional.Características principalesConsumidor asíncrono con RabbitMQ (worker_agent.py): Procesa vacantes desde la cola raw_jobs con control de flujo (prefetch_count=1), confirmaciones explícitas (basic_ack) y manejo resiliente ante errores o falta de cuota.Master CV trazable y validación estricta (master_cv.py, schemas.py): Separa la fuente de verdad verificada de la generación adaptada mediante esquemas Pydantic v2 (JobPosting, ExperienceSectionItem, TailoredCV), reportando brechas (detected_gaps) en lugar de inventar experiencia.Memoria vectorial con ChromaDB (vector_store.py, scripts/index_cv.py): Indexa bloques atómicos del MASTER_CV con metadatos y embeddings (SentenceTransformer, por defecto all-MiniLM-L6-v2) para recuperar la experiencia más relevante por vacante.Flujo agentic acotado, caché y control de cuota (cv_agent.py, quota_cache.py): Incluye herramientas (tools) sobre el MASTER_CV y la base vectorial, caché por hash de vacante, límite diario configurable (MAX_DAILY_LLM_CALLS) y modo DRY_RUN para probar sin consumir cuota.Cliente OpenRouter y exportación (llm_client.py, exporter.py): Conecta a OpenRouter mediante la interfaz compatible con OpenAI, valida la salida estructurada (con reintento acotado y saneo de IDs trazables) y exporta cada CV adaptado en formatos .json y .md.Observabilidad opcional con Langfuse y alertas en Telegram (observability.py, worker_agent.py): Registra trazas de forma no-bloqueante (degradando en silencio si no está configurado o falla la red) y envía alertas enriquecidas por Telegram con sanitización segura de Markdown.Arquitectura del flujo[Cola RabbitMQ: raw_jobs]
         │
         ▼
[Pre-filtro: candidate_profile.py] ──(is_match=False)──► [Descartar + ACK (0 llamadas LLM)]
         │ (is_match=True)
         ▼
[Caché por hash & Cuota diaria: quota_cache.py]
         │
         ├──(Cache hit)─────────────────────────────► [Recuperar CV cacheado]
         │
         └──(Cache miss + DRY_RUN=true)────────────► [Tools + ChromaDB + Mock válido (0 cuota)]
         │
         └──(Cache miss + DRY_RUN=false + cuota ok)► [Tools + ChromaDB + OpenRouter + Pydantic]
                                                                │
                                                                ▼
                                                [Exportar .json / .md: exporter.py]
                                                                │
                                                                ▼
                                                [Traza Langfuse + Alerta Telegram]
Estructura del proyectojobseeker/
├── candidate_profile.py          # Perfil base y criterios de pre-matching de vacantes
├── master_cv.py                  # Fuente de verdad atómica y trazable del CV maestro
├── schemas.py                    # Modelos Pydantic v2 (JobPosting, TailoredCV, etc.)
├── vector_store.py               # Persistencia y búsqueda semántica con ChromaDB
├── quota_cache.py                # Caché por hash de vacante y control de cuota diaria
├── cv_agent.py                   # Flujo agentic acotado con tools, DRY_RUN y modo live
├── llm_client.py                 # Cliente OpenRouter (API compatible con OpenAI)
├── exporter.py                   # Exportador de CVs adaptados a .json y .md
├── observability.py              # Trazabilidad opcional y no-bloqueante con Langfuse
├── worker_agent.py               # Worker consumidor de RabbitMQ + alertas Telegram
├── scripts/
│   ├── index_cv.py               # CLI para indexar/reindexar MASTER_CV en ChromaDB
│   └── test_step4_live.py        # Prueba manual contra OpenRouter (consume cuota)
├── tests/
│   ├── test_step1_schemas.py
│   ├── test_step2_vector_store.py
│   ├── test_step3_cv_agent.py
│   ├── test_step4_openrouter_exporter.py
│   └── test_step5_worker_integration.py
├── Dockerfile.worker
├── docker-compose.yml
├── requirements.txt
└── .env.example
Configuración inicialCrear entorno e instalar dependencias:python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install pytest
Configurar variables de entorno:Copiá .env.example a .env y completá los valores que necesites:cp .env.example .env
Variables principales:VariableDescripciónValor por defectoRABBITMQ_HOSTHost de RabbitMQlocalhostENABLE_DYNAMIC_CVHabilita la generación de CV dinámico en el workertrueDRY_RUNSimula el LLM sin red ni consumo de cuotatrueMAX_DAILY_LLM_CALLSTope diario de llamadas reales al LLM2MAX_AGENT_STEPSMáximo de pasos/iteraciones del agente3CV_STATE_FILERuta del archivo JSON de caché y cuota./data/cv_cache_and_quota.jsonCHROMA_PERSIST_DIRDirectorio persistente de ChromaDB./data/chroma_dbCHROMA_COLLECTION_NAMENombre de la colección en ChromaDBmaster_cv_blocksEMBEDDING_MODEL_NAMEModelo de embeddings (SentenceTransformer)all-MiniLM-L6-v2CV_OUTPUT_DIRCarpeta de salida para CVs (.json y .md)./outputs/cvsOPENROUTER_API_KEYClave de API de OpenRouter(vacío)OPENROUTER_MODELModelo en OpenRouteropenrouter/freeOPENROUTER_BASE_URLEndpoint base de OpenRouterhttps://openrouter.ai/api/v1OPENROUTER_SITE_URLHeader opcional HTTP-Referer(vacío)OPENROUTER_APP_NAMEHeader opcional X-Title(vacío)LLM_TIMEOUT_SECONDSTimeout en segundos para peticiones LLM60TELEGRAM_BOT_TOKENToken del bot de Telegram(vacío)TELEGRAM_CHAT_IDID de chat/destino en Telegram(vacío)LANGFUSE_PUBLIC_KEYClave pública de Langfuse (opcional)(vacío)LANGFUSE_SECRET_KEYClave secreta de Langfuse (opcional)(vacío)LANGFUSE_HOSTURL del servidor Langfuse (opcional)(vacío)Uso paso a paso1. Indexar el MASTER_CV en ChromaDBsource venv/bin/activate
python scripts/index_cv.py --persist-dir ./data/chroma_db --collection master_cv_blocks
2. Ejecutar tests unitarios (0 llamadas a OpenRouter, sin internet)source venv/bin/activate
python -m pytest tests/ -v
3. Prueba manual en vivo contra OpenRouter (consume cuota)source venv/bin/activate
export OPENROUTER_API_KEY="tu_clave_openrouter"
export DRY_RUN=false
python scripts/test_step4_live.py
Los archivos generados quedarán en ./outputs/cvs/.4. Ejecutar el worker en local o con Docker ComposeEn local:source venv/bin/activate
python worker_agent.py
Con Docker Compose:docker compose up -d --build
Los directorios ./data y ./outputs se montan como volúmenes persistentes para conservar la base vectorial, la caché de cuota y los currículums generados.Buenas prácticas y anti-alucinaciónCero invención de experiencia: El esquema TailoredCV exige trazabilidad hacia bloques del MASTER_CV y separa explícitamente las brechas frente al puesto en detected_gaps.Cuidado de cuota: Mantené DRY_RUN=true mientras ajustás filtros, prompts o pruebas; reservá DRY_RUN=false para vacantes que pasen el filtro y valga la pena adaptar.