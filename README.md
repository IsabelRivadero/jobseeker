# jobseeker

Pipeline de evaluación de vacantes y generación de CVs adaptados (ATS-friendly) para Isabel Rivadero — Senior Data Scientist / ML Engineer / AI Engineer.

Evalúa vacantes automáticamente, adapta el CV maestro a cada puesto sin alucinaciones (zero-hallucination), renderiza el resultado en formato ATS y lo expone tanto mediante un flujo asíncrono por colas (RabbitMQ) como una interfaz interactiva en Streamlit. Incluye control de costos de LLM, caché determinística, observabilidad opcional con Langfuse y alertas enriquecidas por Telegram.

---

## Badges / Stack tecnológico

`Python 3.10+` `Pydantic v2` `ChromaDB` `SentenceTransformers` `OpenRouter (OpenAI-compatible)` `RabbitMQ` `Streamlit` `Langfuse` `ReportLab (opcional)`

---

## Resumen ejecutivo

**Problema:** adaptar manualmente un CV a cada vacante es lento, propenso a omisiones y genera riesgo de alucinar experiencia o habilidades que el candidato no tiene.

**Solución:** `jobseeker` indexa el CV maestro de forma atómica y trazable (`MASTER_CV`), extrae solo habilidades verificadas frente al puesto (matching híbrido normalizado/n-gramas + similitud semántica con umbral), genera un `TailoredCV` validado con Pydantic v2, renderiza versiones ATS en Markdown/HTML/PDF y expone todo mediante una UI en Streamlit y un worker asíncrono en RabbitMQ. Nunca se inventan skills, empresas ni periodos; lo que no está respaldado en el CV maestro se reporta explícitamente como brecha (`detected_gaps`).

---

## Decisiones de ingeniería y LLMOps

### 1. Zero-Hallucination & Trazabilidad
- Fuente de verdad atómica: `MASTER_CV` en `master_cv.py`, con bloques atómicos (`id`, `category`, `organization`, `role_or_title`, `period`, `domains`, `skills`, `text`, `verified=True`).
- Cada skill del CV adaptado referencia sus `source_block_ids` (IDs reales de `MASTER_CV`).
- Separación explícita de brechas: `detected_gaps` contiene requisitos del puesto no respaldados directamente en el CV maestro.

### 2. Control de costos y resiliencia
- Pre-filtrado antes de llamar al LLM: el agente acotado (`cv_agent.py`) usa herramientas sobre `MASTER_CV` y ChromaDB con límite de pasos (`MAX_AGENT_STEPS`).
- Caché determinística por hash SHA-256 de la vacante (`job_hash` en `quota_cache.py`): misma vacante no regenera el CV ni consume cuota.
- Cuota diaria estricta (`MAX_DAILY_LLM_CALLS`, default 2): `can_call_llm()` / `record_llm_call()` bloquean cuando se agota.
- Modo `DRY_RUN=true` por defecto: nunca llama a OpenRouter ni consume cuota real.

### 3. Matching híbrido determinístico + semántico
- Capa 1: normalización (acentos, mayúsculas, guiones), tokenización y n-gramas de palabras (bigramas/trigramas), con protección contra falsos positivos en tokens cortos (`ai`, `ml`, `go`, `r`, etc.).
- Capa 2: similitud coseno entre embeddings (SentenceTransformers o stub local sin red) cuando la capa 1 no da match directo.
- Umbral configurable: `SKILL_MATCH_THRESHOLD` (default `0.58`).

### 4. Exportación multi-formato ATS + UI
- Salidas estructuradas: `.json` (TailoredCV serializado), `.md`, `_ats.md`, `_ats.html` y `_ats.pdf` (opcional, requiere `reportlab`).
- UI interactiva en Streamlit (`ui_app.py`) con entrada de vacante, estado de cuota, skills relativas al puesto, brechas detectadas y descargas de archivos.

### 5. Observabilidad no-bloqueante
- Trazas opcionales en Langfuse (`observability.py`) que degradan en silencio si faltan claves, el SDK no está disponible o hay errores de red.
- Alertas de Telegram enriquecidas (modo DRY_RUN/LIVE/CACHE, brechas, ruta del archivo exportado) con fallback seguro si falla el parseo Markdown.

---

## Arquitectura del sistema

```mermaid
flowchart LR
    subgraph Entrada
        A[Vacante vía cola RabbitMQ] --> B[worker_agent.py]
        C[Vacante vía UI Streamlit] --> D[ui_app.py]
    end

    subgraph Núcleo RAG + Agente
        B --> E[CVAgent (cv_agent.py)]
        D --> E
        E --> F[MASTER_CV (master_cv.py)]
        E --> G[ChromaDB (vector_store.py)]
        E --> H[QuotaCache (quota_cache.py)]
        E --> I[OpenRouter (llm_client.py)]
    end

    subgraph Salida
        E --> J[TailoredCV (schemas.py)]
        J --> K[Exportador ATS (exporter.py + cv_renderer.py)]
        K --> L[.json / .md / _ats.md / _ats.html / _ats.pdf]
        E --> M[Observabilidad Langfuse]
        E --> N[Telegram]
    end
```

**Dos flujos de entrada que convergen en el mismo núcleo:**

1. **Flujo asíncrono (colas):** `RabbitMQ → worker_agent.py` evalúa la vacante (`evaluar_vacante_con_perfil`), y si hay match genera el `TailoredCV` dinámico, exporta archivos y envía alerta de Telegram enriquecida.
2. **Flujo interactivo (UI):** `Streamlit → ui_app.py` permite ingresar una vacante, ver el estado de cuota, generar el CV adaptado, previsualizar el render ATS y descargar los archivos.

---

## Estructura del repositorio

```
jobseeker/
├── candidate_profile.py        # Perfil base del candidato (skills core, roles objetivo, score mínimo)
├── master_cv.py                # MASTER_CV atómico y trazable (bloques con id, category, text, verified)
├── schemas.py                  # Modelos Pydantic v2: JobPosting, ExperienceSectionItem, TailoredCV
├── vector_store.py             # ChromaDB persistente + embeddings (SentenceTransformers o stub)
├── quota_cache.py              # Caché por job_hash y cuota diaria de llamadas a LLM
├── cv_agent.py                 # Flujo agentic acotado (herramientas, límite de pasos, DRY_RUN/LIVE)
├── llm_client.py               # Cliente OpenRouter (OpenAI-compatible) con guardrails de cuota
├── exporter.py                 # Exportador base: .json y .md del TailoredCV
├── cv_renderer.py              # Matching híbrido skills↔puesto + renderizado ATS (md/html/pdf)
├── observability.py            # Trazador Langfuse no-bloqueante (degrada en silencio)
├── ui_helpers.py               # Helpers puros de UI (parseo de requisitos)
├── ui_app.py                   # Interfaz Streamlit: entrada de vacante, cuota, skills, brechas, descargas
├── worker_agent.py             # Worker consumidor de RabbitMQ (lógica original + CV dinámico opcional)
├── scripts/
│   ├── index_cv.py             # CLI para indexar/reindexar MASTER_CV en ChromaDB
│   └── test_step4_live.py      # Script manual para prueba real contra OpenRouter (1 llamada de cuota)
├── tests/
│   ├── test_step1_schemas.py           # Integridad MASTER_CV + validación TailoredCV
│   ├── test_step2_vector_store.py      # Indexación ChromaDB + búsqueda semántica
│   ├── test_step3_cv_agent.py          # Flujo agentic, caché y DRY_RUN
│   ├── test_step4_openrouter_exporter.py# OpenRouter (mock), caché, cuota, exporter
│   ├── test_step5_worker_integration.py# Integración worker, Langfuse, Telegram
│   ├── test_step6a_ats_renderer.py     # Renderizador ATS (estructura, IDs válidos)
│   ├── test_step6c_ui_helpers.py       # Helpers de UI + flujo end-to-end skills/ATS
│   └── test_step6c_skills_matching.py  # Matching híbrido (n-gramas + semántica)
├── docker-compose.yml          # Orquestación: RabbitMQ + worker (volúmenes ./data y ./outputs)
├── Dockerfile.worker           # Imagen del worker (copia todos los módulos del proyecto)
├── requirements.txt            # Dependencias del proyecto
├── .env.example                # Plantilla de variables de entorno
└── README.md                   # Este documento
```

**Conteo de tests:** `68 tests` pasando en la suite completa (`python -m pytest tests/ -q`), sin red, sin llamadas reales a LLM y sin descarga de modelos pesados (usa `embed_fn` stub en tests).

---

## Quickstart

### 1. Clonar, crear entorno e instalar dependencias

```bash
# Crear y activar entorno virtual
python3 -m venv venv
source venv/bin/activate

# Instalar dependencias (incluye reportlab para PDF ATS y langfuse para trazas)
pip install -r requirements.txt
```

> **Nota:** `reportlab` no está listado en `requirements.txt` porque `cv_renderer.py` tiene un fallback limpio si no está instalado (no genera PDF pero no rompe el flujo). Instálalo manualmente si necesitas exportar PDF ATS: `pip install reportlab`.

### 2. Configurar variables de entorno

```bash
cp .env.example .env
# Editar .env con tus valores (OPENROUTER_API_KEY, claves Langfuse, credenciales Telegram, etc.)
```

Cargar en consola antes de ejecutar Streamlit o el worker:

```bash
set -a && . .env && set +a
```

### 3. Indexar el MASTER_CV en ChromaDB

```bash
python scripts/index_cv.py
# Opcional: personalizar ruta y colección
# python scripts/index_cv.py --persist-dir ./data/chroma_db --collection master_cv_blocks
```

### 4. Correr la suite completa de tests

```bash
python -m pytest tests/ -q
# Resultado esperado: 68 passed (0 llamadas reales, sin internet)
```

### 5. Levantar la interfaz web (Streamlit)

```bash
streamlit run ui_app.py
# Disponible en http://localhost:8501
```

### 6. Levantar el worker asíncrono

**En local:**
```bash
set -a && . .env && set +a
python worker_agent.py
```

**Con Docker Compose:**
```bash
docker compose up -d --build
```

Esto levanta RabbitMQ y el contenedor `job_agent_worker` con los volúmenes `./data` y `./outputs` persistidos.

---

## Referencia de variables de entorno

| Categoría | Variable | Descripción | Valor por defecto |
|---|---|---|---|
| **Core & Cuota** | `CV_STATE_FILE` | Ruta del archivo de estado (caché + cuota) | `./data/cv_cache_and_quota.json` |
| | `MAX_DAILY_LLM_CALLS` | Cupo diario de llamadas a LLM | `2` |
| | `MAX_AGENT_STEPS` | Límite de pasos/iteraciones del agente | `3` |
| | `DRY_RUN` | Modo sin llamadas a OpenRouter ni cuota real | `true` |
| | `ENABLE_DYNAMIC_CV` | Habilitar generación de CV dinámico en el worker | `true` |
| **RAG & Embeddings** | `CHROMA_PERSIST_DIR` | Ruta de persistencia de ChromaDB | `./data/chroma_db` |
| | `CHROMA_COLLECTION_NAME` | Nombre de la colección en ChromaDB | `master_cv_blocks` |
| | `EMBEDDING_MODEL_NAME` | Modelo de SentenceTransformers | `all-MiniLM-L6-v2` |
| | `SKILL_MATCH_THRESHOLD` | Umbral de similitud semántica para matching de skills | `0.58` |
| **LLM / OpenRouter** | `OPENROUTER_API_KEY` | Clave de API de OpenRouter (obligatoria en modo LIVE) | — |
| | `OPENROUTER_MODEL` | Modelo de OpenRouter | `openrouter/openrouter/free` |
| | `OPENROUTER_BASE_URL` | URL base de la API OpenRouter | `https://openrouter.ai/api/v1` |
| | `OPENROUTER_SITE_URL` | HTTP-Referer para OpenRouter | `https://localhost/jobseeker` |
| | `OPENROUTER_APP_NAME` | X-Title para OpenRouter | `jobseeker` |
| | `LLM_TIMEOUT_SECONDS` | Timeout de llamadas a LLM (segundos) | `60` |
| **Observabilidad & Alertas** | `CV_OUTPUT_DIR` | Directorio de salida de CVs exportados | `./outputs/cvs` |
| | `LANGFUSE_PUBLIC_KEY` | Clave pública de Langfuse (opcional) | — |
| | `LANGFUSE_SECRET_KEY` | Clave secreta de Langfuse (opcional) | — |
| | `LANGFUSE_HOST` | Host de Langfuse | `https://cloud.langfuse.com` |
| **RabbitMQ** | `RABBITMQ_HOST` | Host del broker RabbitMQ | `localhost` |
| | `QUEUE_NAME` | Nombre de la cola de vacantes | `raw_jobs` |
| | `TELEGRAM_BOT_TOKEN` | Token del bot de Telegram (opcional) | — |
| | `TELEGRAM_CHAT_ID` | ID del chat de Telegram (opcional) | — |

---

## Notas de uso

- **Modo LIVE vs DRY_RUN:** Por defecto el sistema opera en `DRY_RUN=true`, lo que significa que genera CVs adaptados usando el mapeo determinístico sobre `MASTER_CV` sin consumir cuota de OpenRouter. Para llamadas reales a LLM, configura `DRY_RUN=false` y `OPENROUTER_API_KEY`.
- **Cuota diaria:** En modo LIVE, el sistema respeta `MAX_DAILY_LLM_CALLS`. Cuando se agota, no se realizan más llamadas a OpenRouter ese día y se informa claramente.
- **PDF ATS:** Requiere `reportlab`. Si no está instalado, el flujo continúa generando Markdown y HTML, omitiendo el PDF sin error.
- **Observabilidad:** Langfuse es opcional. Si no configuras `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY`, las trazas se omiten en silencio sin afectar el funcionamiento del worker ni del agente.