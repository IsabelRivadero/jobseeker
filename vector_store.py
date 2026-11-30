# vector_store.py
"""
Indexación y recuperación semántica del MASTER_CV con ChromaDB + Sentence Transformers.

Variables de entorno:
    CHROMA_PERSIST_DIR      ruta de persistencia de ChromaDB  (default: ./data/chroma_db)
    CHROMA_COLLECTION_NAME  nombre de la colección            (default: master_cv_blocks)
    EMBEDDING_MODEL_NAME    nombre del modelo de SentenceTransformer (default: all-MiniLM-L6-v2)

La clase MasterCVDatabase acepta un embedding_function inyectable. Por defecto usa
SentenceTransformer; para tests unitarios rápidos y sin internet se puede inyectar
un stub ligero (ver _KeywordStubEmbeddingFunction) sin tocar el resto de la lógica.
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import Any, Callable, Iterable, List, Optional, Sequence

try:
    import chromadb  # type: ignore
    from chromadb.api.models.Collection import Collection as ChromaCollection  # type: ignore
    _CHROMA_AVAILABLE = True
except Exception:  # pragma: no cover - chromadb opcional en entornos sin el paquete
    chromadb = None  # type: ignore
    ChromaCollection = Any  # type: ignore
    _CHROMA_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
    _SENTENCE_TRANSFORMERS_AVAILABLE = True
except Exception:  # pragma: no cover - sentence-transformers opcional en tests con stub
    SentenceTransformer = None  # type: ignore
    _SENTENCE_TRANSFORMERS_AVAILABLE = False


EmbeddingFunction = Callable[[Sequence[str]], List[List[float]]]


class _KeywordStubEmbeddingFunction:
    """Embedding determinístico y ligero basado en palabras clave.

    Útil para tests unitarios sin internet y sin descargar modelos pesados.
    Produce vectores normalizados sobre un vocabulario fijo, de forma que
    consultas con términos compartidos recuperan los bloques correspondientes.
    """

    VOCAB: Sequence[str] = (
        "llmops", "mlops", "agentic", "agent", "ai", "copilot", "orchestrator",
        "fraud", "prevention", "risk", "anomaly", "autoencoder", "isolation",
        "xgboost", "graph", "nlp", "recommend", "recommendation", "pyspark",
        "azure", "python", "sql", "bigquery", "data", "engineering",
        "education", "diploma", "certification", "skill", "language",
        "english", "spanish",
    )

    def __init__(self, dim: Optional[int] = None):
        self.dim = dim or len(self.VOCAB)
        self._index = {w: i for i, w in enumerate(self.VOCAB)}

    def __call__(self, input: Sequence[str]) -> List[List[float]]:
        """Interfaz de ChromaDB 0.6+: recibe `input` (lista de strings) y devuelve vectores."""
        vectors: List[List[float]] = []
        for text in input:
            tokens = set(str(text).lower().split())
            vec = [0.0] * self.dim
            for word, idx in self._index.items():
                if word in tokens:
                    vec[idx] = 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class _SentenceTransformerEmbeddingFunction:
    """Wrapper de SentenceTransformer con la firma de EmbeddingFunction."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        if SentenceTransformer is None:
            raise ImportError(
                "sentence-transformers no está instalado. "
                "Instálalo con: pip install sentence-transformers"
            )
        self.model = SentenceTransformer(model_name)

    def __call__(self, input: Sequence[str]) -> List[List[float]]:
        """Interfaz de ChromaDB 0.6+: recibe `input` (lista de strings) y devuelve vectores."""
        return self.model.encode(list(input), convert_to_numpy=True).tolist()  # type: ignore[attr-defined]


class MasterCVDatabase:
    """Gestiona la base vectorial persistente del MASTER_CV con ChromaDB."""

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedding_model_name: Optional[str] = None,
        embedding_function: Optional[EmbeddingFunction] = None,
    ) -> None:
        if not _CHROMA_AVAILABLE:
            raise ImportError(
                "chromadb no está instalado. "
                "Instálalo con: pip install chromadb"
            )

        self.persist_dir = persist_dir or os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
        self.collection_name = collection_name or os.getenv("CHROMA_COLLECTION_NAME", "master_cv_blocks")
        self.embedding_model_name = embedding_model_name or os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")

        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.embedding_fn: EmbeddingFunction = embedding_function or _SentenceTransformerEmbeddingFunction(
            self.embedding_model_name
        )
        self._collection: Optional[ChromaCollection] = None

    @property
    def collection(self) -> ChromaCollection:
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=self.embedding_fn,  # type: ignore[arg-type]
            )
        return self._collection

    # ------------------------------------------------------------------ #
    # Construcción de documentos y metadatos
    # ------------------------------------------------------------------ #
    def _build_enriched_text(self, block: dict) -> str:
        """Texto enriquecido para embedding. El document guardado es block["text"]."""
        parts: List[str] = [
            f"Role: {block.get('role_or_title', '')}",
            f"Organization: {block.get('organization', '')}",
            f"Category: {block.get('category', '')}",
            f"Domains: {', '.join(block.get('domains', []))}",
            f"Skills: {', '.join(block.get('skills', []))}",
            f"Text: {block.get('text', '')}",
        ]
        return "\n".join(parts)

    def _primitive_metadata(self, block: dict) -> dict:
        """Metadata solo con tipos primitivos compatibles con ChromaDB."""
        domains = block.get("domains", [])
        skills = block.get("skills", [])
        return {
            "category": str(block.get("category", "")),
            "organization": str(block.get("organization", "")),
            "role_or_title": str(block.get("role_or_title", "")),
            "period": str(block.get("period", "")),
            "verified": bool(block.get("verified", True)),
            "domains_str": ", ".join(domains) if isinstance(domains, list) else str(domains),
            "skills_str": ", ".join(skills) if isinstance(skills, list) else str(skills),
        }

    # ------------------------------------------------------------------ #
    # Indexación
    # ------------------------------------------------------------------ #
    def reindex_master_cv(self, blocks: Iterable[dict], clear_existing: bool = True) -> int:
        """Indexa (o reindexa) los bloques del MASTER_CV.

        Cada bloque se indexa con block["id"] como ID. El document es block["text"]
        (enriquecido para embedding) y la metadata solo contiene tipos primitivos.
        Devuelve la cantidad de bloques indexados.
        """
        blocks = list(blocks)
        if clear_existing:
            try:
                self.client.delete_collection(name=self.collection_name)
            except Exception:
                # La colección puede no existir aún
                pass
            self._collection = None

        col = self.collection

        ids = [str(b["id"]) for b in blocks]
        documents = [self._build_enriched_text(b) for b in blocks]
        metadatas = [self._primitive_metadata(b) for b in blocks]

        col.add(ids=ids, documents=documents, metadatas=metadatas)  # type: ignore[arg-type]
        return len(ids)

    # ------------------------------------------------------------------ #
    # Búsqueda semántica
    # ------------------------------------------------------------------ #
    def search_relevant_experience(
        self,
        query: str,
        top_k: int = 5,
        categories: Optional[List[str]] = None,
    ) -> List[dict]:
        """Busca bloques relevantes por similitud semántica.

        Retorna lista ordenada por relevancia con claves:
            id, text, metadata, distance, score (score = 1 - distance).
        """
        col = self.collection
        where = {"category": {"$in": categories}} if categories else None

        results = col.query(
            query_texts=[query],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        out: List[dict] = []
        for i, bid in enumerate(ids):
            distance = distances[i] if i < len(distances) else None
            out.append(
                {
                    "id": bid,
                    "text": documents[i] if i < len(documents) else "",
                    "metadata": metadatas[i] if i < len(metadatas) else {},
                    "distance": distance,
                    "score": (1.0 - distance) if distance is not None else None,
                }
            )
        return out


__all__ = [
    "MasterCVDatabase",
    "EmbeddingFunction",
    "_KeywordStubEmbeddingFunction",
    "_SentenceTransformerEmbeddingFunction",
]
