"""Vector store abstraction backed by ChromaDB with an in-memory fallback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.ingestion.document_processor import DocumentChunk
from app.vectorstore.embeddings import HashEmbeddingFunction, cosine_similarity


def _normalize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool | None]:
    """Convert metadata values into Chroma-compatible primitives."""

    normalized: dict[str, str | int | float | bool | None] = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            normalized[key] = value
        else:
            normalized[key] = json.dumps(value, default=str)
    return normalized


class VectorStore:
    """Simple retrieval store for document chunks."""

    def __init__(
        self,
        *,
        persist_dir: Path | None = None,
        collection_name: str = "financial_documents",
        embedding_function: HashEmbeddingFunction | None = None,
    ) -> None:
        settings = get_settings()
        self.persist_dir = persist_dir or settings.vector_db_dir
        self.collection_name = collection_name
        self.embedding_function = embedding_function or HashEmbeddingFunction()
        self._memory_chunks: list[DocumentChunk] = []
        self._memory_vectors: list[list[float]] = []
        self._client: Any | None = None
        self._collection: Any | None = None
        self.backend = "memory"
        self._init_chroma()

    def _init_chroma(self) -> None:
        """Initialize ChromaDB if it is available."""

        try:
            import chromadb
        except ImportError:
            return

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
            metadata={"description": "Financial document chunks"},
        )
        self.backend = "chromadb"

    def reset(self) -> None:
        """Clear the active collection."""

        self._memory_chunks = []
        self._memory_vectors = []
        if self._collection is not None:
            existing = self._collection.get(include=[])
            ids = existing.get("ids", [])
            if ids:
                self._collection.delete(ids=ids)

    def delete_collection(self) -> None:
        """Delete the Chroma collection or clear memory data for this store."""

        self._memory_chunks = []
        self._memory_vectors = []
        if self._client is not None and self._collection is not None:
            try:
                self._client.delete_collection(self.collection_name)
            except Exception:
                self.reset()
            finally:
                self._collection = None

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Add document chunks to the vector store."""

        if not chunks:
            return 0

        if self._collection is not None:
            self._collection.upsert(
                ids=[chunk.id for chunk in chunks],
                documents=[chunk.text for chunk in chunks],
                metadatas=[_normalize_metadata(chunk.metadata) for chunk in chunks],
            )
        else:
            for chunk in chunks:
                self._memory_chunks.append(chunk)
                self._memory_vectors.append(self.embedding_function.embed_text(chunk.text))
        return len(chunks)

    def search(self, query: str, *, top_k: int = 5) -> list[DocumentChunk]:
        """Search for chunks relevant to a query."""

        if self._collection is not None:
            query_embedding = self.embedding_function.embed_text(query)
            result = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas"],
            )
            documents = result.get("documents", [[]])[0]
            metadatas = result.get("metadatas", [[]])[0]
            ids = result.get("ids", [[]])[0]
            return [
                DocumentChunk(id=str(chunk_id), text=str(text), metadata=dict(metadata or {}))
                for chunk_id, text, metadata in zip(ids, documents, metadatas)
            ]

        query_vector = self.embedding_function.embed_text(query)
        scored = [
            (cosine_similarity(query_vector, vector), chunk)
            for vector, chunk in zip(self._memory_vectors, self._memory_chunks)
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [chunk for _, chunk in scored[:top_k]]

    def all_chunks(self, *, limit: int = 80) -> list[DocumentChunk]:
        """Return stored chunks for global summary and analytics tasks."""

        if self._collection is not None:
            result = self._collection.get(limit=limit, include=["documents", "metadatas"])
            return [
                DocumentChunk(id=str(chunk_id), text=str(text), metadata=dict(metadata or {}))
                for chunk_id, text, metadata in zip(
                    result.get("ids", []),
                    result.get("documents", []),
                    result.get("metadatas", []),
                )
            ]
        return self._memory_chunks[:limit]

    def chunks_for_filename(self, filename: str, *, limit: int = 80) -> list[DocumentChunk]:
        """Return chunks that belong to an exact indexed filename."""

        if self._collection is not None:
            result = self._collection.get(
                where={"filename": filename},
                limit=limit,
                include=["documents", "metadatas"],
            )
            return [
                DocumentChunk(id=str(chunk_id), text=str(text), metadata=dict(metadata or {}))
                for chunk_id, text, metadata in zip(
                    result.get("ids", []),
                    result.get("documents", []),
                    result.get("metadatas", []),
                )
            ]

        return [
            chunk
            for chunk in self._memory_chunks
            if str(chunk.metadata.get("filename", "")).lower() == filename.lower()
        ][:limit]

    def list_sources(self) -> list[str]:
        """Return indexed source filenames."""

        chunks = self.all_chunks(limit=max(self.count(), 1))
        return sorted(
            {
                str(chunk.metadata.get("filename"))
                for chunk in chunks
                if chunk.metadata.get("filename")
            }
        )

    def count(self) -> int:
        """Return the number of chunks currently indexed."""

        if self._collection is not None:
            return int(self._collection.count())
        return len(self._memory_chunks)


_STORE: VectorStore | None = None


def get_vector_store(settings: Settings | None = None) -> VectorStore:
    """Return a process-wide vector store instance."""

    global _STORE
    if _STORE is None:
        settings = settings or get_settings()
        _STORE = VectorStore(persist_dir=settings.vector_db_dir)
    return _STORE
