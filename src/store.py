from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

from .chunking import compute_similarity
from .embeddings import _mock_embed
from .models import Document

DEFAULT_CHROMA_PATH = ".chroma"
CHROMA_PATH_ENV = "CHROMA_DB_PATH"


class EmbeddingStore:
    """
    A vector store for text chunks.

    Uses a persistent ChromaDB collection when available; falls back to an
    in-memory store otherwise. The embedding_fn parameter allows injection of
    mock embeddings for tests.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_fn: Callable[[str], list[float]] | None = None,
        persist_directory: str | Path | None = None,
        persist: bool = True,
    ) -> None:
        self._embedding_fn = embedding_fn or _mock_embed
        self._collection_name = collection_name
        self._use_chroma = False
        self._store: list[dict[str, Any]] = []
        self._collection = None
        self._next_index = 0
        self._persist = persist

        persist_path = Path(
            persist_directory
            or os.getenv(CHROMA_PATH_ENV)
            or DEFAULT_CHROMA_PATH
        ).resolve()
        self._persist_directory = persist_path

        try:
            import chromadb

            if persist:
                persist_path.mkdir(parents=True, exist_ok=True)
                client = chromadb.PersistentClient(path=str(persist_path))
                self._collection = client.get_or_create_collection(self._collection_name)
            else:
                client = chromadb.EphemeralClient()
                try:
                    client.delete_collection(self._collection_name)
                except Exception:
                    pass
                self._collection = client.create_collection(self._collection_name)
            self._use_chroma = True
            self._next_index = int(self._collection.count())
        except Exception:
            self._use_chroma = False
            self._collection = None

    def _make_record(self, doc: Document) -> dict[str, Any]:
        embedding = self._embedding_fn(doc.content)
        metadata = dict(doc.metadata or {})
        metadata.setdefault("doc_id", doc.id)
        chunk_index = self._next_index
        chunk_id = f"{doc.id}__{chunk_index}"
        record = {
            "id": doc.id,
            "chunk_id": chunk_id,
            "content": doc.content,
            "metadata": metadata,
            "embedding": embedding,
        }
        self._next_index += 1
        return record

    def existing_ids(self, ids: list[str]) -> set[str]:
        """
        Return the subset of ``ids`` that already have at least one chunk in
        the store.

        ``ids`` are matched against ``metadata["doc_id"]`` so callers can ask
        "have I already ingested this logical document?" and use the answer to
        drive incremental ingestion.
        """
        if not ids:
            return set()

        unique_ids = list(set(ids))

        if self._use_chroma and self._collection is not None:
            present: set[str] = set()
            for doc_id in unique_ids:
                result = self._collection.get(where={"doc_id": doc_id}, limit=1)
                if result.get("ids"):
                    present.add(doc_id)
            return present

        present_in_memory = {record["metadata"].get("doc_id") for record in self._store}
        return {identifier for identifier in unique_ids if identifier in present_in_memory}

    def _search_records(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        query_embedding = self._embedding_fn(query)
        scored = []
        for record in records:
            score = compute_similarity(query_embedding, record["embedding"])
            scored.append(
                {
                    "id": record["id"],
                    "content": record["content"],
                    "metadata": record["metadata"],
                    "score": score,
                }
            )
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:top_k]

    def _chroma_query(
        self,
        query: str,
        top_k: int,
        metadata_filter: dict | None = None,
    ) -> list[dict[str, Any]]:
        query_embedding = self._embedding_fn(query)
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
        }
        if metadata_filter:
            kwargs["where"] = dict(metadata_filter)

        result = self._collection.query(**kwargs)

        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        hits: list[dict[str, Any]] = []
        for chunk_id, content, metadata, distance in zip(ids, documents, metadatas, distances):
            metadata = dict(metadata or {})
            doc_id = metadata.get("doc_id", chunk_id)
            # Chroma returns squared-L2 / L2 distance by default; convert to a
            # similarity in [~-1, 1] range so downstream code that expects a
            # "higher is better" score keeps working.
            score = 1.0 - float(distance)
            hits.append(
                {
                    "id": doc_id,
                    "content": content,
                    "metadata": metadata,
                    "score": score,
                }
            )
        return hits

    def add_documents(self, docs: list[Document]) -> None:
        """
        Embed each document's content and store it.

        When ChromaDB is available, documents are written to the collection and
        become the source of truth for subsequent reads. Otherwise they are
        appended to the in-memory store.
        """
        if not docs:
            return

        records = [self._make_record(doc) for doc in docs]

        if self._use_chroma and self._collection is not None:
            self._collection.add(
                ids=[record["chunk_id"] for record in records],
                documents=[record["content"] for record in records],
                embeddings=[record["embedding"] for record in records],
                metadatas=[record["metadata"] for record in records],
            )
            return

        self._store.extend(records)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Find the top_k most similar documents to query.
        """
        if self._use_chroma and self._collection is not None:
            return self._chroma_query(query, top_k)
        return self._search_records(query, self._store, top_k)

    def get_collection_size(self) -> int:
        """Return the total number of stored chunks."""
        if self._use_chroma and self._collection is not None:
            return int(self._collection.count())
        return len(self._store)

    def search_with_filter(self, query: str, top_k: int = 3, metadata_filter: dict = None) -> list[dict]:
        """
        Search with optional metadata pre-filtering.

        First filter stored chunks by metadata_filter, then run similarity search.
        """
        if self._use_chroma and self._collection is not None:
            return self._chroma_query(query, top_k, metadata_filter)

        if not metadata_filter:
            filtered = self._store
        else:
            filtered = [
                record
                for record in self._store
                if all(record["metadata"].get(key) == value for key, value in metadata_filter.items())
            ]
        return self._search_records(query, filtered, top_k)

    def delete_document(self, doc_id: str) -> bool:
        """
        Remove all chunks belonging to a document.

        Returns True if any chunks were removed, False otherwise.
        """
        if self._use_chroma and self._collection is not None:
            before = int(self._collection.count())
            self._collection.delete(where={"doc_id": doc_id})
            after = int(self._collection.count())
            return after < before

        original_size = len(self._store)
        self._store = [record for record in self._store if record["metadata"].get("doc_id") != doc_id]
        return len(self._store) < original_size
