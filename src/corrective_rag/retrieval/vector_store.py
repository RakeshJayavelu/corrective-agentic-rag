"""Qdrant-backed vector store.

Client selection: `settings.qdrant_url` if set, else local files under `settings.qdrant_path`.
Tests pass `location=":memory:"`. Local path mode allows one process at a time.
"""

import uuid
from typing import Any

from corrective_rag.config import Settings
from corrective_rag.retrieval.embedder import Embedder
from corrective_rag.schemas import DocumentChunk

_BATCH = 256


class VectorStoreError(RuntimeError):
    """A vector store problem with a message meant to be shown to the user."""


class EmptyCollectionError(VectorStoreError):
    """Search was called before anything was ingested."""


class StoreLockedError(VectorStoreError):
    """The local Qdrant folder is in use by another client or process."""


def point_id(chunk_id: str) -> str:
    """Deterministic point id, so re-ingesting a chunk overwrites it instead of adding a copy."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class VectorStore:
    def __init__(
        self, settings: Settings, embedder: Embedder, *, location: str | None = None
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.collection = settings.collection
        self._client = self._open_client(settings, location)

    @staticmethod
    def _open_client(settings: Settings, location: str | None) -> Any:
        from qdrant_client import QdrantClient

        if location is not None:
            return QdrantClient(location=location)
        if settings.qdrant_url:
            return QdrantClient(url=settings.qdrant_url)
        try:
            return QdrantClient(path=settings.qdrant_path)
        except RuntimeError as error:
            if "already accessed" not in str(error):
                raise
            raise StoreLockedError(
                f"The Qdrant folder {settings.qdrant_path!r} is locked by another process. "
                "Local path mode allows one process at a time: stop the other process, or set "
                "CRAG_QDRANT_URL to use a Qdrant server."
            ) from error

    # --- collection management ---

    def _stored_dim(self) -> int | None:
        vectors = self._client.get_collection(self.collection).config.params.vectors
        return getattr(vectors, "size", None)

    def ensure_collection(self) -> None:
        """Create the collection with the embedder's dimension; rebuild it if the size differs."""
        from qdrant_client import models

        if self._client.collection_exists(self.collection):
            if self._stored_dim() == self.embedder.dim:
                return
            self._client.delete_collection(self.collection)
        self._client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(
                size=self.embedder.dim, distance=models.Distance.COSINE
            ),
        )

    def _all_point_ids(self) -> set[str]:
        ids: set[str] = set()
        offset = None
        while True:
            points, offset = self._client.scroll(
                self.collection,
                limit=_BATCH,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            ids.update(str(point.id) for point in points)
            if offset is None:
                return ids

    # --- public API ---

    def ingest(self, chunks: list[DocumentChunk]) -> int:
        """Upsert `chunks` and delete stored points whose chunks are not in `chunks`.

        Returns the number of chunks stored.
        """
        from qdrant_client import models

        if not chunks:
            raise VectorStoreError("No chunks to ingest: the corpus is empty.")
        ids = [point_id(chunk.chunk_id) for chunk in chunks]
        if len(set(ids)) != len(ids):
            seen: set[str] = set()
            repeated = sorted(
                {c.chunk_id for c in chunks if c.chunk_id in seen or seen.add(c.chunk_id)}
            )
            raise VectorStoreError(f"Duplicate chunk ids in ingest: {', '.join(repeated)}")

        self.ensure_collection()
        for start in range(0, len(chunks), _BATCH):
            batch = chunks[start : start + _BATCH]
            vectors = self.embedder.embed([chunk.text for chunk in batch])
            self._client.upsert(
                self.collection,
                points=[
                    models.PointStruct(
                        id=ids[start + index],
                        vector=vector,
                        payload={
                            "chunk_id": chunk.chunk_id,
                            "source": chunk.source,
                            "text": chunk.text,
                        },
                    )
                    for index, (chunk, vector) in enumerate(zip(batch, vectors, strict=True))
                ],
                wait=True,
            )

        stale = sorted(self._all_point_ids() - set(ids))
        for start in range(0, len(stale), _BATCH):
            self._client.delete(
                self.collection,
                points_selector=models.PointIdsList(points=stale[start : start + _BATCH]),
                wait=True,
            )
        return len(chunks)

    def count(self) -> int:
        if not self._client.collection_exists(self.collection):
            return 0
        return self._client.count(self.collection, exact=True).count

    def search(self, query: str, top_k: int) -> list[DocumentChunk]:
        """The `top_k` most similar chunks, best first, with the similarity as `score`."""
        if self.count() == 0:
            raise EmptyCollectionError(
                f"The collection {self.collection!r} is empty or missing. "
                "Run `crag ingest` before searching."
            )
        stored_dim = self._stored_dim()
        if stored_dim != self.embedder.dim:
            raise VectorStoreError(
                f"The collection {self.collection!r} holds {stored_dim}-dimension vectors but the "
                f"current embedder produces {self.embedder.dim}. Run `crag ingest` again."
            )
        response = self._client.query_points(
            self.collection,
            query=self.embedder.embed([query])[0],
            limit=top_k,
            with_payload=True,
        )
        return [
            DocumentChunk(
                chunk_id=point.payload["chunk_id"],
                source=point.payload["source"],
                text=point.payload["text"],
                score=float(point.score),
            )
            for point in response.points
        ]

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "VectorStore":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
