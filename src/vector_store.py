"""Vector Store Module.

This module provides vector storage and retrieval capabilities
using FAISS or a NumPy in-memory index.
"""

from typing import Any

import numpy as np


class VectorStore:
    """Handles vector storage and similarity search."""

    def __init__(self, embedding_dim: int = 1536, store_type: str = "faiss"):
        """Initialize the VectorStore.

        Args:
            embedding_dim: Dimension of embeddings.
            store_type: "faiss" or any other value for the NumPy in-memory index.
        """
        self.embedding_dim = embedding_dim
        self.store_type = store_type
        self.vectors: list[np.ndarray] = []
        self.metadata: list[dict[str, Any]] = []
        self._initialize_store()

    def _initialize_store(self) -> None:
        """Initialize the vector store backend."""
        if self.store_type == "faiss":
            import faiss

            self.index = faiss.IndexFlatL2(self.embedding_dim)
        else:
            self.index = None

    def add_vector(
        self, vector: np.ndarray, metadata: dict[str, Any] | None = None
    ) -> None:
        """Add a vector to the store.

        Args:
            vector: Embedding vector.
            metadata: Optional metadata.
        """
        if isinstance(vector, list):
            vector = np.array(vector, dtype=np.float32)

        if vector.shape[0] != self.embedding_dim:
            vector = vector.reshape(-1)

        if self.store_type == "faiss":
            self.index.add(vector.reshape(1, -1).astype(np.float32))

        self.vectors.append(vector)
        self.metadata.append(metadata or {})

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[dict[str, Any]]:
        """Search for similar vectors.

        Args:
            query_vector: Query embedding.
            k: Number of results.

        Returns:
            List of search results with scores and metadata.
        """
        if isinstance(query_vector, list):
            query_vector = np.array(query_vector, dtype=np.float32)

        query_vector = query_vector.reshape(1, -1).astype(np.float32)

        if self.store_type == "faiss":
            distances, indices = self.index.search(query_vector, k)
        elif not self.vectors:
            return []
        else:
            matrix = np.vstack(self.vectors).astype(np.float32)
            squared = ((matrix - query_vector) ** 2).sum(axis=1)
            order = np.argsort(squared)[:k]
            distances = [squared[order].tolist()]
            indices = [order.tolist()]

        results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if 0 <= idx < len(self.metadata):
                meta = self.metadata[idx]
                results.append(
                    {
                        "rank": i + 1,
                        "distance": float(dist),
                        "score": 1.0 / (1.0 + float(dist)),
                        "text": meta.get("text", ""),
                        "metadata": meta,
                    }
                )

        return results

    def save(self, path: str) -> None:
        """Save the vector store to disk.

        Args:
            path: Path to save to.
        """
        if self.store_type == "faiss":
            import faiss

            faiss.write_index(self.index, f"{path}.index")

    def load(self, path: str) -> None:
        """Load the vector store from disk.

        Args:
            path: Path to load from.
        """
        if self.store_type == "faiss":
            import faiss

            self.index = faiss.read_index(f"{path}.index")


def create_vector_store(
    embedding_dim: int = 1536, store_type: str = "faiss"
) -> VectorStore:
    """Factory function to create a vector store.

    Args:
        embedding_dim: Embedding dimension.
        store_type: Store type.

    Returns:
        VectorStore instance.
    """
    return VectorStore(embedding_dim=embedding_dim, store_type=store_type)
