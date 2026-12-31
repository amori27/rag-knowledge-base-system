"""Embedding Module.

Local, dependency-free text embeddings based on feature hashing of word
unigrams and bigrams. Texts that share vocabulary get similar vectors, which
is enough for keyword-style semantic retrieval without an external API.
"""

import hashlib
import itertools
import math
import re

TOKEN_RE = re.compile(r"\w+")


class EmbeddingGenerator:
    """Generates L2-normalized hashed bag-of-words embeddings."""

    def __init__(self, model: str = "hashing", dim: int = 384):
        """Initialize the EmbeddingGenerator.

        Args:
            model: Name stored with the generator (informational).
            dim: Embedding dimension.
        """
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.model = model
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        tokens = TOKEN_RE.findall(text.lower())
        bigrams = [f"{a} {b}" for a, b in itertools.pairwise(tokens)]
        return tokens + bigrams

    def generate(self, text: str) -> list[float]:
        """Generate an embedding for a single text.

        Args:
            text: Input text.

        Returns:
            Embedding vector of length ``dim`` with unit L2 norm
            (all zeros for text without word characters).
        """
        vector = [0.0] * self.dim
        for feature in self._features(text):
            digest = hashlib.md5(feature.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:
            return vector
        return [v / norm for v in vector]

    def generate_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        return [self.generate(text) for text in texts]

    def get_embedding_dimension(self) -> int:
        """Return the embedding dimension."""
        return self.dim


def generate_random_embedding(dim: int = 1536) -> list[float]:
    """Generate a random embedding vector with values in [0, 1).

    Args:
        dim: Embedding dimension.

    Returns:
        Random embedding.
    """
    import random

    return [random.random() for _ in range(dim)]
