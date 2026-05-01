"""Small deterministic embedding function for the local PoC vector store."""

from __future__ import annotations

import hashlib
import math
import re


class HashEmbeddingFunction:
    """A lightweight local embedding function compatible with ChromaDB.

    This is intentionally simple for a PoC. It gives deterministic retrieval without
    external embedding APIs or model downloads. For production, replace it with a
    financial-domain embedding model or a hosted embedding service.
    """

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    @staticmethod
    def name() -> str:
        """Return a Chroma-compatible embedding function name."""

        return "hash-embedding"

    def is_legacy(self) -> bool:
        """Return whether this embedding function uses Chroma's legacy interface."""

        return False

    def default_space(self) -> str:
        """Return the preferred Chroma distance space."""

        return "cosine"

    def supported_spaces(self) -> list[str]:
        """Return Chroma distance spaces supported by this embedding function."""

        return ["cosine"]

    def get_config(self) -> dict[str, int]:
        """Return a serializable Chroma embedding configuration."""

        return {"dimensions": self.dimensions}

    @classmethod
    def build_from_config(cls, config: dict[str, int]) -> "HashEmbeddingFunction":
        """Recreate the embedding function from Chroma config."""

        return cls(dimensions=int(config.get("dimensions", 384)))

    def __call__(self, input: list[str]) -> list[list[float]]:  # noqa: A002 - Chroma API name
        """Embed a list of texts."""

        return self.embed_documents(input)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents for ChromaDB and in-memory retrieval."""

        return [self.embed_text(text) for text in texts]

    def embed_query(self, input: str | list[str]) -> list[float] | list[list[float]]:  # noqa: A002
        """Embed query text for ChromaDB versions that call embed_query."""

        if isinstance(input, list):
            return self.embed_documents(input)
        return self.embed_text(input)

    def embed_text(self, text: str) -> list[float]:
        """Convert text into a normalized hashing-vector representation."""

        vector = [0.0] * self.dimensions
        tokens = re.findall(r"[A-Za-z0-9_.$%/-]+", text.lower())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Compute cosine similarity for normalized or unnormalized vectors."""

    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)
