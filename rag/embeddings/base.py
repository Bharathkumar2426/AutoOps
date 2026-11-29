"""base.py - Base Embedding Model Interface.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2)

Provides:
- BaseEmbeddingModel: Abstract base class for embedding models with batch & single
  text embedding generation, dimension enforcement, and vector validation.
- EmbeddingResult: Container for single embedding outputs with metadata.
- EmbeddingError, EmbeddingDimensionMismatchError, InvalidEmbeddingVectorError:
  Domain exceptions.
"""

from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math


class EmbeddingError(Exception):
    """Base exception for embedding generation failures."""
    pass


class EmbeddingDimensionMismatchError(EmbeddingError, ValueError):
    """Raised when an embedding vector dimension does not match expected dimension."""
    pass


class InvalidEmbeddingVectorError(EmbeddingError, ValueError):
    """Raised when an embedding vector contains non-finite values (NaN, Inf)."""
    pass


@dataclass
class EmbeddingResult:
    """Result of embedding generation for a piece of text."""
    text: str
    vector: List[float]
    model_name: str
    dimension: int
    is_semantic: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseEmbeddingModel(ABC):
    """
    Abstract base interface for embedding providers.
    
    All embedding implementations must:
    1. Define model_name, dimension, and is_semantic flag.
    2. Provide embed_text (single) and embed_batch (batch) methods.
    3. Validate that generated vectors match the declared dimension and contain finite floats.
    """

    def __init__(
        self,
        model_name: str,
        dimension: int,
        is_semantic: bool = False,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError(f"dimension must be a positive integer, got: {dimension}")

        self._model_name = model_name.strip()
        self._dimension = dimension
        self._is_semantic = is_semantic

    @property
    def model_name(self) -> str:
        """Name or identifier of the embedding model."""
        return self._model_name

    @property
    def dimension(self) -> int:
        """Expected output dimension of generated vector embeddings."""
        return self._dimension

    @property
    def is_semantic(self) -> bool:
        """
        Flag indicating if the model produces genuine semantic representations
        (e.g., pretrained neural encoders) vs deterministic lexical/hash representations.
        """
        return self._is_semantic

    @property
    def metadata(self) -> Dict[str, Any]:
        """Metadata describing the embedding model."""
        return {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "is_semantic": self.is_semantic,
        }

    def validate_vector(self, vector: List[float]) -> bool:
        """
        Validates that a generated vector matches the declared dimension
        and contains exclusively finite real numbers.
        
        Raises:
            EmbeddingDimensionMismatchError: If len(vector) != self.dimension.
            InvalidEmbeddingVectorError: If any value is NaN or infinite.
        """
        if not isinstance(vector, (list, tuple)):
            raise InvalidEmbeddingVectorError(
                f"Embedding vector must be a list/tuple of floats, got: {type(vector).__name__}"
            )
        if len(vector) != self.dimension:
            raise EmbeddingDimensionMismatchError(
                f"Vector dimension mismatch: expected {self.dimension}, got {len(vector)}"
            )

        for idx, val in enumerate(vector):
            if not isinstance(val, (int, float)) or math.isnan(val) or math.isinf(val):
                raise InvalidEmbeddingVectorError(
                    f"Vector contains non-finite or non-float value at index {idx}: {val}"
                )
        return True

    @abstractmethod
    def embed_text(self, text: str) -> List[float]:
        """
        Generates an embedding vector for a single string.
        """
        pass

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generates embedding vectors for a list of strings.
        Default implementation iterates over embed_text, but subclasses can override
        with batched vectorized implementations.
        """
        if not texts:
            return []
        vectors: List[List[float]] = []
        for text in texts:
            v = self.embed_text(text)
            self.validate_vector(v)
            vectors.append(v)
        return vectors
