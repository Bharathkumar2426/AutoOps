"""base.py - Base Vector Storage Interface and Data Models.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2)

Provides:
- VectorRecord: Standard container for a stored vector embedding, chunk text, and metadata.
- BaseVectorStore: Abstract interface defining vector record management, dimension validation,
  and storage lifecycle methods.
- VectorStoreError, VectorDimensionMismatchError, InvalidVectorError, DuplicateRecordError,
  RecordNotFoundError: Domain exceptions.
"""

from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import time
import math


class VectorStoreError(Exception):
    """Base exception for vector storage errors."""
    pass


class VectorDimensionMismatchError(VectorStoreError, ValueError):
    """Raised when an ingested vector dimension does not match store dimension."""
    pass


class InvalidVectorError(VectorStoreError, ValueError):
    """Raised when an ingested vector contains non-finite values (NaN, Inf)."""
    pass


class DuplicateRecordError(VectorStoreError, ValueError):
    """Raised when attempting to add a record with an existing chunk_id when policy is 'error'."""
    pass


class RecordNotFoundError(VectorStoreError, KeyError):
    """Raised when a requested chunk record is not found in the vector store."""
    pass


@dataclass
class VectorRecord:
    """
    Individual vector record stored within a vector store.
    """
    chunk_id: str
    document_id: str
    vector: List[float]
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes record to dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "vector": list(self.vector),
            "text": self.text,
            "metadata": self.metadata.copy(),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VectorRecord":
        """Reconstructs record from dictionary."""
        return cls(
            chunk_id=data["chunk_id"],
            document_id=data["document_id"],
            vector=[float(x) for x in data["vector"]],
            text=data["text"],
            metadata=data.get("metadata", {}).copy(),
            created_at=data.get("created_at", time.time()),
        )


class BaseVectorStore(ABC):
    """
    Abstract base interface for vector storage backends.
    """

    def __init__(self, dimension: int) -> None:
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError(f"dimension must be a positive integer, got: {dimension}")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        """Expected dimensionality of stored vectors."""
        return self._dimension

    def validate_vector(self, vector: List[float]) -> bool:
        """
        Validates that a vector matches the store dimension and is finite.
        
        Raises:
            VectorDimensionMismatchError: If len(vector) != self.dimension.
            InvalidVectorError: If vector is not a list of floats or contains NaN/Inf.
        """
        if not isinstance(vector, (list, tuple)):
            raise InvalidVectorError(
                f"Vector must be a list/tuple of floats, got: {type(vector).__name__}"
            )
        if len(vector) != self.dimension:
            raise VectorDimensionMismatchError(
                f"Vector dimension mismatch: store expects {self.dimension}, got {len(vector)}"
            )
        for idx, val in enumerate(vector):
            if not isinstance(val, (int, float)) or math.isnan(val) or math.isinf(val):
                raise InvalidVectorError(
                    f"Vector contains non-finite or invalid number at index {idx}: {val}"
                )
        return True

    @abstractmethod
    def add(self, record: VectorRecord) -> None:
        """Adds a single VectorRecord to the store."""
        pass

    @abstractmethod
    def add_batch(self, records: List[VectorRecord]) -> int:
        """Adds multiple VectorRecords to the store. Returns count of added records."""
        pass

    @abstractmethod
    def get(self, chunk_id: str) -> Optional[VectorRecord]:
        """Retrieves a VectorRecord by its chunk_id, or None if not present."""
        pass

    @abstractmethod
    def get_by_document(self, document_id: str) -> List[VectorRecord]:
        """Retrieves all VectorRecords belonging to a given document_id."""
        pass

    @abstractmethod
    def list_records(self) -> List[VectorRecord]:
        """Returns all records currently stored."""
        pass

    @abstractmethod
    def count(self) -> int:
        """Returns the total number of records stored."""
        pass

    @abstractmethod
    def contains(self, chunk_id: str) -> bool:
        """Returns True if chunk_id exists in the store."""
        pass

    @abstractmethod
    def delete_chunk(self, chunk_id: str) -> bool:
        """Deletes a record by chunk_id. Returns True if found and deleted, False otherwise."""
        pass

    @abstractmethod
    def delete_document(self, document_id: str) -> int:
        """Deletes all records belonging to a document_id. Returns count of deleted records."""
        pass

    @abstractmethod
    def update(self, record: VectorRecord) -> bool:
        """Updates an existing record. Raises RecordNotFoundError if not found."""
        pass

    @abstractmethod
    def clear(self) -> None:
        """Clears all records from the store."""
        pass
