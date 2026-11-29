"""memory_store.py - In-Memory Vector Store with Persistence.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2)

Provides:
- InMemoryVectorStore: High-performance, dictionary-backed vector storage with document indexing,
  configurable duplicate policies, validation, and JSON file persistence.
"""

from typing import List, Dict, Any, Optional, Set
import json
import os
import tempfile

from rag.vector_store.base import (
    BaseVectorStore,
    VectorRecord,
    VectorStoreError,
    VectorDimensionMismatchError,
    InvalidVectorError,
    DuplicateRecordError,
    RecordNotFoundError,
)


class InMemoryVectorStore(BaseVectorStore):
    """
    In-memory vector store implementation.
    
    Supports:
    - O(1) chunk lookup and deletion.
    - O(1) document-level lookup and deletion via document inverted index.
    - Configurable duplicate policies: 'overwrite', 'error', 'skip'.
    - Local JSON file persistence (save / load).
    """

    def __init__(
        self,
        dimension: int = 128,
        on_duplicate: str = "overwrite",
        persist_path: Optional[str] = None,
    ) -> None:
        super().__init__(dimension=dimension)
        if on_duplicate not in ("overwrite", "error", "skip"):
            raise ValueError(
                f"on_duplicate must be one of 'overwrite', 'error', 'skip', got: {on_duplicate}"
            )
        self.on_duplicate = on_duplicate
        self.persist_path = persist_path
        self.embedding_model_name: Optional[str] = None
        self.is_semantic: bool = False

        self._records: Dict[str, VectorRecord] = {}
        self._doc_to_chunks: Dict[str, Set[str]] = {}

        if self.persist_path and os.path.exists(self.persist_path):
            self.load(self.persist_path)

    def add(self, record: VectorRecord) -> None:
        """Adds a single vector record."""
        self.validate_vector(record.vector)

        if record.chunk_id in self._records:
            if self.on_duplicate == "error":
                raise DuplicateRecordError(
                    f"Vector record with chunk_id '{record.chunk_id}' already exists."
                )
            elif self.on_duplicate == "skip":
                return
            # overwrite: remove old doc link if document_id changed
            old_record = self._records[record.chunk_id]
            if old_record.document_id != record.document_id:
                if old_record.document_id in self._doc_to_chunks:
                    self._doc_to_chunks[old_record.document_id].discard(record.chunk_id)

        self._records[record.chunk_id] = record
        if record.document_id not in self._doc_to_chunks:
            self._doc_to_chunks[record.document_id] = set()
        self._doc_to_chunks[record.document_id].add(record.chunk_id)

    def add_batch(self, records: List[VectorRecord]) -> int:
        """Adds a batch of vector records. Returns count of records inserted/overwritten."""
        added_count = 0
        for rec in records:
            if self.on_duplicate == "skip" and rec.chunk_id in self._records:
                continue
            self.add(rec)
            added_count += 1
        return added_count

    def get(self, chunk_id: str) -> Optional[VectorRecord]:
        """Retrieves record by chunk_id."""
        return self._records.get(chunk_id)

    def get_by_document(self, document_id: str) -> List[VectorRecord]:
        """Retrieves all records belonging to a document_id."""
        chunk_ids = self._doc_to_chunks.get(document_id, set())
        return [self._records[cid] for cid in chunk_ids if cid in self._records]

    def list_records(self) -> List[VectorRecord]:
        """Returns all records."""
        return list(self._records.values())

    def count(self) -> int:
        """Returns total record count."""
        return len(self._records)

    def contains(self, chunk_id: str) -> bool:
        """Returns True if chunk_id is present."""
        return chunk_id in self._records

    def delete_chunk(self, chunk_id: str) -> bool:
        """Deletes a chunk record."""
        if chunk_id not in self._records:
            return False

        record = self._records.pop(chunk_id)
        if record.document_id in self._doc_to_chunks:
            self._doc_to_chunks[record.document_id].discard(chunk_id)
            if not self._doc_to_chunks[record.document_id]:
                del self._doc_to_chunks[record.document_id]
        return True

    def delete_document(self, document_id: str) -> int:
        """Deletes all chunks belonging to document_id."""
        chunk_ids = self._doc_to_chunks.pop(document_id, set())
        count = 0
        for cid in chunk_ids:
            if cid in self._records:
                del self._records[cid]
                count += 1
        return count

    def update(self, record: VectorRecord) -> bool:
        """Updates an existing record. Raises RecordNotFoundError if not found."""
        if record.chunk_id not in self._records:
            raise RecordNotFoundError(f"Record with chunk_id '{record.chunk_id}' not found.")
        self.validate_vector(record.vector)
        self.add(record)
        return True

    def clear(self) -> None:
        """Clears all records."""
        self._records.clear()
        self._doc_to_chunks.clear()

    def persist(self, filepath: Optional[str] = None) -> str:
        """
        Serializes store records to a JSON file atomically.
        """
        target_path = filepath or self.persist_path
        if not target_path:
            raise VectorStoreError("No persist path specified for vector store persistence.")

        target_dir = os.path.dirname(os.path.abspath(target_path))
        if target_dir:
            os.makedirs(target_dir, exist_ok=True)

        payload = {
            "version": "1.0",
            "dimension": self.dimension,
            "embedding_model": self.embedding_model_name,
            "is_semantic": self.is_semantic,
            "record_count": len(self._records),
            "records": [r.to_dict() for r in self._records.values()],
        }

        # Write to temporary file first, then atomic rename
        temp_file = target_path + ".tmp"
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        if os.path.exists(target_path):
            os.remove(target_path)
        os.rename(temp_file, target_path)

        self.persist_path = target_path
        return target_path

    def load(self, filepath: str) -> int:
        """
        Loads records from a JSON file.
        Returns count of loaded records.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Persistence file not found: {filepath}")

        with open(filepath, "r", encoding="utf-8") as f:
            payload = json.load(f)

        saved_dim = payload.get("dimension")
        if saved_dim != self.dimension:
            saved_model = payload.get("embedding_model") or "unknown"
            raise VectorDimensionMismatchError(
                f"Persisted vector dimension {saved_dim} (model: '{saved_model}') does not match "
                f"store dimension {self.dimension}. The index was created with a different embedding "
                f"dimension and cannot be reused. Rebuild the index with matching embedding configuration."
            )

        self.embedding_model_name = payload.get("embedding_model")
        self.is_semantic = payload.get("is_semantic", False)

        self.clear()
        raw_records = payload.get("records", [])
        for r_dict in raw_records:
            rec = VectorRecord.from_dict(r_dict)
            self.add(rec)

        self.persist_path = filepath
        return len(self._records)

    @staticmethod
    def inspect_index_file(filepath: str) -> Optional[Dict[str, Any]]:
        """
        Inspects a persisted index JSON file and returns its header metadata
        (version, dimension, record_count, embedding_model, is_semantic)
        without necessarily loading all records into memory.
        """
        if not os.path.exists(filepath):
            return None

        # Attempt fast partial header parse
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                lines = []
                for _ in range(30):
                    line = f.readline()
                    if not line:
                        break
                    lines.append(line)
                    if '"records"' in line:
                        break
            header_text = "".join(lines).rstrip().rstrip(",") + "}"
            parsed = json.loads(header_text)
            return {
                "version": parsed.get("version", "1.0"),
                "dimension": parsed.get("dimension"),
                "record_count": parsed.get("record_count", 0),
                "embedding_model": parsed.get("embedding_model"),
                "is_semantic": parsed.get("is_semantic", False),
            }
        except Exception:
            # Full parse fallback
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return {
                        "version": data.get("version", "1.0"),
                        "dimension": data.get("dimension"),
                        "record_count": data.get("record_count", len(data.get("records", []))),
                        "embedding_model": data.get("embedding_model"),
                        "is_semantic": data.get("is_semantic", False),
                    }
            except Exception:
                return None
