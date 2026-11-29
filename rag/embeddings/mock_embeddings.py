"""mock_embeddings.py - Deterministic Offline Mock Embedding Model.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2)

Provides:
- MockEmbeddingModel: Deterministic, dependency-free embedding generator based on
  salted cryptographic hashing and seeded pseudo-random projection.
- Explicitly flagged as non-semantic (`is_semantic=False`), ideal for testing,
  offline regression verification, and fast local development.
"""

from typing import List, Dict, Any, Optional
import hashlib
import struct
import math
import numpy as np

from rag.embeddings.base import BaseEmbeddingModel, EmbeddingResult


class MockEmbeddingModel(BaseEmbeddingModel):
    """
    Deterministic mock embedding model.
    
    Generates reproducible unit-normalized vectors of arbitrary dimension from input text
    without requiring external model weights or internet access.
    
    NOTE: This model is non-semantic (`is_semantic=False`). It uses stable hash projections
    to ensure that:
    1. Identical text always yields identical vectors.
    2. Output vectors have the configured dimension.
    3. Output vectors are finite and unit-normalized (L2 norm = 1.0).
    4. Fast, isolated, zero-dependency testing is guaranteed.
    """

    def __init__(
        self,
        dimension: int = 128,
        model_name: str = "autoops-mock-embedding",
        normalize: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__(
            model_name=model_name,
            dimension=dimension,
            is_semantic=False,
        )
        self.normalize = normalize
        self.seed = seed

    @property
    def metadata(self) -> Dict[str, Any]:
        """Metadata describing the mock embedding model."""
        base = super().metadata
        base["provider"] = "mock"
        base["seed"] = self.seed
        base["normalize"] = self.normalize
        return base

    def embed_text(self, text: str) -> List[float]:
        """
        Generates a deterministic float vector from input text.
        """
        if not text:
            raw_text = "__empty_text__"
        else:
            raw_text = text

        # Use SHA-256 rounds to seed generation deterministically
        vec = []
        hasher = hashlib.sha256()
        hasher.update(str(self.seed).encode("utf-8"))
        hasher.update(b"::")
        hasher.update(raw_text.encode("utf-8"))
        current_hash = hasher.digest()

        round_idx = 0
        while len(vec) < self.dimension:
            # Consume 4-byte chunks as unsigned integers mapped to float [-1.0, 1.0]
            for byte_idx in range(0, len(current_hash) - 3, 4):
                if len(vec) >= self.dimension:
                    break
                val_int = struct.unpack(">I", current_hash[byte_idx:byte_idx+4])[0]
                # Map 32-bit uint to [-1.0, 1.0]
                val_float = (val_int / 2147483647.5) - 1.0
                vec.append(val_float)

            # Generate next hash round if more dimensions are needed
            round_idx += 1
            hasher = hashlib.sha256()
            hasher.update(current_hash)
            hasher.update(f":round:{round_idx}".encode("utf-8"))
            current_hash = hasher.digest()

        # Normalize if requested
        if self.normalize:
            norm = math.sqrt(sum(x * x for x in vec))
            if norm > 1e-12:
                vec = [x / norm for x in vec]
            else:
                vec[0] = 1.0

        self.validate_vector(vec)
        return vec

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generates deterministic embeddings for a batch of strings.
        """
        if not texts:
            return []
        return [self.embed_text(t) for t in texts]
