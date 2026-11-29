"""local_embeddings.py - Local Semantic Embedding Model Adapter.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2)

Provides:
- SentenceTransformerEmbeddingModel: Adapter for local neural sentence-transformer models.
- Gracefully handles missing sentence-transformers package by raising OptionalDependencyError.
- Explicitly flagged as semantic (`is_semantic=True`).
"""

from typing import List, Dict, Any, Optional
import math

from rag.loaders.base import OptionalDependencyError
from rag.embeddings.base import BaseEmbeddingModel, EmbeddingError


class SentenceTransformerEmbeddingModel(BaseEmbeddingModel):
    """
    Local semantic embedding model adapter backed by sentence-transformers.
    
    NOTE: Requires `sentence-transformers` package. If not installed, instantiating
    or running embeddings raises an `OptionalDependencyError`.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        dimension: int = 384,
        device: Optional[str] = None,
        normalize_embeddings: bool = True,
        model: Optional[Any] = None,
    ) -> None:
        super().__init__(
            model_name=model_name,
            dimension=dimension,
            is_semantic=True,
        )
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self._model = model

    @property
    def metadata(self) -> Dict[str, Any]:
        """Metadata describing the sentence-transformer model."""
        base = super().metadata
        base["provider"] = "sentence-transformers"
        base["device"] = self.device or "default"
        base["normalize_embeddings"] = self.normalize_embeddings
        return base

    def _ensure_model_loaded(self) -> Any:
        """Dynamically imports and initializes sentence_transformers.SentenceTransformer."""
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as e:
            raise OptionalDependencyError(
                f"The 'sentence-transformers' library is required to use "
                f"SentenceTransformerEmbeddingModel ('{self.model_name}').",
                package_name="sentence-transformers",
                install_cmd="pip install sentence-transformers",
            ) from e

        try:
            self._model = SentenceTransformer(self.model_name, device=self.device)
            if hasattr(self._model, "get_sentence_embedding_dimension"):
                actual_dim = self._model.get_sentence_embedding_dimension()
                if actual_dim and actual_dim != self._dimension:
                    self._dimension = actual_dim
            return self._model
        except Exception as e:
            raise EmbeddingError(
                f"Failed to load sentence-transformer model '{self.model_name}': {e}"
            ) from e

    def embed_text(self, text: str) -> List[float]:
        """Generates embedding for a single string using sentence-transformers."""
        model = self._ensure_model_loaded()
        try:
            embedding = model.encode(
                text,
                normalize_embeddings=self.normalize_embeddings,
            )
            raw = embedding.tolist() if hasattr(embedding, "tolist") else embedding
            vec = [float(x) for x in raw]
            self.validate_vector(vec)
            return vec
        except Exception as e:
            if not isinstance(e, EmbeddingError):
                raise EmbeddingError(f"Embedding generation failed: {e}") from e
            raise

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generates batch embeddings using sentence-transformers."""
        if not texts:
            return []
        model = self._ensure_model_loaded()
        try:
            embeddings = model.encode(
                texts,
                normalize_embeddings=self.normalize_embeddings,
                batch_size=len(texts),
            )
            raw_batch = embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings
            vectors: List[List[float]] = []
            for row in raw_batch:
                vec = [float(x) for x in row]
                self.validate_vector(vec)
                vectors.append(vec)
            return vectors
        except Exception as e:
            if not isinstance(e, EmbeddingError):
                raise EmbeddingError(f"Batch embedding generation failed: {e}") from e
            raise
