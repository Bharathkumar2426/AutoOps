"""factory.py - Embedding Model Factory and Resolution.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2 & 7.5)

Provides:
- resolve_embedding_model: Deterministic resolver for embedding models supporting:
  * Genuine semantic neural models (SentenceTransformers, e.g. all-MiniLM-L6-v2).
  * Fast offline mock models (MockEmbeddingModel).
  * Safe environment variable and index-header auto-detection.
"""

from typing import Optional, Dict, Any
import os

from rag.embeddings.base import BaseEmbeddingModel
from rag.embeddings.mock_embeddings import MockEmbeddingModel
from rag.embeddings.local_embeddings import SentenceTransformerEmbeddingModel
from rag.vector_store.memory_store import InMemoryVectorStore


SEMANTIC_PROVIDERS = {"sentence-transformers", "sentence_transformers", "sentencetransformers", "semantic", "neural"}
MOCK_PROVIDERS = {"mock", "lexical", "mock-offline", "deterministic"}


def resolve_embedding_model(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    dimension: Optional[int] = None,
    device: Optional[str] = None,
    normalize: bool = True,
    seed: int = 42,
    index_path: Optional[str] = None,
    model_instance: Optional[Any] = None,
) -> BaseEmbeddingModel:
    """
    Resolves and instantiates the appropriate embedding model based on caller constraints,
    environment variables, or persisted index metadata.

    Resolution Hierarchy:
    1. Explicit caller arguments (`provider="sentence-transformers"` or `provider="mock"`).
    2. Environment variable: `AUTOOPS_EMBEDDING_PROVIDER` (and `AUTOOPS_EMBEDDING_MODEL`).
    3. Persisted index file inspection (if index_path exists, aligns with its dimension/model).
    4. Default fallback: MockEmbeddingModel (safe offline execution).
    """
    target_prov = (provider or "").strip().lower() if provider else None
    if target_prov == "auto":
        target_prov = None

    # 1. Environment variable fallback if not explicitly passed
    if not target_prov:
        env_prov = os.environ.get("AUTOOPS_EMBEDDING_PROVIDER")
        if env_prov and env_prov.strip().lower() != "auto":
            target_prov = env_prov.strip().lower()

    # 2. Persisted index inspection if target_prov still not determined
    if not target_prov and index_path and os.path.exists(index_path):
        header = InMemoryVectorStore.inspect_index_file(index_path)
        if header:
            saved_dim = header.get("dimension")
            saved_model = header.get("embedding_model")
            is_sem = header.get("is_semantic")
            if is_sem or saved_dim == 384 or (saved_model and "minilm" in saved_model.lower()):
                target_prov = "sentence-transformers"
                if not model_name and saved_model:
                    model_name = saved_model
                if not dimension and saved_dim:
                    dimension = saved_dim
            elif saved_dim:
                target_prov = "mock"
                if not dimension:
                    dimension = saved_dim

    # 3. Default fallback to mock for safe offline operation
    if not target_prov:
        target_prov = "mock"

    # Instantiate selected provider
    if target_prov in SEMANTIC_PROVIDERS:
        final_model = (
            model_name
            or os.environ.get("AUTOOPS_EMBEDDING_MODEL")
            or "all-MiniLM-L6-v2"
        )
        final_dim = dimension or 384
        final_device = device or os.environ.get("AUTOOPS_EMBEDDING_DEVICE")
        return SentenceTransformerEmbeddingModel(
            model_name=final_model,
            dimension=final_dim,
            device=final_device,
            normalize_embeddings=normalize,
            model=model_instance,
        )
    else:
        final_model = model_name or "autoops-mock-embedding"
        final_dim = dimension or 64
        return MockEmbeddingModel(
            dimension=final_dim,
            model_name=final_model,
            normalize=normalize,
            seed=seed,
        )
