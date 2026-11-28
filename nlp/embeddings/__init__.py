"""AutoOps AI - Word Embeddings Module (Subphase 5.3).

Exports:
- One-Hot: one_hot_encode, batch_one_hot_encode, compute_orthogonality, demonstrate_one_hot_limitations
- Word2Vec: CBOWModel, SkipGramModel, create_cbow_dataset, create_skipgram_dataset, sample_negative_indices
- GloVe: build_cooccurrence_matrix, glove_weighting_function, GloVeModel, extract_glove_dataset
- Evaluation: compute_cosine_similarity, EmbeddingEvaluator
- Visualization: project_embeddings_pca, plot_embedding_space
"""

from .one_hot import (
    one_hot_encode,
    batch_one_hot_encode,
    compute_orthogonality,
    demonstrate_one_hot_limitations
)
from .word2vec import (
    CBOWModel,
    SkipGramModel,
    create_cbow_dataset,
    create_skipgram_dataset,
    sample_negative_indices
)
from .glove_fundamentals import (
    build_cooccurrence_matrix,
    glove_weighting_function,
    GloVeModel,
    extract_glove_dataset
)
from .embedding_evaluator import (
    compute_cosine_similarity,
    EmbeddingEvaluator
)
from .visualize_embeddings import (
    project_embeddings_pca,
    plot_embedding_space
)

__all__ = [
    "one_hot_encode",
    "batch_one_hot_encode",
    "compute_orthogonality",
    "demonstrate_one_hot_limitations",
    "CBOWModel",
    "SkipGramModel",
    "create_cbow_dataset",
    "create_skipgram_dataset",
    "sample_negative_indices",
    "build_cooccurrence_matrix",
    "glove_weighting_function",
    "GloVeModel",
    "extract_glove_dataset",
    "compute_cosine_similarity",
    "EmbeddingEvaluator",
    "project_embeddings_pca",
    "plot_embedding_space"
]
