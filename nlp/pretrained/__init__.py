"""nlp/pretrained - BERT & Pretrained Language Model Foundations.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.7)

This package implements BERT fundamentals, tokenizer management, model wrappers,
and fine-tuning pipelines:
- BERTEmbeddings, simulate_mlm_masking, format_sentence_pair_for_nsp, PolysemyContextualDemo
- OfflineBERTTokenizer, PretrainedTokenizerWrapper
- is_transformers_available, TransformersNotAvailableError, PretrainedModelNotFoundError
- BERTModelWrapper, EducationalBERTClassifier
- LogClassifier
- run_finetuning_experiment, calculate_classification_metrics
- generate_cross_model_comparison
"""

from .bert_fundamentals import (
    BERTEmbeddings,
    simulate_mlm_masking,
    format_sentence_pair_for_nsp,
    PolysemyContextualDemo,
    CLS_TOKEN,
    SEP_TOKEN,
    MASK_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
    SPECIAL_TOKENS,
)
from .tokenizer import (
    OfflineBERTTokenizer,
    PretrainedTokenizerWrapper,
    is_transformers_available,
    TransformersNotAvailableError,
    PretrainedModelNotFoundError,
)
from .model_wrapper import (
    BERTModelWrapper,
    EducationalBERTClassifier,
)
from .log_classifier import (
    LogClassifier,
    CATEGORIES,
    CATEGORY_TO_ID,
    ID_TO_CATEGORY,
)
from .fine_tuning import (
    run_finetuning_experiment,
    calculate_classification_metrics,
)
from .model_comparison import (
    generate_cross_model_comparison,
)

__all__ = [
    "BERTEmbeddings",
    "simulate_mlm_masking",
    "format_sentence_pair_for_nsp",
    "PolysemyContextualDemo",
    "CLS_TOKEN",
    "SEP_TOKEN",
    "MASK_TOKEN",
    "PAD_TOKEN",
    "UNK_TOKEN",
    "SPECIAL_TOKENS",
    "OfflineBERTTokenizer",
    "PretrainedTokenizerWrapper",
    "is_transformers_available",
    "TransformersNotAvailableError",
    "PretrainedModelNotFoundError",
    "BERTModelWrapper",
    "EducationalBERTClassifier",
    "LogClassifier",
    "CATEGORIES",
    "CATEGORY_TO_ID",
    "ID_TO_CATEGORY",
    "run_finetuning_experiment",
    "calculate_classification_metrics",
    "generate_cross_model_comparison",
]
