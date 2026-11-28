"""AutoOps AI - Recurrent Sequence Models Module (Subphase 5.4).

Exports:
- Mathematical transitions: vanilla_rnn_step, lstm_step, gru_step
- Unified classifier: RecurrentLogClassifier, count_parameters
- Benchmark runner: run_recurrent_benchmark, load_and_split_dataset, calculate_metrics
"""

from .recurrent_cells import (
    vanilla_rnn_step,
    lstm_step,
    gru_step
)
from .sequence_classifier import (
    RecurrentLogClassifier,
    count_parameters
)
from .compare_recurrent_models import (
    run_recurrent_benchmark,
    load_and_split_dataset,
    calculate_metrics
)

__all__ = [
    "vanilla_rnn_step",
    "lstm_step",
    "gru_step",
    "RecurrentLogClassifier",
    "count_parameters",
    "run_recurrent_benchmark",
    "load_and_split_dataset",
    "calculate_metrics"
]
