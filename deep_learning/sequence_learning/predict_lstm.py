"""predict_lstm.py - Standalone Inference CLI for PyTorch LSTM Log Classifier.

AutoOps AI – Sequence Learning: Inference Pipeline

This module handles:
1. Loading the serialized LSTM model checkpoint (outputs/lstm_log_classifier.pt).
2. Loading the serialized vocabulary artifact (outputs/log_vocab.json).
3. Accepting arbitrary raw log strings from CLI arguments or interactive prompts.
4. Robust input validation:
   - Gracefully rejecting empty, None, or whitespace-only inputs.
   - Mapping unseen tokens to <UNK> (index 1).
5. Outputting predicted class and raw output softmax distributions.
   (Note: Softmax scores are transparently reported as uncalibrated model scores).
"""

import sys
from pathlib import Path
from typing import Dict, Any
import torch

from tokenizer import LogTokenizer
from vocabulary import Vocabulary, PAD_IDX, UNK_IDX
from sequence_pipeline import pad_or_truncate_sequence, OUTPUTS_DIR, VOCAB_PATH, IDX_TO_CLASS, CLASS_TO_IDX
from lstm_model import LogClassifierLSTM

CHECKPOINT_PATH = OUTPUTS_DIR / "lstm_log_classifier.pt"
CLASSES = ["INFO", "WARNING", "ERROR"]


class LSTMLogPredictor:
    """
    Production-pattern inference engine for LSTM log classification.
    """
    def __init__(self, checkpoint_path: Path = CHECKPOINT_PATH, vocab_path: Path = VOCAB_PATH, max_len: int = 12):
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found at: {checkpoint_path}\n"
                "Please run 'py -3.12 deep_learning/sequence_learning/train_lstm.py' first."
            )
        if not vocab_path.exists():
            raise FileNotFoundError(
                f"Vocabulary artifact not found at: {vocab_path}\n"
                "Please run 'py -3.12 deep_learning/sequence_learning/train_lstm.py' first."
            )

        self.max_len = max_len
        self.tokenizer = LogTokenizer()
        self.vocab = Vocabulary.load(vocab_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        vocab_size = len(self.vocab)
        self.model = LogClassifierLSTM(
            vocab_size=vocab_size,
            embedding_dim=32,
            hidden_dim=24,
            num_classes=3,
            dropout_p=0.30,
            padding_idx=0
        ).to(self.device)

        state_dict = torch.load(checkpoint_path, weights_only=True, map_location=self.device)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

    def predict(self, message: str) -> Dict[str, Any]:
        """
        Classifies a single raw log message string.
        Safely handles empty, invalid, and unseen token scenarios.
        """
        if not message or not isinstance(message, str) or not message.strip():
            return {
                "message": message,
                "error": "Empty or whitespace-only log message provided. Cannot classify.",
                "predicted_class": None,
                "raw_score": 0.0,
                "class_probabilities": {},
                "tokens": [],
                "sequence_ids": []
            }

        cleaned = message.strip()
        tokens = self.tokenizer.tokenize(cleaned)
        indices = self.vocab.numericalize(tokens)
        padded = pad_or_truncate_sequence(indices, max_len=self.max_len, pad_idx=self.vocab.pad_idx)

        tensor_input = torch.tensor([padded], dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits = self.model(tensor_input)
            probs = torch.softmax(logits, dim=-1).squeeze(0)
            pred_idx = int(torch.argmax(probs).item())
            prob_list = probs.cpu().tolist()

        pred_class = IDX_TO_CLASS[pred_idx]
        raw_score = float(prob_list[pred_idx]) * 100.0
        prob_dict = {CLASSES[i]: float(prob_list[i]) for i in range(len(CLASSES))}

        return {
            "message": cleaned,
            "error": None,
            "predicted_class": pred_class,
            "raw_score": raw_score,
            "class_probabilities": prob_dict,
            "tokens": tokens,
            "sequence_ids": padded,
            "unk_count": padded.count(UNK_IDX),
            "pad_count": padded.count(PAD_IDX)
        }


def display_prediction(res: Dict[str, Any]):
    print("=" * 75)
    print("AUTOOPS AI – PYTORCH LSTM INFERENCE RESULT")
    print("=" * 75)
    if res["error"]:
        print("Status : REJECTED")
        print(f"Reason : {res['error']}")
        print("=" * 75)
        return

    print(f"Input Log Message   : \"{res['message']}\"")
    print(f"Tokenized Sequence  : {res['tokens']}")
    print(f"Padded IDs (Len {len(res['sequence_ids'])}): {res['sequence_ids']}")
    print(f"Diagnostics         : {len(res['tokens'])} tokens, {res['pad_count']} <PAD>s, {res['unk_count']} <UNK>s")
    print(f"\nPredicted Class     : [{res['predicted_class']}]")
    print(f"Raw Softmax Score   : {res['raw_score']:.2f}% (Note: Uncalibrated output score)")
    print("\nClass Score Distribution:")
    for cls_name, score in sorted(res["class_probabilities"].items(), key=lambda x: x[1], reverse=True):
        bar = "#" * int(score * 30)
        print(f"  {cls_name:<8} : {score * 100:5.1f}% [{bar:<30}]")
    print("=" * 75)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_log = " ".join(sys.argv[1:])
    else:
        input_log = "Database connection pool exhausted: failed to acquire connection"

    predictor = LSTMLogPredictor()
    result = predictor.predict(input_log)
    display_prediction(result)
