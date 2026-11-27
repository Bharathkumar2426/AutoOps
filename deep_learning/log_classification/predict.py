"""predict.py - Standalone PyTorch Inference Pipeline for Log Messages.

AutoOps AI – Deep Learning: Log Classification

This script demonstrates:
1. Loading the frozen PyTorch model checkpoint (outputs/log_classifier_pytorch.pt).
2. Loading the matching text preprocessor (outputs/text_preprocessor.joblib).
3. Accepting arbitrary log strings via command-line arguments (CLI) or interactive demo.
4. Input validation (gracefully rejecting empty or whitespace strings).
5. Transforming log text into a PyTorch feature tensor using the exact training vocabulary.
6. Evaluating forward pass under torch.no_grad() and model.eval().
7. Outputting predicted class [INFO, WARNING, ERROR] and calibrated class probabilities.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn

from preprocessing import LogTextPreprocessor, PREPROCESSOR_PATH, IDX_TO_CLASS
from model import LogClassifierMLP

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
CHECKPOINT_PATH = OUTPUTS_DIR / "log_classifier_pytorch.pt"
CLASSES = ["INFO", "WARNING", "ERROR"]


class PyTorchLogPredictor:
    """
    Encapsulates loaded preprocessor, PyTorch model, and inference routines.
    """
    def __init__(self, checkpoint_path=CHECKPOINT_PATH, preprocessor_path=PREPROCESSOR_PATH):
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found at: {checkpoint_path}\n"
                "Please run 'py -3.12 deep_learning/log_classification/train.py' first."
            )
        if not preprocessor_path.exists():
            raise FileNotFoundError(
                f"Preprocessor artifact not found at: {preprocessor_path}\n"
                "Please run 'py -3.12 deep_learning/log_classification/train.py' first."
            )

        # 1. Load preprocessor
        self.preprocessor = LogTextPreprocessor.load(preprocessor_path)
        vocab_dim = len(self.preprocessor.vectorizer.vocabulary_)

        # 2. Reconstruct model architecture and load checkpoint
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = LogClassifierMLP(input_dim=vocab_dim, num_classes=3).to(self.device)
        
        # Load weights with strict=True (No bypasses!)
        state_dict = torch.load(checkpoint_path, weights_only=True, map_location=self.device)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

    def predict(self, message: str) -> dict:
        """
        Classifies a single log message.
        Returns a dictionary with predicted_class, confidence, probabilities, and status.
        """
        # Safe input validation
        if not message or not isinstance(message, str) or not message.strip():
            return {
                "message": message,
                "error": "Empty or whitespace-only log message provided. Cannot classify.",
                "predicted_class": None,
                "confidence": 0.0,
                "probabilities": {}
            }

        cleaned_msg = message.strip()

        # Transform message using preprocessor
        feature_tensor = self.preprocessor.transform_text_to_tensor(cleaned_msg).to(self.device)
        non_zero_words = int((feature_tensor != 0).sum().item())

        with torch.no_grad():
            logits = self.model(feature_tensor)
            probs_tensor = torch.softmax(logits, dim=-1).squeeze()
            pred_idx = int(torch.argmax(probs_tensor).item()) if probs_tensor.ndim > 0 else 0
            probs = probs_tensor.cpu().tolist()

        pred_class = IDX_TO_CLASS[pred_idx]
        confidence = float(probs[pred_idx]) * 100

        prob_dict = {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}

        return {
            "message": cleaned_msg,
            "error": None,
            "predicted_class": pred_class,
            "confidence": confidence,
            "probabilities": prob_dict,
            "recognized_features": non_zero_words
        }


def display_prediction(result: dict):
    print("=" * 75)
    print("AUTOOPS AI – PYTORCH LOG CLASSIFICATION INFERENCE")
    print("=" * 75)

    if result["error"]:
        print("Status : REJECTED")
        print(f"Reason : {result['error']}")
        print("=" * 75)
        return

    print(f"Input Message    : \"{result['message']}\"")
    print(f"Predicted Class  : [{result['predicted_class']}]")
    print(f"Confidence Score : {result['confidence']:.2f}%")
    print(f"Known Vocab Words: {result['recognized_features']} term(s)")
    print("\nClass Probability Distribution:")
    for cls, p in sorted(result["probabilities"].items(), key=lambda x: x[1], reverse=True):
        bar = "#" * int(p * 30)
        print(f"  {cls:>7}: {p * 100:5.2f}% | {bar}")
    print("=" * 75)


def main():
    import numpy as np  # Local import for main demo

    try:
        predictor = PyTorchLogPredictor()
    except Exception as exc:
        print(f"Initialization Error: {exc}")
        sys.exit(1)

    # 1. Check CLI argument
    if len(sys.argv) > 1:
        user_message = " ".join(sys.argv[1:])
        res = predictor.predict(user_message)
        display_prediction(res)
    else:
        # 2. Run built-in demonstration examples
        print("No log message passed as argument. Running demonstration examples:\n")
        demo_logs = [
            "AutoOps service initialized. Version: 1.0.0",
            "Disk space low on volume /data: only 12% free space remaining",
            "Database connection failed: connection pool exhausted",
            "   ",  # Invalid empty input check
            "Kafka consumer group rebalance failed: broker connection lost"
        ]

        for demo in demo_logs:
            res = predictor.predict(demo)
            display_prediction(res)
            print()

        print("Tip: You can classify custom logs by passing them as arguments:")
        print('  py -3.12 deep_learning/log_classification/predict.py "Your log message here"')


if __name__ == "__main__":
    main()
