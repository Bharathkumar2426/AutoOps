"""predict_log.py - Standalone Log Message Classification for AutoOps AI.

Sub-Phase 3.7 (Part 2): Inference script for new, unseen log messages.

Capabilities:
1. Loads serialized TF-IDF vectorizer and trained model from ml/models/.
2. Accepts log message via command-line argument (CLI) or interactive prompt.
3. Performs input validation (empty/whitespace checks).
4. Transforms text message into numerical TF-IDF feature vector.
5. Predicts log classification (INFO, WARNING, ERROR).
6. Displays predicted class and calibrated class probabilities (confidence scores).
"""

import sys
from pathlib import Path
import joblib

# ---------------------------------------------------------------------------
# Step 1: Define Model Paths and Load Artifacts
# ---------------------------------------------------------------------------
MODELS_DIR = Path("ml/models")
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = MODELS_DIR / "log_classifier.joblib"


def load_artifacts():
    """Loads and returns the serialized vectorizer and model."""
    if not VECTORIZER_PATH.exists() or not MODEL_PATH.exists():
        print("=" * 65)
        print("ERROR: Model artifacts not found!")
        print("=" * 65)
        print(f"Expected to find:")
        print(f"  - Vectorizer: {VECTORIZER_PATH}")
        print(f"  - Classifier: {MODEL_PATH}")
        print("\nPlease run 'py -3.12 ml/save_model.py' first to train and save the model.")
        sys.exit(1)

    vectorizer = joblib.load(VECTORIZER_PATH)
    classifier = joblib.load(MODEL_PATH)
    return vectorizer, classifier


def classify_log_message(message: str, vectorizer, classifier):
    """
    Validates, vectorizes, and classifies a single log message.

    Returns:
        dict with keys: 'predicted_label', 'probabilities', 'error'
    """
    # Safe input handling
    if not message or not message.strip():
        return {
            "error": "Empty log message provided. Cannot classify empty or whitespace-only text."
        }

    cleaned_msg = message.strip()

    # Transform message using the fitted vectorizer
    msg_vector = vectorizer.transform([cleaned_msg])

    # Check if any words in the message were in the vocabulary
    if msg_vector.nnz == 0:
        oov_warning = True
    else:
        oov_warning = False

    # Predict class
    predicted_label = classifier.predict(msg_vector)[0]

    # Calculate probabilities (MultinomialNB provides calibrated predict_proba)
    probabilities = {}
    if hasattr(classifier, "predict_proba"):
        probs = classifier.predict_proba(msg_vector)[0]
        for cls_name, prob in zip(classifier.classes_, probs):
            probabilities[cls_name] = round(float(prob), 4)

    return {
        "message": cleaned_msg,
        "predicted_label": predicted_label,
        "probabilities": probabilities,
        "has_known_terms": not oov_warning,
        "error": None
    }


def display_result(result: dict):
    """Prints a structured, beginner-friendly classification report."""
    print("=" * 65)
    print("AUTOOPS AI - LOG CLASSIFICATION RESULT")
    print("=" * 65)

    if result["error"]:
        print(f"Status: REJECTED")
        print(f"Reason: {result['error']}")
        print("=" * 65)
        return

    print(f"Input Log Message: \"{result['message']}\"")
    print(f"Predicted Class:   [{result['predicted_label']}]")
    print()

    if not result["has_known_terms"]:
        print("Notice: None of the words in this message were present in the")
        print("training vocabulary. Prediction is based solely on class prior probabilities.")
        print()

    if result["probabilities"]:
        print("Confidence / Class Probabilities (MultinomialNB):")
        for cls, prob in sorted(result["probabilities"].items(), key=lambda x: x[1], reverse=True):
            bar = "#" * int(prob * 25)
            print(f"  {cls:>7}: {prob * 100:5.1f}% | {bar}")
        print("\nNote: Probabilities are calculated using Bayes' theorem from the")
        print("training data frequency distribution.")
    else:
        print("Notice: The selected model does not output calibrated probabilities.")

    print("=" * 65)


def main():
    vectorizer, classifier = load_artifacts()

    # Check for CLI argument: e.g. py -3.12 ml/predict_log.py "Disk latency spike"
    if len(sys.argv) > 1:
        log_input = " ".join(sys.argv[1:])
        result = classify_log_message(log_input, vectorizer, classifier)
        display_result(result)
    else:
        # If no arguments provided, test three demonstration logs
        print("No log message passed as argument. Running demonstration examples:\n")
        demo_logs = [
            "Worker thread pool initialized with 16 active workers",
            "Slow query execution on orders table: duration 3200ms",
            "Fatal exception: database connection refused on port 5432"
        ]
        for demo in demo_logs:
            res = classify_log_message(demo, vectorizer, classifier)
            display_result(res)
            print()

        print("Tip: You can classify any custom log message by passing it as a command argument:")
        print('  py -3.12 ml/predict_log.py "Your custom log message here"')


if __name__ == "__main__":
    main()
