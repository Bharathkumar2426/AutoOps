"""save_model.py - Model and Vectorizer Serialization for AutoOps AI.

Sub-Phase 3.7 (Part 1): Saving the selected model and TF-IDF vectorizer.

Selected Model: Multinomial Naive Bayes (MultinomialNB)
- Outperformed other models in Sub-Phase 3.6 (highest accuracy and F1-score).
- Achieved 100% recall on critical ERROR logs (zero false negatives on outages).
- Generates calibrated class probability distributions via predict_proba().

Artifacts Saved:
- ml/models/tfidf_vectorizer.joblib : Fitted text feature extractor.
- ml/models/log_classifier.joblib  : Trained classification model.
"""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# ---------------------------------------------------------------------------
# Step 1: Define Paths
# ---------------------------------------------------------------------------
DATASET_PATH = Path("ml/log_dataset.csv")
MODELS_DIR = Path("ml/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = MODELS_DIR / "log_classifier.joblib"

print("=" * 65)
print("1. TRAINING AND SERIALIZING SELECTED MODEL")
print("=" * 65)

# ---------------------------------------------------------------------------
# Step 2: Load Dataset and Prepare Features
# ---------------------------------------------------------------------------
df = pd.read_csv(DATASET_PATH)
X = df["message"]
y = df["label"]

print(f"Loaded {len(df)} records from {DATASET_PATH}")

# Fit vectorizer across labeled training data to maximize vocabulary coverage
vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X)
print(f"Fitted TF-IDF vectorizer. Vocabulary size: {len(vectorizer.vocabulary_)} terms.")

# Train the selected best-performing classifier (Multinomial Naive Bayes)
classifier = MultinomialNB()
classifier.fit(X_tfidf, y)
print("Successfully trained Multinomial Naive Bayes classifier.")
print()

# ---------------------------------------------------------------------------
# Step 3: Serialize Artifacts using Joblib
# ---------------------------------------------------------------------------
# joblib is optimized for storing NumPy arrays and scikit-learn estimators.
print("=" * 65)
print("2. SAVING ARTIFACTS TO DISK")
print("=" * 65)

joblib.dump(vectorizer, VECTORIZER_PATH)
print(f"Saved TF-IDF Vectorizer to: {VECTORIZER_PATH} (size: {VECTORIZER_PATH.stat().st_size} bytes)")

joblib.dump(classifier, MODEL_PATH)
print(f"Saved Trained Model to:     {MODEL_PATH} (size: {MODEL_PATH.stat().st_size} bytes)")
print()

# ---------------------------------------------------------------------------
# Step 4: Verify Saved Artifacts Compatibility
# ---------------------------------------------------------------------------
print("=" * 65)
print("3. VERIFYING ARTIFACT COMPATIBILITY")
print("=" * 65)

loaded_vectorizer = joblib.load(VECTORIZER_PATH)
loaded_classifier = joblib.load(MODEL_PATH)

test_phrase = ["Database connection pool exhausted: timeout"]
test_vector = loaded_vectorizer.transform(test_phrase)
predicted_label = loaded_classifier.predict(test_vector)[0]
probabilities = loaded_classifier.predict_proba(test_vector)[0]

print(f"Sanity Check Input: '{test_phrase[0]}'")
print(f"Predicted Label:    {predicted_label}")
print("Class Probabilities:")
for cls, prob in zip(loaded_classifier.classes_, probabilities):
    print(f"  - {cls}: {prob * 100:.2f}%")

print()
print("Artifact compatibility confirmed. Ready for standalone prediction.")
print("=" * 65)
