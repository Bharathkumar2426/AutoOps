"""train_model.py - Train ML Classifiers for AutoOps Log Messages.

Sub-Phase 3.5: Training multiple classification models on TF-IDF log vectors.

Algorithms Trained:
1. Multinomial Naive Bayes (MultinomialNB)
2. Logistic Regression (LogisticRegression)
3. Support Vector Machine (LinearSVC)

This script demonstrates:
- Preparing reproducible train/test splits and TF-IDF features.
- Training each algorithm on the training dataset (X_train_tfidf, y_train).
- Measuring initial training accuracy and initial test accuracy.
- Emphasizing why a model should NEVER be chosen based on training accuracy alone.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

# ---------------------------------------------------------------------------
# Step 1: Load Dataset, Split Data, and Vectorize Features
# ---------------------------------------------------------------------------
DATASET_PATH = Path("ml/log_dataset.csv")

print("=" * 65)
print("1. DATA PREPARATION & TF-IDF VECTORIZATION")
print("=" * 65)

df = pd.read_csv(DATASET_PATH)
X = df["message"]
y = df["label"]

# Same reproducible stratified split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Fit vectorizer strictly on training data
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print(f"Dataset records: {len(df)}")
print(f"Training set:    {X_train_tfidf.shape[0]} samples, {X_train_tfidf.shape[1]} features")
print(f"Testing set:     {X_test_tfidf.shape[0]} samples, {X_test_tfidf.shape[1]} features")
print()

# ---------------------------------------------------------------------------
# Step 2: Define the Three Classification Algorithms
# ---------------------------------------------------------------------------
# 1. Multinomial Naive Bayes:
#    A probabilistic classifier applying Bayes' Theorem with the "naive"
#    assumption of feature independence. Excellent baseline for text data.
#
# 2. Logistic Regression:
#    A linear model that learns a set of weights for each word to model
#    class probabilities using the logistic/softmax function.
#
# 3. Support Vector Machine (LinearSVC):
#    Finds an optimal hyperplane that maximizes the margin separating classes
#    in the high-dimensional TF-IDF feature space.
print("=" * 65)
print("2. INITIALIZING CLASSIFIERS")
print("=" * 65)

models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(random_state=42),
    "Support Vector Machine (LinearSVC)": LinearSVC(random_state=42)
}

for name in models:
    print(f"Initialized: {name}")
print()

# ---------------------------------------------------------------------------
# Step 3: Train Each Model
# ---------------------------------------------------------------------------
# Training (fit) allows each algorithm to learn associations between
# TF-IDF word features and the corresponding log category (INFO/WARNING/ERROR).
print("=" * 65)
print("3. TRAINING MODELS (Fitting on Training Set)")
print("=" * 65)

trained_models = {}
for name, model in models.items():
    print(f"Training '{name}'...")
    model.fit(X_train_tfidf, y_train)
    trained_models[name] = model
    print(f" -> Completed training for {name}")
print()

# ---------------------------------------------------------------------------
# Step 4: Initial Comparative Evaluation
# ---------------------------------------------------------------------------
# We calculate:
# - Training Accuracy: How accurately the model classifies the data it already saw.
# - Testing Accuracy:  How accurately the model classifies unseen test logs.
#
# CRITICAL ML CONCEPT:
# High training accuracy (e.g. 100%) can simply mean the model memorized the
# training data (overfitting). We must NEVER declare a winning model based
# on training accuracy alone. Comprehensive metrics (precision, recall, F1,
# confusion matrices) on unseen testing data will follow in Sub-Phase 3.6.
print("=" * 65)
print("4. INITIAL ACCURACY COMPARISON")
print("=" * 65)

results = []
for name, model in trained_models.items():
    train_acc = model.score(X_train_tfidf, y_train) * 100
    test_acc = model.score(X_test_tfidf, y_test) * 100
    results.append({
        "Model": name,
        "Train Accuracy (%)": round(train_acc, 2),
        "Test Accuracy (%)": round(test_acc, 2)
    })

comparison_df = pd.DataFrame(results)
print(comparison_df.to_string(index=False))
print()

print("=" * 65)
print("IMPORTANT NOTE ON EVALUATION:")
print("=" * 65)
print("- Training accuracy alone does NOT determine the best model.")
print("- A model with 100% training accuracy may be overfitting.")
print("- Full evaluation using Precision, Recall, F1-Score, and Confusion")
print("  Matrices on unseen test data will be performed in Sub-Phase 3.6.")
print("=" * 65)
