"""vectorize_text.py - Text Vectorization using TF-IDF for AutoOps Log Messages.

Sub-Phase 3.4: Converting raw text log messages into numerical feature vectors.

This script demonstrates:
1. Loading the labeled log dataset and performing the identical train/test split.
2. Initializing TfidfVectorizer from scikit-learn.
3. Fitting the vectorizer ONLY on the training data (X_train) to learn the vocabulary and IDF weights.
4. Transforming both X_train and X_test into numerical sparse feature matrices.
5. Preventing Data Leakage by ensuring X_test is never seen during vectorizer fitting.
6. Inspecting the learned vocabulary and sample TF-IDF numerical vectors.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------------------------------------------------------------------------
# Step 1: Load Dataset and Perform Train/Test Split (Matching Sub-Phase 3.3)
# ---------------------------------------------------------------------------
DATASET_PATH = Path("ml/log_dataset.csv")

print("=" * 60)
print("1. LOADING AND SPLITTING DATASET")
print("=" * 60)

df = pd.read_csv(DATASET_PATH)
X = df["message"]
y = df["label"]

# Reproducible, stratified split identical to split_dataset.py
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Total dataset records: {len(df)}")
print(f"Training samples (X_train): {len(X_train)}")
print(f"Testing samples  (X_test):  {len(X_test)}")
print()

# ---------------------------------------------------------------------------
# Step 2: Initialize TF-IDF Vectorizer
# ---------------------------------------------------------------------------
# What is TF-IDF?
# - TF (Term Frequency): How frequently a word appears in a specific log message.
# - IDF (Inverse Document Frequency): Down-weights common words that appear across
#   many logs (like "the", "to", "for") and gives higher weight to informative,
#   distinctive terms (like "failed", "deadlock", "timeout", "latency").
#
# lowercase=True (default): Normalizes all words to lower-case.
# stop_words='english' (optional, or default None): Keeps log tokens intact.
# Standard TfidfVectorizer tokenizes on word boundaries.
print("=" * 60)
print("2. INITIALIZING TF-IDF VECTORIZER")
print("=" * 60)

vectorizer = TfidfVectorizer()
print("TfidfVectorizer initialized with default settings.")
print()

# ---------------------------------------------------------------------------
# Step 3: Fit on X_train, Transform Both X_train and X_test
# ---------------------------------------------------------------------------
# CRITICAL ML CONCEPT: AVOIDING DATA LEAKAGE
# - fit(): Learns the vocabulary (unique words) and computes IDF weights.
#   We fit ONLY on X_train.
# - transform(): Uses the learned vocabulary and IDF weights to convert text
#   into numerical vectors.
# - For X_train, we can use fit_transform() as an efficient shortcut.
# - For X_test, we MUST call transform() ONLY. We NEVER call fit() or
#   fit_transform() on testing data, because the model in production will only
#   encounter new, unseen inputs using its previously learned vocabulary.
print("=" * 60)
print("3. VECTORIZATION (FIT ON TRAIN, TRANSFORM TRAIN & TEST)")
print("=" * 60)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Fit and transform complete.")
print(f"X_train_tfidf type: {type(X_train_tfidf).__name__}")
print(f"X_test_tfidf type:  {type(X_test_tfidf).__name__}")
print()

# ---------------------------------------------------------------------------
# Step 4: Display Matrix Shapes
# ---------------------------------------------------------------------------
# The shape of a TF-IDF matrix is (number_of_samples, vocabulary_size).
# Notice that both train and test matrices have the exact same number of columns
# (features), which corresponds to the vocabulary learned from the training set.
print("=" * 60)
print("4. TRANSFORMED MATRIX SHAPES")
print("=" * 60)
print(f"X_train_tfidf shape: {X_train_tfidf.shape} -> (31 logs, {X_train_tfidf.shape[1]} word features)")
print(f"X_test_tfidf shape:  {X_test_tfidf.shape}  -> (8 logs,  {X_test_tfidf.shape[1]} word features)")
print()

# ---------------------------------------------------------------------------
# Step 5: Inspect Learned Vocabulary
# ---------------------------------------------------------------------------
# get_feature_names_out() returns the sorted array of words recognized by the vectorizer.
# vocabulary_ maps each word string to its corresponding column index in the matrix.
print("=" * 60)
print("5. VOCABULARY INSPECTION")
print("=" * 60)
feature_names = vectorizer.get_feature_names_out()
print(f"Total unique words in training vocabulary: {len(feature_names)}")
print("Sample vocabulary words (first 20 words alphabetically):")
print(list(feature_names[:20]))
print()

# Check for domain-specific log keywords in the vocabulary
sample_keywords = ["connection", "database", "failed", "timeout", "disk", "memory", "health", "user"]
print("Presence and column indices of key log words:")
for word in sample_keywords:
    if word in vectorizer.vocabulary_:
        print(f"  - '{word}': column index {vectorizer.vocabulary_[word]}")
    else:
        print(f"  - '{word}': NOT in training vocabulary")
print()

# ---------------------------------------------------------------------------
# Step 6: Sample Numerical TF-IDF Vector Display
# ---------------------------------------------------------------------------
# Let's inspect a single training log message and its corresponding numerical vector.
print("=" * 60)
print("6. SAMPLE NUMERICAL REPRESENTATION")
print("=" * 60)
first_log_index = 0
sample_raw_message = X_train.iloc[first_log_index]
sample_label = y_train.iloc[first_log_index]
sample_vector = X_train_tfidf[first_log_index]

print(f"Original Log [{sample_label}]: \"{sample_raw_message}\"")
print(f"Number of non-zero entries in this vector: {sample_vector.nnz}")
print()
print("Non-zero TF-IDF values for words in this message:")
# Convert sparse row to a dictionary of word: tfidf_score
dense_row = sample_vector.toarray()[0]
non_zero_indices = dense_row.nonzero()[0]
for idx in non_zero_indices:
    word = feature_names[idx]
    score = dense_row[idx]
    print(f"  {word:>15} -> {score:.4f}")

print("=" * 60)
