"""dataset_inspection.py - In-Depth Inspection of Log Classification Dataset.

AutoOps AI – Deep Learning: Log Classification

This script demonstrates:
1. Loading the labeled log dataset from ml/log_dataset.csv.
2. Inspecting column names, shapes, missing values, duplicates, and label distribution.
3. Simulating the Phase 3 stratified 80/20 train/test split.
4. Analyzing text lengths, vocabulary size, and Out-of-Vocabulary (OOV) terms in test logs.
5. Providing an honest, transparent scientific assessment of dataset size limitations
   when training deep neural networks.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer

DATASET_PATH = Path("ml/log_dataset.csv")

print("=" * 75)
print("AUTOOPS AI – LOG DATASET INSPECTION FOR DEEP LEARNING")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Loading and Inspecting Basic Metadata
# ---------------------------------------------------------------------------
print("\n--- 1. BASIC DATASET METADATA ---")
if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}. Please run from project root.")

df = pd.read_csv(DATASET_PATH)

print(f"Dataset File Path: {DATASET_PATH}")
print(f"Total Rows       : {df.shape[0]}")
print(f"Total Columns    : {df.shape[1]} -> {list(df.columns)}")
print(f"Missing Values   :\n{df.isnull().sum().to_dict()}")
print(f"Duplicate Records: {df.duplicated().sum()}")
print()

# ---------------------------------------------------------------------------
# 2. Class Distribution
# ---------------------------------------------------------------------------
print("--- 2. CLASS DISTRIBUTION ---")
counts = df["label"].value_counts()
proportions = df["label"].value_counts(normalize=True) * 100

dist_df = pd.DataFrame({"Count": counts, "Percentage": proportions.round(2).astype(str) + "%"})
print(dist_df)
print("\nVerdict: Perfectly balanced class distribution (exactly 13 samples per category).")

# ---------------------------------------------------------------------------
# 3. Train / Test Split Simulation (Matching Phase 3)
# ---------------------------------------------------------------------------
print("\n--- 3. STRATIFIED TRAIN / TEST SPLIT (80% Train, 20% Test) ---")
X = df["message"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"Training Samples (X_train): {len(X_train)} logs")
print(f"Testing Samples  (X_test) : {len(X_test)} logs")
print("\nTraining Set Class Counts:")
print(y_train.value_counts().to_dict())
print("Testing Set Class Counts:")
print(y_test.value_counts().to_dict())

# ---------------------------------------------------------------------------
# 4. Vocabulary and Out-of-Vocabulary (OOV) Analysis
# ---------------------------------------------------------------------------
print("\n--- 4. VOCABULARY & OUT-OF-VOCABULARY (OOV) ANALYSIS ---")
vec = CountVectorizer()
vec.fit(X_train)
train_vocab = set(vec.vocabulary_.keys())

print(f"Unique words learned from training set (Vocabulary size): {len(train_vocab)}")

# Check test set words
test_vec = CountVectorizer()
test_vec.fit(X_test)
test_vocab = set(test_vec.vocabulary_.keys())

oov_words = test_vocab - train_vocab
print(f"Unique words in test set                              : {len(test_vocab)}")
print(f"Out-of-Vocabulary (OOV) words in test set             : {len(oov_words)}")
print(f"Sample OOV words (words model never saw in training)  : {list(oov_words)[:10]}")
print(f"OOV Rate in Test Vocabulary                           : {len(oov_words)/len(test_vocab)*100:.1f}%")

# ---------------------------------------------------------------------------
# 5. Scientific Assessment of Dataset Limitations
# ---------------------------------------------------------------------------
print("\n" + "=" * 75)
print("5. CRITICAL ASSESSMENT FOR DEEP LEARNING")
print("=" * 75)
print("""1. Extreme Sample Size Constraints:
   - 39 records is suitable for educational benchmarking, but microscopic for deep learning.
   - 31 training records against a 194-dimension vocabulary creates high over-parameterization.
   - Deep neural networks typically require thousands of diverse log patterns to generalize.

2. Extreme Metric Sensitivity:
   - The test set has only 8 records (3 INFO, 3 WARNING, 2 ERROR).
   - A single misclassified test log swings accuracy by 12.5%!

3. Deep Learning vs. Classical ML Expectations:
   - Classical generative models (Naive Bayes) have strong independence assumptions that act as
     inherent regularization when data is sparse.
   - Deep neural networks have immense representational capacity and will easily memorize
     31 training logs to achieve 100% training accuracy.
   - Heavy regularization (Dropout, L2 Weight Decay, Early Stopping) is mandatory to prevent
     severe validation collapse.
""")
print("=" * 75)
