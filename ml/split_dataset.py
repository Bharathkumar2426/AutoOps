"""split_dataset.py - Train/Test Splitting for AutoOps Log Dataset.

Sub-Phase 3.3: Splitting the dataset into Training and Testing subsets.

This script demonstrates:
1. Loading the labeled log dataset from ml/log_dataset.csv.
2. Separating features (X: log messages) and target labels (y: category).
3. Splitting data into training (80%) and testing (20%) sets using train_test_split.
4. Using 'stratify=y' to preserve class balance across train and test sets.
5. Using 'random_state=42' for reproducible results.
6. Inspecting the shapes and class distributions of the resulting splits.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Step 1: Define Dataset Path and Load Dataset
# ---------------------------------------------------------------------------
# Path to the labeled log dataset relative to the project root.
DATASET_PATH = Path("ml/log_dataset.csv")

print("=" * 60)
print("1. LOADING DATASET")
print("=" * 60)

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset file not found at '{DATASET_PATH}'. "
        "Please ensure you are running this script from the AutoOps project root."
    )

df = pd.read_csv(DATASET_PATH)
print(f"Dataset successfully loaded from: {DATASET_PATH}")
print(f"Total records: {len(df)}")
print()

# ---------------------------------------------------------------------------
# Step 2: Separate Features (X) and Target Labels (y)
# ---------------------------------------------------------------------------
# In machine learning:
# - X represents the input features (independent variables).
#   Here, X is the 'message' column containing the raw log strings.
# - y represents the target output (dependent variable).
#   Here, y is the 'label' column (INFO, WARNING, ERROR) we want to predict.
print("=" * 60)
print("2. SEPARATING FEATURES (X) AND TARGET LABELS (y)")
print("=" * 60)

X = df["message"]
y = df["label"]

print(f"Feature set (X) type: {type(X).__name__}, total items: {len(X)}")
print(f"Target label (y) type: {type(y).__name__}, total items: {len(y)}")
print()

# ---------------------------------------------------------------------------
# Step 3: Split into Training and Testing Sets
# ---------------------------------------------------------------------------
# Parameters:
# - test_size=0.2: Reserves 20% of the dataset for testing (~8 samples),
#   leaving 80% for training (~31 samples).
# - random_state=42: Sets a fixed pseudo-random seed so the split is identical
#   every time the script is executed.
# - stratify=y: Ensures that each subset (train and test) maintains the same
#   proportion of each class (INFO, WARNING, ERROR) as the original dataset.
print("=" * 60)
print("3. PERFORMING STRATIFIED TRAIN/TEST SPLIT")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Split completed successfully.")
print()

# ---------------------------------------------------------------------------
# Step 4: Display Dataset Shapes
# ---------------------------------------------------------------------------
# Shape shows the dimensions of the subsets.
# For a 1D Series, shape is (n_samples,).
print("=" * 60)
print("4. DATASET SHAPES")
print("=" * 60)
print(f"Training Features (X_train) shape: {X_train.shape}")
print(f"Training Labels   (y_train) shape: {y_train.shape}")
print(f"Testing Features  (X_test)  shape: {X_test.shape}")
print(f"Testing Labels    (y_test)  shape: {y_test.shape}")
print()

# ---------------------------------------------------------------------------
# Step 5: Verify Class Distribution
# ---------------------------------------------------------------------------
# Stratification ensures balanced representation across all classes.
# Let's inspect the exact counts of INFO, WARNING, and ERROR in both splits.
print("=" * 60)
print("5. CLASS DISTRIBUTION (value_counts)")
print("=" * 60)

print("Training Set Label Distribution (y_train):")
print(y_train.value_counts())
print()

print("Testing Set Label Distribution (y_test):")
print(y_test.value_counts())
print()

# Display normalized percentages to show the proportion balance
print("Training Set Proportions:")
print((y_train.value_counts(normalize=True) * 100).round(2).astype(str) + "%")
print()

print("Testing Set Proportions:")
print((y_test.value_counts(normalize=True) * 100).round(2).astype(str) + "%")
print("=" * 60)
