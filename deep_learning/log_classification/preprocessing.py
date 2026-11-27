"""preprocessing.py - Text-to-Tensor Preprocessing and Artifact Serialization.

AutoOps AI – Deep Learning: Log Classification

This script demonstrates:
1. Loading the log dataset and performing the identical stratified 80/20 train/test split.
2. Fitting a TF-IDF feature extractor STRICTLY on X_train to prevent data leakage.
3. Converting sparse TF-IDF text features into dense PyTorch FloatTensors.
4. Mapping string labels ('INFO', 'WARNING', 'ERROR') to integer class indices (0, 1, 2).
5. Wrapping training and validation data into PyTorch TensorDataset and DataLoader objects.
6. Serializing the fitted preprocessor and label mappings to outputs/text_preprocessor.joblib.
7. Safe handling of empty, whitespace, and out-of-vocabulary inference strings.
"""

from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

DATASET_PATH = Path("ml/log_dataset.csv")
OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
PREPROCESSOR_PATH = OUTPUTS_DIR / "text_preprocessor.joblib"

# Standard class mapping
CLASS_TO_IDX = {"INFO": 0, "WARNING": 1, "ERROR": 2}
IDX_TO_CLASS = {0: "INFO", 1: "WARNING", 2: "ERROR"}


class LogTextPreprocessor:
    """
    Manages text vectorization, tensor conversion, and label mapping
    between raw log strings and PyTorch tensors.
    """
    def __init__(self, max_features=None):
        self.vectorizer = TfidfVectorizer(max_features=max_features)
        self.class_to_idx = CLASS_TO_IDX
        self.idx_to_class = IDX_TO_CLASS
        self.is_fitted = False
        
    def fit(self, texts):
        """Fits TF-IDF vocabulary strictly on training texts."""
        self.vectorizer.fit(texts)
        self.is_fitted = True
        return self
        
    def transform_text_to_tensor(self, texts) -> torch.FloatTensor:
        """Converts raw string list or single string into a 2D dense FloatTensor."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor has not been fitted yet! Call fit() first.")
            
        if isinstance(texts, str):
            texts = [texts]
            
        # Clean and safely handle empty strings
        cleaned = [t.strip() if (t and isinstance(t, str) and t.strip()) else "" for t in texts]
        sparse_matrix = self.vectorizer.transform(cleaned)
        dense_array = sparse_matrix.toarray().astype(np.float32)
        return torch.tensor(dense_array, dtype=torch.float32)
        
    def transform_labels_to_tensor(self, labels) -> torch.LongTensor:
        """Converts string labels ('INFO', 'WARNING', 'ERROR') to a 1D LongTensor."""
        indices = [self.class_to_idx[l.strip().upper()] for l in labels]
        return torch.tensor(indices, dtype=torch.long)
        
    def save(self, file_path: Path):
        """Serializes the fitted preprocessor to disk."""
        joblib.dump(self, file_path)
        
    @staticmethod
    def load(file_path: Path):
        """Loads a saved preprocessor from disk."""
        if not file_path.exists():
            raise FileNotFoundError(f"Preprocessor artifact not found at {file_path}")
        return joblib.load(file_path)


def prepare_log_data(batch_size=8, random_state=42):
    """
    Loads dataset, isolates held-out test data, splits training into train and validation,
    fits preprocessor strictly on train text to eliminate leakage,
    and returns PyTorch DataLoaders along with test tuples.

    Dataset Partition:
    - Total: 39 samples
    - Test Set (isolated): 8 samples (20% stratified, matching Phase 3)
    - Development: 31 samples (80% stratified)
      -> Train Split: 25 samples (~80% of development, stratified)
      -> Validation Split: 6 samples (~20% of development, stratified: 2 INFO, 2 WARNING, 2 ERROR)
    """
    df = pd.read_csv(DATASET_PATH)
    X = df["message"]
    y = df["label"]

    # 1. Stratified 80/20 train/test split (Identical held-out test set to Phase 3)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    # 2. Stratified train/val split from development set ONLY (zero test leakage)
    # 6 samples out of 31 is ~19.35%, yielding exactly 2 samples per class (2 INFO, 2 WARNING, 2 ERROR)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=6, random_state=random_state, stratify=y_dev
    )

    # 3. Initialize and fit preprocessor STRICTLY on X_train
    preprocessor = LogTextPreprocessor()
    preprocessor.fit(X_train)

    # 4. Transform training, validation, and testing data to tensors
    X_train_tensor = preprocessor.transform_text_to_tensor(X_train)
    y_train_tensor = preprocessor.transform_labels_to_tensor(y_train)

    X_val_tensor = preprocessor.transform_text_to_tensor(X_val)
    y_val_tensor = preprocessor.transform_labels_to_tensor(y_val)

    X_test_tensor = preprocessor.transform_text_to_tensor(X_test)
    y_test_tensor = preprocessor.transform_labels_to_tensor(y_test)

    # 5. Wrap into DataLoaders
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    test_tuple = (X_test, y_test, X_test_tensor, y_test_tensor)
    train_tuple = (X_train, y_train, X_train_tensor, y_train_tensor)
    val_tuple = (X_val, y_val, X_val_tensor, y_val_tensor)
    return preprocessor, train_loader, val_loader, test_loader, test_tuple, train_tuple, val_tuple


if __name__ == "__main__":
    print("=" * 75)
    print("AUTOOPS AI – TEXT PREPROCESSING & ARTIFACT EXPORT")
    print("=" * 75)

    preprocessor, train_loader, val_loader, test_loader, (raw_test_x, raw_test_y, X_test_t, y_test_t), _, _ = prepare_log_data()

    vocab_size = len(preprocessor.vectorizer.vocabulary_)
    print(f"\n1. Successfully fit TF-IDF preprocessor on {len(train_loader.dataset)} training samples.")
    print(f"2. Validation set isolated: {len(val_loader.dataset)} samples (for early stopping).")
    print(f"3. Held-out test set isolated: {len(test_loader.dataset)} samples (for final evaluation).")
    print(f"4. Learned vocabulary size (Input feature dimension): {vocab_size} words.")
    print(f"5. Transformed Train Tensor shape: {train_loader.dataset.tensors[0].shape}")
    print(f"6. Transformed Val Tensor shape  : {val_loader.dataset.tensors[0].shape}")
    print(f"7. Transformed Test Tensor shape : {X_test_t.shape}")
    print(f"8. Test Target Tensor shape      : {y_test_t.shape} (dtype: {y_test_t.dtype})")

    # Serialize preprocessor artifact
    preprocessor.save(PREPROCESSOR_PATH)
    print(f"\nSaved preprocessor artifact to: {PREPROCESSOR_PATH} ({PREPROCESSOR_PATH.stat().st_size} bytes)")

    # Sanity check inference transformation on custom strings
    print("\n--- SANITY CHECK ON SAMPLE INFERENCE STRINGS ---")
    demo_msgs = [
        "Database connection pool exhausted",
        "Routine health check passed successfully",
        "",  # Empty message check
        "    "  # Whitespace message check
    ]
    for msg in demo_msgs:
        t = preprocessor.transform_text_to_tensor(msg)
        non_zero = (t != 0).sum().item()
        print(f"Input: \"{msg}\" -> Tensor shape: {t.shape}, Non-zero features: {non_zero}")

    print("\n" + "=" * 75)
    print("PREPROCESSING MODULE COMPLETE: Artifact saved and verified.")
    print("=" * 75)
