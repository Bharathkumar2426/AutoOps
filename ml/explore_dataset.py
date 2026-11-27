"""explore_dataset.py - Educational dataset exploration with Pandas.

This script demonstrates fundamental Pandas operations to inspect the
AutoOps log dataset (ml/log_dataset.csv). Designed to be run from the
AutoOps project root.
"""

from pathlib import Path
import pandas as pd

# 1. Define dataset path and load CSV using pandas.read_csv()
# Path("ml/log_dataset.csv") works directly when executed from the AutoOps project root.
DATASET_PATH = Path("ml/log_dataset.csv")

print("=" * 60)
print("1. LOADING DATASET")
print("=" * 60)
# pd.read_csv reads tabular data from a CSV file into a DataFrame
df = pd.read_csv(DATASET_PATH)
print(f"Successfully loaded dataset from: {DATASET_PATH}\n")

# 2. Print the first five rows using head()
# df.head() previews the top rows (default: 5) to inspect structure and sample data
print("=" * 60)
print("2. FIRST FIVE ROWS (head())")
print("=" * 60)
print(df.head())
print()

# 3. Print the number of rows and columns using shape
# df.shape is a tuple (num_rows, num_columns) representing DataFrame dimensions
print("=" * 60)
print("3. DATASET DIMENSIONS (shape)")
print("=" * 60)
num_rows, num_cols = df.shape
print(f"Rows:    {num_rows}")
print(f"Columns: {num_cols}")
print(f"Shape tuple: {df.shape}\n")

# 4. Display column names and data types
# df.dtypes reveals the inferred data type for each column (e.g., 'object' for strings)
print("=" * 60)
print("4. COLUMN NAMES AND DATA TYPES (dtypes)")
print("=" * 60)
print(df.dtypes)
print()

# 5. Count each category using value_counts() on the 'label' column
# value_counts() tallies the frequency of each distinct value in a Series
print("=" * 60)
print("5. CATEGORY COUNTS (value_counts() on 'label')")
print("=" * 60)
print(df["label"].value_counts())
print()

# 6. Check for missing values using isnull().sum()
# df.isnull() creates a boolean mask (True for missing / NaN values),
# and .sum() counts the total number of missing values per column.
print("=" * 60)
print("6. MISSING VALUES CHECK (isnull().sum())")
print("=" * 60)
print(df.isnull().sum())
print("=" * 60)
