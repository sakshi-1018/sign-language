import pandas as pd
from pathlib import Path

# Location of metadata files
metadata_path = Path("datasets/INCLUDE/metadata")

# Read the three dataset splits
train = pd.read_parquet(metadata_path / "train-00000-of-00001.parquet")
val = pd.read_parquet(metadata_path / "val-00000-of-00001.parquet")
test = pd.read_parquet(metadata_path / "test-00000-of-00001.parquet")

# Display basic information
print("\nTRAIN DATA")
print(train.head())
print(train.info())

print("\nVALIDATION DATA")
print(val.head())
print(val.info())

print("\nTEST DATA")
print(test.head())
print(test.info())

# Combine splits for dataset exploration
data = pd.concat([train, val, test], ignore_index=True)

print("\nTOTAL DATASET INFORMATION")
print("Total videos:", len(data))
print("Total columns:", len(data.columns))

print("\nColumn names:")
print(data.columns.tolist())

print("\nNumber of unique signs:")
print(data["label"].nunique())

print("\nNumber of categories:")
print(data["parent_label"].nunique())

print("\nINCLUDE-50 distribution:")
print(data["include_50"].value_counts())

print("\nVideos per category:")
print(data["parent_label"].value_counts())

print("\nMissing values:")
print(data.isnull().sum())

# Save combined metadata for further exploration
data.to_csv(metadata_path / "combined_metadata.csv", index=False)

print("\nMetadata inspection completed!")
