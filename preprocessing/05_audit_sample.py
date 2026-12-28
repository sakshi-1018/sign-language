import pandas as pd
from pathlib import Path

path = Path("datasets/INCLUDE/metadata")

files = [
    "train-00000-of-00001.parquet",
    "val-00000-of-00001.parquet",
    "test-00000-of-00001.parquet"
]

data = pd.concat(
    [pd.read_parquet(path / f) for f in files],
    ignore_index=True
)

sample = pd.read_csv(path / "selected_sample.csv")

print("DUPLICATE VIDEO PATHS IN FULL DATASET:")
duplicates = data[data.duplicated("video_path", keep=False)]
print(duplicates[["label", "parent_label", "video_path"]].to_string(index=False))

print("\nSELECTED SAMPLE:")
print(sample[["label", "parent_label", "video_path"]].to_string(index=False))

print("\nDUPLICATE PATHS IN SAMPLE:")
print(sample[sample.duplicated("video_path", keep=False)])