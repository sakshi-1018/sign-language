import pandas as pd
from pathlib import Path

metadata_path = Path("datasets/INCLUDE/metadata")

files = [
    "train-00000-of-00001.parquet",
    "val-00000-of-00001.parquet",
    "test-00000-of-00001.parquet"
]

data = pd.concat(
    [pd.read_parquet(metadata_path / file) for file in files],
    ignore_index=True
)

# Select one video per category first
sample = data.groupby("parent_label", group_keys=False).head(1)

# Add more videos until we have 20
remaining = data.drop(sample.index)
sample = pd.concat([sample, remaining]).head(20)

# Save selected video paths and labels
sample.to_csv(
    metadata_path / "selected_sample.csv",
    index=False
)

print("Selected videos:", len(sample))
print(sample[["parent_label", "label", "video_path"]].to_string(index=False))
print("\nSample selection saved!")