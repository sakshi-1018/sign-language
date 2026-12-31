import pandas as pd

meta = "datasets/INCLUDE/metadata/"
for split in ["train", "val", "test"]:
    df = pd.read_parquet(meta + f"{split}-00000-of-00001.parquet")
    print("\n", split, "rows:", len(df), "unique videos:", df["video_path"].nunique())
    print(df["include_50"].value_counts())