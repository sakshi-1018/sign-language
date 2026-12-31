import pandas as pd

meta = "datasets/INCLUDE/metadata/"
parts = []
for split in ["test", "val", "train"]:
    df = pd.read_parquet(meta + f"{split}-00000-of-00001.parquet")
    df = df[df["include_50"] == False]                             # full split only
    df = df[df["label"] == df["video_path"].str.split("/").str[-2]]  # drop wrong labels
    df["split"] = split
    parts.append(df[["video_path", "split"]])

splits = pd.concat(parts).drop_duplicates()
print("Videos in more than one split:", splits["video_path"].duplicated().sum())
splits = splits.drop_duplicates("video_path")

path = "outputs/INCLUDE_full/manifest.csv"
manifest = pd.read_csv(path).drop(columns="split", errors="ignore")
manifest = manifest.merge(splits, on="video_path", how="left")
manifest.to_csv(path, index=False)

print(manifest["split"].value_counts(dropna=False))