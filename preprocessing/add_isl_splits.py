import hashlib
import numpy as np
import pandas as pd

folder = "outputs/ISL_CSLTR/"
m = pd.read_csv(folder + "manifest.csv")

# Identical copies of a video get the same ID, so they stay in the same split
m["id"] = [hashlib.md5(np.load(folder + f)["keypoints"].tobytes()).hexdigest()
           for f in m["file"]]

rng = np.random.default_rng(42)          # fixed seed = same split every time
split = {}
for sentence, group in m.groupby("sentence"):
    ids = sorted(i for i in group["id"].unique() if i not in split)
    rng.shuffle(ids)
    n = max(1, round(len(ids) * 0.15)) if len(ids) >= 3 else 0
    for k, i in enumerate(ids):
        split[i] = "test" if k < n else "val" if k < 2 * n else "train"

m["split"] = m["id"].map(split)
print("Identical copies found:", m["id"].duplicated().sum())
m.drop(columns="id").to_csv(folder + "manifest.csv", index=False)
print(m["split"].value_counts())