from pathlib import Path
import numpy as np
import pandas as pd
import requests
from remotezip import RemoteZip

from extract import extract
from normalize import normalize

META = Path("datasets/INCLUDE/metadata")
RAW = Path("datasets/INCLUDE/raw_videos")
OUT = Path("outputs/INCLUDE")
OUT.mkdir(parents=True, exist_ok=True)

sample = pd.read_csv(META / "selected_sample_clean.csv")
mapping = pd.read_csv(META / "sample_archive_mapping.csv")
mapping = mapping.drop_duplicates("video_path").set_index("video_path")

record = requests.get("https://zenodo.org/api/records/4010759").json()
urls = {f["key"]: f["links"]["self"] for f in record["files"]}

done = []
for i, row in enumerate(sample.itertuples(), 1):
    print(f"[{i}/{len(sample)}] {row.label}")
    try:
        info = mapping.loc[row.video_path]
        video = RAW / info["zip_path"]
        if not video.exists():                      # download only once
            with RemoteZip(urls[info["archive"]]) as z:
                z.extract(info["zip_path"], RAW)

        points, mask = extract(video)
        points, mask = normalize(points, mask)

        # Folder names in the filename, so MVI numbers can't clash
        name = row.video_path.replace("/", "__").rsplit(".", 1)[0] + ".npz"
        np.savez_compressed(OUT / name, keypoints=points, mask=mask)

        done.append({
            "file": name,
            "label": row.label,
            "frames": len(points),
            "left_hand": mask[:, 33].mean().round(2),
            "right_hand": mask[:, 54].mean().round(2),
        })
    except Exception as error:
        print("   FAILED:", repr(error))            # carry on with the rest

pd.DataFrame(done).to_csv(OUT / "manifest.csv", index=False)
print(f"\nDone: {len(done)} of {len(sample)}")