import sys, shutil, tempfile
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import numpy as np
import pandas as pd
import requests

from extract import extract
from normalize import normalize

OUT = Path("outputs/INCLUDE_full")
OUT.mkdir(parents=True, exist_ok=True)
meta = pd.read_csv("datasets/INCLUDE/metadata/combined_metadata_clean.csv")

def out_file(video_path):
    return OUT / (video_path.replace("/", "__").rsplit(".", 1)[0] + ".npz")

def key(path):                       # "category/sign/video", ignoring capitals
    return "/".join(path.split("/")[-3:]).casefold()

wanted = {key(p): p for p in meta["video_path"]}
category = sys.argv[1] if len(sys.argv) > 1 else ""   # "" means everything

record = requests.get("https://zenodo.org/api/records/4010759").json()
archives = [f for f in record["files"]
            if f["key"].endswith(".zip") and f["key"].startswith(category)]

for n, f in enumerate(archives, 1):
    print(f"\n=== Zip {n}/{len(archives)}: {f['key']} ===")
    finished = OUT / (f["key"] + ".done")
    if finished.exists():
        continue
    try:
        with tempfile.TemporaryDirectory(dir=".") as tmp:   # deleted afterwards
            zip_path = Path(tmp) / f["key"]
            urlretrieve(f["links"]["self"], zip_path)
            failed = 0
            with ZipFile(zip_path) as z:
                for member in z.namelist():
                    video_path = wanted.get(key(member))
                    if video_path is None or out_file(video_path).exists():
                        continue
                    try:
                        video = Path(z.extract(member, tmp))
                        points, mask = normalize(*extract(video))
                        part = OUT / "unfinished.tmp.npz"
                        np.savez_compressed(part, keypoints=points, mask=mask)
                        part.replace(out_file(video_path))  # only complete files
                        video.unlink()
                        print("  saved", video_path)
                    except Exception as error:
                        failed += 1
                        print("  FAILED", video_path, repr(error))
            if failed == 0:
                finished.touch()
    except Exception as error:
        print("  ZIP FAILED:", repr(error))

# The list your teammates load
meta["file"] = [out_file(p).name for p in meta["video_path"]]
done = meta[[(OUT / name).exists() for name in meta["file"]]]
done.to_csv(OUT / "manifest.csv", index=False)
print(f"\nSaved so far: {len(done)} of {len(meta)}")