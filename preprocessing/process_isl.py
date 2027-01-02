from pathlib import Path
import numpy as np
import pandas as pd

from extract import extract
from normalize import normalize

ROOT = Path("datasets/ISL_CSLTR")
OUT = Path("outputs/ISL_CSLTR")
OUT.mkdir(parents=True, exist_ok=True)

videos = sorted(p for p in ROOT.rglob("*") if p.suffix.lower() in {".mp4", ".mov"})
done = []

for i, video in enumerate(videos, 1):
    sentence = video.parent.name             # folder name = the sentence
    name = f"{sentence}__{video.name}.npz"
    print(f"[{i}/{len(videos)}] {sentence}")
    try:
        if not (OUT / name).exists():        # skip finished ones on re-runs
            points, mask = normalize(*extract(video))
            part = OUT / "unfinished.tmp.npz"
            np.savez_compressed(part, keypoints=points, mask=mask)
            part.replace(OUT / name)
        done.append({"file": name, "sentence": sentence})
    except Exception as error:
        print("   FAILED:", video.name, repr(error))

pd.DataFrame(done).to_csv(OUT / "manifest.csv", index=False)
print(f"\nSaved {len(done)} of {len(videos)}")