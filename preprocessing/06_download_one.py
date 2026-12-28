import pandas as pd
import requests
from remotezip import RemoteZip

# 1. Your map of which video is inside which zip
mapping = pd.read_csv("datasets/INCLUDE/metadata/sample_archive_mapping.csv")
row = mapping.iloc[0]   # just the first video

# 2. Ask Zenodo for the download link of each zip
record = requests.get("https://zenodo.org/api/records/4010759").json()
urls = {f["key"]: f["links"]["self"] for f in record["files"]}

# 3. Pull that one video out, without downloading the whole zip
with RemoteZip(urls[row["archive"]]) as z:
    z.extract(row["zip_path"], "datasets/INCLUDE/raw_videos")

print("Sign:", row["label"])
print("Saved:", row["zip_path"])