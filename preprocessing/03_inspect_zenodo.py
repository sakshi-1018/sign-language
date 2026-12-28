import json
from urllib.request import urlopen

url = "https://zenodo.org/api/records/4010759"

with urlopen(url) as response:
    record = json.loads(response.read())

print("Dataset:", record["metadata"]["title"])
print("\nAvailable files:\n")

for file in record["files"]:
    print("Name:", file["key"])
    print("Size (GB):", round(file["size"] / (1024 ** 3), 2))
    print("Download URL:", file["links"]["self"])
    print("-" * 50)