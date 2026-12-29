
import pandas as pd
import requests
from remotezip import RemoteZip
from pathlib import Path

metadata_path = Path("datasets/INCLUDE/metadata")
sample = pd.read_csv(metadata_path / "selected_sample.csv")

# Get the list of available Zenodo archives
api_url = "https://zenodo.org/api/records/4010759"
response = requests.get(api_url)
response.raise_for_status()

record = response.json()

archives = [
    file for file in record["files"]
    if file["key"].endswith(".zip")
]

results = []

# Only inspect archives belonging to selected categories
categories = sample["parent_label"].unique()

for category in categories:

    category_archives = [
        archive for archive in archives
        if archive["key"].startswith(category + "_")
    ]

    print(f"\nSearching category: {category}")

    for archive in category_archives:

        name = archive["key"]
        url = archive["links"]["self"]

        print("Checking:", name)

        try:
            with RemoteZip(url) as zip_file:
                zip_names = zip_file.namelist()

            for _, row in sample[
                sample["parent_label"] == category
            ].iterrows():

                target = row["video_path"].replace("\\", "/").lstrip("./").casefold()

                matches = [
                    item for item in zip_names
                    if item.replace("\\", "/").casefold().endswith(target)
                ]

                if matches:
                    for match in matches:
                        results.append({
                            "label": row["label"],
                            "parent_label": category,
                            "video_path": row["video_path"],
                            "archive": name,
                            "zip_path": match
                        })

        except Exception as error:
            print("Could not inspect", name, ":", error)

# Save archive mapping
output = pd.DataFrame(results)
output.to_csv(
    metadata_path / "sample_archive_mapping.csv",
    index=False
)

print("\nSEARCH COMPLETED")
print("Matched entries:", len(output))
print(output.to_string(index=False))
print("\nMapping saved!")
