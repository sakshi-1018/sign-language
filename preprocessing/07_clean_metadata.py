import pandas as pd

folder = "datasets/INCLUDE/metadata/"

for name in ["combined_metadata", "selected_sample"]:
    df = pd.read_csv(folder + name + ".csv")

    # "Places/26. University/MVI_3376.MOV" -> "26. University"
    true_label = df["video_path"].str.split("/").str[-2]

    # Keep rows where the label agrees with the folder
    df = df[df["label"] == true_label]

    # One row per video (True wins for include_50)
    df = df.sort_values("include_50", ascending=False)
    df = df.drop_duplicates("video_path")

    df.to_csv(folder + name + "_clean.csv", index=False)
    print(name, "->", len(df), "videos,", df["label"].nunique(), "signs")