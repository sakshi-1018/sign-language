import pandas as pd

def clean(text):                      # ignore capitals, punctuation, extra spaces
    text = str(text).lower()
    text = "".join(c for c in text if c.isalnum())
    return " ".join(text.split())

g = pd.read_csv("datasets/ISL_CSLTR/corpus_csv_files/ISL Corpus sign glosses.csv")
g.columns = g.columns.str.strip()
glosses = {clean(s): str(w).strip().replace("CONGRATULATIIONS", "CONGRATULATIONS")
           for s, w in zip(g["Sentence"], g["SIGN GLOSSES"])}

path = "outputs/ISL_CSLTR/manifest.csv"
manifest = pd.read_csv(path)
manifest["glosses"] = manifest["sentence"].map(lambda s: glosses.get(clean(s)))
manifest.to_csv(path, index=False)

missing = manifest[manifest["glosses"].isna()]["sentence"].unique()
print("Videos with glosses:", manifest["glosses"].notna().sum(), "of", len(manifest))
print("Sentences with no match:", list(missing))