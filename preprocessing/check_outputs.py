from pathlib import Path
import numpy as np

folder = Path("outputs/INCLUDE_full")
files = list(folder.glob("*.npz"))
no_hands = []

for f in files:
    mask = np.load(f)["mask"]
    if not mask[:, 33:75].any():      # neither hand found in any frame
        no_hands.append(f.name)

print("Files:", len(files))
print("Videos with no hands at all:", len(no_hands))
for name in no_hands[:20]:
    print("  ", name)