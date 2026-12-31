from pathlib import Path

root = Path("datasets/ISL_CSLTR")
videos = [p for p in root.rglob("*") if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}]
sheets = [p for p in root.rglob("*") if p.suffix.lower() in {".csv", ".xlsx", ".xls", ".txt"}]

print("Videos:", len(videos))
for p in videos[:10]:
    print("  ", p.relative_to(root))

print("Label files:")
for p in sheets[:20]:
    print("  ", p.relative_to(root))