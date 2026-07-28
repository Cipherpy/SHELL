from pathlib import Path

ROOT = Path("/gpu_das_hdd/reshma/Mollusc/Public_dataset")          # parent directory containing the folders
DRY_RUN = False            # change to False to actually rename
RECURSIVE = False         # change to True to rename subfolders too

folders = ROOT.rglob("*") if RECURSIVE else ROOT.iterdir()

folders = [p for p in folders if p.is_dir() and "_" in p.name]

# Rename deepest folders first if recursive
folders.sort(key=lambda p: len(p.parts), reverse=True)

for folder in folders:
    new_name = folder.name.replace("_", " ")
    new_path = folder.with_name(new_name)

    if new_path.exists():
        print(f"Skipping: {folder} -> {new_path} already exists")
        continue

    print(f"Rename: {folder} -> {new_path}")

    if not DRY_RUN:
        folder.rename(new_path)