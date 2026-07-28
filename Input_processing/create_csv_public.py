import pandas as pd
from pathlib import Path

# Folder structure example:
# dataset/
#   public_7000/
#     Species name/
#       img1.jpg
#   local_100/
#     Species name/
#       img2.jpg

ROOT = Path("/gpu_das_hdd/reshma/Mollusc")
OUTPUT_CSV = "image_taxonomy_metadata_ood.csv"

rows = []

for dataset_source in ["mollusc_ood"]:
    source_dir = ROOT / dataset_source

    for species_dir in source_dir.iterdir():
        if not species_dir.is_dir():
            continue

        raw_species_name = species_dir.name

        for img_path in species_dir.glob("*"):
            if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"]:
                continue

            rows.append({
                "image_id": img_path.name,
                "dataset_source": dataset_source,
                "raw_species_name": raw_species_name,
                "accepted_species_name": "",
                "aphia_id_or_gbif_taxon_id": "",
                "genus": "",
                "family": "",
                "order": "",
                "class": "",
            })

df = pd.DataFrame(rows)

df.to_csv(OUTPUT_CSV, index=False)

print(f"Saved {len(df)} rows to {OUTPUT_CSV}")