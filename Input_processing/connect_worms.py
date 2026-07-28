import time
import requests
import pandas as pd
from tqdm import tqdm

INPUT_CSV = "/home/reshma/Mollusc_AI/Input_processing/image_taxonomy_metadata_test.csv"
OUTPUT_CSV = "image_taxonomy_metadata_worms_filled_test.csv"

WORMS_BASE_URL = "https://www.marinespecies.org/rest"
SLEEP_SECONDS = 0.2


def get_worms_record(species_name):
    """
    Query WoRMS using a species name and return the best taxonomic record.
    """

    if pd.isna(species_name) or str(species_name).strip() == "":
        return None

    species_name = str(species_name).strip()

    url = f"{WORMS_BASE_URL}/AphiaRecordsByName/{species_name}"

    params = {
        "like": "false",
        "marine_only": "false",
        "offset": 1,
    }

    try:
        response = requests.get(url, params=params, timeout=20)

        if response.status_code != 200:
            return None

        records = response.json()

        if not records:
            return None

        # Prefer accepted exact species-level record
        accepted_records = [
            r for r in records
            if r.get("status") == "accepted"
        ]

        if accepted_records:
            return accepted_records[0]

        # Otherwise return first available record
        return records[0]

    except Exception as e:
        print(f"Error for {species_name}: {e}")
        return None


def extract_taxonomy(record):
    """
    Extract useful taxonomy fields from a WoRMS AphiaRecord.
    """

    if record is None:
        return {
            "accepted_species_name": "",
            "aphia_id_or_gbif_taxon_id": "",
            "genus": "",
            "family": "",
            "order": "",
            "class": "",
        }

    return {
        "accepted_species_name": record.get("valid_name", "") or record.get("scientificname", ""),
        "aphia_id_or_gbif_taxon_id": record.get("valid_AphiaID", "") or record.get("AphiaID", ""),
        "genus": record.get("genus", ""),
        "family": record.get("family", ""),
        "order": record.get("order", ""),
        "class": record.get("class", ""),
    }


df = pd.read_csv(INPUT_CSV)

required_columns = [
    "image_id",
    "dataset_source",
    "raw_species_name",
    "accepted_species_name",
    "aphia_id_or_gbif_taxon_id",
    "genus",
    "family",
    "order",
    "class",
]

for col in required_columns:
    if col not in df.columns:
        df[col] = ""

# Query only unique species names to avoid repeated API calls
unique_species = (
    df["raw_species_name"]
    .dropna()
    .astype(str)
    .str.strip()
    .unique()
)

taxonomy_cache = {}

for species_name in tqdm(unique_species, desc="Querying WoRMS"):
    record = get_worms_record(species_name)
    taxonomy_cache[species_name] = extract_taxonomy(record)
    time.sleep(SLEEP_SECONDS)

# Fill dataframe
for idx, row in df.iterrows():
    raw_name = str(row["raw_species_name"]).strip()

    if raw_name in taxonomy_cache:
        taxonomy = taxonomy_cache[raw_name]

        df.at[idx, "accepted_species_name"] = taxonomy["accepted_species_name"]
        df.at[idx, "aphia_id_or_gbif_taxon_id"] = taxonomy["aphia_id_or_gbif_taxon_id"]
        df.at[idx, "genus"] = taxonomy["genus"]
        df.at[idx, "family"] = taxonomy["family"]
        df.at[idx, "order"] = taxonomy["order"]
        df.at[idx, "class"] = taxonomy["class"]

df.to_csv(OUTPUT_CSV, index=False)

print(f"Saved filled CSV to: {OUTPUT_CSV}")
print(f"Total images: {len(df)}")
print(f"Unique species queried: {len(unique_species)}")