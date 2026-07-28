"""
For every true species, genus, and family in merged_silhouette_per_image.csv,
find its nearest competing taxon at the same rank.

Nearest competing taxon
------------------------
For a taxon T, the nearest competing taxon is the other taxon U (same rank,
dataset_source == "test") that minimises the mean pairwise Euclidean
distance between T's image embeddings and U's image embeddings, computed in
the original 256-D DINOv2 embedding space. This is the same "distance to
the nearest other cluster" quantity that drives the b(i) term of the
silhouette score -- i.e. the cluster T is most easily confused with.

Unlike nearest_competing_taxa.py (which is restricted to the top/bottom 10
highest- and lowest-separation taxa per rank), this script covers every
taxon at every rank that has at least one image in the test domain.

Required files
---------------
1. merged_silhouette_per_image.csv
2. dinov2_test_taxonomy_embeddings.csv

Output
------
- nearest_taxa_all.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


# ---------------------------------------------------------------------
# User settings
# ---------------------------------------------------------------------

PER_IMAGE_CSV = Path("/media/cmlre/Hod/mollusc/M1/silhouette_scores/merged_silhouette_per_image.csv")
EMBEDDING_CSV = Path("/media/cmlre/Hod/mollusc/M1/embedding_csvs/dinov2_test_taxonomy_embeddings.csv")

OUTPUT_CSV = Path("/media/cmlre/Hod/mollusc/M1/silhouette_scores/nearest_taxa_all.csv")

RANKS = ("species", "genus", "family")


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def parse_embedding(value: object) -> np.ndarray:
    """Parse one embedding stored as a CSV string."""
    text = str(value).strip()

    if len(text) >= 2 and text[0] in "[(" and text[-1] in "])":
        text = text[1:-1]

    vector = np.fromstring(text, sep=",", dtype=np.float32)

    if vector.size == 0:
        vector = np.fromstring(text, sep=" ", dtype=np.float32)

    if vector.ndim != 1 or vector.size == 0:
        raise ValueError(f"Could not parse embedding: {value!r}")

    if not np.isfinite(vector).all():
        raise ValueError("Embedding contains NaN or infinite values.")

    return vector


def load_and_merge() -> pd.DataFrame:
    """
    Merge per-image taxonomy/silhouettes with the original embedding
    vectors using unique specimen_id, restricted to the test domain.
    """
    per_image = pd.read_csv(PER_IMAGE_CSV)
    embeddings = pd.read_csv(
        EMBEDDING_CSV,
        usecols=["specimen_id", "embedding"],
    )

    required_per_image = {
        "specimen_id",
        "dataset_source",
        "species_true",
        "genus_true",
        "family_true",
    }
    missing = required_per_image.difference(per_image.columns)

    if missing:
        raise ValueError(f"{PER_IMAGE_CSV.name} is missing: {sorted(missing)}")

    if not per_image["specimen_id"].is_unique:
        raise ValueError("specimen_id is not unique in merged_silhouette_per_image.csv.")

    if not embeddings["specimen_id"].is_unique:
        raise ValueError("specimen_id is not unique in the embedding CSV.")

    merged = per_image.merge(
        embeddings,
        on="specimen_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = merged["_merge"] != "both"

    if unmatched.any():
        examples = merged.loc[unmatched, ["specimen_id", "_merge"]].head(10)
        raise ValueError(
            f"{int(unmatched.sum())} rows lack embeddings:\n"
            + examples.to_string(index=False)
        )

    merged = merged.drop(columns="_merge")
    merged = merged[merged["dataset_source"] == "test"].reset_index(drop=True)

    vectors = [parse_embedding(value) for value in merged["embedding"]]
    dimensions = {vector.size for vector in vectors}

    if len(dimensions) != 1:
        raise ValueError(f"Inconsistent embedding dimensions: {sorted(dimensions)}")

    merged["embedding_vector"] = vectors

    return merged


def nearest_competing_taxon(
    taxon: str,
    embeddings_by_taxon: dict[str, np.ndarray],
) -> tuple[str, float, int]:
    """
    Find the other taxon (same rank) whose images are, on average, closest
    in embedding space to this taxon's images.
    """
    own_embeddings = embeddings_by_taxon[taxon]

    best_competitor = None
    best_distance = np.inf
    best_n_images = 0

    for other_taxon, other_embeddings in embeddings_by_taxon.items():
        if other_taxon == taxon:
            continue

        mean_distance = float(
            cdist(own_embeddings, other_embeddings, metric="euclidean").mean()
        )

        if mean_distance < best_distance:
            best_competitor = other_taxon
            best_distance = mean_distance
            best_n_images = other_embeddings.shape[0]

    if best_competitor is None:
        raise ValueError(f"No competing taxon found for {taxon!r} -- it is the only taxon at this rank.")

    return best_competitor, best_distance, best_n_images


def compute_nearest_competitors(rank: str, id_data: pd.DataFrame) -> pd.DataFrame:
    """
    For every taxon at one rank, find its nearest competing taxon among all
    other test-domain taxa at that same rank.
    """
    taxon_column = f"{rank}_true"

    embeddings_by_taxon = {
        taxon: np.vstack(group["embedding_vector"].to_numpy())
        for taxon, group in id_data.groupby(taxon_column)
    }

    records = []

    for taxon, own_embeddings in embeddings_by_taxon.items():
        n_images = own_embeddings.shape[0]

        if len(embeddings_by_taxon) < 2:
            competitor, distance, competitor_n_images = None, np.nan, 0
        else:
            competitor, distance, competitor_n_images = nearest_competing_taxon(
                taxon,
                embeddings_by_taxon,
            )

        records.append(
            {
                "rank": rank,
                "taxon": taxon,
                "n_images": int(n_images),
                "nearest_competing_taxon": competitor,
                "nearest_competing_taxon_n_images": competitor_n_images,
                "mean_distance_to_nearest_competing_taxon": distance,
            }
        )

    return pd.DataFrame.from_records(records)


def main() -> None:
    id_data = load_and_merge()

    results = pd.concat(
        [compute_nearest_competitors(rank, id_data) for rank in RANKS],
        ignore_index=True,
    )

    results = results.sort_values(
        ["rank", "mean_distance_to_nearest_competing_taxon"],
        ascending=[True, True],
    ).reset_index(drop=True)

    results.to_csv(OUTPUT_CSV, index=False)

    for rank in RANKS:
        subset = results[results["rank"] == rank]
        print(f"\n{rank.capitalize()} ({len(subset)} taxa):")
        print(
            subset.head(10)[
                [
                    "taxon",
                    "n_images",
                    "nearest_competing_taxon",
                    "mean_distance_to_nearest_competing_taxon",
                ]
            ].to_string(index=False)
        )

    print(f"\nOutput: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
