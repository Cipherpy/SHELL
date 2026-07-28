"""
For the highest- and lowest-separation ID-test species, genus, and family
identified in silhouette_summary_by_taxon.csv, find each taxon's nearest
competing taxon at the same rank.

Nearest competing taxon
------------------------
For a taxon T, the nearest competing taxon is the other taxon U (same rank,
dataset_source == "test") that minimises the mean pairwise Euclidean
distance between T's image embeddings and U's image embeddings, computed in
the original 256-D DINOv2 embedding space. This is the same "distance to
the nearest other cluster" quantity that drives the b(i) term of the
silhouette score, averaged over every image of T -- i.e. the cluster T is
most easily confused with.

Selection rule (same as plot_highest_lowest_id_<rank>_tsne.py)
----------------------------------------------------------------
- dataset_source == "test"
- eligible_min_10_images == True
- n_images >= 10
- highest/lowest mean Euclidean silhouette, 10 taxa per side, per rank

Required files
---------------
1. merged_silhouette_per_image.csv
2. silhouette_summary_by_taxon.csv
3. dinov2_test_taxonomy_embeddings.csv

Output
------
- nearest_competing_taxa.csv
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
TAXON_SUMMARY_CSV = Path("/media/cmlre/Hod/mollusc/M1/silhouette_scores/silhouette_summary_by_taxon.csv")
EMBEDDING_CSV = Path("/media/cmlre/Hod/mollusc/M1/embedding_csvs/dinov2_test_taxonomy_embeddings.csv")

OUTPUT_CSV = Path("/media/cmlre/Hod/mollusc/M1/silhouette_scores/nearest_competing_taxa.csv")

N_PER_GROUP = 10
MIN_IMAGES = 10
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


def as_boolean(series: pd.Series) -> pd.Series:
    """Robustly interpret a CSV boolean column."""
    if pd.api.types.is_bool_dtype(series):
        return series

    return (
        series.astype(str)
        .str.strip()
        .str.casefold()
        .isin({"true", "1", "yes"})
    )


def load_and_merge() -> pd.DataFrame:
    """
    Merge corrected per-image taxonomy/silhouettes with the original
    embedding vectors using unique specimen_id, restricted to the ID-test
    domain.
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


def select_taxa(rank: str) -> pd.DataFrame:
    """
    Select the highest and lowest eligible ID-test taxa for one rank,
    directly from silhouette_summary_by_taxon.csv.
    """
    summary = pd.read_csv(TAXON_SUMMARY_CSV)

    required = {
        "dataset_source",
        "rank",
        "taxon",
        "n_images",
        "mean_euclidean_silhouette",
        "eligible_min_10_images",
    }
    missing = required.difference(summary.columns)

    if missing:
        raise ValueError(f"{TAXON_SUMMARY_CSV.name} is missing: {sorted(missing)}")

    eligible = summary[
        (summary["dataset_source"] == "test")
        & (summary["rank"] == rank)
        & as_boolean(summary["eligible_min_10_images"])
        & (summary["n_images"] >= MIN_IMAGES)
        & summary["mean_euclidean_silhouette"].notna()
    ].copy()

    if len(eligible) < 2 * N_PER_GROUP:
        raise ValueError(f"Too few eligible {rank} taxa for the requested top/bottom groups.")

    highest = eligible.nlargest(N_PER_GROUP, "mean_euclidean_silhouette").copy()
    lowest = eligible.nsmallest(N_PER_GROUP, "mean_euclidean_silhouette").copy()

    highest["selection_group"] = "highest"
    lowest["selection_group"] = "lowest"

    return pd.concat([highest, lowest], ignore_index=True)


def nearest_competing_taxon(
    taxon: str,
    taxon_column: str,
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
        raise ValueError(f"No competing {taxon_column} found for {taxon!r}.")

    return best_competitor, best_distance, best_n_images


def compute_nearest_competitors(rank: str, id_data: pd.DataFrame) -> pd.DataFrame:
    """
    For every selected (highest/lowest) taxon at one rank, find its nearest
    competing taxon among all ID-test taxa at that same rank.
    """
    taxon_column = f"{rank}_true"
    selected = select_taxa(rank)

    embeddings_by_taxon = {
        taxon: np.vstack(group["embedding_vector"].to_numpy())
        for taxon, group in id_data.groupby(taxon_column)
    }

    records = []

    for row in selected.itertuples(index=False):
        taxon = row.taxon

        if taxon not in embeddings_by_taxon:
            raise ValueError(f"Selected {rank} is absent from per-image data: {taxon}")

        competitor, distance, competitor_n_images = nearest_competing_taxon(
            taxon,
            taxon_column,
            embeddings_by_taxon,
        )

        records.append(
            {
                "rank": rank,
                "selection_group": row.selection_group,
                "taxon": taxon,
                "n_images": int(row.n_images),
                "mean_euclidean_silhouette": float(row.mean_euclidean_silhouette),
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
        ["rank", "selection_group", "mean_euclidean_silhouette"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    results.to_csv(OUTPUT_CSV, index=False)

    for rank in RANKS:
        for group in ("highest", "lowest"):
            subset = results[
                (results["rank"] == rank) & (results["selection_group"] == group)
            ]

            print(f"\n{group.capitalize()} ID-test {rank}:")
            print(
                subset[
                    [
                        "taxon",
                        "n_images",
                        "mean_euclidean_silhouette",
                        "nearest_competing_taxon",
                        "mean_distance_to_nearest_competing_taxon",
                    ]
                ].to_string(index=False)
            )

    print(f"\nOutput: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
