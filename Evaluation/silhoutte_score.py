"""
Nearest-taxon analysis for DINOv2 mollusc embeddings.

WHAT THIS ADDS TO YOUR EXISTING SCRIPT
--------------------------------------
sklearn's silhouette_samples computes b(i) -- the mean distance from image i
to the nearest OTHER taxon -- but discards which taxon that was.

This script recomputes the silhouette by hand so it can keep that identity.
For every species / genus / family you get:

    * mean silhouette (same number your other script produces)
    * mean_within_distance   how spread out the taxon's own images are
    * nearest_taxon          the single most confusable other taxon
    * distance_to_nearest    mean distance to that taxon's images
    * separation_ratio       distance_to_nearest / mean_within_distance
                             > 1.0 = separated, ~1.0 = touching, < 1.0 = fused
    * modal_nearest_taxon    per-image majority vote (robust to outliers)
    * quality_band           plain-language verdict

PREREQUISITE
------------
Run your merge/silhouette script first. This one reads its per-image output
so the WoRMS-corrected labels and the validated merge are reused, not redone.

OUTPUTS
-------
1. taxon_cluster_quality.csv        one row per taxon -- the main table
2. taxon_nearest_top3.csv           top 3 confusable neighbours per taxon
3. per_image_nearest_taxon.csv      per-image silhouette + nearest taxon
4. distance_matrix_<rank>_<domain>.csv   full taxon x taxon mean distances
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances_chunked


# ---------------------------------------------------------------------
# File paths -- edit these to match your machine
# ---------------------------------------------------------------------

EMBEDDING_CSV = Path(
    "/media/cmlre/Hod/mollusc/M1/embedding_csvs/dinov2_test_taxonomy_embeddings.csv"
)
PER_IMAGE_CSV = Path(
    "/media/cmlre/Hod/mollusc/M1/silhouette_scores/merged_silhouette_per_image.csv"
)
OUTPUT_DIR = Path("/media/cmlre/Hod/mollusc/M1/silhouette_scores/")


# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------

# Set to False to reproduce your current Euclidean numbers exactly.
# Set to True to L2-normalise first, which makes Euclidean distance rank
# pairs identically to cosine distance -- usually the fairer choice for
# DINOv2 CLS features, because it removes raw vector-magnitude effects.
# Run it both ways and report whichever you can justify; do not mix them.
L2_NORMALISE = False

# Taxa with fewer images than this are still computed, but flagged as
# unreliable so they do not pollute your rankings in the paper.
MIN_IMAGES_FOR_REPORT = 10

# How much RAM (MB) the distance computation may use per chunk.
# Lower this if you hit memory errors on a large split.
WORKING_MEMORY_MB = 512

RANKS = [
    ("species", "species_true"),
    ("genus", "genus_true"),
    ("family", "family_true"),
]


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def parse_embedding(value: object) -> np.ndarray:
    """Convert an embedding stored as text into a 1-D NumPy array."""
    text = str(value).strip()

    if len(text) >= 2 and text[0] in "[(" and text[-1] in "])":
        text = text[1:-1]

    vector = np.fromstring(text, sep=",", dtype=np.float32)

    if vector.size == 0:
        vector = np.fromstring(text, sep=" ", dtype=np.float32)

    if vector.size == 0:
        raise ValueError(f"Could not parse embedding: {value!r}")

    if not np.isfinite(vector).all():
        raise ValueError("Embedding contains NaN or infinite values.")

    return vector


def mean_distance_to_every_class(
    features: np.ndarray,
    class_index: np.ndarray,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build an (n_images x n_classes) table.

    Cell [i, c] = mean Euclidean distance from image i to all images of
    class c. For the image's OWN class the image itself is excluded from
    the average, which is what the silhouette definition requires.

    Distances are computed in chunks so the full n x n matrix never has
    to exist in memory at once.
    """
    n_images = features.shape[0]

    # one-hot matrix: multiplying a distance chunk by this sums the
    # distances class by class in a single matrix product.
    one_hot = np.zeros((n_images, n_classes), dtype=np.float64)
    one_hot[np.arange(n_images), class_index] = 1.0
    class_counts = one_hot.sum(axis=0)

    distance_sums = np.zeros((n_images, n_classes), dtype=np.float64)

    row_start = 0
    for chunk in pairwise_distances_chunked(
        features,
        metric="euclidean",
        working_memory=WORKING_MEMORY_MB,
    ):
        row_stop = row_start + chunk.shape[0]
        distance_sums[row_start:row_stop] = chunk @ one_hot
        row_start = row_stop

    # Denominator: class size, minus one for the image's own class.
    denominator = np.repeat(class_counts[None, :], n_images, axis=0)
    denominator[np.arange(n_images), class_index] = (
        class_counts[class_index] - 1.0
    )

    with np.errstate(invalid="ignore", divide="ignore"):
        mean_distances = distance_sums / denominator

    # A singleton class divides by zero -- mark it undefined.
    mean_distances[~np.isfinite(mean_distances)] = np.nan

    return mean_distances, class_counts


def quality_band(score: float) -> str:
    """Turn a silhouette value into a plain-language verdict."""
    if pd.isna(score):
        return "undefined (fewer than 2 images)"
    if score >= 0.50:
        return "strong -- compact and well separated"
    if score >= 0.25:
        return "moderate -- separated but with overlap"
    if score >= 0.00:
        return "weak -- sits on the boundary"
    return "poor -- closer to another taxon than its own"


# ---------------------------------------------------------------------
# Core analysis for one dataset_source and one taxonomic rank
# ---------------------------------------------------------------------

def analyse_group(
    frame: pd.DataFrame,
    features: np.ndarray,
    rank: str,
    label_column: str,
    domain: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    labels = frame[label_column].astype(str).to_numpy()
    classes, class_index = np.unique(labels, return_inverse=True)
    n_classes = classes.size
    n_images = features.shape[0]

    if n_classes < 2:
        print(f"  Skipping {domain}/{rank}: fewer than two classes.")
        return None

    mean_distances, class_counts = mean_distance_to_every_class(
        features,
        class_index,
        n_classes,
    )

    rows = np.arange(n_images)

    # a(i): mean distance to the image's own taxon
    a_values = mean_distances[rows, class_index]

    # b(i): mean distance to the nearest OTHER taxon, and its identity
    other_classes = mean_distances.copy()
    other_classes[rows, class_index] = np.inf
    other_classes[np.isnan(other_classes)] = np.inf

    nearest_index = np.argmin(other_classes, axis=1)
    b_values = other_classes[rows, nearest_index]

    # silhouette, guarding against a zero denominator
    denominator = np.maximum(a_values, b_values)
    silhouette = np.full(n_images, np.nan, dtype=float)
    valid = denominator > 0
    silhouette[valid] = (
        b_values[valid] - a_values[valid]
    ) / denominator[valid]

    # Undefined for singleton classes, exactly as sklearn treats them.
    silhouette[class_counts[class_index] < 2] = np.nan

    per_image = pd.DataFrame(
        {
            "dataset_source": domain,
            "rank": rank,
            "image_id": frame["image_id"].to_numpy(),
            "specimen_id": frame["specimen_id"].to_numpy(),
            "taxon": labels,
            "silhouette": silhouette,
            "mean_distance_own_taxon": a_values,
            "nearest_other_taxon": classes[nearest_index],
            "mean_distance_nearest_taxon": b_values,
        }
    )

    # ---- taxon x taxon mean distance matrix -------------------------
    distance_frame = pd.DataFrame(mean_distances, columns=classes)
    distance_frame["__taxon__"] = labels
    matrix = (
        distance_frame.groupby("__taxon__")
        .mean()
        .reindex(index=classes, columns=classes)
    )
    matrix.index.name = "taxon"

    # ---- one summary row per taxon ----------------------------------
    silhouette_by_taxon = per_image.groupby("taxon")["silhouette"]
    vote_counts = (
        per_image.groupby(["taxon", "nearest_other_taxon"])
        .size()
        .rename("votes")
        .reset_index()
    )

    summary_rows = []
    top3_rows = []

    for position, taxon in enumerate(classes):
        within = matrix.loc[taxon, taxon]
        neighbours = matrix.loc[taxon].drop(labels=taxon).dropna()
        neighbours = neighbours.sort_values()

        nearest_taxon = None
        nearest_distance = np.nan
        separation_ratio = np.nan

        if not neighbours.empty:
            nearest_taxon = neighbours.index[0]
            nearest_distance = float(neighbours.iloc[0])
            if pd.notna(within) and within > 0:
                separation_ratio = nearest_distance / float(within)

            for place, (other, distance) in enumerate(
                neighbours.head(3).items(), start=1
            ):
                top3_rows.append(
                    {
                        "dataset_source": domain,
                        "rank": rank,
                        "taxon": taxon,
                        "neighbour_place": place,
                        "neighbour_taxon": other,
                        "mean_distance": float(distance),
                        "separation_ratio": (
                            float(distance) / float(within)
                            if pd.notna(within) and within > 0
                            else np.nan
                        ),
                    }
                )

        votes = vote_counts[vote_counts["taxon"] == taxon]
        modal_taxon = None
        modal_fraction = np.nan
        if not votes.empty:
            best = votes.loc[votes["votes"].idxmax()]
            modal_taxon = best["nearest_other_taxon"]
            modal_fraction = float(best["votes"]) / float(votes["votes"].sum())

        mean_silhouette = (
            float(silhouette_by_taxon.mean().get(taxon, np.nan))
            if taxon in silhouette_by_taxon.groups
            else np.nan
        )

        summary_rows.append(
            {
                "dataset_source": domain,
                "rank": rank,
                "taxon": taxon,
                "n_images": int(class_counts[position]),
                "mean_silhouette": mean_silhouette,
                "sd_silhouette": float(
                    silhouette_by_taxon.std().get(taxon, np.nan)
                ),
                "mean_within_distance": (
                    float(within) if pd.notna(within) else np.nan
                ),
                "nearest_taxon": nearest_taxon,
                "distance_to_nearest": nearest_distance,
                "separation_ratio": separation_ratio,
                "modal_nearest_taxon": modal_taxon,
                "modal_nearest_fraction": modal_fraction,
                "quality_band": quality_band(mean_silhouette),
                "reliable_sample_size": (
                    int(class_counts[position]) >= MIN_IMAGES_FOR_REPORT
                ),
            }
        )

    summary = pd.DataFrame(summary_rows)
    top3 = pd.DataFrame(top3_rows)

    return per_image, summary, top3, matrix


# ---------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # 1. Load the validated labels and the raw embeddings
    # -------------------------------------------------------------
    labels_df = pd.read_csv(PER_IMAGE_CSV)
    embeddings_df = pd.read_csv(
        EMBEDDING_CSV,
        usecols=["specimen_id", "embedding"],
    )

    merged = labels_df.merge(
        embeddings_df,
        on="specimen_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if (merged["_merge"] != "both").any():
        missing = int((merged["_merge"] != "both").sum())
        raise ValueError(
            f"{missing} rows in the per-image file have no embedding. "
            "Re-run the merge script first."
        )

    merged = merged.drop(columns="_merge").reset_index(drop=True)

    # -------------------------------------------------------------
    # 2. Parse embeddings into a matrix
    # -------------------------------------------------------------
    vectors = [parse_embedding(value) for value in merged["embedding"]]
    dimensions = {vector.size for vector in vectors}

    if len(dimensions) != 1:
        raise ValueError(
            f"Inconsistent embedding dimensions: {sorted(dimensions)}"
        )

    features = np.vstack(vectors).astype(np.float32, copy=False)

    if L2_NORMALISE:
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        features = features / norms
        print("Embeddings L2-normalised (Euclidean now ranks as cosine).")

    print(
        f"Loaded {features.shape[0]:,} embeddings "
        f"of dimension {features.shape[1]}."
    )

    # -------------------------------------------------------------
    # 3. Analyse every dataset_source x rank combination
    # -------------------------------------------------------------
    all_per_image = []
    all_summaries = []
    all_top3 = []

    for domain, domain_frame in merged.groupby("dataset_source", sort=False):
        domain_frame = domain_frame.reset_index(drop=True)
        row_positions = merged.index[
            merged["dataset_source"] == domain
        ].to_numpy()
        domain_features = features[row_positions]

        print(f"\n{domain}: {len(domain_frame):,} images")

        for rank, label_column in RANKS:
            result = analyse_group(
                frame=domain_frame,
                features=domain_features,
                rank=rank,
                label_column=label_column,
                domain=str(domain),
            )

            if result is None:
                continue

            per_image, summary, top3, matrix = result
            all_per_image.append(per_image)
            all_summaries.append(summary)
            all_top3.append(top3)

            matrix_path = (
                OUTPUT_DIR / f"distance_matrix_{rank}_{domain}.csv"
            )
            matrix.to_csv(matrix_path)

            n_taxa = summary.shape[0]
            print(f"  {rank}: {n_taxa} taxa -> {matrix_path.name}")

    # -------------------------------------------------------------
    # 4. Save combined outputs
    # -------------------------------------------------------------
    per_image_all = pd.concat(all_per_image, ignore_index=True)
    summary_all = pd.concat(all_summaries, ignore_index=True)
    top3_all = pd.concat(all_top3, ignore_index=True)

    summary_all = summary_all.sort_values(
        ["dataset_source", "rank", "mean_silhouette"],
        ascending=[True, True, False],
        na_position="last",
    )

    per_image_all.to_csv(
        OUTPUT_DIR / "per_image_nearest_taxon.csv", index=False
    )
    summary_all.to_csv(
        OUTPUT_DIR / "taxon_cluster_quality.csv", index=False
    )
    top3_all.to_csv(
        OUTPUT_DIR / "taxon_nearest_top3.csv", index=False
    )

    # -------------------------------------------------------------
    # 5. Console report
    # -------------------------------------------------------------
    report_columns = [
        "taxon",
        "n_images",
        "mean_silhouette",
        "nearest_taxon",
        "separation_ratio",
    ]

    for domain in summary_all["dataset_source"].unique():
        for rank, _ in RANKS:
            block = summary_all[
                (summary_all["dataset_source"] == domain)
                & (summary_all["rank"] == rank)
                & (summary_all["reliable_sample_size"])
                & (summary_all["mean_silhouette"].notna())
            ]

            if block.empty:
                continue

            print(
                f"\n=== {domain} / {rank} "
                f"(n >= {MIN_IMAGES_FOR_REPORT}) ==="
            )
            print("Best separated:")
            print(
                block[report_columns]
                .head(5)
                .to_string(index=False)
            )
            print("Worst separated, with their nearest confusable taxon:")
            print(
                block[report_columns]
                .tail(10)
                .sort_values("mean_silhouette")
                .to_string(index=False)
            )

    # -------------------------------------------------------------
    # 6. Are the confusions taxonomically sensible?
    # -------------------------------------------------------------
    species_block = summary_all[summary_all["rank"] == "species"].copy()

    genus_lookup = (
        merged.drop_duplicates("species_true")
        .set_index("species_true")["genus_true"]
        .to_dict()
    )
    family_lookup = (
        merged.drop_duplicates("species_true")
        .set_index("species_true")["family_true"]
        .to_dict()
    )

    species_block["same_genus_as_nearest"] = species_block.apply(
        lambda row: genus_lookup.get(row["taxon"])
        == genus_lookup.get(row["nearest_taxon"]),
        axis=1,
    )
    species_block["same_family_as_nearest"] = species_block.apply(
        lambda row: family_lookup.get(row["taxon"])
        == family_lookup.get(row["nearest_taxon"]),
        axis=1,
    )

    species_block.to_csv(
        OUTPUT_DIR / "species_confusion_taxonomic_sanity.csv", index=False
    )

    print("\n=== Are nearest-species confusions taxonomically sensible? ===")
    for domain in species_block["dataset_source"].unique():
        block = species_block[species_block["dataset_source"] == domain]
        same_genus = float(block["same_genus_as_nearest"].mean())
        same_family = float(block["same_family_as_nearest"].mean())
        print(
            f"  {domain}: nearest species shares the genus "
            f"{same_genus:.1%} of the time, the family "
            f"{same_family:.1%} of the time."
        )

    print(f"\nAll outputs written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()