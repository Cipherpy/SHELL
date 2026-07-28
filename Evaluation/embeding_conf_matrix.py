"""
Create embedding-derived confusion matrices at species, genus, and family levels.

Prediction rule
---------------
Leave-one-image-out 1-nearest-neighbour (1-NN):

1. Use each ID-test image as a query.
2. Exclude the query image itself from the gallery.
3. Find the closest remaining image in the original embedding space.
4. Assign the neighbour's ground-truth species, genus, and family as the
   predicted labels.
5. Compare those predictions with the query's ground-truth labels.

This produces an embedding-retrieval confusion matrix. It is not a confusion
matrix from a trained classification head.

Important limitation
--------------------
If several images depict the same biological specimen, leave-one-image-out
1-NN can be optimistic. Set BIOLOGICAL_SPECIMEN_COLUMN to a real specimen
grouping column when available; all images from the same specimen will then
be excluded from the query's gallery.

Inputs
------
- merged_silhouette_per_image.csv
- dinov2_test_taxonomy_embeddings.csv

Outputs
-------
- embedding_1nn_predictions.csv
- embedding_1nn_metrics.csv
- full count and row-normalized matrices for species/genus/family
- per-taxon recall and principal confusion tables
"""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    pairwise_distances_chunked,
)


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

BASE_DIR = Path("/media/cmlre/Hod/mollusc/M1/silhouette_scores")
EMBEDDING_DIR = Path("/media/cmlre/Hod/mollusc/M1/embedding_csvs")

PER_IMAGE_CSV = BASE_DIR / "merged_silhouette_per_image.csv"
EMBEDDING_CSV = EMBEDDING_DIR / "dinov2_test_taxonomy_embeddings.csv"
OUTPUT_DIR = BASE_DIR / "embedding_confusion_results"

DATASET_SOURCE = "test"
DISTANCE_METRIC = "cosine"
WORKING_MEMORY_MB = 512

# Set this to the name of a real biological-specimen grouping column if one
# exists. The current specimen_id is an image-path key, not necessarily a
# biological specimen identifier.
BIOLOGICAL_SPECIMEN_COLUMN: str | None = None

RANK_COLUMNS = {
    "species": "species_true",
    "genus": "genus_true",
    "family": "family_true",
}

# Optional explicit taxonomy corrections.
# Example:
# TAXONOMY_CORRECTIONS = {
#     "Bathytoma oldhami": {
#         "genus_true": "Bathytoma",
#         "family_true": "Borsoniidae",
#     },
# }
TAXONOMY_CORRECTIONS: dict[str, dict[str, str]] = {}


# ---------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------

def parse_embedding(value: object) -> np.ndarray:
    """Parse a vector stored as '[v1,v2,...]' or 'v1,v2,...'."""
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


def load_data() -> tuple[pd.DataFrame, np.ndarray]:
    """Merge corrected taxonomy metadata with embeddings by specimen_id."""
    metadata = pd.read_csv(PER_IMAGE_CSV)
    embedding_df = pd.read_csv(
        EMBEDDING_CSV,
        usecols=["specimen_id", "embedding"],
    )

    required_metadata = {
        "specimen_id",
        "image_id",
        "dataset_source",
        "species_true",
        "genus_true",
        "family_true",
    }
    missing = required_metadata.difference(metadata.columns)

    if missing:
        raise ValueError(
            f"{PER_IMAGE_CSV.name} is missing columns: {sorted(missing)}"
        )

    if not metadata["specimen_id"].is_unique:
        raise ValueError(
            "specimen_id is not unique in merged_silhouette_per_image.csv."
        )

    if not embedding_df["specimen_id"].is_unique:
        raise ValueError(
            "specimen_id is not unique in the embedding CSV."
        )

    merged = metadata.merge(
        embedding_df,
        on="specimen_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = merged["_merge"] != "both"
    if unmatched.any():
        examples = merged.loc[
            unmatched,
            ["specimen_id", "_merge"],
        ].head(10)

        raise ValueError(
            f"{int(unmatched.sum())} metadata rows lack embeddings:\n"
            + examples.to_string(index=False)
        )

    merged = (
        merged.drop(columns="_merge")
        .loc[lambda frame: frame["dataset_source"] == DATASET_SOURCE]
        .reset_index(drop=True)
    )

    if merged.empty:
        raise ValueError(
            f"No rows found for dataset_source={DATASET_SOURCE!r}."
        )

    for species, replacements in TAXONOMY_CORRECTIONS.items():
        mask = merged["species_true"].eq(species)
        for column, new_value in replacements.items():
            if column not in merged.columns:
                raise ValueError(
                    f"Correction column does not exist: {column}"
                )
            merged.loc[mask, column] = new_value

    vectors = [parse_embedding(value) for value in merged["embedding"]]
    dimensions = {vector.size for vector in vectors}

    if len(dimensions) != 1:
        raise ValueError(
            f"Inconsistent embedding dimensions: {sorted(dimensions)}"
        )

    features = np.vstack(vectors).astype(np.float32, copy=False)

    return merged, features


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def audit_taxonomic_hierarchy(frame: pd.DataFrame) -> None:
    """Warn when one accepted species maps to multiple genera or families."""
    hierarchy = (
        frame.groupby("species_true")
        .agg(
            n_genera=("genus_true", "nunique"),
            n_families=("family_true", "nunique"),
            genera=("genus_true", lambda values: sorted(set(values))),
            families=("family_true", lambda values: sorted(set(values))),
        )
    )

    inconsistent = hierarchy[
        (hierarchy["n_genera"] > 1)
        | (hierarchy["n_families"] > 1)
    ]

    if not inconsistent.empty:
        warnings.warn(
            "Some species map to multiple genera or families. "
            "Correct the taxonomy and rerun before publication:\n"
            + inconsistent.to_string()
        )


# ---------------------------------------------------------------------
# Leave-one-image/specimen-out nearest neighbour
# ---------------------------------------------------------------------

def calculate_1nn_predictions(
    frame: pd.DataFrame,
    features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return nearest-neighbour row indices and distances.

    The query itself is always excluded. When BIOLOGICAL_SPECIMEN_COLUMN is
    set, every gallery image with the same specimen group is also excluded.
    """
    n_images = len(frame)
    neighbour_index = np.full(n_images, -1, dtype=int)
    neighbour_distance = np.full(n_images, np.nan, dtype=float)

    exclusion_groups = None

    if BIOLOGICAL_SPECIMEN_COLUMN is not None:
        if BIOLOGICAL_SPECIMEN_COLUMN not in frame.columns:
            raise ValueError(
                f"BIOLOGICAL_SPECIMEN_COLUMN "
                f"{BIOLOGICAL_SPECIMEN_COLUMN!r} is absent."
            )
        exclusion_groups = (
            frame[BIOLOGICAL_SPECIMEN_COLUMN]
            .astype(str)
            .to_numpy()
        )

    row_start = 0

    for distance_chunk in pairwise_distances_chunked(
        features,
        metric=DISTANCE_METRIC,
        working_memory=WORKING_MEMORY_MB,
    ):
        row_stop = row_start + distance_chunk.shape[0]

        for local_row, global_row in enumerate(
            range(row_start, row_stop)
        ):
            # Exclude the query itself.
            distance_chunk[local_row, global_row] = np.inf

            # Optionally exclude all views of the same biological specimen.
            if exclusion_groups is not None:
                same_group = (
                    exclusion_groups == exclusion_groups[global_row]
                )
                distance_chunk[local_row, same_group] = np.inf

            best = int(np.argmin(distance_chunk[local_row]))
            best_distance = float(distance_chunk[local_row, best])

            if not np.isfinite(best_distance):
                raise ValueError(
                    "No eligible neighbour remained for query row "
                    f"{global_row}. Check the specimen-group exclusion."
                )

            neighbour_index[global_row] = best
            neighbour_distance[global_row] = best_distance

        row_start = row_stop

    return neighbour_index, neighbour_distance


# ---------------------------------------------------------------------
# Ordering and summaries
# ---------------------------------------------------------------------

def most_frequent_mapping(
    frame: pd.DataFrame,
    key: str,
    value: str,
) -> dict[str, str]:
    """Map each key to its most frequent associated value."""
    counts = (
        frame.groupby([key, value])
        .size()
        .rename("n")
        .reset_index()
        .sort_values(
            [key, "n", value],
            ascending=[True, False, True],
        )
    )

    return (
        counts.drop_duplicates(key)
        .set_index(key)[value]
        .astype(str)
        .to_dict()
    )


def ordered_taxa(frame: pd.DataFrame, rank: str) -> list[str]:
    """Taxonomically order labels to make matrix structure readable."""
    if rank == "species":
        table = (
            frame[
                ["species_true", "genus_true", "family_true"]
            ]
            .groupby("species_true")
            .agg(
                genus_true=(
                    "genus_true",
                    lambda values: values.value_counts().index[0],
                ),
                family_true=(
                    "family_true",
                    lambda values: values.value_counts().index[0],
                ),
            )
            .reset_index()
            .sort_values(
                ["family_true", "genus_true", "species_true"]
            )
        )
        return table["species_true"].astype(str).tolist()

    if rank == "genus":
        family_map = most_frequent_mapping(
            frame,
            "genus_true",
            "family_true",
        )
        taxa = sorted(
            frame["genus_true"].astype(str).unique(),
            key=lambda genus: (family_map.get(genus, ""), genus),
        )
        return taxa

    if rank == "family":
        return sorted(
            frame["family_true"].astype(str).unique()
        )

    raise ValueError(f"Unknown rank: {rank}")


def build_per_taxon_summary(
    labels: list[str],
    counts: np.ndarray,
    true_values: np.ndarray,
    predicted_values: np.ndarray,
) -> pd.DataFrame:
    """Calculate per-class recall and the principal directed confusion."""
    rows: list[dict[str, object]] = []

    for row_index, taxon in enumerate(labels):
        mask = true_values == taxon
        n_images = int(mask.sum())
        correct = int(np.sum(predicted_values[mask] == taxon))

        off_diagonal = counts[row_index].copy()
        off_diagonal[row_index] = 0

        if off_diagonal.sum() > 0:
            top_column = int(np.argmax(off_diagonal))
            top_taxon = labels[top_column]
            top_count = int(off_diagonal[top_column])
            top_rate = top_count / n_images
        else:
            top_taxon = ""
            top_count = 0
            top_rate = 0.0

        rows.append(
            {
                "taxon": taxon,
                "n_images": n_images,
                "correct_1nn": correct,
                "recall_1nn": correct / n_images,
                "principal_confusion": top_taxon,
                "principal_confusion_count": top_count,
                "principal_confusion_rate": top_rate,
            }
        )

    return pd.DataFrame(rows)


def build_directed_confusion_table(
    labels: list[str],
    counts: np.ndarray,
) -> pd.DataFrame:
    """Return every non-zero directed off-diagonal confusion."""
    rows: list[dict[str, object]] = []
    row_totals = counts.sum(axis=1)

    for row_index, true_taxon in enumerate(labels):
        for column_index, predicted_taxon in enumerate(labels):
            if row_index == column_index:
                continue

            count = int(counts[row_index, column_index])

            if count == 0:
                continue

            rows.append(
                {
                    "true_taxon": true_taxon,
                    "predicted_taxon": predicted_taxon,
                    "count": count,
                    "rate_within_true_taxon": (
                        count / row_totals[row_index]
                    ),
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "true_taxon",
                "predicted_taxon",
                "count",
                "rate_within_true_taxon",
            ]
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            ["count", "rate_within_true_taxon"],
            ascending=[False, False],
        )
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frame, features = load_data()
    audit_taxonomic_hierarchy(frame)

    neighbour_index, neighbour_distance = calculate_1nn_predictions(
        frame,
        features,
    )

    neighbour_frame = frame.iloc[neighbour_index].reset_index(drop=True)

    predictions = frame[
        [
            "image_id",
            "specimen_id",
            "dataset_source",
            "species_true",
            "genus_true",
            "family_true",
        ]
    ].copy()

    predictions = predictions.rename(
        columns={
            "species_true": "true_species",
            "genus_true": "true_genus",
            "family_true": "true_family",
        }
    )

    predictions["neighbour_image_id"] = (
        neighbour_frame["image_id"].to_numpy()
    )
    predictions["neighbour_specimen_id"] = (
        neighbour_frame["specimen_id"].to_numpy()
    )
    predictions["neighbour_distance"] = neighbour_distance

    predictions["predicted_species"] = (
        neighbour_frame["species_true"].astype(str).to_numpy()
    )
    predictions["predicted_genus"] = (
        neighbour_frame["genus_true"].astype(str).to_numpy()
    )
    predictions["predicted_family"] = (
        neighbour_frame["family_true"].astype(str).to_numpy()
    )

    for rank in RANK_COLUMNS:
        predictions[f"{rank}_correct"] = (
            predictions[f"true_{rank}"]
            == predictions[f"predicted_{rank}"]
        )

    predictions.to_csv(
        OUTPUT_DIR / "embedding_1nn_predictions.csv",
        index=False,
    )

    metric_rows: list[dict[str, object]] = []

    for rank, true_column in RANK_COLUMNS.items():
        predicted_column = f"predicted_{rank}"
        truth = predictions[f"true_{rank}"].astype(str).to_numpy()
        predicted = predictions[predicted_column].astype(str).to_numpy()

        labels = ordered_taxa(frame, rank)

        counts = confusion_matrix(
            truth,
            predicted,
            labels=labels,
        )

        row_totals = counts.sum(axis=1, keepdims=True)
        normalized = np.divide(
            counts,
            row_totals,
            out=np.zeros_like(counts, dtype=float),
            where=row_totals != 0,
        )

        pd.DataFrame(
            counts,
            index=labels,
            columns=labels,
        ).rename_axis(
            index="true_taxon",
            columns="predicted_taxon",
        ).to_csv(
            OUTPUT_DIR
            / f"confusion_matrix_{rank}_counts.csv"
        )

        pd.DataFrame(
            normalized,
            index=labels,
            columns=labels,
        ).rename_axis(
            index="true_taxon",
            columns="predicted_taxon",
        ).to_csv(
            OUTPUT_DIR
            / f"confusion_matrix_{rank}_row_normalized.csv"
        )

        taxon_summary = build_per_taxon_summary(
            labels,
            counts,
            truth,
            predicted,
        )
        taxon_summary.to_csv(
            OUTPUT_DIR / f"confusion_summary_{rank}.csv",
            index=False,
        )

        directed = build_directed_confusion_table(
            labels,
            counts,
        )
        directed.to_csv(
            OUTPUT_DIR / f"directed_confusions_{rank}.csv",
            index=False,
        )

        metric_rows.append(
            {
                "dataset_source": DATASET_SOURCE,
                "prediction_rule": (
                    "leave-one-image-out 1-NN"
                    if BIOLOGICAL_SPECIMEN_COLUMN is None
                    else (
                        "leave-one-specimen-out 1-NN "
                        f"({BIOLOGICAL_SPECIMEN_COLUMN})"
                    )
                ),
                "distance_metric": DISTANCE_METRIC,
                "rank": rank,
                "n_images": len(truth),
                "n_taxa": len(labels),
                "overall_accuracy": accuracy_score(
                    truth,
                    predicted,
                ),
                "balanced_accuracy": balanced_accuracy_score(
                    truth,
                    predicted,
                ),
                "macro_f1": f1_score(
                    truth,
                    predicted,
                    average="macro",
                ),
                "n_errors": int(np.sum(truth != predicted)),
            }
        )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(
        OUTPUT_DIR / "embedding_1nn_metrics.csv",
        index=False,
    )

    print("\nEmbedding-derived leave-one-out 1-NN results")
    print(metrics.to_string(index=False))

    for rank in RANK_COLUMNS:
        confusion_path = (
            OUTPUT_DIR / f"directed_confusions_{rank}.csv"
        )
        confusions = pd.read_csv(confusion_path)

        print(f"\nTop directed {rank} confusions:")
        if confusions.empty:
            print("  No errors.")
        else:
            print(confusions.head(10).to_string(index=False))

    print(f"\nAll outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()