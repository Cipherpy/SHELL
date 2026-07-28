
"""
Merge DINOv2 embeddings with Final_test ground-truth taxonomy and calculate
Euclidean silhouette coefficients at species, genus, and family levels.

Ground-truth mapping
--------------------
Final_test columns:
    raw_species_name       -> used only to reconstruct specimen_id
    accepted_species_name  -> authoritative species label
    genus                  -> authoritative genus label
    family                 -> authoritative family label

Merge key
---------
specimen_id = raw_species_name + "/" + image_id

Silhouette calculation
----------------------
Silhouettes are calculated separately within each dataset_source
(e.g. "test" and "mollusc_ood"), so ID and OOD samples are not mixed.

Outputs
-------
1. merged_silhouette_per_image.csv
2. silhouette_summary_by_taxon.csv
3. label_merge_audit.csv
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_samples


# ---------------------------------------------------------------------
# File paths
# ---------------------------------------------------------------------

EMBEDDING_CSV = Path("/media/cmlre/Hod/mollusc/M1/embedding_csvs/dinov2_ood_taxonomy_embeddings.csv")
GROUND_TRUTH_CSV = Path("/media/cmlre/Hod/mollusc/Final_ood.csv")

PER_IMAGE_OUTPUT = Path("/media/cmlre/Hod/mollusc/M1/silhouette_scores/merged_silhouette_per_image_ood.csv")
TAXON_SUMMARY_OUTPUT = Path("/media/cmlre/Hod/mollusc/M1/silhouette_scores/silhouette_summary_by_taxon_ood.csv")
MERGE_AUDIT_OUTPUT = Path("/media/cmlre/Hod/mollusc/M1/silhouette_scores/label_merge_audit_ood.csv")


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def parse_embedding(value: object) -> np.ndarray:
    """
    Convert an embedding stored as text into a 1-D NumPy array.

    Accepted examples:
        [0.10,0.20,0.30]
        0.10,0.20,0.30
    """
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


def normalize_label(series: pd.Series) -> pd.Series:
    """Normalize labels only for mismatch auditing."""
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.casefold()
    )


def calculate_domain_silhouette(
    merged: pd.DataFrame,
    embeddings: np.ndarray,
    label_column: str,
    output_column: str,
) -> None:
    """
    Calculate one Euclidean silhouette coefficient per image.

    The calculation is performed separately for every dataset_source.

    Singleton classes are assigned NaN because their silhouette is undefined.
    """
    merged[output_column] = np.nan
    count_column = f"{label_column}_count_within_domain"
    merged[count_column] = 0

    for domain, domain_index in merged.groupby(
        "dataset_source",
        sort=False,
    ).groups.items():

        row_positions = merged.index.get_indexer(domain_index)
        domain_embeddings = embeddings[row_positions]
        domain_labels = (
            merged.loc[domain_index, label_column]
            .astype(str)
            .to_numpy()
        )

        unique_labels, counts = np.unique(
            domain_labels,
            return_counts=True,
        )

        if unique_labels.size < 2:
            print(
                f"Skipping {domain}/{label_column}: "
                "fewer than two taxonomic classes."
            )
            continue

        if unique_labels.size >= len(domain_labels):
            print(
                f"Skipping {domain}/{label_column}: "
                "every image has a unique label."
            )
            continue

        scores = silhouette_samples(
            domain_embeddings,
            domain_labels,
            metric="euclidean",
        )

        count_lookup = dict(zip(unique_labels, counts))
        class_counts = np.array(
            [count_lookup[label] for label in domain_labels],
            dtype=int,
        )

        # Silhouette is undefined for singleton classes.
        scores = scores.astype(float)
        scores[class_counts < 2] = np.nan

        merged.loc[domain_index, output_column] = scores
        merged.loc[domain_index, count_column] = class_counts


def make_taxon_summary(
    merged: pd.DataFrame,
    rank: str,
    label_column: str,
    score_column: str,
) -> pd.DataFrame:
    """Create a class-level summary for one taxonomic rank."""
    summary = (
        merged.groupby(
            ["dataset_source", label_column],
            dropna=False,
        )
        .agg(
            n_images=("image_id", "size"),
            n_defined=(
                score_column,
                lambda values: int(values.notna().sum()),
            ),
            mean_euclidean_silhouette=(score_column, "mean"),
            median_euclidean_silhouette=(score_column, "median"),
            sd_euclidean_silhouette=(score_column, "std"),
            minimum_euclidean_silhouette=(score_column, "min"),
            maximum_euclidean_silhouette=(score_column, "max"),
        )
        .reset_index()
        .rename(columns={label_column: "taxon"})
    )

    summary.insert(1, "rank", rank)
    summary["eligible_min_10_images"] = summary["n_images"] >= 10

    return summary


# ---------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------

def main() -> None:
    # -------------------------------------------------------------
    # 1. Read input files
    # -------------------------------------------------------------
    embeddings_df = pd.read_csv(EMBEDDING_CSV)
    ground_truth_df = pd.read_csv(GROUND_TRUTH_CSV)

    required_embedding_columns = {
        "image_id",
        "specimen_id",
        "embedding",
    }
    required_ground_truth_columns = {
        "image_id",
        "raw_species_name",
        "accepted_species_name",
        "genus",
        "family",
        "dataset_source",
    }

    missing_embedding = required_embedding_columns.difference(
        embeddings_df.columns
    )
    missing_ground_truth = required_ground_truth_columns.difference(
        ground_truth_df.columns
    )

    if missing_embedding:
        raise ValueError(
            "Embedding file is missing columns: "
            f"{sorted(missing_embedding)}"
        )

    if missing_ground_truth:
        raise ValueError(
            "Ground-truth file is missing columns: "
            f"{sorted(missing_ground_truth)}"
        )

    # -------------------------------------------------------------
    # 2. Construct specimen_id in Final_test
    # -------------------------------------------------------------
    ground_truth_df["specimen_id"] = (
        ground_truth_df["raw_species_name"]
        .astype(str)
        .str.strip()
        + "/"
        + ground_truth_df["image_id"]
        .astype(str)
        .str.strip()
    )

    # -------------------------------------------------------------
    # 3. Validate merge-key uniqueness
    # -------------------------------------------------------------
    if embeddings_df["specimen_id"].isna().any():
        raise ValueError(
            "Embedding file contains missing specimen_id values."
        )

    if ground_truth_df["specimen_id"].isna().any():
        raise ValueError(
            "Ground-truth file contains missing specimen_id values."
        )

    if not embeddings_df["specimen_id"].is_unique:
        duplicates = embeddings_df.loc[
            embeddings_df["specimen_id"].duplicated(False),
            "specimen_id",
        ].head(10)
        raise ValueError(
            "Embedding specimen_id is not unique. Examples:\n"
            + "\n".join(duplicates.astype(str))
        )

    if not ground_truth_df["specimen_id"].is_unique:
        duplicates = ground_truth_df.loc[
            ground_truth_df["specimen_id"].duplicated(False),
            "specimen_id",
        ].head(10)
        raise ValueError(
            "Ground-truth specimen_id is not unique. Examples:\n"
            + "\n".join(duplicates.astype(str))
        )

    # -------------------------------------------------------------
    # 4. Rename columns before merging
    # -------------------------------------------------------------
    embedding_rename = {}

    for column in ("species", "genus", "family"):
        if column in embeddings_df.columns:
            embedding_rename[column] = (
                f"{column}_embedding_export"
            )

    embeddings_df = embeddings_df.rename(
        columns=embedding_rename
    )

    ground_truth_df = ground_truth_df.rename(
        columns={
            "image_id": "image_id_ground_truth",
            "raw_species_name": "species_raw",
            "accepted_species_name": "species_true",
            "genus": "genus_true",
            "family": "family_true",
            "order": "order_true",
            "class": "class_true",
            "aphia_id_or_gbif_taxon_id": "taxon_id",
        }
    )

    ground_truth_columns = [
        "specimen_id",
        "image_id_ground_truth",
        "dataset_source",
        "species_raw",
        "species_true",
        "genus_true",
        "family_true",
    ]

    for optional_column in (
        "order_true",
        "class_true",
        "taxon_id",
    ):
        if optional_column in ground_truth_df.columns:
            ground_truth_columns.append(optional_column)

    # -------------------------------------------------------------
    # 5. Strict one-to-one merge
    # -------------------------------------------------------------
    merged = embeddings_df.merge(
        ground_truth_df[ground_truth_columns],
        on="specimen_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = merged["_merge"] != "both"

    if unmatched.any():
        examples = merged.loc[
            unmatched,
            ["image_id", "specimen_id", "_merge"],
        ].head(20)

        raise ValueError(
            f"{int(unmatched.sum())} embedding rows did not match "
            "Final_test.\n"
            + examples.to_string(index=False)
        )

    merged = merged.drop(columns="_merge")

    # -------------------------------------------------------------
    # 6. Validate image_id after merge
    # -------------------------------------------------------------
    image_id_match = (
        merged["image_id"].astype(str).str.strip()
        == merged["image_id_ground_truth"]
        .astype(str)
        .str.strip()
    )

    if not image_id_match.all():
        examples = merged.loc[
            ~image_id_match,
            [
                "specimen_id",
                "image_id",
                "image_id_ground_truth",
            ],
        ].head(20)

        raise ValueError(
            "image_id disagreement after specimen_id merge.\n"
            + examples.to_string(index=False)
        )

    # -------------------------------------------------------------
    # 7. Audit old versus authoritative taxonomy labels
    # -------------------------------------------------------------
    for rank in ("species", "genus", "family"):
        old_column = f"{rank}_embedding_export"
        true_column = f"{rank}_true"
        mismatch_column = f"{rank}_label_mismatch"

        if old_column in merged.columns:
            merged[mismatch_column] = (
                normalize_label(merged[old_column])
                != normalize_label(merged[true_column])
            )
        else:
            merged[mismatch_column] = False

    # -------------------------------------------------------------
    # 8. Parse embeddings
    # -------------------------------------------------------------
    vectors = [
        parse_embedding(value)
        for value in merged["embedding"]
    ]

    dimensions = {vector.size for vector in vectors}

    if len(dimensions) != 1:
        raise ValueError(
            "Embedding vectors have inconsistent dimensions: "
            f"{sorted(dimensions)}"
        )

    embedding_matrix = np.vstack(vectors).astype(
        np.float32,
        copy=False,
    )

    if len(embedding_matrix) != len(merged):
        raise RuntimeError(
            "Embedding matrix and merged metadata row counts differ."
        )

    # -------------------------------------------------------------
    # 9. Calculate silhouettes separately within ID and OOD
    # -------------------------------------------------------------
    calculate_domain_silhouette(
        merged=merged,
        embeddings=embedding_matrix,
        label_column="species_true",
        output_column="euclidean_silhouette_species",
    )

    calculate_domain_silhouette(
        merged=merged,
        embeddings=embedding_matrix,
        label_column="genus_true",
        output_column="euclidean_silhouette_genus",
    )

    calculate_domain_silhouette(
        merged=merged,
        embeddings=embedding_matrix,
        label_column="family_true",
        output_column="euclidean_silhouette_family",
    )

    # -------------------------------------------------------------
    # 10. Save per-image output
    # -------------------------------------------------------------
    per_image_columns = [
        column
        for column in [
            "image_id",
            "image_id_ground_truth",
            "specimen_id",
            "dataset_source",
            "species_raw",
            "species_true",
            "genus_true",
            "family_true",
            "order_true",
            "class_true",
            "taxon_id",
            "species_embedding_export",
            "genus_embedding_export",
            "family_embedding_export",
            "species_label_mismatch",
            "genus_label_mismatch",
            "family_label_mismatch",
            "species_true_count_within_domain",
            "euclidean_silhouette_species",
            "genus_true_count_within_domain",
            "euclidean_silhouette_genus",
            "family_true_count_within_domain",
            "euclidean_silhouette_family",
        ]
        if column in merged.columns
    ]

    merged[per_image_columns].to_csv(
        PER_IMAGE_OUTPUT,
        index=False,
    )

    # -------------------------------------------------------------
    # 11. Save species/genus/family summaries
    # -------------------------------------------------------------
    summaries = [
        make_taxon_summary(
            merged,
            rank="species",
            label_column="species_true",
            score_column="euclidean_silhouette_species",
        ),
        make_taxon_summary(
            merged,
            rank="genus",
            label_column="genus_true",
            score_column="euclidean_silhouette_genus",
        ),
        make_taxon_summary(
            merged,
            rank="family",
            label_column="family_true",
            score_column="euclidean_silhouette_family",
        ),
    ]

    taxon_summary = pd.concat(
        summaries,
        ignore_index=True,
    )

    taxon_summary = taxon_summary.sort_values(
        [
            "dataset_source",
            "rank",
            "mean_euclidean_silhouette",
        ],
        ascending=[True, True, False],
        na_position="last",
    )

    taxon_summary.to_csv(
        TAXON_SUMMARY_OUTPUT,
        index=False,
    )

    # -------------------------------------------------------------
    # 12. Save only label disagreements for audit
    # -------------------------------------------------------------
    mismatch_mask = (
        merged["species_label_mismatch"]
        | merged["genus_label_mismatch"]
        | merged["family_label_mismatch"]
    )

    audit_columns = [
        column
        for column in [
            "image_id",
            "specimen_id",
            "dataset_source",
            "species_embedding_export",
            "species_true",
            "genus_embedding_export",
            "genus_true",
            "family_embedding_export",
            "family_true",
            "species_label_mismatch",
            "genus_label_mismatch",
            "family_label_mismatch",
        ]
        if column in merged.columns
    ]

    merged.loc[
        mismatch_mask,
        audit_columns,
    ].to_csv(
        MERGE_AUDIT_OUTPUT,
        index=False,
    )

    # -------------------------------------------------------------
    # 13. Console summary
    # -------------------------------------------------------------
    print(
        f"Successfully merged {len(merged):,} image embeddings "
        "with Final_test ground truth."
    )

    print("\nRows by dataset_source:")
    print(
        merged["dataset_source"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nCorrected label disagreements:")
    for rank in ("species", "genus", "family"):
        count = int(
            merged[f"{rank}_label_mismatch"].sum()
        )
        print(
            f"  {rank}: {count:,}/{len(merged):,} "
            f"({count / len(merged):.2%})"
        )

    print("\nOutputs:")
    print(f"  Per image: {PER_IMAGE_OUTPUT}")
    print(f"  Taxon summary: {TAXON_SUMMARY_OUTPUT}")
    print(f"  Label audit: {MERGE_AUDIT_OUTPUT}")

    # Example: ID-test species rankings with at least 10 images.
    id_species = taxon_summary[
        (taxon_summary["dataset_source"] == "test")
        & (taxon_summary["rank"] == "species")
        & (taxon_summary["eligible_min_10_images"])
        & (
            taxon_summary[
                "mean_euclidean_silhouette"
            ].notna()
        )
    ].copy()

    print("\nHighest ID-test species, n >= 10:")
    print(
        id_species[
            [
                "taxon",
                "n_images",
                "mean_euclidean_silhouette",
            ]
        ]
        .head(5)
        .to_string(index=False)
    )

    print("\nLowest ID-test species, n >= 10:")
    print(
        id_species[
            [
                "taxon",
                "n_images",
                "mean_euclidean_silhouette",
            ]
        ]
        .tail(5)
        .sort_values(
            "mean_euclidean_silhouette"
        )
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()