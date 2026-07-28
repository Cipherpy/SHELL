#!/usr/bin/env python3
"""Create hierarchy-distance plots from *_hierarchy_distance_summary.csv files.

Expected input files
--------------------
One CSV for every representation/backbone combination. Each CSV must contain
four rows and these columns:

    model, stratum, median_distance, q1_distance, q3_distance

The script creates:
1. Four separate taxonomy-aware distance-ordering plots (CLIP, DINOv2,
   ResNet-152, and ViT).
2. One combined taxonomy-aware plot containing all four backbones.
3. One all-20-model median/IQR plot.

When *_hierarchy_score_summary.csv files are present, the all-model figure is
ordered by overall H. Otherwise, it uses a fixed representation/backbone order.

Example
-------
python plot_hierarchy_distance_summaries.py \
    --data-dir /home/reshma/Mollusc_AI/M0/results \
    --output-dir /home/reshma/Mollusc_AI/M0/results/plots
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = [
    "Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif",
]
plt.rcParams["font.size"] = 11

REPRESENTATION_ORDER: List[str] = [
    "Frozen",
    "PCA",
    "Flat",
    "Multirank",
    "Taxonomy-aware",
]
BACKBONE_ORDER: List[str] = ["CLIP", "DINOv2", "ResNet-152", "ViT"]

STRATUM_ORDER: List[str] = [
    "same_species",
    "same_genus_different_species",
    "same_family_different_genera",
    "different_families",
]

STRATUM_LABELS: Dict[str, str] = {
    "same_species": "Same species",
    "same_genus_different_species": "Same genus,\ndifferent species",
    "same_family_different_genera": "Same family,\ndifferent genera",
    "different_families": "Different families",
}

REQUIRED_DISTANCE_COLUMNS = {
    "model",
    "stratum",
    "median_distance",
    "q1_distance",
    "q3_distance",
}


class InputDataError(ValueError):
    """Raised when an input summary file is incomplete or inconsistent."""


def infer_representation(filename: str) -> str:
    """Infer the representation from the beginning of the file name."""
    name = filename.lower()
    prefix_map = {
        "frozen_": "Frozen",
        "pca_": "PCA",
        "flat_": "Flat",
        "multirank_": "Multirank",
        "taxonomy_": "Taxonomy-aware",
        "taxonomy-aware_": "Taxonomy-aware",
    }
    for prefix, representation in prefix_map.items():
        if name.startswith(prefix):
            return representation
    raise InputDataError(
        f"Cannot infer representation from file name: {filename}. "
        "Use a file name beginning with frozen_, pca_, flat_, multirank_, "
        "or taxonomy_."
    )


def normalize_backbone(value: str) -> str:
    """Normalize model/backbone names used in the CSV files."""
    key = str(value).strip().lower().replace("_", "").replace("-", "")
    aliases = {
        "clip": "CLIP",
        "dinov2": "DINOv2",
        "resnet": "ResNet-152",
        "resnet152": "ResNet-152",
        "vit": "ViT",
    }
    if key not in aliases:
        raise InputDataError(f"Unknown model/backbone label: {value!r}")
    return aliases[key]


def _validate_distance_frame(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    missing = REQUIRED_DISTANCE_COLUMNS.difference(df.columns)
    if missing:
        raise InputDataError(
            f"{path.name} is missing required columns: {sorted(missing)}"
        )

    if len(df) != 4:
        raise InputDataError(
            f"{path.name} must contain exactly four strata; found {len(df)} rows."
        )

    observed_strata = set(df["stratum"].astype(str))
    expected_strata = set(STRATUM_ORDER)
    if observed_strata != expected_strata:
        raise InputDataError(
            f"{path.name} has unexpected strata. "
            f"Expected {sorted(expected_strata)}, found {sorted(observed_strata)}."
        )

    model_values = df["model"].dropna().astype(str).unique()
    if len(model_values) != 1:
        raise InputDataError(
            f"{path.name} must contain exactly one model label; "
            f"found {model_values.tolist()}."
        )

    out = df.copy()
    for column in ["median_distance", "q1_distance", "q3_distance"]:
        out[column] = pd.to_numeric(out[column], errors="raise")

    invalid = ~(
        (out["q1_distance"] <= out["median_distance"])
        & (out["median_distance"] <= out["q3_distance"])
    )
    if invalid.any():
        bad = out.loc[
            invalid,
            ["stratum", "q1_distance", "median_distance", "q3_distance"],
        ]
        raise InputDataError(
            f"{path.name} contains quartiles that do not satisfy "
            f"Q1 <= median <= Q3:\n{bad.to_string(index=False)}"
        )

    out["Representation"] = infer_representation(path.name)
    out["Backbone"] = normalize_backbone(model_values[0])
    out["Source_File"] = path.name
    out["stratum"] = pd.Categorical(
        out["stratum"], categories=STRATUM_ORDER, ordered=True
    )
    return out.sort_values("stratum").reset_index(drop=True)


def load_distance_summaries(data_dir: Path) -> pd.DataFrame:
    """Load and validate all hierarchy distance-summary CSV files.

    Files are searched recursively because each representation/backbone pair
    keeps its CSVs in its own subdirectory, e.g.
    ``<data_dir>/frozen/resnet152/frozen_resnet_hierarchy_distance_summary.csv``.
    """
    paths = sorted(data_dir.rglob("*hierarchy_distance_summary*.csv"))
    if not paths:
        raise FileNotFoundError(
            f"No *hierarchy_distance_summary*.csv files found under {data_dir} "
            "(searched recursively)."
        )

    frames = [_validate_distance_frame(pd.read_csv(path), path) for path in paths]
    combined = pd.concat(frames, ignore_index=True)

    duplicate_keys = combined.duplicated(
        subset=["Representation", "Backbone", "stratum"], keep=False
    )
    if duplicate_keys.any():
        duplicate_rows = combined.loc[
            duplicate_keys,
            ["Representation", "Backbone", "stratum", "Source_File"],
        ].sort_values(["Representation", "Backbone", "stratum"])
        raise InputDataError(
            "Duplicate representation/backbone/stratum records were found. "
            "Keep only one distance-summary file per model combination:\n"
            f"{duplicate_rows.to_string(index=False)}"
        )

    return combined


def load_overall_h_scores(data_dir: Path) -> Optional[pd.DataFrame]:
    """Load overall H values for ordering the all-model plot, when available."""
    paths = sorted(data_dir.rglob("*hierarchy_score_summary.csv"))
    if not paths:
        return None

    rows: List[dict] = []
    for path in paths:
        df = pd.read_csv(path)
        if len(df) != 1 or "model" not in df.columns or "H" not in df.columns:
            raise InputDataError(
                f"{path.name} must contain one row with columns 'model' and 'H'."
            )
        rows.append(
            {
                "Representation": infer_representation(path.name),
                "Backbone": normalize_backbone(df.loc[0, "model"]),
                "H": float(df.loc[0, "H"]),
                "Score_Source_File": path.name,
            }
        )

    scores = pd.DataFrame(rows)
    if scores.duplicated(["Representation", "Backbone"]).any():
        duplicated = scores.loc[
            scores.duplicated(["Representation", "Backbone"], keep=False)
        ]
        raise InputDataError(
            "Duplicate score summaries were found:\n"
            f"{duplicated.to_string(index=False)}"
        )
    return scores


def get_model_frame(
    distances: pd.DataFrame, representation: str, backbone: str
) -> pd.DataFrame:
    """Return one four-row model frame in the required stratum order."""
    frame = distances.loc[
        (distances["Representation"] == representation)
        & (distances["Backbone"] == backbone)
    ].copy()
    if len(frame) != 4:
        raise InputDataError(
            f"Expected four rows for {representation} / {backbone}; "
            f"found {len(frame)}."
        )
    frame["stratum"] = pd.Categorical(
        frame["stratum"], categories=STRATUM_ORDER, ordered=True
    )
    return frame.sort_values("stratum").reset_index(drop=True)


def _save_figure(fig: plt.Figure, output_stem: Path, dpi: int) -> None:
    """Save a figure as PNG, SVG, and PDF."""
    fig.savefig(output_stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")


def plot_one_taxonomy_model(
    distances: pd.DataFrame,
    backbone: str,
    output_dir: Path,
    dpi: int,
) -> None:
    """Create one taxonomy-aware median/IQR distance-ordering figure."""
    frame = get_model_frame(distances, "Taxonomy-aware", backbone)

    x = np.arange(len(STRATUM_ORDER), dtype=float)
    median = frame["median_distance"].to_numpy(dtype=float)
    q1 = frame["q1_distance"].to_numpy(dtype=float)
    q3 = frame["q3_distance"].to_numpy(dtype=float)
    errors = np.vstack([median - q1, q3 - median])

    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    ax.errorbar(
        x,
        median,
        yerr=errors,
        fmt="o-",
        capsize=5,
        linewidth=1.5,
        markersize=7,
    )
    ax.set_xticks(x, [STRATUM_LABELS[s] for s in STRATUM_ORDER])
    ax.set_xlabel("Taxonomic pair stratum")
    ax.set_ylabel("Cosine distance, median (IQR)")

    upper_limit = max(1.05, float(q3.max()) + 0.16)
    ax.set_ylim(0, upper_limit)

    annotation_offset = upper_limit * 0.018
    for xi, med, lower, upper in zip(x, median, q1, q3):
        ax.text(
            xi,
            upper + annotation_offset,
            f"{med:.3f}\n[{lower:.3f}–{upper:.3f}]",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.tight_layout()
    safe_backbone = backbone.lower().replace("-", "").replace(" ", "")
    _save_figure(
        fig,
        output_dir / f"taxonomy_aware_{safe_backbone}_distance_ordering",
        dpi,
    )
    plt.close(fig)


def plot_all_four_taxonomy_models(
    distances: pd.DataFrame,
    output_dir: Path,
    dpi: int,
) -> None:
    """Plot all four taxonomy-aware backbones together on one axis."""
    x = np.arange(len(STRATUM_ORDER), dtype=float)
    offsets = np.linspace(-0.18, 0.18, len(BACKBONE_ORDER))
    markers = ["o", "s", "^", "D"]

    fig, ax = plt.subplots(figsize=(10.6, 6.4))
    for backbone, offset, marker in zip(BACKBONE_ORDER, offsets, markers):
        frame = get_model_frame(distances, "Taxonomy-aware", backbone)
        median = frame["median_distance"].to_numpy(dtype=float)
        q1 = frame["q1_distance"].to_numpy(dtype=float)
        q3 = frame["q3_distance"].to_numpy(dtype=float)
        errors = np.vstack([median - q1, q3 - median])

        ax.errorbar(
            x + offset,
            median,
            yerr=errors,
            fmt=marker + "-",
            capsize=4,
            linewidth=1.25,
            markersize=6,
            label=backbone,
        )

    ax.set_xticks(x, [STRATUM_LABELS[s] for s in STRATUM_ORDER])
    ax.set_xlabel("Taxonomic pair stratum")
    ax.set_ylabel("Cosine distance, median (IQR)")
    ax.legend(title="Backbone", frameon=True)
    ax.set_xlim(-0.45, len(STRATUM_ORDER) - 0.55)

    maximum_q3 = distances.loc[
        distances["Representation"] == "Taxonomy-aware", "q3_distance"
    ].max()
    ax.set_ylim(0, max(1.05, float(maximum_q3) + 0.10))

    fig.tight_layout()
    _save_figure(
        fig,
        output_dir / "figure_distance_ordering_taxonomy_all_4_models",
        dpi,
    )
    plt.close(fig)


def _structured_model_order(distances: pd.DataFrame) -> List[Tuple[str, str]]:
    available = set(
        zip(distances["Representation"].astype(str), distances["Backbone"].astype(str))
    )
    return [
        (representation, backbone)
        for representation in REPRESENTATION_ORDER
        for backbone in BACKBONE_ORDER
        if (representation, backbone) in available
    ]


def _h_ranked_model_order(
    distances: pd.DataFrame, scores: Optional[pd.DataFrame]
) -> List[Tuple[str, str]]:
    if scores is None:
        return _structured_model_order(distances)

    distance_keys = set(
        zip(distances["Representation"].astype(str), distances["Backbone"].astype(str))
    )
    score_keys = set(
        zip(scores["Representation"].astype(str), scores["Backbone"].astype(str))
    )
    if distance_keys != score_keys:
        missing_scores = sorted(distance_keys - score_keys)
        extra_scores = sorted(score_keys - distance_keys)
        raise InputDataError(
            "Distance and score summaries do not cover the same model combinations. "
            f"Missing score rows: {missing_scores}; extra score rows: {extra_scores}."
        )

    # Ascending H puts the strongest model at the top of a conventional y-axis.
    ranked = scores.sort_values(
        ["H", "Representation", "Backbone"], ascending=[True, True, True]
    )
    return list(zip(ranked["Representation"], ranked["Backbone"]))


def plot_all_models_median_iqr(
    distances: pd.DataFrame,
    scores: Optional[pd.DataFrame],
    output_dir: Path,
    dpi: int,
    order_by_h: bool,
) -> None:
    """Create the all-model horizontal median/IQR plot."""
    if order_by_h:
        model_order = _h_ranked_model_order(distances, scores)
    else:
        model_order = _structured_model_order(distances)

    if len(model_order) != 20:
        raise InputDataError(
            f"The all-model figure expects 20 combinations; found {len(model_order)}."
        )

    score_lookup: Dict[Tuple[str, str], float] = {}
    if scores is not None:
        score_lookup = {
            (str(row.Representation), str(row.Backbone)): float(row.H)
            for row in scores.itertuples(index=False)
        }

    labels: List[str] = []
    for representation, backbone in model_order:
        label = f"{representation} / {backbone}"
        if order_by_h and (representation, backbone) in score_lookup:
            label += f"  (H={score_lookup[(representation, backbone)]:.3f})"
        labels.append(label)

    base_y = np.arange(len(model_order), dtype=float)
    offsets = [-0.24, -0.08, 0.08, 0.24]
    markers = ["o", "s", "^", "D"]

    fig, ax = plt.subplots(figsize=(12.4, 12.8))
    for stratum, offset, marker in zip(STRATUM_ORDER, offsets, markers):
        medians: List[float] = []
        q1_values: List[float] = []
        q3_values: List[float] = []

        for representation, backbone in model_order:
            frame = get_model_frame(distances, representation, backbone)
            row = frame.loc[frame["stratum"].astype(str) == stratum].iloc[0]
            medians.append(float(row["median_distance"]))
            q1_values.append(float(row["q1_distance"]))
            q3_values.append(float(row["q3_distance"]))

        med = np.asarray(medians)
        q1 = np.asarray(q1_values)
        q3 = np.asarray(q3_values)

        ax.errorbar(
            med,
            base_y + offset,
            xerr=np.vstack([med - q1, q3 - med]),
            fmt=marker,
            linestyle="none",
            capsize=2.5,
            markersize=5,
            label=STRATUM_LABELS[stratum].replace("\n", " "),
        )

    ax.set_yticks(base_y, labels)
    ax.set_xlabel("Cosine distance, median with interquartile range")
    ax.set_ylabel("Embedding space")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=False,
    )
    ax.set_xlim(left=0)

    fig.tight_layout()
    _save_figure(
        fig,
        output_dir / "figure_distance_median_IQR_all_20_models",
        dpi,
    )
    plt.close(fig)


def write_combined_distance_table(distances: pd.DataFrame, output_dir: Path) -> None:
    """Export the loaded summaries in a convenient sorted table."""
    table = distances.copy()
    table["Representation"] = pd.Categorical(
        table["Representation"], categories=REPRESENTATION_ORDER, ordered=True
    )
    table["Backbone"] = pd.Categorical(
        table["Backbone"], categories=BACKBONE_ORDER, ordered=True
    )
    table["stratum"] = pd.Categorical(
        table["stratum"], categories=STRATUM_ORDER, ordered=True
    )
    table = table.sort_values(["Representation", "Backbone", "stratum"])
    table.to_csv(output_dir / "combined_hierarchy_distance_summaries.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot median and IQR hierarchy-distance summaries."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("."),
        help="Directory containing the hierarchy summary CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("hierarchy_distance_plots"),
        help="Directory in which figures will be written.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=1200,
        help="Resolution for PNG output (default: 300).",
    )
    parser.add_argument(
        "--structured-order",
        action="store_true",
        help=(
            "Order the all-model figure by representation/backbone rather than "
            "by overall H."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    distances = load_distance_summaries(data_dir)
    scores = load_overall_h_scores(data_dir)

    observed_models = set(
        zip(distances["Representation"].astype(str), distances["Backbone"].astype(str))
    )
    expected_models = {
        (representation, backbone)
        for representation in REPRESENTATION_ORDER
        for backbone in BACKBONE_ORDER
    }
    if observed_models != expected_models:
        missing = sorted(expected_models - observed_models)
        extra = sorted(observed_models - expected_models)
        raise InputDataError(
            f"Expected the standard 20 combinations. Missing: {missing}; extra: {extra}."
        )

    # Four separate taxonomy-aware figures.
    for backbone in BACKBONE_ORDER:
        plot_one_taxonomy_model(distances, backbone, output_dir, args.dpi)

    # One combined taxonomy-aware figure containing all four backbones.
    plot_all_four_taxonomy_models(distances, output_dir, args.dpi)

    # One all-20-model figure.
    plot_all_models_median_iqr(
        distances=distances,
        scores=scores,
        output_dir=output_dir,
        dpi=args.dpi,
        order_by_h=not args.structured_order,
    )

    write_combined_distance_table(distances, output_dir)

    print(f"Loaded {len(observed_models)} representation/backbone combinations.")
    print(f"Figures written to: {output_dir}")
    print("Created:")
    for path in sorted(output_dir.iterdir()):
        print(f"  {path.name}")


if __name__ == "__main__":
    main()