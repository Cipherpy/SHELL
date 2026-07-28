"""
Plot species-, genus-, and family-level confusion matrices in the visual style
of the supplied reference figure.

Input files
-----------
For each rank, the script expects:

    confusion_matrix_<rank>_row_normalized.csv
    confusion_matrix_<rank>_counts.csv

The row-normalized matrix controls the red cell shading.
The raw count matrix supplies the integer text printed inside each cell.

Rows are ground-truth taxa and columns are embedding-derived 1-NN predictions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Paths and options
# ---------------------------------------------------------------------

INPUT_DIR = Path("/media/cmlre/Hod/mollusc/M1/silhouette_scores/embedding_confusion_results")
OUTPUT_DIR = Path("/media/cmlre/Hod/mollusc/M1/silhouette_scores/reference_style_confusion_matrices")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANKS = ("species", "genus", "family")

# Same count-in-every-cell appearance as the reference figure.
# Set to False to print only non-zero cells in very large matrices.
ANNOTATE_ALL_CELLS = True

# Red heatmap, as in the reference.
COLORMAP = "Reds"

# Publication outputs.
PNG_DPI = 300

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
    }
)


# ---------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------

def load_matrix(rank: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    normalized_path = (
        INPUT_DIR / f"confusion_matrix_{rank}_row_normalized.csv"
    )
    counts_path = INPUT_DIR / f"confusion_matrix_{rank}_counts.csv"

    if not normalized_path.exists():
        raise FileNotFoundError(normalized_path)

    if not counts_path.exists():
        raise FileNotFoundError(
            f"{counts_path} is required to print raw counts inside cells."
        )

    normalized = pd.read_csv(normalized_path, index_col=0)
    counts = pd.read_csv(counts_path, index_col=0)

    normalized.index = normalized.index.astype(str)
    normalized.columns = normalized.columns.astype(str)
    counts.index = counts.index.astype(str)
    counts.columns = counts.columns.astype(str)

    if normalized.shape != counts.shape:
        raise ValueError(
            f"{rank}: normalized and count matrices have different shapes: "
            f"{normalized.shape} versus {counts.shape}"
        )

    if not normalized.index.equals(counts.index):
        raise ValueError(f"{rank}: row labels differ between the two files.")

    if not normalized.columns.equals(counts.columns):
        raise ValueError(
            f"{rank}: column labels differ between the two files."
        )

    values = normalized.to_numpy(dtype=float)

    if np.nanmin(values) < -1e-12 or np.nanmax(values) > 1 + 1e-12:
        raise ValueError(
            f"{rank}: the normalized matrix contains values outside [0, 1]."
        )

    return normalized, counts


# ---------------------------------------------------------------------
# Plot settings by matrix size
# ---------------------------------------------------------------------

def size_settings(n_classes: int) -> dict[str, float | tuple[float, float]]:
    """
    Increase canvas size and reduce annotation fonts as the matrix grows.
    """
    if n_classes >= 60:
        return {
            "figsize": (28.0, 26.0),
            "tick_font": 5.4,
            "cell_font": 2.6,
            "axis_font": 12.0,
            "title_font": 15.0,
            "rotation": 55.0,
        }

    if n_classes >= 40:
        return {
            "figsize": (22.0, 20.0),
            "tick_font": 6.5,
            "cell_font": 3.4,
            "axis_font": 12.0,
            "title_font": 15.0,
            "rotation": 55.0,
        }

    return {
        "figsize": (16.0, 14.0),
        "tick_font": 8.0,
        "cell_font": 5.0,
        "axis_font": 12.0,
        "title_font": 15.0,
        "rotation": 50.0,
    }


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

def plot_reference_style(
    normalized: pd.DataFrame,
    counts: pd.DataFrame,
    rank: str,
) -> None:
    labels = normalized.index.tolist()
    n_classes = len(labels)
    settings = size_settings(n_classes)

    fig, ax = plt.subplots(figsize=settings["figsize"])

    image = ax.imshow(
        normalized.to_numpy(dtype=float),
        cmap=COLORMAP,
        vmin=0.0,
        vmax=1.0,
        aspect="equal",
        interpolation="nearest",
    )

    positions = np.arange(n_classes)

    ax.set_xticks(positions)
    ax.set_yticks(positions)

    ax.set_xticklabels(
        labels,
        rotation=settings["rotation"],
        ha="right",
        rotation_mode="anchor",
        fontsize=settings["tick_font"],
    )
    ax.set_yticklabels(
        labels,
        fontsize=settings["tick_font"],
    )

    # Italicize scientific names at species and genus levels.
    if rank in {"species", "genus"}:
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontstyle("italic")

    # Thin white cell boundaries, close to the supplied visual style.
    ax.set_xticks(np.arange(-0.5, n_classes, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_classes, 1), minor=True)
    ax.grid(
        which="minor",
        color="white",
        linestyle="-",
        linewidth=0.35,
        alpha=0.75,
    )
    ax.tick_params(which="minor", bottom=False, left=False)

    count_values = counts.to_numpy(dtype=int)
    normalized_values = normalized.to_numpy(dtype=float)

    # Print raw counts in every cell, including zero, as in the reference.
    for row_index in range(n_classes):
        for column_index in range(n_classes):
            count = int(count_values[row_index, column_index])

            if not ANNOTATE_ALL_CELLS and count == 0:
                continue

            # White text only for the darkest cells; black elsewhere.
            text_color = (
                "white"
                if normalized_values[row_index, column_index] >= 0.72
                else "black"
            )

            ax.text(
                column_index,
                row_index,
                str(count),
                ha="center",
                va="center",
                fontsize=settings["cell_font"],
                color=text_color,
                fontweight=(
                    "bold"
                    if row_index == column_index
                    else "normal"
                ),
            )

    singular = {
        "species": "Species",
        "genus": "Genus",
        "family": "Family",
    }[rank]

    ax.set_title(
        f"{singular} Confusion Matrix",
        fontsize=settings["title_font"],
        pad=12,
    )
    ax.set_ylabel(
        f"Original {singular}",
        fontsize=settings["axis_font"],
    )
    ax.set_xlabel(
        f"Predicted {singular}",
        fontsize=settings["axis_font"],
        labelpad=14,
    )

    # Keep first row at the top.
    ax.set_ylim(n_classes - 0.5, -0.5)
    ax.set_xlim(-0.5, n_classes - 0.5)

    # The reference figure has no colorbar, so none is included here.
    fig.tight_layout()

    output_stem = OUTPUT_DIR / f"confusion_matrix_{rank}_reference_style"

    fig.savefig(
        output_stem.with_suffix(".png"),
        dpi=PNG_DPI,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        output_stem.with_suffix(".pdf"),
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def main() -> None:
    for rank in RANKS:
        normalized, counts = load_matrix(rank)
        plot_reference_style(normalized, counts, rank)

        print(
            f"Created {rank} matrix with "
            f"{normalized.shape[0]} classes."
        )

    print(f"Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()