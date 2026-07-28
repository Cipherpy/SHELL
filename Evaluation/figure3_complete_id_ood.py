"""
Create Figure 3: ID-test and within-OOD retrieval across representations.

Important
---------
The supplied table labels the metric as "mAP". Keep METRIC_LABEL = "mAP"
unless AP was first computed separately for every taxon and then averaged
equally across taxa. After verifying class balancing, change the label to
"Macro-mAP".

The supplied results contain one point estimate per condition and no
training-seed or query-level bootstrap output. The current figure therefore
does not display confidence intervals. Optional confidence intervals can be
added by supplying ci_low and ci_high columns to plot_panel().
"""

from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = [
    "Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif",
]
plt.rcParams["font.size"] = 11

OUT = Path(__file__).resolve().parent
XLSX_PATH = OUT / "fig3.xlsx"
METRIC_LABEL = "mAP"  # Change to "Macro-mAP" only after class-balanced verification.
SAVE_DPI = 1200

REPRESENTATION_ORDER = [
    "Frozen",
    "PCA-256",
    "Flat",
    "Multirank",
    "Taxonomy-aware",
]

BACKBONE_ORDER = [
    "ResNet-152",
    "ViT-B/16",
    "CLIP ViT-B/32",
    "DINOv2-base",
]

RANK_ORDER = ["Species", "Genus", "Family"]
DOMAIN_ORDER = ["ID-test", "OOD"]

MARKERS = ["o", "s", "^", "D"]
LINESTYLES = ["-", "--", "-.", ":"]

SHEET_TO_DOMAIN = {"ID-test": "ID-test", "OOD": "OOD"}

REPRESENTATION_LABELS = {
    "frozen": "Frozen",
    "pca": "PCA-256",
    "flat": "Flat",
    "multirank": "Multirank",
    "taxonomy-aware": "Taxonomy-aware",
}

BACKBONE_LABELS = {
    "resnet152": "ResNet-152",
    "vit": "ViT-B/16",
    "clip": "CLIP ViT-B/32",
    "dinov2": "DINOv2-base",
}


def build_data(xlsx_path: Path = XLSX_PATH) -> pd.DataFrame:
    """Load the ID-test and within-OOD mAP values from fig3.xlsx into long format."""
    frames = []
    for sheet_name, domain in SHEET_TO_DOMAIN.items():
        sheet = pd.read_excel(xlsx_path, sheet_name=sheet_name)
        sheet = sheet.rename(columns={"Unnamed: 0": "representation"})
        sheet["domain"] = domain
        sheet["representation"] = sheet["representation"].map(REPRESENTATION_LABELS)
        sheet["backbone"] = sheet["model"].map(BACKBONE_LABELS)
        frames.append(
            sheet[
                [
                    "domain", "representation", "backbone",
                    "mAP_species", "mAP_genus", "mAP_family",
                ]
            ]
        )

    wide = pd.concat(frames, ignore_index=True).rename(
        columns={
            "mAP_species": "Species",
            "mAP_genus": "Genus",
            "mAP_family": "Family",
        }
    )

    long = wide.melt(
        id_vars=["domain", "representation", "backbone"],
        value_vars=RANK_ORDER,
        var_name="rank",
        value_name="mAP",
    )
    long["domain"] = pd.Categorical(
        long["domain"], categories=DOMAIN_ORDER, ordered=True
    )
    long["representation"] = pd.Categorical(
        long["representation"], categories=REPRESENTATION_ORDER, ordered=True
    )
    long["backbone"] = pd.Categorical(
        long["backbone"], categories=BACKBONE_ORDER, ordered=True
    )
    long["rank"] = pd.Categorical(
        long["rank"], categories=RANK_ORDER, ordered=True
    )
    return long.sort_values(
        ["domain", "rank", "backbone", "representation"]
    ).reset_index(drop=True)


def comparison_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive taxonomy-aware comparisons for each domain and rank."""
    records = []
    controls = ["Frozen", "PCA-256", "Flat", "Multirank"]

    for domain in DOMAIN_ORDER:
        for rank in RANK_ORDER:
            panel = data[(data["domain"] == domain) & (data["rank"] == rank)]
            wide = panel.pivot(
                index="backbone",
                columns="representation",
                values="mAP",
            ).reindex(BACKBONE_ORDER)

            best_control = wide[controls].max(axis=1)
            records.append(
                {
                    "domain": domain,
                    "rank": rank,
                    "taxonomy_aware_mean": wide["Taxonomy-aware"].mean(),
                    "delta_vs_frozen": (
                        wide["Taxonomy-aware"] - wide["Frozen"]
                    ).mean(),
                    "delta_vs_multirank": (
                        wide["Taxonomy-aware"] - wide["Multirank"]
                    ).mean(),
                    "delta_vs_strongest_control": (
                        wide["Taxonomy-aware"] - best_control
                    ).mean(),
                    "wins_or_ties_vs_strongest_control": int(
                        (wide["Taxonomy-aware"] >= best_control).sum()
                    ),
                    "wins_vs_frozen": int(
                        (wide["Taxonomy-aware"] > wide["Frozen"]).sum()
                    ),
                    "wins_vs_multirank": int(
                        (wide["Taxonomy-aware"] > wide["Multirank"]).sum()
                    ),
                }
            )

    return pd.DataFrame(records)


def plot_panel(
    data: pd.DataFrame,
    domain: str,
    rank: str,
    panel_letter: str,
    show_y_labels: bool,
    png_path: Path,
    svg_path: Path,
) -> None:
    """
    Draw one independent panel.

    If ci_low and ci_high columns are later added to the input dataframe,
    error bars are drawn automatically.
    """
    panel = data[(data["domain"] == domain) & (data["rank"] == rank)].copy()
    x = np.arange(len(REPRESENTATION_ORDER))
    x_labels = ["Frozen", "PCA-256", "Flat", "Multi-\nrank", "Taxonomy-\naware"]

    fig = plt.figure(figsize=(4.2, 3.3), dpi=SAVE_DPI)
    ax = fig.add_axes([0.20, 0.25, 0.72, 0.62])

    for idx, backbone in enumerate(BACKBONE_ORDER):
        series = (
            panel[panel["backbone"] == backbone]
            .sort_values("representation")
        )
        y = series["mAP"].to_numpy()

        if {"ci_low", "ci_high"}.issubset(series.columns):
            lower = y - series["ci_low"].to_numpy()
            upper = series["ci_high"].to_numpy() - y
            ax.errorbar(
                x,
                y,
                yerr=np.vstack([lower, upper]),
                marker=MARKERS[idx],
                linestyle=LINESTYLES[idx],
                linewidth=1.7,
                markersize=4.8,
                capsize=2.5,
                label=backbone,
            )
        else:
            ax.plot(
                x,
                y,
                marker=MARKERS[idx],
                linestyle=LINESTYLES[idx],
                linewidth=1.7,
                markersize=4.8,
                label=backbone,
            )

    ax.set_title(rank, fontweight="bold", pad=8)
    ax.set_xlim(-0.15, 4.15)
    ax.set_ylim(0.35, 0.92)
    ax.set_yticks(np.arange(0.4, 0.91, 0.1))
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=11)
    ax.set_xlabel("Representation", fontsize=11)

    if show_y_labels:
        ax.set_ylabel(f"{domain}\n{METRIC_LABEL}", fontsize=11)
    else:
        ax.tick_params(axis="y", labelleft=False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.text(
        0.035,
        0.935,
        panel_letter,
        fontsize=11,
        fontweight="bold",
        ha="left",
        va="top",
    )

    fig.savefig(png_path, dpi=SAVE_DPI)
    fig.savefig(svg_path, dpi=SAVE_DPI)
    plt.close(fig)


def make_legend_banner(path: Path) -> None:
    """Create a single shared legend using default plot colors."""
    fig = plt.figure(figsize=(12.6, 1.2), dpi=SAVE_DPI)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.axis("off")

    for idx, backbone in enumerate(BACKBONE_ORDER):
        ax.plot(
            [],
            [],
            marker=MARKERS[idx],
            linestyle=LINESTYLES[idx],
            linewidth=1.7,
            markersize=5,
            label=backbone,
        )

    ax.legend(
        loc="center",
        ncol=4,
        frameon=False,
        fontsize=11,
        handlelength=2.6,
        columnspacing=2.0,
    )
    fig.savefig(path, dpi=SAVE_DPI)
    plt.close(fig)


def assemble_composite(
    banner_path: Path,
    panel_paths: list[Path],
    output_png: Path,
    output_pdf: Path,
) -> None:
    """Assemble six independently drawn panels into a 2 × 3 figure."""
    banner = Image.open(banner_path).convert("RGB")
    panels = [Image.open(path).convert("RGB") for path in panel_paths]

    panel_w, panel_h = panels[0].size
    canvas_w = panel_w * 3
    canvas_h = banner.height + panel_h * 2

    if banner.width != canvas_w:
        banner = banner.resize((canvas_w, banner.height))

    background = banner.getpixel((0, 0))
    canvas = Image.new("RGB", (canvas_w, canvas_h), background)
    canvas.paste(banner, (0, 0))

    for index, panel in enumerate(panels):
        row = index // 3
        col = index % 3
        canvas.paste(
            panel,
            (col * panel_w, banner.height + row * panel_h),
        )

    canvas.save(output_png, dpi=(SAVE_DPI, SAVE_DPI))
    canvas.save(output_pdf, "PDF", resolution=float(SAVE_DPI))


def main() -> None:
    data = build_data()
    data.to_csv(OUT / "figure3_id_ood_values.csv", index=False)

    summary = comparison_summary(data)
    summary.to_csv(OUT / "figure3_comparison_summary.csv", index=False)

    panel_dir = OUT / "figure3_panels"
    panel_dir.mkdir(exist_ok=True)

    panel_paths: list[Path] = []
    panel_svgs: list[Path] = []
    letters = iter("ABCDEF")

    for domain in DOMAIN_ORDER:
        for col_index, rank in enumerate(RANK_ORDER):
            stem = f"{domain.lower().replace('-', '_')}_{rank.lower()}"
            png_path = panel_dir / f"{stem}.png"
            svg_path = panel_dir / f"{stem}.svg"
            plot_panel(
                data=data,
                domain=domain,
                rank=rank,
                panel_letter=next(letters),
                show_y_labels=(col_index == 0),
                png_path=png_path,
                svg_path=svg_path,
            )
            panel_paths.append(png_path)
            panel_svgs.append(svg_path)

    banner_path = panel_dir / "legend_banner.png"
    make_legend_banner(banner_path)

    assemble_composite(
        banner_path=banner_path,
        panel_paths=panel_paths,
        output_png=OUT / "figure3_id_ood_retrieval.png",
        output_pdf=OUT / "figure3_id_ood_retrieval.pdf",
    )

    with ZipFile(
        OUT / "figure3_editable_panels.zip",
        "w",
        compression=ZIP_DEFLATED,
    ) as archive:
        for path in panel_svgs:
            archive.write(path, arcname=path.name)


if __name__ == "__main__":
    main()