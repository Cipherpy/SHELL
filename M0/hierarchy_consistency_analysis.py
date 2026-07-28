#!/usr/bin/env python3
"""Compute class-balanced taxonomic hierarchy consistency from image embeddings.

Expected input columns:
    image_id, specimen_id, species, genus, family, embedding

The embedding column may contain Python/JSON-style lists, for example:
    "[0.12, -0.05, ...]"
Alternatively, omit the embedding column and provide numeric columns named z_0, z_1, ...

The script:
1. validates the taxonomy;
2. L2-normalizes image embeddings;
3. averages embeddings within physical specimens and re-normalizes;
4. samples four balanced pair strata;
5. computes cosine distances;
6. estimates H_SG, H_GF, H_FO, H and cluster-bootstrap confidence intervals;
7. writes auditable CSV tables and two figures.
"""

from __future__ import annotations

import argparse
import ast
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STRATA = (
    "same_species",
    "same_genus_different_species",
    "same_family_different_genera",
    "different_families",
)

DISPLAY_NAMES = {
    "same_species": "Same species",
    "same_genus_different_species": "Same genus, different species",
    "same_family_different_genera": "Same family, different genera",
    "different_families": "Different families",
}

REQUIRED_METADATA = ("image_id", "specimen_id", "species", "genus", "family")


@dataclass(frozen=True)
class AnalysisResult:
    specimen_metadata: pd.DataFrame
    specimen_embeddings: np.ndarray
    pairs: pd.DataFrame
    pair_distances: pd.DataFrame
    distance_summary: pd.DataFrame
    score_summary: pd.DataFrame
    bootstrap_scores: pd.DataFrame


def read_table(path: Path, sheet_name: str | None = None) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=sheet_name or 0)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported input format: {suffix}. Use CSV, XLSX/XLS, or Parquet.")


def parse_embedding(value: Any) -> np.ndarray:
    """Parse one embedding stored as a list/array or list-like string."""
    if isinstance(value, np.ndarray):
        arr = value
    elif isinstance(value, (list, tuple)):
        arr = np.asarray(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("Encountered an empty embedding string.")

        # Common representations: "array([...])", "tensor([...])", "([...])".
        for prefix in ("array(", "tensor("):
            if text.startswith(prefix) and text.endswith(")"):
                text = text[len(prefix) : -1]
                break

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = ast.literal_eval(text)
        arr = np.asarray(parsed)
    else:
        raise TypeError(f"Unsupported embedding value type: {type(value)!r}")

    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("Embedding is empty or contains NaN/inf values.")
    return arr


def extract_embeddings(df: pd.DataFrame, embedding_col: str) -> np.ndarray:
    if embedding_col in df.columns:
        vectors = [parse_embedding(v) for v in df[embedding_col].tolist()]
    else:
        z_cols = [c for c in df.columns if str(c).startswith("z_")]
        if not z_cols:
            raise KeyError(
                f"No '{embedding_col}' column and no z_0, z_1, ... columns were found."
            )

        def z_key(name: str) -> tuple[int, str]:
            tail = str(name).split("z_", 1)[1]
            return (int(tail), str(name)) if tail.isdigit() else (10**9, str(name))

        z_cols = sorted(z_cols, key=z_key)
        vectors = [row for row in df[z_cols].to_numpy(dtype=np.float32)]

    dims = {int(v.size) for v in vectors}
    if len(dims) != 1:
        raise ValueError(f"Embeddings have inconsistent dimensions: {sorted(dims)}")
    return np.vstack(vectors).astype(np.float32, copy=False)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 0):
        bad = np.flatnonzero(norms.reshape(-1) <= 0)[:10].tolist()
        raise ValueError(f"Zero-norm embeddings found at rows {bad}.")
    return x / norms


def validate_input(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_METADATA if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    clean = df.copy()
    for col in REQUIRED_METADATA:
        clean[col] = clean[col].astype("string").str.strip()

    invalid = clean[list(REQUIRED_METADATA)].isna().any(axis=1)
    invalid |= (clean[list(REQUIRED_METADATA)] == "").any(axis=1)
    if invalid.any():
        raise ValueError(
            f"{int(invalid.sum())} rows have missing/blank image, specimen, or taxonomy fields."
        )

    # Each physical specimen must have one taxonomy.
    for col in ("species", "genus", "family"):
        counts = clean.groupby("specimen_id", observed=True)[col].nunique(dropna=False)
        bad = counts[counts != 1]
        if not bad.empty:
            raise ValueError(
                f"Some specimen_id values map to multiple {col} labels. Examples: "
                f"{bad.index[:10].tolist()}"
            )

    # The taxonomy itself must be nested.
    species_to_genus = clean.groupby("species", observed=True)["genus"].nunique()
    bad_species = species_to_genus[species_to_genus != 1]
    if not bad_species.empty:
        raise ValueError(
            "Some species map to multiple genera. Standardize taxonomy first. Examples: "
            f"{bad_species.index[:10].tolist()}"
        )

    genus_to_family = clean.groupby("genus", observed=True)["family"].nunique()
    bad_genera = genus_to_family[genus_to_family != 1]
    if not bad_genera.empty:
        raise ValueError(
            "Some genera map to multiple families. Standardize taxonomy first. Examples: "
            f"{bad_genera.index[:10].tolist()}"
        )

    return clean.reset_index(drop=True)


def aggregate_to_specimens(
    image_df: pd.DataFrame, image_embeddings: np.ndarray
) -> tuple[pd.DataFrame, np.ndarray]:
    """Average normalized image embeddings within specimen, then re-normalize."""
    image_embeddings = l2_normalize(image_embeddings)
    groups = image_df.groupby("specimen_id", sort=False, observed=True).indices

    metadata_rows: list[dict[str, Any]] = []
    specimen_vectors: list[np.ndarray] = []

    for specimen_id, indices in groups.items():
        idx = np.asarray(indices, dtype=np.int64)
        first = image_df.iloc[int(idx[0])]
        vector = image_embeddings[idx].mean(axis=0)
        specimen_vectors.append(vector)
        metadata_rows.append(
            {
                "specimen_id": str(specimen_id),
                "species": str(first["species"]),
                "genus": str(first["genus"]),
                "family": str(first["family"]),
                "n_images": int(idx.size),
                "image_ids": "|".join(image_df.iloc[idx]["image_id"].astype(str).tolist()),
            }
        )

    specimen_df = pd.DataFrame(metadata_rows)
    specimen_x = l2_normalize(np.vstack(specimen_vectors).astype(np.float32))
    specimen_df.insert(0, "specimen_row", np.arange(len(specimen_df), dtype=np.int64))
    return specimen_df, specimen_x


def balanced_schedule(items: Sequence[Any], n: int, rng: np.random.Generator) -> list[Any]:
    """Return n items with counts differing by at most one, randomized within cycles."""
    items = list(items)
    if not items:
        raise ValueError("Cannot create a balanced schedule from an empty item list.")
    out: list[Any] = []
    while len(out) < n:
        order = rng.permutation(len(items))
        needed = n - len(out)
        out.extend(items[int(i)] for i in order[:needed])
    return out


def sample_balanced_pairs(
    meta: pd.DataFrame,
    n_pairs_per_stratum: int,
    seed: int,
    min_specimens_per_species: int = 2,
) -> pd.DataFrame:
    """Sample four class-balanced taxonomic pair distributions.

    Sampling target:
      same species: species are equally weighted;
      same genus/different species: eligible genera are equally weighted;
      same family/different genera: eligible families are equally weighted;
      different families: unordered family pairs are equally weighted.

    Pair draws are Monte Carlo draws from these balanced targets. Exact specimen pairs
    may recur for very small taxa; confidence intervals therefore cluster by balance_unit.
    """
    if n_pairs_per_stratum <= 0:
        raise ValueError("n_pairs_per_stratum must be positive.")
    if min_specimens_per_species < 2:
        raise ValueError("min_specimens_per_species must be at least 2.")

    rng = np.random.default_rng(seed)

    species_to_rows = {
        str(k): np.asarray(v, dtype=np.int64)
        for k, v in meta.groupby("species", sort=False, observed=True).indices.items()
    }
    genus_to_species = {
        str(k): list(pd.unique(g["species"].astype(str)))
        for k, g in meta.groupby("genus", sort=False, observed=True)
    }
    family_to_genera = {
        str(k): list(pd.unique(g["genus"].astype(str)))
        for k, g in meta.groupby("family", sort=False, observed=True)
    }
    genus_to_rows = {
        str(k): np.asarray(v, dtype=np.int64)
        for k, v in meta.groupby("genus", sort=False, observed=True).indices.items()
    }

    # Taxonomy lookup tables.
    genus_to_family = (
        meta.drop_duplicates("genus").set_index("genus")["family"].astype(str).to_dict()
    )

    eligible_species = sorted(
        [s for s, rows in species_to_rows.items() if len(rows) >= min_specimens_per_species]
    )
    eligible_genera = sorted([g for g, spp in genus_to_species.items() if len(spp) >= 2])
    eligible_families = sorted([f for f, genera in family_to_genera.items() if len(genera) >= 2])
    all_families = sorted(family_to_genera)
    family_pairs = list(combinations(all_families, 2))

    if not eligible_species:
        raise ValueError("No species has enough specimens for the same-species stratum.")
    if not eligible_genera:
        raise ValueError("No genus contains at least two species.")
    if not eligible_families:
        raise ValueError("No family contains at least two genera.")
    if not family_pairs:
        raise ValueError("At least two families are required.")

    rows_out: list[dict[str, Any]] = []

    def add_pair(stratum: str, i: int, j: int, unit: str) -> None:
        if i == j:
            raise RuntimeError("Sampler generated a self-pair.")
        a, b = (i, j) if i < j else (j, i)
        ri, rj = meta.iloc[a], meta.iloc[b]
        rows_out.append(
            {
                "stratum": stratum,
                "specimen_i": str(ri["specimen_id"]),
                "specimen_j": str(rj["specimen_id"]),
                "species_i": str(ri["species"]),
                "species_j": str(rj["species"]),
                "genus_i": str(ri["genus"]),
                "genus_j": str(rj["genus"]),
                "family_i": str(ri["family"]),
                "family_j": str(rj["family"]),
                "balance_unit": unit,
                "sampling_seed": int(seed),
            }
        )

    # 1. Same species, different specimens.
    for species in balanced_schedule(eligible_species, n_pairs_per_stratum, rng):
        i, j = rng.choice(species_to_rows[species], size=2, replace=False)
        add_pair("same_species", int(i), int(j), f"species::{species}")

    # 2. Same genus, different species.
    for genus in balanced_schedule(eligible_genera, n_pairs_per_stratum, rng):
        sp1, sp2 = rng.choice(genus_to_species[genus], size=2, replace=False)
        i = int(rng.choice(species_to_rows[str(sp1)]))
        j = int(rng.choice(species_to_rows[str(sp2)]))
        add_pair(
            "same_genus_different_species",
            i,
            j,
            f"genus::{genus}",
        )

    # 3. Same family, different genera.
    for family in balanced_schedule(eligible_families, n_pairs_per_stratum, rng):
        g1, g2 = rng.choice(family_to_genera[family], size=2, replace=False)
        sp1 = str(rng.choice(genus_to_species[str(g1)]))
        sp2 = str(rng.choice(genus_to_species[str(g2)]))
        i = int(rng.choice(species_to_rows[sp1]))
        j = int(rng.choice(species_to_rows[sp2]))
        add_pair(
            "same_family_different_genera",
            i,
            j,
            f"family::{family}",
        )

    # 4. Different families, balancing unordered family pairs.
    for family1, family2 in balanced_schedule(family_pairs, n_pairs_per_stratum, rng):
        g1 = str(rng.choice(family_to_genera[str(family1)]))
        g2 = str(rng.choice(family_to_genera[str(family2)]))
        # Defensive check against inconsistent taxonomy.
        if genus_to_family[g1] == genus_to_family[g2]:
            raise RuntimeError("Different-family sampler selected genera from the same family.")
        sp1 = str(rng.choice(genus_to_species[g1]))
        sp2 = str(rng.choice(genus_to_species[g2]))
        i = int(rng.choice(species_to_rows[sp1]))
        j = int(rng.choice(species_to_rows[sp2]))
        unit = "family_pair::" + "||".join(sorted((str(family1), str(family2))))
        add_pair("different_families", i, j, unit)

    pairs = pd.DataFrame(rows_out)
    pairs.insert(0, "pair_id", np.arange(len(pairs), dtype=np.int64))
    pairs["pair_key"] = pairs.apply(
        lambda r: "||".join(sorted((str(r["specimen_i"]), str(r["specimen_j"])))), axis=1
    )
    validate_pair_strata(pairs)
    return pairs


def validate_pair_strata(pairs: pd.DataFrame) -> None:
    same_specimen = pairs["specimen_i"].eq(pairs["specimen_j"])
    if same_specimen.any():
        raise ValueError("Pair table contains same-specimen pairs.")

    expected = np.select(
        [
            pairs["species_i"].eq(pairs["species_j"]),
            pairs["genus_i"].eq(pairs["genus_j"]),
            pairs["family_i"].eq(pairs["family_j"]),
        ],
        [
            "same_species",
            "same_genus_different_species",
            "same_family_different_genera",
        ],
        default="different_families",
    )
    mismatch = pairs["stratum"].to_numpy() != expected
    if mismatch.any():
        examples = pairs.loc[mismatch].head(5).to_dict("records")
        raise ValueError(f"Pair-stratum validation failed. Examples: {examples}")


def load_pair_index(path: Path) -> pd.DataFrame:
    pairs = pd.read_csv(path)
    required = {
        "pair_id", "stratum", "specimen_i", "specimen_j",
        "species_i", "species_j", "genus_i", "genus_j",
        "family_i", "family_j", "balance_unit",
    }
    missing = sorted(required.difference(pairs.columns))
    if missing:
        raise KeyError(f"Pair-index file is missing columns: {missing}")
    for col in (
        "stratum", "specimen_i", "specimen_j", "species_i", "species_j",
        "genus_i", "genus_j", "family_i", "family_j", "balance_unit",
    ):
        pairs[col] = pairs[col].astype(str)
    if "pair_key" not in pairs.columns:
        pairs["pair_key"] = pairs.apply(
            lambda r: "||".join(sorted((str(r["specimen_i"]), str(r["specimen_j"])))),
            axis=1,
        )
    validate_pair_strata(pairs)
    return pairs


def attach_cosine_distances(
    specimen_meta: pd.DataFrame,
    specimen_embeddings: np.ndarray,
    pairs: pd.DataFrame,
    model_name: str,
) -> pd.DataFrame:
    specimen_embeddings = l2_normalize(specimen_embeddings)
    id_to_row = pd.Series(
        specimen_meta["specimen_row"].to_numpy(),
        index=specimen_meta["specimen_id"].astype(str),
    )
    i = pairs["specimen_i"].map(id_to_row)
    j = pairs["specimen_j"].map(id_to_row)
    if i.isna().any() or j.isna().any():
        raise KeyError("Some pair specimen IDs are absent from the embedding table.")

    ii = i.to_numpy(dtype=np.int64)
    jj = j.to_numpy(dtype=np.int64)
    similarity = np.einsum("ij,ij->i", specimen_embeddings[ii], specimen_embeddings[jj])
    distances = 1.0 - np.clip(similarity, -1.0, 1.0)

    out = pairs.copy()
    out["model"] = model_name
    out["embedding_dim"] = int(specimen_embeddings.shape[1])
    out["distance_metric"] = "cosine_distance"
    out["distance"] = distances.astype(np.float64)
    return out


def probability_less(a: Iterable[float], b: Iterable[float]) -> float:
    """Estimate P(A < B) + 0.5 P(A = B) exactly from two empirical samples."""
    x = np.asarray(list(a), dtype=np.float64)
    y = np.asarray(list(b), dtype=np.float64)
    if x.size == 0 or y.size == 0:
        return float("nan")
    ys = np.sort(y)
    left = np.searchsorted(ys, x, side="left")
    right = np.searchsorted(ys, x, side="right")
    n_greater = y.size - right
    n_equal = right - left
    return float(np.sum(n_greater + 0.5 * n_equal) / (x.size * y.size))


def compute_h(pair_distances: pd.DataFrame) -> dict[str, float]:
    d = {
        stratum: pair_distances.loc[
            pair_distances["stratum"].eq(stratum), "distance"
        ].to_numpy(dtype=np.float64)
        for stratum in STRATA
    }
    h_sg = probability_less(d[STRATA[0]], d[STRATA[1]])
    h_gf = probability_less(d[STRATA[1]], d[STRATA[2]])
    h_fo = probability_less(d[STRATA[2]], d[STRATA[3]])
    return {
        "H_SG": h_sg,
        "H_GF": h_gf,
        "H_FO": h_fo,
        "H": float(np.mean([h_sg, h_gf, h_fo])),
    }


def summarize_distances(pair_distances: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for stratum in STRATA:
        g = pair_distances.loc[pair_distances["stratum"].eq(stratum)]
        x = g["distance"].to_numpy(dtype=np.float64)
        records.append(
            {
                "model": str(g["model"].iloc[0]),
                "stratum": stratum,
                "stratum_label": DISPLAY_NAMES[stratum],
                "n_pair_draws": int(x.size),
                "n_unique_pairs": int(g["pair_key"].nunique()),
                "n_balance_units": int(g["balance_unit"].nunique()),
                "mean_distance": float(np.mean(x)),
                "sd_distance": float(np.std(x, ddof=1)) if x.size > 1 else float("nan"),
                "median_distance": float(np.median(x)),
                "q1_distance": float(np.quantile(x, 0.25)),
                "q3_distance": float(np.quantile(x, 0.75)),
            }
        )
    return pd.DataFrame(records)


def _cluster_resample_distances(
    g: pd.DataFrame, rng: np.random.Generator
) -> np.ndarray:
    clusters = {
        str(unit): sub["distance"].to_numpy(dtype=np.float64)
        for unit, sub in g.groupby("balance_unit", sort=False, observed=True)
    }
    units = list(clusters)
    selected = rng.choice(units, size=len(units), replace=True)
    chunks: list[np.ndarray] = []
    for unit in selected:
        values = clusters[str(unit)]
        # Resample within the selected taxonomic cluster as well.
        chunks.append(rng.choice(values, size=values.size, replace=True))
    return np.concatenate(chunks)


def cluster_bootstrap_h(
    pair_distances: pd.DataFrame,
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    if n_bootstrap <= 0:
        return pd.DataFrame(columns=["bootstrap", "H_SG", "H_GF", "H_FO", "H"])

    rng = np.random.default_rng(seed)
    by_stratum = {
        s: pair_distances.loc[pair_distances["stratum"].eq(s)].copy()
        for s in STRATA
    }
    records: list[dict[str, float | int]] = []
    for b in range(n_bootstrap):
        d = {s: _cluster_resample_distances(by_stratum[s], rng) for s in STRATA}
        h_sg = probability_less(d[STRATA[0]], d[STRATA[1]])
        h_gf = probability_less(d[STRATA[1]], d[STRATA[2]])
        h_fo = probability_less(d[STRATA[2]], d[STRATA[3]])
        records.append(
            {
                "bootstrap": b,
                "H_SG": h_sg,
                "H_GF": h_gf,
                "H_FO": h_fo,
                "H": float(np.mean([h_sg, h_gf, h_fo])),
            }
        )
    return pd.DataFrame(records)


def summarize_scores(
    pair_distances: pd.DataFrame,
    bootstrap_scores: pd.DataFrame,
) -> pd.DataFrame:
    point = compute_h(pair_distances)
    model = str(pair_distances["model"].iloc[0])
    row: dict[str, Any] = {
        "model": model,
        "embedding_dim": int(pair_distances["embedding_dim"].iloc[0]),
        "distance_metric": str(pair_distances["distance_metric"].iloc[0]),
        **point,
    }

    for metric in ("H_SG", "H_GF", "H_FO", "H"):
        if bootstrap_scores.empty:
            row[f"{metric}_ci_low"] = float("nan")
            row[f"{metric}_ci_high"] = float("nan")
        else:
            low, high = np.quantile(
                bootstrap_scores[metric].to_numpy(dtype=np.float64), [0.025, 0.975]
            )
            row[f"{metric}_ci_low"] = float(low)
            row[f"{metric}_ci_high"] = float(high)

    medians = (
        pair_distances.groupby("stratum", observed=True)["distance"].median().to_dict()
    )
    row["median_ordering_holds"] = bool(
        medians[STRATA[0]] < medians[STRATA[1]] < medians[STRATA[2]] < medians[STRATA[3]]
    )
    row["n_pair_draws_per_stratum"] = int(
        pair_distances.groupby("stratum", observed=True).size().min()
    )
    return pd.DataFrame([row])


def plot_distance_distributions(pair_distances: pd.DataFrame, path: Path) -> None:
    data = [
        pair_distances.loc[pair_distances["stratum"].eq(s), "distance"].to_numpy()
        for s in STRATA
    ]
    labels = [DISPLAY_NAMES[s] for s in STRATA]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.set_ylabel("Cosine distance")
    ax.set_title(str(pair_distances["model"].iloc[0]))
    ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_h_components(score_summary: pd.DataFrame, path: Path) -> None:
    row = score_summary.iloc[0]
    metrics = ["H_SG", "H_GF", "H_FO", "H"]
    labels = ["Species < genus", "Genus < family", "Family < other", "Overall H"]
    values = np.asarray([row[m] for m in metrics], dtype=float)
    lows = np.asarray([row[f"{m}_ci_low"] for m in metrics], dtype=float)
    highs = np.asarray([row[f"{m}_ci_high"] for m in metrics], dtype=float)
    yerr = np.vstack([values - lows, highs - values])

    fig, ax = plt.subplots(figsize=(8, 5.5))
    x = np.arange(len(metrics))
    ax.errorbar(x, values, yerr=yerr, fmt="o", capsize=4)
    ax.axhline(0.5, linestyle="--", linewidth=1)
    ax.set_xticks(x, labels, rotation=18)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Ordering probability")
    ax.set_title(str(row["model"]))
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_analysis(
    input_path: Path,
    output_dir: Path,
    model_name: str,
    embedding_col: str = "embedding",
    sheet_name: str | None = None,
    n_pairs_per_stratum: int = 20_000,
    n_bootstrap: int = 1_000,
    seed: int = 20260721,
    min_specimens_per_species: int = 2,
    pair_index_path: Path | None = None,
) -> AnalysisResult:
    raw = read_table(input_path, sheet_name=sheet_name)
    if "split" in raw.columns:
        observed_splits = sorted(raw["split"].dropna().astype(str).str.strip().unique().tolist())
        if len(observed_splits) > 1:
            raise ValueError(
                "Input contains multiple splits. Run the hierarchy analysis separately "
                f"for each split; observed splits: {observed_splits}"
            )
    clean = validate_input(raw)
    image_x = extract_embeddings(clean, embedding_col=embedding_col)
    specimen_meta, specimen_x = aggregate_to_specimens(clean, image_x)

    if pair_index_path is None:
        pairs = sample_balanced_pairs(
            specimen_meta,
            n_pairs_per_stratum=n_pairs_per_stratum,
            seed=seed,
            min_specimens_per_species=min_specimens_per_species,
        )
    else:
        pairs = load_pair_index(pair_index_path)
    pair_distances = attach_cosine_distances(
        specimen_meta, specimen_x, pairs, model_name=model_name
    )
    distance_summary = summarize_distances(pair_distances)
    bootstrap_scores = cluster_bootstrap_h(
        pair_distances, n_bootstrap=n_bootstrap, seed=seed + 1
    )
    score_summary = summarize_scores(pair_distances, bootstrap_scores)

    output_dir.mkdir(parents=True, exist_ok=True)
    specimen_meta.to_csv(output_dir / "specimen_metadata.csv", index=False)
    np.save(output_dir / "specimen_embeddings.npy", specimen_x)
    pairs.to_csv(output_dir / "balanced_pair_index.csv", index=False)
    pair_distances.to_csv(output_dir / "pair_distances.csv", index=False)
    distance_summary.to_csv(output_dir / "hierarchy_distance_summary.csv", index=False)
    score_summary.to_csv(output_dir / "hierarchy_score_summary.csv", index=False)
    bootstrap_scores.to_csv(output_dir / "hierarchy_bootstrap_scores.csv", index=False)
    plot_distance_distributions(
        pair_distances, output_dir / "hierarchy_distance_distributions.png"
    )
    plot_h_components(score_summary, output_dir / "hierarchy_H_components.png")

    return AnalysisResult(
        specimen_metadata=specimen_meta,
        specimen_embeddings=specimen_x,
        pairs=pairs,
        pair_distances=pair_distances,
        distance_summary=distance_summary,
        score_summary=score_summary,
        bootstrap_scores=bootstrap_scores,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV, XLSX/XLS, or Parquet input table")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--embedding-col", default="embedding")
    parser.add_argument("--sheet", default=None, help="Excel sheet name; first sheet by default")
    parser.add_argument("--pairs", type=int, default=20_000, help="Pair draws per stratum")
    parser.add_argument(
        "--pair-index",
        type=Path,
        default=None,
        help="Reuse an existing balanced_pair_index.csv across embedding spaces",
    )
    parser.add_argument("--bootstraps", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument(
        "--min-specimens-per-species",
        type=int,
        default=2,
        help="Eligibility threshold for the same-species stratum",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run_analysis(
        input_path=args.input,
        output_dir=args.output_dir,
        model_name=args.model_name,
        embedding_col=args.embedding_col,
        sheet_name=args.sheet,
        n_pairs_per_stratum=args.pairs,
        n_bootstrap=args.bootstraps,
        seed=args.seed,
        min_specimens_per_species=args.min_specimens_per_species,
        pair_index_path=args.pair_index,
    )
    print("\nDistance summary:\n")
    print(result.distance_summary.to_string(index=False))
    print("\nHierarchy score summary:\n")
    print(result.score_summary.to_string(index=False))


if __name__ == "__main__":
    main()