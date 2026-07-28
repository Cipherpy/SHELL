"""
Embedding evaluation for test (labelled) and OOD (unlabelled) datasets.

Test metrics  : silhouette score, k-NN accuracy, Recall@K, mAP  (species/genus/family)
OOD metrics   : internal cluster cohesion, distance to test clusters,
                nearest-test-neighbour species identification, OOD novelty score

Usage:
    python evaluate_embeddings.py --model m0
    python evaluate_embeddings.py --model dinov2
    python evaluate_embeddings.py --model m0 --output_dir results/eval
"""

import os
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).parent
EMBED_DIR = SCRIPT_DIR / "embeddings"
META_TEST_CSV = SCRIPT_DIR.parent / "Input_processing" / "Final_test.csv"

MODEL_FILES = {
    # "vit_taxonomy_2": {
    #     "test": "/home/reshma/Mollusc_AI/M1/results/vit_taxonomy_metric/m0_test_species_embeddings_taxonomy.pt",
    #     "ood":  "/home/reshma/Mollusc_AI/M1/results/vit_taxonomy_metric/m0_unlabelled_species_embeddings_taxonomy.pt",
    # },
    # "dinov2": {
    #     "test": EMBED_DIR / "dinov2_test_species_embeddings.pt",
    #     "ood":  EMBED_DIR / "dinov2_unlabelled_species_embeddings.pt",
    # },
    # "dinov2_taxonomy_2": {
    #     "test": "/home/reshma/Mollusc_AI/M1/results/dinov2_taxonomy_metric 2/dinov2_test_species_embeddings_taxonomy.pt",
    #     "ood":  "/home/reshma/Mollusc_AI/M1/results/dinov2_taxonomy_metric 2/dinov2_unlabelled_species_embeddings_taxonomy.pt",
    # },
    # "resnet_taxonomy_2": {
    #     "test": "/home/reshma/Mollusc_AI/M1/results/resnet_151_taxonomy_metric/resnet152_test_embeddings_taxonomy.pt",
    #     "ood":  "/home/reshma/Mollusc_AI/M1/results/resnet_151_taxonomy_metric/resnet152_unlabelled_species_embeddings_taxonomy.pt",
    # },
    "clip_taxonomy_2": {
        "test":"/home/reshma/Mollusc_AI/M1/results/clip_taxonomy_metric/clip_test_species_embeddings_taxonomy.pt",
        "ood":  "/home/reshma/Mollusc_AI/M1/results/clip_taxonomy_metric/clip_unlabelled_species_embeddings_taxonomy.pt",
    },
}


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_embeddings(pt_path: Path) -> tuple[np.ndarray, list[str]]:
    data = torch.load(pt_path, map_location="cpu", weights_only=False)
    embeddings = data["embeddings"].numpy().astype(np.float32)
    paths = data["image_paths"]
    return embeddings, paths


def species_from_path(p: str) -> str:
    """Extract label from the parent folder name of the image path."""
    return Path(p).parent.name


def build_test_df(embeddings: np.ndarray, paths: list[str], meta_csv: Path) -> pd.DataFrame:
    """Merge test embeddings with taxonomy metadata."""
    meta = pd.read_csv(meta_csv)
    # meta key is just the filename (no directory)
    meta["image_id_clean"] = meta["image_id"].apply(lambda x: Path(x).name)

    rows = []
    for i, p in enumerate(paths):
        fname = Path(p).name
        species_folder = species_from_path(p)
        rows.append({"idx": i, "image_id_clean": fname, "species_folder": species_folder})

    df = pd.DataFrame(rows)
    df = df.merge(meta, on="image_id_clean", how="left")
    df = df.drop_duplicates(subset="idx", keep="first").reset_index(drop=True)

    # Fall back to folder name if metadata lookup missed
    df["species"] = df["accepted_species_name"].fillna(df["species_folder"])
    df["genus"]   = df["genus"].fillna("Unknown")
    df["family"]  = df["family"].fillna("Unknown")

    df["embedding_idx"] = df["idx"]
    return df


def build_ood_df(embeddings: np.ndarray, paths: list[str]) -> pd.DataFrame:
    rows = [{"idx": i, "sp_label": species_from_path(p)} for i, p in enumerate(paths)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def silhouette(embeddings: np.ndarray, labels: np.ndarray, sample_size: int = 2000) -> float:
    unique, counts = np.unique(labels, return_counts=True)
    valid_classes = unique[counts >= 2]
    mask = np.isin(labels, valid_classes)
    emb_f = embeddings[mask]
    lab_f = labels[mask]
    if len(np.unique(lab_f)) < 2:
        return float("nan")
    n = min(len(emb_f), sample_size)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(emb_f), size=n, replace=False)
    return float(silhouette_score(emb_f[idx], lab_f[idx], metric="cosine"))


def knn_accuracy(embeddings: np.ndarray, labels: np.ndarray, k: int = 5) -> float:
    """Leave-one-out k-NN accuracy."""
    unique, counts = np.unique(labels, return_counts=True)
    valid = unique[counts >= 2]
    mask = np.isin(labels, valid)
    emb = embeddings[mask]
    lab = labels[mask]
    if len(np.unique(lab)) < 2:
        return float("nan")
    clf = KNeighborsClassifier(n_neighbors=k, metric="cosine", algorithm="brute")
    clf.fit(emb, lab)
    # LOO: exclude self (k+1 neighbours, drop first)
    neigh_dist, neigh_idx = clf.kneighbors(emb, n_neighbors=k + 1)
    correct = 0
    for i in range(len(emb)):
        neighbours = neigh_idx[i][1:]   # skip self
        votes = lab[neighbours]
        pred = np.bincount(votes).argmax()
        if pred == lab[i]:
            correct += 1
    return correct / len(emb)


def recall_at_k(embeddings: np.ndarray, labels: np.ndarray, k: int = 5) -> float:
    """Mean Recall@K: fraction of top-K retrievals from the same class (excluding self)."""
    from sklearn.metrics.pairwise import cosine_similarity
    # Sample for speed if large
    n = len(embeddings)
    if n > 3000:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, size=3000, replace=False)
        embeddings = embeddings[idx]
        labels = labels[idx]
        n = 3000

    sims = cosine_similarity(embeddings)
    np.fill_diagonal(sims, -1)  # exclude self

    recalls = []
    for i in range(n):
        top_k_idx = np.argsort(sims[i])[::-1][:k]
        same_class = np.sum(labels[top_k_idx] == labels[i])
        total_same = max(np.sum(labels == labels[i]) - 1, 1)
        recalls.append(same_class / min(k, total_same))
    return float(np.mean(recalls))


def mean_average_precision(embeddings: np.ndarray, labels: np.ndarray, max_n: int = 2000) -> float:
    """mAP over all queries."""
    from sklearn.metrics.pairwise import cosine_similarity
    n = len(embeddings)
    if n > max_n:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, size=max_n, replace=False)
        embeddings = embeddings[idx]
        labels = labels[idx]
        n = max_n

    sims = cosine_similarity(embeddings)
    np.fill_diagonal(sims, -1)

    aps = []
    for i in range(n):
        sorted_idx = np.argsort(sims[i])[::-1]
        relevant = (labels[sorted_idx] == labels[i]).astype(float)
        n_relevant = relevant.sum()
        if n_relevant == 0:
            continue
        precision_at = np.cumsum(relevant) / (np.arange(len(relevant)) + 1)
        ap = (precision_at * relevant).sum() / n_relevant
        aps.append(ap)
    return float(np.mean(aps)) if aps else float("nan")


def intra_inter_ratio(embeddings: np.ndarray, labels: np.ndarray, max_n: int = 2000) -> dict:
    """Ratio of mean intra-class cosine distance to mean inter-class cosine distance."""
    from sklearn.metrics.pairwise import cosine_distances
    n = len(embeddings)
    if n > max_n:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, size=max_n, replace=False)
        embeddings = embeddings[idx]
        labels = labels[idx]

    D = cosine_distances(embeddings)
    mask_intra = labels[:, None] == labels[None, :]
    np.fill_diagonal(mask_intra, False)
    mask_inter = ~mask_intra
    np.fill_diagonal(mask_inter, False)

    intra = D[mask_intra].mean() if mask_intra.any() else float("nan")
    inter = D[mask_inter].mean() if mask_inter.any() else float("nan")
    ratio = intra / inter if inter > 0 else float("nan")
    return {"intra_class_dist": float(intra), "inter_class_dist": float(inter), "intra_inter_ratio": float(ratio)}


# ---------------------------------------------------------------------------
# OOD-specific analysis
# ---------------------------------------------------------------------------

def ood_novelty_scores(test_emb: np.ndarray, ood_emb: np.ndarray, k: int = 5) -> np.ndarray:
    """Mean cosine distance from each OOD sample to its k nearest test neighbours."""
    from sklearn.metrics.pairwise import cosine_distances
    D = cosine_distances(ood_emb, test_emb)        # (n_ood, n_test)
    top_k = np.sort(D, axis=1)[:, :k]
    return top_k.mean(axis=1)


def ood_nearest_test_species(
    test_emb: np.ndarray,
    test_labels: np.ndarray,
    ood_emb: np.ndarray,
    k: int = 5,
) -> pd.DataFrame:
    """For each OOD sample, report top-K most frequent test species among nearest neighbours."""
    from sklearn.metrics.pairwise import cosine_distances
    D = cosine_distances(ood_emb, test_emb)
    rows = []
    for i in range(len(ood_emb)):
        nn_idx = np.argsort(D[i])[:k]
        nn_species = test_labels[nn_idx]
        species_dist = {sp: float(D[i][nn_idx[nn_species == sp]].mean())
                        for sp in np.unique(nn_species)}
        top_species = sorted(species_dist, key=species_dist.get)[:3]
        rows.append({
            "ood_idx": i,
            "top1_species": top_species[0] if len(top_species) > 0 else "",
            "top2_species": top_species[1] if len(top_species) > 1 else "",
            "top3_species": top_species[2] if len(top_species) > 2 else "",
            "mean_dist_to_top1": species_dist.get(top_species[0], float("nan")),
        })
    return pd.DataFrame(rows)


def ood_distance_summary(
    test_emb: np.ndarray,
    ood_emb: np.ndarray,
) -> dict:
    """Compare OOD-to-test distances vs within-test distances."""
    from sklearn.metrics.pairwise import cosine_distances
    # OOD to test
    D_ood_test = cosine_distances(ood_emb, test_emb)
    ood_min_dists = D_ood_test.min(axis=1)          # each OOD's closest test neighbour

    # Within-test (sampled)
    n = min(len(test_emb), 1000)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(test_emb), n, replace=False)
    D_test_test = cosine_distances(test_emb[idx])
    np.fill_diagonal(D_test_test, np.inf)
    test_min_dists = D_test_test.min(axis=1)

    return {
        "ood_to_test_min_dist_mean": float(ood_min_dists.mean()),
        "ood_to_test_min_dist_std":  float(ood_min_dists.std()),
        "ood_to_test_min_dist_median": float(np.median(ood_min_dists)),
        "within_test_min_dist_mean": float(test_min_dists.mean()),
        "within_test_min_dist_std":  float(test_min_dists.std()),
        "within_test_min_dist_median": float(np.median(test_min_dists)),
        "ood_further_than_test_pct": float(
            (ood_min_dists > test_min_dists.mean()).mean() * 100
        ),
    }


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate(model: str, output_dir: Path):
    print(f"\n{'='*60}")
    print(f"  Embedding evaluation — model: {model.upper()}")
    print(f"{'='*60}\n")

    output_dir.mkdir(parents=True, exist_ok=True)
    results = {"model": model}

    # ---- Load ---------------------------------------------------------------
    print("Loading embeddings ...")
    test_emb, test_paths = load_embeddings(MODEL_FILES[model]["test"])
    ood_emb,  ood_paths  = load_embeddings(MODEL_FILES[model]["ood"])

    print(f"  Test : {test_emb.shape}  |  OOD : {ood_emb.shape}")

    # ---- Build labelled test dataframe --------------------------------------
    print("Building test labels from metadata ...")
    test_df = build_test_df(test_emb, test_paths, META_TEST_CSV)
    ood_df  = build_ood_df(ood_emb, ood_paths)

    le_sp  = LabelEncoder().fit(test_df["species"])
    le_ge  = LabelEncoder().fit(test_df["genus"])
    le_fa  = LabelEncoder().fit(test_df["family"])

    y_sp = le_sp.transform(test_df["species"])
    y_ge = le_ge.transform(test_df["genus"])
    y_fa = le_fa.transform(test_df["family"])

    n_species = len(le_sp.classes_)
    n_genus   = len(le_ge.classes_)
    n_family  = len(le_fa.classes_)
    print(f"  Classes — species: {n_species} | genus: {n_genus} | family: {n_family}")

    # ---- Test-set clustering quality ----------------------------------------
    print("\n[1/4] Silhouette scores (cosine) ...")
    sil = {
        "species": silhouette(test_emb, y_sp),
        "genus":   silhouette(test_emb, y_ge),
        "family":  silhouette(test_emb, y_fa),
    }
    for level, score in sil.items():
        print(f"  Silhouette ({level}): {score:.4f}")
    results["silhouette"] = sil

    # ---- k-NN accuracy ------------------------------------------------------
    print("\n[2/4] k-NN accuracy (k=5, LOO) ...")
    knn = {
        "species": knn_accuracy(test_emb, y_sp, k=5),
        "genus":   knn_accuracy(test_emb, y_ge, k=5),
        "family":  knn_accuracy(test_emb, y_fa, k=5),
    }
    for level, acc in knn.items():
        print(f"  k-NN accuracy ({level}): {acc:.4f}")
    results["knn_accuracy_k5"] = knn

    # ---- Retrieval metrics --------------------------------------------------
    print("\n[3/4] Retrieval metrics ...")
    retrieval = {}
    for level, y in [("species", y_sp), ("genus", y_ge), ("family", y_fa)]:
        r1  = recall_at_k(test_emb, y, k=1)
        r5  = recall_at_k(test_emb, y, k=5)
        r10 = recall_at_k(test_emb, y, k=10)
        mAP = mean_average_precision(test_emb, y)
        ii  = intra_inter_ratio(test_emb, y)
        retrieval[level] = {
            "R@1": r1, "R@5": r5, "R@10": r10, "mAP": mAP, **ii
        }
        print(f"  [{level}] R@1={r1:.4f}  R@5={r5:.4f}  R@10={r10:.4f}  mAP={mAP:.4f}  "
              f"intra/inter={ii['intra_inter_ratio']:.4f}")
    results["retrieval"] = retrieval

    # ---- OOD analysis -------------------------------------------------------
    print("\n[4/4] OOD analysis ...")

    # Internal OOD clustering
    le_ood = LabelEncoder().fit(ood_df["sp_label"])
    y_ood  = le_ood.transform(ood_df["sp_label"])
    n_ood_classes = len(le_ood.classes_)
    print(f"  OOD classes (sp labels): {n_ood_classes}")

    sil_ood = silhouette(ood_emb, y_ood) if n_ood_classes >= 2 else float("nan")
    print(f"  OOD internal silhouette : {sil_ood:.4f}")
    results["ood_silhouette"] = sil_ood

    # OOD novelty scores
    novelty = ood_novelty_scores(test_emb, ood_emb, k=5)
    print(f"  OOD novelty (mean dist to 5-NN test): {novelty.mean():.4f} ± {novelty.std():.4f}")
    results["ood_novelty"] = {
        "mean": float(novelty.mean()),
        "std":  float(novelty.std()),
        "min":  float(novelty.min()),
        "max":  float(novelty.max()),
        "median": float(np.median(novelty)),
    }

    # Per-OOD-sp-label novelty
    sp_novelty = {}
    for sp in le_ood.classes_:
        mask = ood_df["sp_label"] == sp
        sp_novelty[sp] = float(novelty[mask.values].mean())
    results["ood_novelty_per_label"] = sp_novelty
    print("  Novelty per OOD label:")
    for sp, v in sp_novelty.items():
        print(f"    {sp}: {v:.4f}")

    # Distance summary: OOD vs within-test
    dist_summary = ood_distance_summary(test_emb, ood_emb)
    print(f"\n  OOD min-dist to test : {dist_summary['ood_to_test_min_dist_mean']:.4f} "
          f"(± {dist_summary['ood_to_test_min_dist_std']:.4f})")
    print(f"  Within-test min-dist  : {dist_summary['within_test_min_dist_mean']:.4f} "
          f"(± {dist_summary['within_test_min_dist_std']:.4f})")
    print(f"  OOD samples further than avg test-to-test: "
          f"{dist_summary['ood_further_than_test_pct']:.1f}%")
    results["ood_distance_summary"] = dist_summary

    # Nearest test species per OOD sample
    sp_labels_arr = np.array(test_df["species"].tolist())
    nn_df = ood_nearest_test_species(test_emb, sp_labels_arr, ood_emb, k=10)
    nn_df["sp_label"] = ood_df["sp_label"].values
    nn_df["novelty_score"] = novelty

    print("\n  Nearest test species for each OOD label:")
    for sp in le_ood.classes_:
        sub = nn_df[nn_df["sp_label"] == sp]
        top = sub["top1_species"].value_counts().head(3)
        print(f"    {sp} → {top.index.tolist()}")

    # ---- Save results -------------------------------------------------------
    json_path = output_dir / f"{model}_eval_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Metrics saved to : {json_path}")

    nn_csv_path = output_dir / f"{model}_ood_nearest_species.csv"
    nn_df.to_csv(nn_csv_path, index=False)
    print(f"  OOD nn table saved to : {nn_csv_path}")

    # ---- Summary table ------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"  SUMMARY — {model.upper()}")
    print(f"{'='*60}")
    print(f"  {'Metric':<35} {'Species':>8} {'Genus':>8} {'Family':>8}")
    print(f"  {'-'*59}")
    for metric_name, key in [("Silhouette", "silhouette"),
                              ("k-NN Accuracy (k=5)", "knn_accuracy_k5")]:
        row = results[key]
        print(f"  {metric_name:<35} {row['species']:>8.4f} {row['genus']:>8.4f} {row['family']:>8.4f}")
    for metric_name, r_key in [("Recall@1", "R@1"), ("Recall@5", "R@5"),
                                ("Recall@10", "R@10"), ("mAP", "mAP"),
                                ("Intra/Inter ratio", "intra_inter_ratio")]:
        row = results["retrieval"]
        print(f"  {metric_name:<35} {row['species'][r_key]:>8.4f} "
              f"{row['genus'][r_key]:>8.4f} {row['family'][r_key]:>8.4f}")
    print(f"  {'-'*59}")
    print(f"  {'OOD Silhouette':<35} {sil_ood:>8.4f}")
    print(f"  {'OOD Novelty (mean)':<35} {novelty.mean():>8.4f}")
    print(f"  {'% OOD more novel than test avg':<35} {dist_summary['ood_further_than_test_pct']:>7.1f}%")
    print(f"{'='*60}\n")

    return results


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate embedding quality")
    valid_models = list(MODEL_FILES.keys())
    parser.add_argument("--model", choices=valid_models, default=valid_models[0],
                        help="Which embedding model to evaluate")
    parser.add_argument("--output_dir", default="/home/reshma/Mollusc_AI/M0/embedding_final/results/eval",
                        help="Directory to save metric files (relative to M0/)")
    args = parser.parse_args()

    out = SCRIPT_DIR / args.output_dir
    evaluate(args.model, out)
