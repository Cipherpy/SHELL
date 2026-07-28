"""
Per-class test-set performance evaluation for raw backbone embeddings (M0).

Mirrors the metrics used in evaluate_classification.py (LOO k-NN, silhouette,
intra/inter distance) but breaks them down per species / genus / family
instead of reporting a single aggregate number per level.

For each species, genus, and family in the test set, computes:
  - n_samples          : number of test images with that label
  - knn_k1_accuracy    : leave-one-out k-NN accuracy (k=1)
  - knn_k5_accuracy    : leave-one-out k-NN accuracy (k=5)
  - top_predicted      : most frequently predicted label by LOO k-NN k=1
  - top3_predicted     : top-3 predicted labels with counts
  - silhouette_mean    : mean per-sample silhouette score (cosine) for the class
  - intra_dist_mean    : mean pairwise cosine distance within the class
  - inter_dist_mean    : mean cosine distance to samples of other classes
  - intra_inter_ratio  : intra_dist_mean / inter_dist_mean (lower = tighter cluster)

Classes with fewer than 2 samples can't be evaluated with leave-one-out k-NN
(removing the single example leaves no same-class neighbour to learn from),
so they're still listed with their n_samples but metrics are NaN.

Outputs per model:
  {model}_per_species_test.csv
  {model}_per_genus_test.csv
  {model}_per_family_test.csv

Combined across all models (mean accuracy):
  per_species_test_all_models.csv
  per_genus_test_all_models.csv
  per_family_test_all_models.csv

Usage:
    python evaluate_test_per_class.py
    python evaluate_test_per_class.py --output_dir results/test_per_class_eval
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import silhouette_samples
from sklearn.metrics.pairwise import cosine_distances
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

SCRIPT_DIR    = Path(__file__).parent
EMBED_DIR     = SCRIPT_DIR / "embedding_final/"
META_TEST_CSV = SCRIPT_DIR.parent / "Input_processing" / "Final_test.csv"

MODELS = {
    "resnet152": {"test": EMBED_DIR / "resnet152_mollusc_test_multirank256_embeddings.pt"},
    "vit":       {"test": EMBED_DIR / "vit_mollusc_test_multirank256_embeddings.pt"},
    "clip":      {"test": EMBED_DIR / "clip_mollusc_test_multirank256_embeddings.pt"},
    "dinov2":    {"test": EMBED_DIR / "dinov2_mollusc_test_multirank256_embeddings.pt"},
}

LEVELS = ["species", "genus", "family"]


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_pt(path: Path):
    data  = torch.load(path, map_location="cpu", weights_only=False)
    emb   = data["embeddings"].numpy().astype(np.float32)
    paths = data["image_paths"]
    return emb, paths


def label_from_path(p: str) -> str:
    return Path(p).parent.name


def build_labels(paths, meta_csv: Path) -> pd.DataFrame:
    """Merge embedding paths with metadata CSV to get species/genus/family labels."""
    meta = pd.read_csv(meta_csv)
    meta["_key"] = meta["image_id"].apply(lambda x: Path(x).name)
    rows = [{"idx": i, "_key": Path(p).name, "folder": label_from_path(p)}
            for i, p in enumerate(paths)]

    df = pd.DataFrame(rows).merge(meta, on="_key", how="left")
    df = df.drop_duplicates("idx", keep="first").reset_index(drop=True)

    df["species"] = df["accepted_species_name"].fillna(df["folder"])
    df["genus"]   = df["genus"].fillna("Unknown")
    df["family"]  = df["family"].fillna("Unknown")
    return df


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def knn_loo_predict(emb, y, k):
    """Leave-one-out k-NN predictions, restricted to classes with >=2 samples."""
    uniq, cnt = np.unique(y, return_counts=True)
    mask = np.isin(y, uniq[cnt >= 2])
    emb_f, y_f = emb[mask], y[mask]

    clf = KNeighborsClassifier(n_neighbors=k + 1, metric="cosine", algorithm="brute")
    clf.fit(emb_f, y_f)
    _, nn_idx = clf.kneighbors(emb_f, n_neighbors=k + 1)
    preds = np.array([
        np.bincount(y_f[nn_idx[i][1:]]).argmax() for i in range(len(emb_f))
    ])
    return mask, y_f, preds


def per_class_silhouette(emb_f, y_f, n=3000):
    """Mean per-sample cosine silhouette score, grouped by class (subsampled)."""
    if len(np.unique(y_f)) < 2:
        return {}
    n = min(len(emb_f), n)
    idx = np.random.default_rng(42).choice(len(emb_f), n, replace=False)
    emb_s, y_s = emb_f[idx], y_f[idx]
    vals = silhouette_samples(emb_s, y_s, metric="cosine")
    return {cls: float(vals[y_s == cls].mean()) for cls in np.unique(y_s)}


def per_class_intra_inter(emb_f, y_f, n=3000):
    """Mean intra-class / inter-class cosine distance, grouped by class (subsampled)."""
    if len(emb_f) > n:
        idx = np.random.default_rng(42).choice(len(emb_f), n, replace=False)
        emb_s, y_s = emb_f[idx], y_f[idx]
    else:
        emb_s, y_s = emb_f, y_f

    D = cosine_distances(emb_s)
    out = {}
    for cls in np.unique(y_s):
        mask_cls = y_s == cls
        if mask_cls.sum() >= 2:
            sub = D[np.ix_(mask_cls, mask_cls)]
            iu = np.triu_indices(mask_cls.sum(), k=1)
            intra = float(sub[iu].mean())
        else:
            intra = float("nan")
        inter = float(D[mask_cls][:, ~mask_cls].mean()) if (~mask_cls).any() else float("nan")
        out[cls] = (intra, inter)
    return out


# ---------------------------------------------------------------------------
# Per-class aggregation
# ---------------------------------------------------------------------------

def per_class_df(le: LabelEncoder, full_y: np.ndarray, y_f: np.ndarray,
                 pred_k1: np.ndarray, pred_k5: np.ndarray,
                 sil_map: dict, intra_inter_map: dict) -> pd.DataFrame:
    """
    Build a per-class performance DataFrame for one taxonomy level.
    Each row = one unique class name in the test set.
    """
    rows = []
    for cls in np.unique(y_f):
        mask = y_f == cls
        act  = y_f[mask]
        pk1  = pred_k1[mask]
        pk5  = pred_k5[mask]

        n        = int(mask.sum())
        acc_k1   = float((pk1 == act).mean())
        acc_k5   = float((pk5 == act).mean())
        top_pred = le.inverse_transform([pd.Series(pk1).mode().iloc[0]])[0]

        pred_counts = pd.Series(pk1).value_counts()
        top3_preds  = " | ".join(
            f"{le.inverse_transform([lbl])[0]}({cnt})"
            for lbl, cnt in pred_counts.head(3).items()
        )

        sil = sil_map.get(cls, float("nan"))
        intra, inter = intra_inter_map.get(cls, (float("nan"), float("nan")))
        ratio = float(intra / inter) if inter not in (0, None) and not np.isnan(intra) and not np.isnan(inter) and inter != 0 else float("nan")

        rows.append({
            "actual_class":     le.inverse_transform([cls])[0],
            "n_samples":        n,
            "knn_k1_accuracy":  acc_k1,
            "knn_k5_accuracy":  acc_k5,
            "top_predicted":    top_pred,
            "top3_predicted":   top3_preds,
            "silhouette_mean":  sil,
            "intra_dist_mean":  intra,
            "inter_dist_mean":  inter,
            "intra_inter_ratio": ratio,
        })

    # classes excluded from LOO evaluation (fewer than 2 samples)
    included = set(np.unique(y_f).tolist())
    for cls in range(len(le.classes_)):
        if cls in included:
            continue
        n_orig = int((full_y == cls).sum())
        if n_orig == 0:
            continue
        rows.append({
            "actual_class":     le.inverse_transform([cls])[0],
            "n_samples":        n_orig,
            "knn_k1_accuracy":  float("nan"),
            "knn_k5_accuracy":  float("nan"),
            "top_predicted":    "",
            "top3_predicted":   "",
            "silhouette_mean":  float("nan"),
            "intra_dist_mean":  float("nan"),
            "inter_dist_mean":  float("nan"),
            "intra_inter_ratio": float("nan"),
        })

    df = pd.DataFrame(rows).sort_values("knn_k1_accuracy", ascending=True, na_position="first")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Per-model evaluation
# ---------------------------------------------------------------------------

def evaluate_model(model_name: str, paths: dict, output_dir: Path):
    test_path = paths["test"]

    if not test_path.exists():
        print(f"  [{model_name}] SKIP — missing: {test_path}")
        return None

    print(f"\n{'='*60}")
    print(f"  {model_name.upper()}")
    print(f"{'='*60}")

    emb_test, test_paths = load_pt(test_path)
    df_test = build_labels(test_paths, META_TEST_CSV)

    print(f"  test={emb_test.shape[0]} samples  dim={emb_test.shape[1]}")

    per_level_dfs = {}
    for level in LEVELS:
        le = LabelEncoder()
        full_y = le.fit_transform(df_test[level].values)

        mask, y_f, pred_k1 = knn_loo_predict(emb_test, full_y, k=1)
        _,    _,   pred_k5 = knn_loo_predict(emb_test, full_y, k=5)
        emb_f = emb_test[mask]

        sil_map         = per_class_silhouette(emb_f, y_f)
        intra_inter_map = per_class_intra_inter(emb_f, y_f)

        df_cls = per_class_df(le, full_y, y_f, pred_k1, pred_k5, sil_map, intra_inter_map)
        per_level_dfs[level] = df_cls

        out_path = output_dir / f"{model_name}_per_{level}_test.csv"
        df_cls.to_csv(out_path, index=False)

        evaluated = df_cls["knn_k1_accuracy"].notna()
        n_correct = int((df_cls.loc[evaluated, "knn_k1_accuracy"] == 1.0).sum())
        n_total   = int(evaluated.sum())
        n_skipped = len(df_cls) - n_total
        print(f"  {level:<8}: {n_total} classes evaluated  |  "
              f"{n_skipped} skipped (n<2)  |  "
              f"{n_correct} fully correct  |  "
              f"mean acc={df_cls.loc[evaluated, 'knn_k1_accuracy'].mean():.4f}  |  "
              f"saved {out_path.name}")

    return per_level_dfs


# ---------------------------------------------------------------------------
# Combined CSV across all models
# ---------------------------------------------------------------------------

def build_combined(all_model_dfs: dict, level: str, output_dir: Path):
    """
    Merge per-class accuracy from all models into a wide CSV.
    Columns: actual_class, n_samples, {model}_knn_k1, {model}_knn_k5,
             {model}_top_predicted, {model}_silhouette, mean_accuracy (across models).
    """
    model_names = list(all_model_dfs.keys())
    if not model_names:
        return

    key_col = "actual_class"

    base = all_model_dfs[model_names[0]][[key_col, "n_samples"]].copy()

    acc_cols = []
    for model_name, df in all_model_dfs.items():
        merged = df[[key_col, "knn_k1_accuracy", "knn_k5_accuracy",
                    "top_predicted", "silhouette_mean"]]
        merged = merged.rename(columns={
            "knn_k1_accuracy": f"{model_name}_knn_k1",
            "knn_k5_accuracy": f"{model_name}_knn_k5",
            "top_predicted":   f"{model_name}_top_pred",
            "silhouette_mean": f"{model_name}_silhouette",
        })
        base = base.merge(merged, on=key_col, how="left")
        acc_cols.append(f"{model_name}_knn_k1")

    base["mean_knn_k1_accuracy"] = base[acc_cols].mean(axis=1)
    base = base.sort_values("mean_knn_k1_accuracy", ascending=True, na_position="first").reset_index(drop=True)

    out_path = output_dir / f"per_{level}_test_all_models.csv"
    base.to_csv(out_path, index=False)
    print(f"  Combined {level} CSV → {out_path.name} ({len(base)} rows)")


# ---------------------------------------------------------------------------
# Console summary table
# ---------------------------------------------------------------------------

def print_summary(all_model_dfs: dict):
    # all_model_dfs: {level: {model_name: DataFrame}}
    print(f"\n{'='*80}")
    print("  PER-CLASS MEAN ACCURACY — TEST SET (LOO k-NN k=1)")
    print(f"{'='*80}")

    model_names = []
    for lv in LEVELS:
        if all_model_dfs.get(lv):
            model_names = list(all_model_dfs[lv].keys())
            break

    header = f"  {'Level':<10}{'Class':<38}" + \
             "".join(f"{m:>12}" for m in model_names) + \
             f"  {'mean':>8}"
    print(header)
    print(f"  {'-'*90}")

    for level in LEVELS:
        level_dfs = all_model_dfs.get(level, {})
        if not level_dfs:
            continue

        all_classes = set()
        for df in level_dfs.values():
            all_classes.update(df["actual_class"].tolist())

        for cls in sorted(all_classes):
            accs = []
            row = f"  {level:<10}{str(cls):<38}"
            for model_name, df in level_dfs.items():
                match = df[df["actual_class"] == cls]
                if match.empty or pd.isna(match["knn_k1_accuracy"].iloc[0]):
                    row += f"{'N/A':>12}"
                else:
                    acc = match["knn_k1_accuracy"].iloc[0]
                    accs.append(acc)
                    row += f"{acc:>12.4f}"
            mean = np.mean(accs) if accs else float("nan")
            row += f"  {mean:>8.4f}"
            print(row)
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Per-class test-set performance evaluation for M0 raw backbone embeddings"
    )
    parser.add_argument("--output_dir", default="/home/reshma/Mollusc_AI/M0/embedding_final/results/multirank/test_per_class_eval",
                        help="Directory to save CSVs (default: M0/embedding_final/results/multirank/test_per_class_eval)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {out_dir}\n")

    per_level_results: dict = {lv: {} for lv in LEVELS}

    for model_name, paths in MODELS.items():
        result = evaluate_model(model_name, paths, out_dir)
        if result is None:
            continue
        for level in LEVELS:
            per_level_results[level][model_name] = result[level]

    print("\n--- Building combined CSVs ---")
    for level in LEVELS:
        if per_level_results[level]:
            build_combined(per_level_results[level], level, out_dir)

    if any(per_level_results[lv] for lv in LEVELS):
        print_summary(per_level_results)

    print("\nDone.")


if __name__ == "__main__":
    main()
