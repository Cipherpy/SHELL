"""
Per-class OOD performance evaluation for raw backbone embeddings (M0).

For each species, genus, and family in the OOD set, computes:
  - n_samples          : number of OOD images with that label
  - knn_k1_accuracy    : fraction correctly classified (k=1, test as gallery)
  - knn_k5_accuracy    : fraction correctly classified (k=5, test as gallery)
  - top_predicted      : most frequently predicted label by k-NN k=1
  - novelty_mean       : mean distance to 5-NN in test (how far from training)
  - novelty_std        : std of novelty scores
  - in_test_gallery    : whether this label appears in the test set

Outputs per model:
  {model}_per_species_ood.csv
  {model}_per_genus_ood.csv
  {model}_per_family_ood.csv

Combined across all models (mean accuracy):
  per_species_ood_all_models.csv
  per_genus_ood_all_models.csv
  per_family_ood_all_models.csv

Usage:
    python evaluate_ood_per_class.py
    python evaluate_ood_per_class.py --output_dir results/ood_per_class_eval
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import cosine_distances
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

SCRIPT_DIR    = Path(__file__).parent
EMBED_DIR     = SCRIPT_DIR / "embedding_final/"
META_TEST_CSV = SCRIPT_DIR.parent / "Input_processing" / "Final_test.csv"
META_OOD_CSV  = SCRIPT_DIR.parent / "Input_processing" / "Final_ood.csv"

MODELS = {
    "resnet152": {
        "test": EMBED_DIR / "resnet152_mollusc_test_multirank256_embeddings.pt",
        "ood":  EMBED_DIR / "resnet152_mollusc_ood_multirank256_embeddings.pt",
    },
    "vit": {
        "test": EMBED_DIR / "vit_mollusc_test_multirank256_embeddings.pt",
        "ood":  EMBED_DIR / "vit_mollusc_ood_multirank256_embeddings.pt",
    },
    "clip": {
        "test": EMBED_DIR / "clip_mollusc_test_multirank256_embeddings.pt",
        "ood":  EMBED_DIR / "clip_mollusc_ood_multirank256_embeddings.pt",
    },
    "dinov2": {
        "test": EMBED_DIR / "dinov2_mollusc_test_multirank256_embeddings.pt",
        "ood":  EMBED_DIR / "dinov2_mollusc_ood_multirank256_embeddings.pt",
    },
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


def build_labels(paths, meta_csv: Path, use_folder_key: bool = False) -> pd.DataFrame:
    """Merge embedding paths with metadata CSV to get species/genus/family labels.

    use_folder_key=True: join on 'species_folder/filename' compound key.
    Required for OOD data where multiple species share the same filename
    (e.g. Series001--Z00.tif repeats across every species folder).
    """
    meta = pd.read_csv(meta_csv)
    if use_folder_key:
        meta["_key"] = (meta["raw_species_name"].astype(str) + "/"
                        + meta["image_id"].apply(lambda x: Path(x).name))
        rows = [{"idx": i,
                 "_key": f"{Path(p).parent.name}/{Path(p).name}",
                 "folder": label_from_path(p)}
                for i, p in enumerate(paths)]
    else:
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

def knn_predict(train_emb, train_labels, query_emb, k=1):
    clf = KNeighborsClassifier(n_neighbors=k, metric="cosine", algorithm="brute")
    clf.fit(train_emb, train_labels)
    return clf.predict(query_emb)


def novelty_scores(test_emb, ood_emb, k=5):
    """Mean cosine distance to k nearest test neighbours for each OOD sample."""
    D = cosine_distances(ood_emb, test_emb)
    return np.sort(D, axis=1)[:, :k].mean(axis=1)


# ---------------------------------------------------------------------------
# Per-class aggregation
# ---------------------------------------------------------------------------

def per_class_df(level: str, actual: np.ndarray, predicted_k1: np.ndarray,
                 predicted_k5: np.ndarray, novelty: np.ndarray,
                 test_label_set: set) -> pd.DataFrame:
    """
    Build a per-class performance DataFrame for one taxonomy level.
    Each row = one unique class name in the OOD set.
    """
    rows = []
    for cls in np.unique(actual):
        mask = actual == cls
        act  = actual[mask]
        pk1  = predicted_k1[mask]
        pk5  = predicted_k5[mask]
        nov  = novelty[mask]

        n        = int(mask.sum())
        acc_k1   = float((pk1 == act).mean())
        acc_k5   = float((pk5 == act).mean())
        top_pred = pd.Series(pk1).mode().iloc[0]
        in_test  = cls in test_label_set

        # top-3 predicted labels with their counts
        pred_counts = pd.Series(pk1).value_counts()
        top3_preds  = " | ".join(
            f"{lbl}({cnt})" for lbl, cnt in pred_counts.head(3).items()
        )

        rows.append({
            f"actual_{level}":    cls,
            "n_samples":          n,
            "knn_k1_accuracy":    acc_k1,
            "knn_k5_accuracy":    acc_k5,
            "top_predicted":      top_pred,
            "top3_predicted":     top3_preds,
            "novelty_mean":       float(nov.mean()),
            "novelty_std":        float(nov.std()),
            "novelty_min":        float(nov.min()),
            "novelty_max":        float(nov.max()),
            "in_test_gallery":    in_test,
        })

    df = pd.DataFrame(rows).sort_values("knn_k1_accuracy", ascending=True)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Per-model evaluation
# ---------------------------------------------------------------------------

def evaluate_model(model_name: str, paths: dict, output_dir: Path):
    test_path = paths["test"]
    ood_path  = paths["ood"]

    missing = [p for p in [test_path, ood_path] if not p.exists()]
    if missing:
        print(f"  [{model_name}] SKIP — missing: {[str(m) for m in missing]}")
        return None

    print(f"\n{'='*60}")
    print(f"  {model_name.upper()}")
    print(f"{'='*60}")

    emb_test, test_paths = load_pt(test_path)
    emb_ood,  ood_paths  = load_pt(ood_path)

    df_test = build_labels(test_paths, META_TEST_CSV)
    df_ood  = build_labels(ood_paths,  META_OOD_CSV, use_folder_key=True)

    print(f"  test={emb_test.shape[0]} samples  ood={emb_ood.shape[0]} samples  "
          f"dim={emb_test.shape[1]}")

    # novelty scores are level-agnostic
    nov = novelty_scores(emb_test, emb_ood, k=5)

    per_level_dfs = {}
    for level in LEVELS:
        le = LabelEncoder()
        y_test = le.fit_transform(df_test[level].values)

        # re-encode OOD labels using the same fitted encoder
        # labels not seen in test get mapped to -1
        ood_raw    = df_ood[level].values
        test_set   = set(le.classes_)
        known_mask = np.isin(ood_raw, list(test_set))
        y_ood_enc  = np.full(len(ood_raw), -1, dtype=int)
        y_ood_enc[known_mask] = le.transform(ood_raw[known_mask])

        # predictions from test-gallery k-NN (encoded label space)
        pred_k1_enc = knn_predict(emb_test, y_test, emb_ood, k=1)
        pred_k5_enc = knn_predict(emb_test, y_test, emb_ood, k=5)

        # decode back to string labels
        pred_k1 = le.inverse_transform(pred_k1_enc)
        pred_k5 = le.inverse_transform(pred_k5_enc)
        actual  = ood_raw

        df_cls = per_class_df(level, actual, pred_k1, pred_k5, nov, test_set)
        per_level_dfs[level] = df_cls

        out_path = output_dir / f"{model_name}_per_{level}_ood.csv"
        df_cls.to_csv(out_path, index=False)

        n_correct = int((df_cls["knn_k1_accuracy"] == 1.0).sum())
        n_total   = len(df_cls)
        print(f"  {level:<8}: {n_total} classes  |  "
              f"{n_correct} fully correct  |  "
              f"mean acc={df_cls['knn_k1_accuracy'].mean():.4f}  |  "
              f"saved {out_path.name}")

    return per_level_dfs


# ---------------------------------------------------------------------------
# Combined CSV across all models
# ---------------------------------------------------------------------------

def build_combined(all_model_dfs: dict, level: str, output_dir: Path):
    """
    Merge per-class accuracy from all models into a wide CSV.
    Columns: actual_{level}, n_samples, in_test_gallery,
             {model}_knn_k1, {model}_knn_k5, {model}_top_predicted,
             novelty_mean (averaged), mean_accuracy (across models).
    """
    model_names = list(all_model_dfs.keys())
    if not model_names:
        return

    key_col = f"actual_{level}"

    # start from first model's base columns
    base = all_model_dfs[model_names[0]][[
        key_col, "n_samples", "in_test_gallery",
        "novelty_mean", "novelty_std"
    ]].copy()

    acc_cols = []
    for model_name, df in all_model_dfs.items():
        merged = df[[key_col, "knn_k1_accuracy", "knn_k5_accuracy", "top_predicted"]]
        merged = merged.rename(columns={
            "knn_k1_accuracy": f"{model_name}_knn_k1",
            "knn_k5_accuracy": f"{model_name}_knn_k5",
            "top_predicted":   f"{model_name}_top_pred",
        })
        base = base.merge(merged, on=key_col, how="left")
        acc_cols.append(f"{model_name}_knn_k1")

    base["mean_knn_k1_accuracy"] = base[acc_cols].mean(axis=1)
    base = base.sort_values("mean_knn_k1_accuracy", ascending=True).reset_index(drop=True)

    out_path = output_dir / f"per_{level}_ood_all_models.csv"
    base.to_csv(out_path, index=False)
    print(f"  Combined {level} CSV → {out_path.name} ({len(base)} rows)")


# ---------------------------------------------------------------------------
# Console summary table
# ---------------------------------------------------------------------------

def print_summary(all_model_dfs: dict):
    # all_model_dfs: {level: {model_name: DataFrame}}
    print(f"\n{'='*80}")
    print("  PER-CLASS MEAN ACCURACY — OOD (k-NN k=1, test gallery)")
    print(f"{'='*80}")

    # collect model names from any non-empty level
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
            all_classes.update(df[f"actual_{level}"].tolist())

        for cls in sorted(all_classes):
            accs = []
            row = f"  {level:<10}{str(cls):<38}"
            for model_name, df in level_dfs.items():
                match = df[df[f"actual_{level}"] == cls]
                if match.empty:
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
        description="Per-class OOD performance evaluation for M0 raw backbone embeddings"
    )
    parser.add_argument("--output_dir", default="/home/reshma/Mollusc_AI/M0/embedding_final/results/multirank/ood_per_class_eval",
                        help="Directory to save CSVs (default: M0/embedding_final/results/multirank/ood_per_class_eval)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {out_dir}\n")

    # per_level_results[level][model_name] = DataFrame
    per_level_results: dict = {lv: {} for lv in LEVELS}

    for model_name, paths in MODELS.items():
        result = evaluate_model(model_name, paths, out_dir)
        if result is None:
            continue
        for level in LEVELS:
            per_level_results[level][model_name] = result[level]

    # combined CSVs
    print("\n--- Building combined CSVs ---")
    for level in LEVELS:
        if per_level_results[level]:
            build_combined(per_level_results[level], level, out_dir)

    # console summary
    if any(per_level_results[lv] for lv in LEVELS):
        print_summary(per_level_results)

    print("\nDone.")


if __name__ == "__main__":
    main()
