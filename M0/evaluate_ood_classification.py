"""
OOD-focused classification evaluation for raw backbone embeddings (M0).

Evaluates raw embeddings (pre-taxonomy-head) from four backbones:
    - resnet152  (2048-dim)
    - vit        (768-dim)
    - clip       (512-dim)
    - dinov2     (768-dim)

Test set acts as the labelled gallery; OOD images are the query set.

Metrics computed on the OOD set:
  - k-NN classification  : accuracy (k=1, k=5) using test as gallery
  - Linear probe         : logistic regression trained on test, evaluated on OOD
  - Silhouette           : embedding cluster quality within OOD (cosine)
  - Retrieval            : R@1, R@5, R@10, mAP within OOD set
  - Intra/inter ratio    : within-class vs between-class distance within OOD
  - OOD detection AUROC  : distance-based score to separate OOD from test
  - Novelty score        : mean distance to 5-NN in test set
  - Nearest test species : top-3 test species per OOD sample

All metrics computed at species, genus, and family level.

Usage:
    python evaluate_ood_classification.py
    python evaluate_ood_classification.py --output_dir results/ood_classification_eval
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

SCRIPT_DIR    = Path(__file__).parent
EMBED_DIR     = SCRIPT_DIR / "embedding_final"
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
    Required for OOD data where multiple species share the same filename.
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


def encode(labels):
    le = LabelEncoder()
    return le.fit_transform(labels), le


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def silhouette_metric(emb, y, n=2000):
    uniq, cnt = np.unique(y, return_counts=True)
    mask = np.isin(y, uniq[cnt >= 2])
    emb_f, y_f = emb[mask], y[mask]
    if len(np.unique(y_f)) < 2:
        return float("nan")
    n = min(len(emb_f), n)
    idx = np.random.default_rng(42).choice(len(emb_f), n, replace=False)
    return float(silhouette_score(emb_f[idx], y_f[idx], metric="cosine"))


def knn_classification(train_emb, train_labels, query_emb, query_labels, k=1):
    clf = KNeighborsClassifier(n_neighbors=k, metric="cosine", algorithm="brute")
    clf.fit(train_emb, train_labels)
    preds = clf.predict(query_emb)
    return float((preds == query_labels).mean()), preds


def linear_probe_ood(train_emb, train_labels, query_emb, query_labels):
    """Train logistic regression on test, evaluate on OOD (seen classes only)."""
    uniq, cnt = np.unique(train_labels, return_counts=True)
    mask = np.isin(train_labels, uniq[cnt >= 2])
    if mask.sum() == 0 or len(np.unique(train_labels[mask])) < 2:
        return float("nan")
    clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs",
                             multi_class="multinomial", n_jobs=-1)
    clf.fit(train_emb[mask], train_labels[mask])
    train_classes = set(np.unique(train_labels[mask]))
    eval_mask = np.isin(query_labels, list(train_classes))
    if eval_mask.sum() == 0:
        return float("nan")
    return float(clf.score(query_emb[eval_mask], query_labels[eval_mask]))


def retrieval_metrics(emb, y, max_n=3000):
    from sklearn.metrics.pairwise import cosine_similarity
    n = len(emb)
    if n > max_n:
        idx = np.random.default_rng(42).choice(n, max_n, replace=False)
        emb, y = emb[idx], y[idx]
        n = max_n

    sims = cosine_similarity(emb)
    np.fill_diagonal(sims, -1)

    r1 = r5 = r10 = 0
    aps = []
    for i in range(n):
        order    = np.argsort(sims[i])[::-1]
        relevant = (y[order] == y[i]).astype(float)
        n_rel    = relevant.sum()
        if n_rel == 0:
            continue
        r1  += relevant[0]
        r5  += relevant[:5].sum()  / min(5,  n_rel)
        r10 += relevant[:10].sum() / min(10, n_rel)
        prec = np.cumsum(relevant) / (np.arange(len(relevant)) + 1)
        aps.append((prec * relevant).sum() / n_rel)

    return {
        "R@1":  r1  / n,
        "R@5":  r5  / n,
        "R@10": r10 / n,
        "mAP":  float(np.mean(aps)) if aps else float("nan"),
    }


def intra_inter(emb, y, max_n=2000):
    from sklearn.metrics.pairwise import cosine_distances
    if len(emb) > max_n:
        idx = np.random.default_rng(42).choice(len(emb), max_n, replace=False)
        emb, y = emb[idx], y[idx]
    D    = cosine_distances(emb)
    same = y[:, None] == y[None, :]
    np.fill_diagonal(same, False)
    intra = D[same].mean()  if same.any()  else float("nan")
    anti  = ~same & ~np.eye(len(y), dtype=bool)
    inter = D[anti].mean()  if anti.any()  else float("nan")
    ratio = float(intra / inter) if inter else float("nan")
    return float(intra), float(inter), ratio


def ood_detection_auroc(test_emb, ood_emb, k=5):
    from sklearn.metrics.pairwise import cosine_distances
    D_test = cosine_distances(test_emb)
    np.fill_diagonal(D_test, np.inf)
    test_scores = np.sort(D_test, axis=1)[:, k - 1]

    D_ood      = cosine_distances(ood_emb, test_emb)
    ood_scores = np.sort(D_ood, axis=1)[:, k - 1]

    scores = np.concatenate([test_scores, ood_scores])
    labels = np.concatenate([np.zeros(len(test_scores)), np.ones(len(ood_scores))])
    return float(roc_auc_score(labels, scores))


def ood_novelty(test_emb, ood_emb, k=5):
    from sklearn.metrics.pairwise import cosine_distances
    D = cosine_distances(ood_emb, test_emb)
    return np.sort(D, axis=1)[:, :k].mean(axis=1)


def ood_nearest_species(test_emb, test_species, ood_emb, ood_labels, k=10):
    from sklearn.metrics.pairwise import cosine_distances
    D    = cosine_distances(ood_emb, test_emb)
    rows = []
    for i, lbl in enumerate(ood_labels):
        nn_idx  = np.argsort(D[i])[:k]
        nn_sp   = test_species[nn_idx]
        nn_dist = D[i][nn_idx]
        sp_dist = {}
        for sp, d in zip(nn_sp, nn_dist):
            sp_dist.setdefault(sp, []).append(d)
        sp_mean = {sp: np.mean(dists) for sp, dists in sp_dist.items()}
        top3 = sorted(sp_mean, key=sp_mean.get)[:3]
        rows.append({
            "ood_label":    lbl,
            "top1_species": top3[0] if len(top3) > 0 else "",
            "top1_dist":    sp_mean.get(top3[0], float("nan")) if top3 else float("nan"),
            "top2_species": top3[1] if len(top3) > 1 else "",
            "top3_species": top3[2] if len(top3) > 2 else "",
            "novelty_score": float(D[i][:k].mean()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Per-model OOD evaluation
# ---------------------------------------------------------------------------

def evaluate_model_ood(model_name, emb_test, df_test, emb_ood, df_ood, output_dir):

    print(f"\n{'='*60}")
    print(f"  {model_name.upper()}  —  dim={emb_ood.shape[1]}  "
          f"test={emb_test.shape[0]}  ood={emb_ood.shape[0]}")
    print(f"{'='*60}")

    res = {"model": model_name, "embedding_dim": int(emb_ood.shape[1])}

    y_ood_sp, le_ood_sp = encode(df_ood["species"].values)
    y_ood_ge, le_ood_ge = encode(df_ood["genus"].values)
    y_ood_fa, le_ood_fa = encode(df_ood["family"].values)

    y_test_sp, _ = encode(df_test["species"].values)
    y_test_ge, _ = encode(df_test["genus"].values)
    y_test_fa, _ = encode(df_test["family"].values)

    print(f"  OOD: {le_ood_sp.classes_.shape[0]} species | "
          f"{le_ood_ge.classes_.shape[0]} genera | "
          f"{le_ood_fa.classes_.shape[0]} families")

    ood_levels  = [("species", y_ood_sp, le_ood_sp),
                   ("genus",   y_ood_ge,  le_ood_ge),
                   ("family",  y_ood_fa,  le_ood_fa)]
    test_labels = {"species": y_test_sp, "genus": y_test_ge, "family": y_test_fa}

    # ---- 1. k-NN classification (test gallery → OOD query) -----------------
    print("\n[1/5] k-NN classification (test→OOD) ...")
    knn = {}
    for lv, y_ood, _ in ood_levels:
        y_test = test_labels[lv]
        acc1, _ = knn_classification(emb_test, y_test, emb_ood, y_ood, k=1)
        acc5, _ = knn_classification(emb_test, y_test, emb_ood, y_ood, k=5)
        knn[lv] = {"k1": acc1, "k5": acc5}
        print(f"  {lv}: k=1 → {acc1:.4f}  k=5 → {acc5:.4f}")
    res["knn_accuracy"] = knn

    # ---- 2. Linear probe (train on test, eval on OOD) ----------------------
    print("\n[2/5] Linear probe (train=test, eval=OOD) ...")
    lp = {}
    for lv, y_ood, _ in ood_levels:
        y_test = test_labels[lv]
        acc = linear_probe_ood(emb_test, y_test, emb_ood, y_ood)
        lp[lv] = acc
        print(f"  {lv}: {acc:.4f}")
    res["linear_probe"] = lp

    # ---- 3. Silhouette within OOD ------------------------------------------
    print("\n[3/5] Silhouette within OOD ...")
    sil = {}
    for lv, y_ood, _ in ood_levels:
        s = silhouette_metric(emb_ood, y_ood)
        sil[lv] = s
        print(f"  {lv}: {s:.4f}")
    res["silhouette"] = sil

    # ---- 4. Retrieval within OOD -------------------------------------------
    print("\n[4/5] Retrieval & intra/inter within OOD ...")
    ret = {}
    for lv, y_ood, _ in ood_levels:
        r = retrieval_metrics(emb_ood, y_ood)
        intra, inter, ratio = intra_inter(emb_ood, y_ood)
        ret[lv] = {**r, "intra_dist": intra, "inter_dist": inter,
                   "intra_inter_ratio": ratio}
        print(f"  {lv}: R@1={r['R@1']:.4f}  R@5={r['R@5']:.4f}  "
              f"R@10={r['R@10']:.4f}  mAP={r['mAP']:.4f}  "
              f"intra/inter={ratio:.4f}")
    res["retrieval"] = ret

    # ---- 5. OOD vs test separation -----------------------------------------
    print("\n[5/5] OOD detection & novelty ...")

    auroc = ood_detection_auroc(emb_test, emb_ood, k=5)
    res["ood_detection_auroc"] = auroc
    print(f"  OOD detection AUROC: {auroc:.4f}")

    nov = ood_novelty(emb_test, emb_ood, k=5)
    res["ood_novelty"] = {"mean": float(nov.mean()), "std": float(nov.std()),
                          "median": float(np.median(nov))}
    print(f"  Novelty (mean dist to 5-NN test): {nov.mean():.4f} ± {nov.std():.4f}")

    nn_df = ood_nearest_species(
        emb_test, np.array(df_test["species"]),
        emb_ood,  np.array(df_ood["species"]), k=10
    )
    nn_df["model"]      = model_name
    nn_df["ood_genus"]  = df_ood["genus"].values
    nn_df["ood_family"] = df_ood["family"].values
    print("  Nearest test species per OOD sample:")
    for lbl in le_ood_sp.classes_:
        rows_for_lbl = nn_df[nn_df["ood_label"] == lbl]
        if rows_for_lbl.empty:
            continue
        row = rows_for_lbl.iloc[0]
        print(f"    {lbl:<35} → {row['top1_species']}  (dist={row['top1_dist']:.3f})")

    json_path = output_dir / f"{model_name}_ood_eval.json"
    with open(json_path, "w") as f:
        json.dump(res, f, indent=2)

    nn_path = output_dir / f"{model_name}_ood_nearest_species.csv"
    nn_df.to_csv(nn_path, index=False)
    print(f"\n  Saved: {json_path.name}  |  {nn_path.name}")
    return res


# ---------------------------------------------------------------------------
# Summary table + CSV
# ---------------------------------------------------------------------------

def print_summary(all_results):
    print(f"\n{'='*80}")
    print("  OOD CLASSIFICATION — CROSS-MODEL SUMMARY")
    print(f"{'='*80}")
    metrics = [
        ("k-NN k=1 (species)",         lambda r: r["knn_accuracy"]["species"]["k1"]),
        ("k-NN k=5 (species)",         lambda r: r["knn_accuracy"]["species"]["k5"]),
        ("k-NN k=1 (genus)",           lambda r: r["knn_accuracy"]["genus"]["k1"]),
        ("k-NN k=1 (family)",          lambda r: r["knn_accuracy"]["family"]["k1"]),
        ("Linear probe (species)",     lambda r: r["linear_probe"]["species"]),
        ("Linear probe (genus)",       lambda r: r["linear_probe"]["genus"]),
        ("Linear probe (family)",      lambda r: r["linear_probe"]["family"]),
        ("Silhouette OOD (species)",   lambda r: r["silhouette"]["species"]),
        ("Silhouette OOD (genus)",     lambda r: r["silhouette"]["genus"]),
        ("Silhouette OOD (family)",    lambda r: r["silhouette"]["family"]),
        ("R@1 OOD (species)",          lambda r: r["retrieval"]["species"]["R@1"]),
        ("R@5 OOD (species)",          lambda r: r["retrieval"]["species"]["R@5"]),
        ("mAP OOD (species)",          lambda r: r["retrieval"]["species"]["mAP"]),
        ("Intra/inter OOD (species)",  lambda r: r["retrieval"]["species"]["intra_inter_ratio"]),
        ("OOD Detection AUROC",        lambda r: r["ood_detection_auroc"]),
        ("OOD Novelty (mean)",         lambda r: r["ood_novelty"]["mean"]),
    ]
    models = [r["model"] for r in all_results]
    header = f"  {'Metric':<30}" + "".join(f"{m:>14}" for m in models)
    print(header)
    print(f"  {'-'*86}")
    for name, fn in metrics:
        row = f"  {name:<30}"
        for r in all_results:
            try:
                v = fn(r)
                row += f"{v:>14.4f}"
            except Exception:
                row += f"{'N/A':>14}"
        print(row)
    print(f"{'='*80}\n")


def save_summary_csv(all_results, output_dir):
    rows = []
    for r in all_results:
        flat = {"model": r["model"], "embedding_dim": r["embedding_dim"]}
        for level in ["species", "genus", "family"]:
            flat[f"knn_k1_{level}"]       = r["knn_accuracy"][level]["k1"]
            flat[f"knn_k5_{level}"]       = r["knn_accuracy"][level]["k5"]
            flat[f"linear_probe_{level}"] = r["linear_probe"][level]
            flat[f"silhouette_{level}"]   = r["silhouette"][level]
            flat[f"R@1_{level}"]          = r["retrieval"][level]["R@1"]
            flat[f"R@5_{level}"]          = r["retrieval"][level]["R@5"]
            flat[f"R@10_{level}"]         = r["retrieval"][level]["R@10"]
            flat[f"mAP_{level}"]          = r["retrieval"][level]["mAP"]
            flat[f"intra_inter_{level}"]  = r["retrieval"][level]["intra_inter_ratio"]
        flat["ood_detection_auroc"] = r["ood_detection_auroc"]
        flat["ood_novelty_mean"]    = r["ood_novelty"]["mean"]
        flat["ood_novelty_std"]     = r["ood_novelty"]["std"]
        flat["ood_novelty_median"]  = r["ood_novelty"]["median"]
        rows.append(flat)

    df = pd.DataFrame(rows)
    path = output_dir / "classification_eval_summary.csv"
    df.to_csv(path, index=False)
    print(f"Summary CSV saved: {path}")
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results  = []
    printed_meta = False

    for model_name, files in MODELS.items():
        missing = [k for k, p in files.items() if not Path(p).exists()]
        if missing:
            print(f"\n[SKIP] {model_name} — missing: "
                  + ", ".join(f"{k}: {files[k]}" for k in missing))
            continue

        emb_test, test_paths = load_pt(files["test"])
        emb_ood,  ood_paths  = load_pt(files["ood"])

        df_test = build_labels(test_paths, META_TEST_CSV)
        df_ood  = build_labels(ood_paths,  META_OOD_CSV, use_folder_key=True)

        if not printed_meta:
            print(f"\nTest set: {len(df_test)} images | "
                  f"{df_test['species'].nunique()} species | "
                  f"{df_test['genus'].nunique()} genera | "
                  f"{df_test['family'].nunique()} families")
            print(f"OOD set:  {len(df_ood)} images | "
                  f"{df_ood['species'].nunique()} species | "
                  f"{df_ood['genus'].nunique()} genera | "
                  f"{df_ood['family'].nunique()} families")
            printed_meta = True

        result = evaluate_model_ood(
            model_name=model_name,
            emb_test=emb_test,
            df_test=df_test,
            emb_ood=emb_ood,
            df_ood=df_ood,
            output_dir=output_dir,
        )
        all_results.append(result)

    if all_results:
        print_summary(all_results)
        save_summary_csv(all_results, output_dir)
    else:
        print("\nNo models evaluated — check that embedding .pt files exist in embeddings_new/.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="OOD-focused classification evaluation for M0 raw backbone embeddings"
    )
    parser.add_argument("--output_dir", default="/home/reshma/Mollusc_AI/M0/embedding_final/results/multirank/ood_classification_eval",
                        help="Directory to save outputs (default: M0/embedding_final/results/multirank/ood_classification_eval)")
    args = parser.parse_args()
    main(SCRIPT_DIR / args.output_dir)
