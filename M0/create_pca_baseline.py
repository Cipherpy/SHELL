"""
PCA-256 dimensionality-reduction baseline for all four backbone embeddings.

Fits one PCA model per backbone using PUBLIC embeddings only (no leakage),
then applies that same PCA to public, test, and OOD embeddings.

Output files (written into embedding_final/):
    {model}_mollusc_public_pca256_embeddings.pt
    {model}_mollusc_test_pca256_embeddings.pt
    {model}_mollusc_ood_pca256_embeddings.pt

PCA models saved in saved_models/pca/:
    {model}_pca256.joblib

Usage:
    python create_pca_baseline.py
    python create_pca_baseline.py --n_components 128
    python create_pca_baseline.py --models dinov2 clip
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

SCRIPT_DIR = Path(__file__).parent
EMBED_DIR  = SCRIPT_DIR / "embedding_final"
PCA_DIR    = SCRIPT_DIR / "embedding_final"/ "saved_models" / "pca"

MODELS = {
    "dinov2":   768,
    "vit":      768,
    "clip":     512,
    "resnet152": 2048,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_pt(path: Path):
    data = torch.load(path, map_location="cpu", weights_only=False)
    emb  = data["embeddings"]
    if not isinstance(emb, torch.Tensor):
        emb = torch.from_numpy(np.array(emb))
    emb = emb.float()
    if not torch.isfinite(emb).all():
        raise ValueError(f"Non-finite values in {path}")
    return data, emb.numpy()


def save_pt(original_data: dict, transformed: torch.Tensor,
            out_path: Path, model_name: str, pca_path: Path,
            explained_var: float):
    out = dict(original_data)
    out["embeddings"]                     = transformed
    out["model_id"]                       = f"{model_name}_pca256"
    out["embedding_dim"]                  = int(transformed.shape[1])
    out["pca_path"]                       = str(pca_path)
    out["pca_explained_variance_ratio_sum"] = explained_var
    out["l2_normalized_after_pca"]        = True
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_path)
    print(f"  Saved → {out_path.name}  shape={tuple(transformed.shape)}")


# ---------------------------------------------------------------------------
# Per-model processing
# ---------------------------------------------------------------------------

def process_model(model_name: str, n_components: int):
    pub_pt   = EMBED_DIR / f"{model_name}_mollusc_public_embeddings.pt"
    test_pt  = EMBED_DIR / f"{model_name}_mollusc_test_embeddings.pt"
    ood_pt   = EMBED_DIR / f"{model_name}_mollusc_ood_embeddings.pt"
    pca_path = PCA_DIR   / f"{model_name}_pca{n_components}.joblib"

    missing = [p for p in [pub_pt, test_pt, ood_pt] if not p.exists()]
    if missing:
        print(f"\n[{model_name}] SKIP — missing: {[m.name for m in missing]}")
        return

    print(f"\n{'='*60}")
    print(f"  {model_name.upper()}  (n_components={n_components})")
    print(f"{'='*60}")

    # ---- Fit PCA on public (training) embeddings only ----------------------
    pub_data, pub_emb = load_pt(pub_pt)
    n_samples, input_dim = pub_emb.shape
    print(f"  Public embeddings: {pub_emb.shape}")

    max_components = min(n_samples, input_dim)
    if n_components > max_components:
        raise ValueError(
            f"Cannot fit {n_components} components with "
            f"{n_samples} samples and {input_dim} dims (max={max_components})."
        )

    solver = "randomized" if n_components < max_components else "full"
    pca = PCA(n_components=n_components, whiten=False,
              svd_solver=solver, random_state=42)
    pca.fit(pub_emb)

    explained = float(pca.explained_variance_ratio_.sum())
    print(f"  Explained variance retained: {explained:.4f}")

    PCA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pca": pca, "input_dim": input_dim,
                 "output_dim": n_components, "whiten": False,
                 "explained_variance_ratio_sum": explained,
                 "fit_source": str(pub_pt)}, pca_path)
    print(f"  PCA model saved → {pca_path.name}")

    # ---- Transform all three splits ----------------------------------------
    for split_name, split_pt in [("public", pub_pt),
                                   ("test",   test_pt),
                                   ("ood",    ood_pt)]:
        data, emb = load_pt(split_pt)
        if emb.shape[1] != input_dim:
            print(f"  [WARN] {split_name} dim {emb.shape[1]} ≠ "
                  f"PCA input {input_dim} — skipping")
            continue

        transformed = pca.transform(emb).astype(np.float32)
        t_tensor    = F.normalize(torch.from_numpy(transformed), p=2, dim=1)

        out_path = EMBED_DIR / f"{model_name}_mollusc_{split_name}_pca{n_components}_embeddings.pt"
        save_pt(data, t_tensor, out_path, model_name, pca_path, explained)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fit training-only PCA and transform public/test/OOD embeddings"
    )
    parser.add_argument("--n_components", type=int, default=256,
                        help="PCA output dimension (default: 256)")
    parser.add_argument("--models", nargs="+", default=list(MODELS.keys()),
                        choices=list(MODELS.keys()),
                        help="Which models to process (default: all four)")
    args = parser.parse_args()

    print(f"Output dimension : {args.n_components}")
    print(f"Models           : {args.models}")
    print(f"Embedding dir    : {EMBED_DIR}")

    for model_name in args.models:
        process_model(model_name, args.n_components)

    print("\nDone.")


if __name__ == "__main__":
    main()
