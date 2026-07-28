"""
Independent multi-rank supervised control (Section 2.X).

For each backbone, trains a 256-dim projection head with three independent
cross-entropy classifiers (species / genus / family) and NO hierarchical
contrastive mechanism.  Processes all four backbones in a single run.

Loss:
    L_multi = λ_s·CE_species + λ_g·CE_genus + λ_f·CE_family
    λ_s=1.00  λ_g=0.50  λ_f=0.25

Projector is architecturally identical to the taxonomy-aware head in M1:
    LayerNorm → Linear(d,1024) → GELU → Dropout(0.1) → Linear(1024,256) → L2-norm

Input embeddings:
    embedding_final/{model}_mollusc_public_embeddings.pt   (fit/train)
    embedding_final/{model}_mollusc_test_embeddings.pt
    embedding_final/{model}_mollusc_ood_embeddings.pt

Outputs:
    embedding_final/{model}_mollusc_public_multirank256_embeddings.pt
    embedding_final/{model}_mollusc_test_multirank256_embeddings.pt
    embedding_final/{model}_mollusc_ood_multirank256_embeddings.pt
    saved_models/multirank/{model}_multirank_head.pt

Usage:
    python create_multirank_baseline.py
    python create_multirank_baseline.py --models dinov2 clip
    python create_multirank_baseline.py --epochs 60 --metadata_csv ../Input_processing/Final_public_taxonomy_corrected.csv
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neighbors import KNeighborsClassifier
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).parent
EMBED_DIR  = SCRIPT_DIR / "embedding_final"
CKPT_DIR   = SCRIPT_DIR / "saved_models" / "multirank"

MODEL_DIMS: Dict[str, int] = {
    "dinov2":    768,
    "vit":       768,
    "clip":      512,
    "resnet152": 2048,
}


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Architecture — identical to TaxonomyProjectionHead in M1
# ---------------------------------------------------------------------------

class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 1024,
                 output_dim: int = 256, dropout: float = 0.10):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(F.normalize(x, dim=-1)), dim=-1)


class MultiRankHead(nn.Module):
    """
    z_i = ProjectionHead(x_i)
    ŷ_species = W_s · z_i + c_s
    ŷ_genus   = W_g · z_i + c_g
    ŷ_family  = W_f · z_i + c_f
    """
    def __init__(self, input_dim: int, n_species: int,
                 n_genera: int, n_families: int,
                 hidden_dim: int = 1024, output_dim: int = 256,
                 dropout: float = 0.10):
        super().__init__()
        self.proj         = ProjectionHead(input_dim, hidden_dim, output_dim, dropout)
        self.species_head = nn.Linear(output_dim, n_species)
        self.genus_head   = nn.Linear(output_dim, n_genera)
        self.family_head  = nn.Linear(output_dim, n_families)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

    def forward(self, x: torch.Tensor):
        z = self.proj(x)
        return self.species_head(z), self.genus_head(z), self.family_head(z), z


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_pt(path: Path):
    data = torch.load(path, map_location="cpu", weights_only=False)
    emb  = data["embeddings"]
    if isinstance(emb, np.ndarray):
        emb = torch.from_numpy(emb)
    return emb.float(), [str(p) for p in data["image_paths"]], data


def clean_taxon(v) -> str:
    s = str(v).strip()
    return "Unknown" if s.lower() in {"", "nan", "none", "null", "na",
                                       "n/a", "unknown", "unidentified"} else s


def build_dataframe(paths: List[str], meta_csv: Path,
                    min_per_species: int = 2) -> pd.DataFrame:
    meta = pd.read_csv(meta_csv)
    col_map: Dict[str, str] = {}
    for purpose, candidates in [
        ("image",   ["image_id", "filename", "file_name", "image_path"]),
        ("species", ["accepted_species_name", "species", "taxon", "label"]),
        ("genus",   ["genus", "accepted_genus"]),
        ("family",  ["family", "accepted_family"]),
    ]:
        for c in candidates:
            if c in meta.columns:
                col_map[purpose] = c
                break
        if purpose not in col_map:
            raise ValueError(f"No column found for '{purpose}' in {meta_csv}")

    meta["_key"] = meta[col_map["image"]].apply(lambda x: Path(x).name)
    meta = meta.drop_duplicates("_key", keep="first")

    rows = pd.DataFrame({
        "embedding_idx": np.arange(len(paths)),
        "_key":   [Path(p).name for p in paths],
        "folder": [Path(p).parent.name for p in paths],
    })
    df = rows.merge(
        meta[["_key", col_map["species"], col_map["genus"], col_map["family"]]],
        on="_key", how="left"
    ).rename(columns={col_map["species"]: "species",
                      col_map["genus"]:   "genus",
                      col_map["family"]:  "family"})

    for col in ("species", "genus", "family"):
        df[col] = df[col].apply(clean_taxon)
    mask = df["species"] == "Unknown"
    df.loc[mask, "species"] = df.loc[mask, "folder"].apply(clean_taxon)

    df = df[(df["species"] != "Unknown") &
            (df["genus"]   != "Unknown") &
            (df["family"]  != "Unknown")].copy()
    counts = df["species"].value_counts()
    df = df[df["species"].isin(counts[counts >= min_per_species].index)].copy()

    print(f"    rows={len(df):,}  "
          f"species={df['species'].nunique()}  "
          f"genus={df['genus'].nunique()}  "
          f"family={df['family'].nunique()}")
    return df.reset_index(drop=True)


def encode_labels(series: pd.Series) -> Tuple[np.ndarray, list, dict]:
    classes = sorted(series.unique().tolist())
    mapping = {c: i for i, c in enumerate(classes)}
    return series.map(mapping).to_numpy(np.int64), classes, mapping


def stratified_split(y: np.ndarray, val_frac: float,
                     seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for cls in np.unique(y):
        idxs = np.where(y == cls)[0]
        rng.shuffle(idxs)
        if val_frac <= 0 or len(idxs) < 4:
            train_idx.extend(idxs); continue
        n_val = max(1, min(int(round(len(idxs) * val_frac)), len(idxs) - 2))
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])
    return np.array(train_idx), np.array(val_idx)


class EmbeddingDataset(Dataset):
    def __init__(self, x, y_sp, y_ge, y_fa, idx):
        self.x    = x[idx]
        self.y_sp = torch.from_numpy(y_sp[idx]).long()
        self.y_ge = torch.from_numpy(y_ge[idx]).long()
        self.y_fa = torch.from_numpy(y_fa[idx]).long()

    def __len__(self):  return len(self.x)
    def __getitem__(self, i): return self.x[i], self.y_sp[i], self.y_ge[i], self.y_fa[i]


# ---------------------------------------------------------------------------
# Transform & validate
# ---------------------------------------------------------------------------

@torch.no_grad()
def transform_all(model: nn.Module, x: torch.Tensor,
                  device: torch.device, bs: int = 4096) -> np.ndarray:
    model.eval()
    return torch.cat([model.embed(x[i:i+bs].to(device)).cpu()
                      for i in range(0, len(x), bs)]).numpy()


@torch.no_grad()
def val_knn(model, x, y_sp, y_ge, y_fa, tr_idx, va_idx, device, k, bs):
    if len(va_idx) == 0:
        return {}
    z_tr = transform_all(model, x[tr_idx], device, bs)
    z_va = transform_all(model, x[va_idx], device, bs)
    out  = {}
    for name, y in [("species", y_sp), ("genus", y_ge), ("family", y_fa)]:
        clf = KNeighborsClassifier(n_neighbors=min(k, len(tr_idx)),
                                   metric="cosine", algorithm="brute")
        clf.fit(z_tr, y[tr_idx])
        out[f"val_{name}_knn@{k}"] = float((clf.predict(z_va) == y[va_idx]).mean())
    return out


# ---------------------------------------------------------------------------
# Per-model training
# ---------------------------------------------------------------------------

def process_model(model_name: str, meta_csv: Path,
                  args: argparse.Namespace, device: torch.device) -> None:
    pub_pt  = EMBED_DIR / f"{model_name}_mollusc_public_embeddings.pt"
    test_pt = EMBED_DIR / f"{model_name}_mollusc_test_embeddings.pt"
    ood_pt  = EMBED_DIR / f"{model_name}_mollusc_ood_embeddings.pt"

    missing = [p for p in [pub_pt, test_pt, ood_pt] if not p.exists()]
    if missing:
        print(f"  SKIP — missing: {[m.name for m in missing]}")
        return

    # ---- Load public embeddings -------------------------------------------
    x_all, image_paths, orig_data = load_pt(pub_pt)
    print(f"  Public: {tuple(x_all.shape)}")

    df = build_dataframe(image_paths, meta_csv, args.min_images_per_species)
    cand_idx = df["embedding_idx"].to_numpy(np.int64)
    x_cand   = x_all[cand_idx].contiguous()

    y_sp, sp_cls, sp_map = encode_labels(df["species"])
    y_ge, ge_cls, ge_map = encode_labels(df["genus"])
    y_fa, fa_cls, fa_map = encode_labels(df["family"])

    tr_idx, va_idx = stratified_split(y_sp, args.val_fraction, args.seed)
    print(f"  Train={len(tr_idx):,}  Val={len(va_idx):,}")

    ds     = EmbeddingDataset(x_cand, y_sp, y_ge, y_fa, tr_idx)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, pin_memory=(device.type == "cuda"))

    # ---- Build model -------------------------------------------------------
    input_dim = x_all.shape[1]
    net = MultiRankHead(
        input_dim=input_dim,
        n_species=len(sp_cls), n_genera=len(ge_cls), n_families=len(fa_cls),
        hidden_dim=args.hidden_dim, output_dim=args.output_dim,
        dropout=args.dropout,
    ).to(device)

    opt  = torch.optim.AdamW(net.parameters(),
                              lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path  = CKPT_DIR / f"{model_name}_multirank_head.pt"
    best_score = -1.0
    best_epoch = -1
    history    = []

    # ---- Training loop -----------------------------------------------------
    for epoch in range(1, args.epochs + 1):
        net.train()
        losses = []
        for xb, ysp, yge, yfa in loader:
            xb  = xb.to(device,  non_blocking=True)
            ysp = ysp.to(device, non_blocking=True)
            yge = yge.to(device, non_blocking=True)
            yfa = yfa.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            sp_l, ge_l, fa_l, _ = net(xb)

            # L_multi = λ_s·CE_species + λ_g·CE_genus + λ_f·CE_family
            loss = (args.lambda_s * F.cross_entropy(sp_l, ysp)
                  + args.lambda_g * F.cross_entropy(ge_l, yge)
                  + args.lambda_f * F.cross_entropy(fa_l, yfa))

            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            opt.step()
            losses.append(loss.item())

        sched.step()

        val_m  = val_knn(net, x_cand, y_sp, y_ge, y_fa,
                          tr_idx, va_idx, device,
                          k=args.val_knn_k, bs=args.transform_batch)
        score  = (val_m.get(f"val_species_knn@{args.val_knn_k}", 0.0)
                + 0.50 * val_m.get(f"val_genus_knn@{args.val_knn_k}", 0.0)
                + 0.25 * val_m.get(f"val_family_knn@{args.val_knn_k}", 0.0))

        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"],
               "loss": float(np.mean(losses)), **val_m, "score": score}
        history.append(row)
        print(f"  epoch {epoch:>3d}  loss={row['loss']:.4f}  score={score:.4f}")

        if score > best_score:
            best_score, best_epoch = score, epoch
            torch.save({
                "model_state_dict": net.state_dict(),
                "model_name": model_name,
                "input_dim": input_dim,
                "hidden_dim": args.hidden_dim,
                "output_dim": args.output_dim,
                "dropout": args.dropout,
                "n_species": len(sp_cls), "n_genera": len(ge_cls),
                "n_families": len(fa_cls),
                "species_classes": sp_cls, "genus_classes": ge_cls,
                "family_classes": fa_cls,
                "species_map": sp_map, "genus_map": ge_map, "family_map": fa_map,
                "lambda_s": args.lambda_s, "lambda_g": args.lambda_g,
                "lambda_f": args.lambda_f,
                "best_epoch": best_epoch, "best_score": best_score,
            }, ckpt_path)

    pd.DataFrame(history).to_csv(
        CKPT_DIR / f"{model_name}_training_history.csv", index=False)
    print(f"  Best epoch={best_epoch}  score={best_score:.4f}")
    print(f"  Checkpoint → {ckpt_path.name}")

    # ---- Reload best & transform all splits --------------------------------
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    net  = MultiRankHead(
        input_dim=ckpt["input_dim"],
        n_species=ckpt["n_species"], n_genera=ckpt["n_genera"],
        n_families=ckpt["n_families"],
        hidden_dim=ckpt["hidden_dim"], output_dim=ckpt["output_dim"],
        dropout=ckpt["dropout"],
    ).to(device)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()

    tag = f"multirank{args.output_dim}"
    for split_name, split_pt in [("public", pub_pt),
                                  ("test",   test_pt),
                                  ("ood",    ood_pt)]:
        x_s, paths_s, data_s = load_pt(split_pt)
        z_s = torch.from_numpy(
            transform_all(net, x_s, device, args.transform_batch))
        out = dict(data_s)
        out.update({
            "embeddings":     z_s,
            "image_paths":    paths_s,
            "model_id":       f"{model_name}_{tag}",
            "embedding_dim":  args.output_dim,
            "control":        "independent_multirank",
            "lambda_s": args.lambda_s, "lambda_g": args.lambda_g,
            "lambda_f": args.lambda_f,
        })
        out_path = EMBED_DIR / f"{model_name}_mollusc_{split_name}_{tag}_embeddings.pt"
        torch.save(out, out_path)
        print(f"  Saved → {out_path.name}  shape={tuple(z_s.shape)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="Independent multi-rank supervised control (Section 2.X)"
    )
    p.add_argument("--models", nargs="+", default=list(MODEL_DIMS),
                   choices=list(MODEL_DIMS),
                   help="Backbones to process (default: all four)")
    p.add_argument("--metadata_csv",
                   default="../Input_processing/Final_public.csv")

    # Projector — identical to M1
    p.add_argument("--output_dim",  type=int,   default=256)
    p.add_argument("--hidden_dim",  type=int,   default=1024)
    p.add_argument("--dropout",     type=float, default=0.10)

    # Loss rank weights  λ_s, λ_g, λ_f
    p.add_argument("--lambda_s",    type=float, default=1.00)
    p.add_argument("--lambda_g",    type=float, default=0.50)
    p.add_argument("--lambda_f",    type=float, default=0.25)

    # Training — match M1
    p.add_argument("--epochs",      type=int,   default=40)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--weight_decay",type=float, default=1e-4)
    p.add_argument("--grad_clip",   type=float, default=1.0)
    p.add_argument("--batch_size",  type=int,   default=256)
    p.add_argument("--val_fraction",type=float, default=0.10)
    p.add_argument("--val_knn_k",   type=int,   default=5)
    p.add_argument("--min_images_per_species", type=int, default=2)
    p.add_argument("--transform_batch",        type=int, default=4096)
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--cpu",         action="store_true")
    args = p.parse_args()

    set_seed(args.seed)
    device   = torch.device("cuda" if torch.cuda.is_available()
                             and not args.cpu else "cpu")
    meta_csv = Path(args.metadata_csv)

    print(f"Device     : {device}")
    print(f"Models     : {args.models}")
    print(f"Metadata   : {meta_csv}")
    print(f"Loss       : {args.lambda_s}·CE_sp + {args.lambda_g}·CE_ge + {args.lambda_f}·CE_fa")
    print(f"Output dim : {args.output_dim}")
    print()

    for model_name in args.models:
        print(f"\n{'='*60}")
        print(f"  {model_name.upper()}  (input_dim={MODEL_DIMS[model_name]})")
        print(f"{'='*60}")
        process_model(model_name, meta_csv, args, device)

    print("\nDone.")


if __name__ == "__main__":
    main()
