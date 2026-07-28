"""
Train a flat multi-rank classification head on frozen backbone embeddings.
Supports all four backbones: dinov2, vit, clip, resnet152.

This is the control baseline against the taxonomy-aware contrastive head (M1).

Key design rules for a fair comparison:
  - IDENTICAL projector architecture to TaxonomyProjectionHead in M1
  - IDENTICAL optimizer, LR, weight decay, epochs, seed
  - Only difference: cross-entropy at three ranks instead of
    hierarchical contrastive loss (no hierarchy-specific mechanism)

Input:
    embedding_final/{model}_mollusc_public_embeddings.pt
    ../Input_processing/Final_public.csv  (or Final_public_taxonomy_corrected.csv)

Output (in results_final/{model}_flat_head/):
    taxonomy_head_best.pt
    training_history.csv
    training_taxonomy_labels_used.csv
    {model}_mollusc_public_embeddings_flat.pt
    {model}_mollusc_test_embeddings_flat.pt
    {model}_mollusc_ood_embeddings_flat.pt

Usage:
    python train_flat_head.py --model dinov2
    python train_flat_head.py --model vit
    python train_flat_head.py --model clip
    python train_flat_head.py --model resnet152
    python train_flat_head.py --model clip --metadata_csv ../Input_processing/Final_public_taxonomy_corrected.csv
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


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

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
# Projector — MUST match TaxonomyProjectionHead in M1
# ---------------------------------------------------------------------------

class TaxonomyProjectionHead(nn.Module):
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
        x = F.normalize(x, dim=-1)
        return F.normalize(self.net(x), dim=-1)


class FlatMultiRankHead(nn.Module):
    def __init__(self, input_dim: int, n_species: int, n_genera: int,
                 n_families: int, hidden_dim: int = 1024,
                 output_dim: int = 256, dropout: float = 0.10):
        super().__init__()
        self.projector    = TaxonomyProjectionHead(input_dim, hidden_dim,
                                                    output_dim, dropout)
        self.species_head = nn.Linear(output_dim, n_species)
        self.genus_head   = nn.Linear(output_dim, n_genera)
        self.family_head  = nn.Linear(output_dim, n_families)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(x)

    def forward(self, x: torch.Tensor):
        z = self.projector(x)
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
    col_map = {}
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
    df = rows.merge(meta[["_key", col_map["species"],
                           col_map["genus"], col_map["family"]]],
                    on="_key", how="left")
    df = df.rename(columns={col_map["species"]: "species",
                             col_map["genus"]:   "genus",
                             col_map["family"]:  "family"})

    for col in ("species", "genus", "family"):
        df[col] = df[col].apply(clean_taxon)
    # Fall back to folder name for unknown species
    mask = df["species"] == "Unknown"
    df.loc[mask, "species"] = df.loc[mask, "folder"].apply(clean_taxon)

    df = df[(df["species"] != "Unknown") &
            (df["genus"]   != "Unknown") &
            (df["family"]  != "Unknown")].copy()

    counts = df["species"].value_counts()
    df = df[df["species"].isin(counts[counts >= min_per_species].index)].copy()

    print(f"  Usable rows: {len(df):,}  "
          f"species={df['species'].nunique()}  "
          f"genus={df['genus'].nunique()}  "
          f"family={df['family'].nunique()}")
    return df.reset_index(drop=True)


def encode_labels(series: pd.Series) -> Tuple[np.ndarray, list, dict]:
    classes = sorted(series.unique().tolist())
    mapping = {c: i for i, c in enumerate(classes)}
    return series.map(mapping).to_numpy(dtype=np.int64), classes, mapping


def stratified_split(y: np.ndarray, val_frac: float,
                     seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for cls in np.unique(y):
        idxs = np.where(y == cls)[0]
        rng.shuffle(idxs)
        if val_frac <= 0 or len(idxs) < 4:
            train_idx.extend(idxs)
            continue
        n_val = max(1, min(int(round(len(idxs) * val_frac)), len(idxs) - 2))
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])
    return np.array(train_idx), np.array(val_idx)


class EmbeddingDataset(Dataset):
    def __init__(self, x: torch.Tensor, y_sp, y_ge, y_fa, indices):
        self.x    = x[indices]
        self.y_sp = torch.from_numpy(y_sp[indices]).long()
        self.y_ge = torch.from_numpy(y_ge[indices]).long()
        self.y_fa = torch.from_numpy(y_fa[indices]).long()

    def __len__(self):  return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y_sp[i], self.y_ge[i], self.y_fa[i]


# ---------------------------------------------------------------------------
# Validation helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def transform_all(model: nn.Module, x: torch.Tensor,
                  device: torch.device, bs: int = 4096) -> np.ndarray:
    model.eval()
    parts = []
    for i in range(0, len(x), bs):
        parts.append(model.embed(x[i:i+bs].to(device)).cpu())
    return torch.cat(parts).numpy()


@torch.no_grad()
def val_knn(model, x, y_sp, y_ge, y_fa,
            train_idx, val_idx, device, k=5, bs=4096):
    if len(val_idx) == 0:
        return {}
    z_tr = transform_all(model, x[train_idx], device, bs)
    z_va = transform_all(model, x[val_idx],   device, bs)
    out  = {}
    for name, y in [("species", y_sp), ("genus", y_ge), ("family", y_fa)]:
        clf = KNeighborsClassifier(n_neighbors=min(k, len(train_idx)),
                                   metric="cosine", algorithm="brute")
        clf.fit(z_tr, y[train_idx])
        out[f"val_{name}_knn@{k}"] = float(
            (clf.predict(z_va) == y[val_idx]).mean())
    return out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    script_dir = Path(__file__).parent
    embed_dir  = script_dir / "embedding_final"

    model_name = args.model
    if model_name not in MODEL_DIMS:
        raise ValueError(f"Unknown model '{model_name}'. "
                         f"Choose from: {list(MODEL_DIMS)}")
    expected_dim = MODEL_DIMS[model_name]

    train_pt = (Path(args.train_pt) if args.train_pt
                else embed_dir / f"{model_name}_mollusc_public_embeddings.pt")
    apply_pts = ([Path(p) for p in args.apply_pt] if args.apply_pt else [
        embed_dir / f"{model_name}_mollusc_test_embeddings.pt",
        embed_dir / f"{model_name}_mollusc_ood_embeddings.pt",
    ])
    output_dir = (Path(args.output_dir) if args.output_dir
                  else script_dir / "results_final" / f"{model_name}_flat_head")
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available()
                          and not args.cpu else "cpu")
    print(f"\n{'='*60}")
    print(f"  Model : {model_name.upper()}  (expected dim={expected_dim})")
    print(f"  Device: {device}")
    print(f"  Output: {output_dir}")
    print(f"{'='*60}")

    # ---- Load public embeddings --------------------------------------------
    x_all, image_paths, orig_data = load_pt(train_pt)
    print(f"Loaded {tuple(x_all.shape)} from {train_pt.name}")
    if x_all.shape[1] != expected_dim:
        print(f"  [WARN] dim {x_all.shape[1]} ≠ expected {expected_dim} "
              f"for {model_name}")

    # ---- Labels ------------------------------------------------------------
    df = build_dataframe(image_paths, Path(args.metadata_csv),
                         args.min_images_per_species)
    df.to_csv(output_dir / "training_taxonomy_labels_used.csv", index=False)

    cand_idx = df["embedding_idx"].to_numpy(np.int64)
    x_cand   = x_all[cand_idx].contiguous()

    y_sp, sp_cls, sp_map = encode_labels(df["species"])
    y_ge, ge_cls, ge_map = encode_labels(df["genus"])
    y_fa, fa_cls, fa_map = encode_labels(df["family"])

    tr_idx, va_idx = stratified_split(y_sp, args.val_fraction, args.seed)
    print(f"Train: {len(tr_idx):,}  Val: {len(va_idx):,}")

    ds     = EmbeddingDataset(x_cand, y_sp, y_ge, y_fa, tr_idx)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers,
                        pin_memory=(device.type == "cuda"))

    # ---- Model -------------------------------------------------------------
    input_dim = x_all.shape[1]
    model = FlatMultiRankHead(
        input_dim=input_dim,
        n_species=len(sp_cls), n_genera=len(ge_cls), n_families=len(fa_cls),
        hidden_dim=args.hidden_dim, output_dim=args.output_dim,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(),
                                   lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    ckpt_path   = output_dir / "taxonomy_head_best.pt"
    best_score  = -1.0
    best_epoch  = -1
    history     = []

    # ---- Training loop -----------------------------------------------------
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []

        for xb, ysp, yge, yfa in loader:
            xb  = xb.to(device,  non_blocking=True)
            ysp = ysp.to(device, non_blocking=True)
            yge = yge.to(device, non_blocking=True)
            yfa = yfa.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            sp_logits, ge_logits, fa_logits, _ = model(xb)

            loss = (args.species_weight * F.cross_entropy(sp_logits, ysp)
                  + args.genus_weight   * F.cross_entropy(ge_logits, yge)
                  + args.family_weight  * F.cross_entropy(fa_logits, yfa))

            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            losses.append(loss.item())

        scheduler.step()

        val_metrics = val_knn(model, x_cand, y_sp, y_ge, y_fa,
                               tr_idx, va_idx, device,
                               k=args.val_knn_k, bs=args.transform_batch_size)
        score = (val_metrics.get(f"val_species_knn@{args.val_knn_k}", 0.0)
               + 0.50 * val_metrics.get(f"val_genus_knn@{args.val_knn_k}", 0.0)
               + 0.25 * val_metrics.get(f"val_family_knn@{args.val_knn_k}", 0.0))

        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
               "loss_total": float(np.mean(losses)),
               **val_metrics, "selection_score": score}
        history.append(row)
        print(json.dumps(row, indent=2))

        if score > best_score:
            best_score, best_epoch = score, epoch
            torch.save({
                "model_state_dict": model.state_dict(),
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
                "args": vars(args), "best_epoch": best_epoch,
                "best_score": best_score,
            }, ckpt_path)
            print(f"  Saved best checkpoint (score={best_score:.4f})")

    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    print(f"\nBest epoch: {best_epoch}  score: {best_score:.4f}")

    # ---- Reload best & transform -------------------------------------------
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = FlatMultiRankHead(
        input_dim=ckpt["input_dim"],
        n_species=ckpt["n_species"], n_genera=ckpt["n_genera"],
        n_families=ckpt["n_families"],
        hidden_dim=ckpt["hidden_dim"], output_dim=ckpt["output_dim"],
        dropout=ckpt["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Transform public embeddings
    z_all = torch.from_numpy(
        transform_all(model, x_all, device, args.transform_batch_size))
    out_pub = dict(orig_data)
    out_pub.update({"embeddings": z_all, "image_paths": image_paths,
                    "model_id": f"{model_name}_flat_multirank_256",
                    "embedding_dim": args.output_dim})
    pub_out = output_dir / f"{train_pt.stem}_flat.pt"
    torch.save(out_pub, pub_out)
    print(f"Saved: {pub_out.name}")

    # Transform test / OOD
    for ap in apply_pts:
        if not ap.exists():
            print(f"  [SKIP] not found: {ap}")
            continue
        x_ap, paths_ap, data_ap = load_pt(ap)
        z_ap = torch.from_numpy(
            transform_all(model, x_ap, device, args.transform_batch_size))
        out_ap = dict(data_ap)
        out_ap.update({"embeddings": z_ap, "image_paths": paths_ap,
                       "model_id": f"{model_name}_flat_multirank_256",
                       "embedding_dim": args.output_dim})
        ap_out = output_dir / f"{ap.stem}_flat.pt"
        torch.save(out_ap, ap_out)
        print(f"Saved: {ap_out.name}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train flat multi-rank CE head on frozen backbone embeddings"
    )
    p.add_argument("--model", required=True,
                   choices=list(MODEL_DIMS),
                   help="Backbone model name")
    p.add_argument("--train_pt",      default=None,
                   help="Override path to public .pt (default: auto from --model)")
    p.add_argument("--metadata_csv",
                   default="../Input_processing/Final_public.csv")
    p.add_argument("--output_dir",    default=None,
                   help="Override output dir (default: embedding_final/results/flat_head/{model}_flat_head)")
    p.add_argument("--apply_pt",      nargs="*", default=None,
                   help="Extra .pt files to transform (default: test + ood)")

    # Projector — MUST match M1/train_{model}_tax_head.py
    p.add_argument("--output_dim",   type=int,   default=256)
    p.add_argument("--hidden_dim",   type=int,   default=1024)
    p.add_argument("--dropout",      type=float, default=0.10)

    # Training — MUST match M1 equivalents
    p.add_argument("--epochs",       type=int,   default=40)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip",    type=float, default=1.0)
    p.add_argument("--batch_size",   type=int,   default=256)
    p.add_argument("--val_fraction", type=float, default=0.10)
    p.add_argument("--val_knn_k",    type=int,   default=5)

    # Loss weights — match taxonomic head rank weights
    p.add_argument("--species_weight", type=float, default=1.00)
    p.add_argument("--genus_weight",   type=float, default=0.50)
    p.add_argument("--family_weight",  type=float, default=0.25)

    p.add_argument("--min_images_per_species", type=int, default=2)
    p.add_argument("--transform_batch_size",   type=int, default=4096)
    p.add_argument("--num_workers",  type=int,   default=0)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--cpu",          action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
