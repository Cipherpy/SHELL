#!/usr/bin/env python3
"""
Train a taxonomy-aware metric projection head on frozen CLIP image embeddings.

This script does NOT fine-tune the CLIP image encoder. It expects that CLIP
image embeddings have already been extracted and saved in a .pt file.

Common CLIP image embedding dimensions are 512 for OpenAI CLIP ViT-B/32 or
ViT-B/16, 768 for OpenAI CLIP ViT-L/14, and 1024 or higher for some OpenCLIP
variants. Use --expected_input_dim 0 if your saved embeddings use a different
dimension.

Input:
    .pt file with:
        {
            "embeddings": Tensor or ndarray of shape [N, D],
            "image_paths": list[str]
        }

    metadata CSV with at least:
        image_id / filename / image_path
        accepted_species_name or species
        genus
        family

Output:
    taxonomy_head_best.pt
    <input_stem>_taxonomy.pt
    optional transformed versions of test/OOD embedding files

Example:
    python train_clip_tax_head.py \
        --train_pt ../M0/embeddings/clip_public_56000_embeddings.pt \
        --metadata_csv ../Input_processing/Final_public.csv \
        --output_dir results/clip_taxonomy_metric \
        --backbone_name clip_vit_b32 \
        --expected_input_dim 512 \
        --apply_pt ../M0/embeddings_new/clip_test_embeddings.pt \
                   ../M0/embeddings_new/clip_mollusc_ood_embeddings.pt
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neighbors import KNeighborsClassifier
from torch.utils.data import Dataset, DataLoader, Sampler


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def slugify_name(name: str) -> str:
    """Convert a backbone name into a safe metadata string."""
    s = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    s = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in s)
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_") or "clip_vit_b32"


# ---------------------------------------------------------------------
# Loading embeddings and metadata
# ---------------------------------------------------------------------

def load_pt_embeddings(pt_path: Path) -> Tuple[torch.Tensor, List[str], dict]:
    pt_path = Path(pt_path)
    if pt_path.is_dir():
        raise IsADirectoryError(
            f"Expected a .pt file but got a directory: '{pt_path}'. "
            f"Did you mean one of: {[str(p) for p in pt_path.glob('*.pt')]}?"
        )
    if not pt_path.exists():
        raise FileNotFoundError(f"Embedding file not found: '{pt_path}'")
    data = torch.load(pt_path, map_location="cpu", weights_only=False)

    if "embeddings" not in data:
        raise KeyError(f"{pt_path} does not contain key 'embeddings'.")

    if "image_paths" not in data:
        raise KeyError(f"{pt_path} does not contain key 'image_paths'.")

    x = data["embeddings"]

    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)

    if not torch.is_tensor(x):
        raise TypeError("'embeddings' must be a torch.Tensor or numpy.ndarray.")

    x = x.float()
    paths = [str(p) for p in data["image_paths"]]

    if len(paths) != len(x):
        raise ValueError(
            f"Number of image paths ({len(paths)}) does not match "
            f"number of embeddings ({len(x)})."
        )

    return x, paths, data


def clean_taxon(value: object) -> str:
    if value is None:
        return "Unknown"

    s = str(value).strip()

    bad = {
        "",
        "nan",
        "none",
        "null",
        "na",
        "n/a",
        "unknown",
        "unidentified",
        "not available",
    }

    if s.lower() in bad:
        return "Unknown"

    return s


def resolve_column(
    df: pd.DataFrame,
    requested: Optional[str],
    candidates: List[str],
    purpose: str,
) -> str:
    if requested is not None and requested in df.columns:
        return requested

    for c in candidates:
        if c in df.columns:
            return c

    raise ValueError(
        f"Could not find a column for {purpose}. "
        f"Tried requested={requested!r}, candidates={candidates}. "
        f"Available columns: {list(df.columns)}"
    )


def make_match_key(path_or_id: object, mode: str) -> str:
    s = str(path_or_id)

    if mode == "basename":
        return Path(s).name

    if mode == "fullpath":
        return str(Path(s))

    raise ValueError(f"Unknown match mode: {mode}")


def build_training_dataframe(
    paths: List[str],
    metadata_csv: Path,
    image_col: Optional[str],
    species_col: Optional[str],
    genus_col: Optional[str],
    family_col: Optional[str],
    match_mode: str,
    drop_unknown_higher_taxa: bool,
    min_images_per_species: int,
) -> pd.DataFrame:
    meta = pd.read_csv(metadata_csv)

    image_col = resolve_column(
        meta,
        image_col,
        ["image_id", "filename", "file_name", "image_path", "path"],
        "image identifier",
    )

    species_col = resolve_column(
        meta,
        species_col,
        ["accepted_species_name", "species", "species_name", "taxon", "label"],
        "species",
    )

    genus_col = resolve_column(
        meta,
        genus_col,
        ["genus", "accepted_genus"],
        "genus",
    )

    family_col = resolve_column(
        meta,
        family_col,
        ["family", "accepted_family"],
        "family",
    )

    meta = meta.copy()
    meta["_match_key"] = meta[image_col].apply(lambda x: make_match_key(x, match_mode))

    n_dupes = int(meta["_match_key"].duplicated().sum())
    if n_dupes > 0:
        print(
            f"[warning] Metadata has {n_dupes} duplicate image keys after "
            f"{match_mode!r} matching. Keeping the first occurrence."
        )
        meta = meta.drop_duplicates(subset="_match_key", keep="first")

    meta_small = meta[["_match_key", species_col, genus_col, family_col]].rename(
        columns={
            species_col: "species",
            genus_col: "genus",
            family_col: "family",
        }
    )

    emb_df = pd.DataFrame(
        {
            "embedding_idx": np.arange(len(paths), dtype=np.int64),
            "image_path": paths,
            "_match_key": [make_match_key(p, match_mode) for p in paths],
            "species_folder": [Path(p).parent.name for p in paths],
        }
    )

    df = emb_df.merge(meta_small, on="_match_key", how="left")

    # Fallback to folder name for species only.
    # Do NOT fallback genus/family to folder names, because that can create false taxonomy labels.
    df["species"] = df["species"].apply(clean_taxon)
    df["genus"] = df["genus"].apply(clean_taxon)
    df["family"] = df["family"].apply(clean_taxon)

    df.loc[df["species"] == "Unknown", "species"] = df.loc[
        df["species"] == "Unknown", "species_folder"
    ].apply(clean_taxon)

    before = len(df)

    df = df[df["species"] != "Unknown"].copy()

    if drop_unknown_higher_taxa:
        df = df[(df["genus"] != "Unknown") & (df["family"] != "Unknown")].copy()

    if min_images_per_species > 1:
        counts = df["species"].value_counts()
        valid_species = counts[counts >= min_images_per_species].index
        df = df[df["species"].isin(valid_species)].copy()

    after = len(df)

    if after == 0:
        raise ValueError(
            "No usable training rows remain after filtering. "
            "Check metadata columns, match mode, and unknown-taxonomy filtering."
        )

    print(f"Usable labelled embeddings: {after:,} / {before:,}")
    print(f"Species: {df['species'].nunique():,}")
    print(f"Genus  : {df['genus'].nunique():,}")
    print(f"Family : {df['family'].nunique():,}")

    return df.reset_index(drop=True)


def encode_labels(values: pd.Series) -> Tuple[np.ndarray, List[str], Dict[str, int]]:
    classes = sorted(values.astype(str).unique().tolist())
    mapping = {c: i for i, c in enumerate(classes)}
    y = values.astype(str).map(mapping).to_numpy(dtype=np.int64)
    return y, classes, mapping


# ---------------------------------------------------------------------
# Dataset and hierarchical sampler
# ---------------------------------------------------------------------

class EmbeddingTaxonomyDataset(Dataset):
    def __init__(
        self,
        x: torch.Tensor,
        y_species: np.ndarray,
        y_genus: np.ndarray,
        y_family: np.ndarray,
        indices: np.ndarray,
    ):
        self.x = x[indices].contiguous()
        self.y_species = torch.from_numpy(y_species[indices]).long()
        self.y_genus = torch.from_numpy(y_genus[indices]).long()
        self.y_family = torch.from_numpy(y_family[indices]).long()

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return (
            self.x[idx],
            self.y_species[idx],
            self.y_genus[idx],
            self.y_family[idx],
        )


class HierarchicalBatchSampler(Sampler[List[int]]):
    """
    Builds batches that contain:

        multiple families
        multiple genera per family
        multiple species per genus
        multiple images per species

    This matters because contrastive learning needs positives inside the batch.
    """

    def __init__(
        self,
        y_species: np.ndarray,
        y_genus: np.ndarray,
        y_family: np.ndarray,
        families_per_batch: int,
        genera_per_family: int,
        species_per_genus: int,
        samples_per_species: int,
        steps_per_epoch: int,
        seed: int,
    ):
        self.y_species = np.asarray(y_species)
        self.y_genus = np.asarray(y_genus)
        self.y_family = np.asarray(y_family)

        self.families_per_batch = families_per_batch
        self.genera_per_family = genera_per_family
        self.species_per_genus = species_per_genus
        self.samples_per_species = samples_per_species
        self.steps_per_epoch = steps_per_epoch
        self.seed = seed
        self.epoch = 0

        nested: Dict[int, Dict[int, Dict[int, List[int]]]] = {}

        for idx, (sp, ge, fa) in enumerate(
            zip(self.y_species, self.y_genus, self.y_family)
        ):
            nested.setdefault(int(fa), {}).setdefault(int(ge), {}).setdefault(
                int(sp), []
            ).append(idx)

        self.nested = nested
        self.family_ids = list(nested.keys())

        if len(self.family_ids) == 0:
            raise ValueError("No families available for hierarchical sampling.")

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1

        for _ in range(self.steps_per_epoch):
            batch: List[int] = []

            chosen_families = rng.choice(
                self.family_ids,
                size=self.families_per_batch,
                replace=len(self.family_ids) < self.families_per_batch,
            )

            for fa in chosen_families:
                genus_dict = self.nested[int(fa)]
                genus_ids = list(genus_dict.keys())

                # Prefer genera that contain at least two species,
                # because they can contribute genus-level positives.
                valid_genus_ids = [
                    g for g in genus_ids if len(genus_dict[g].keys()) >= 2
                ]
                if len(valid_genus_ids) == 0:
                    valid_genus_ids = genus_ids

                chosen_genera = rng.choice(
                    valid_genus_ids,
                    size=self.genera_per_family,
                    replace=len(valid_genus_ids) < self.genera_per_family,
                )

                for ge in chosen_genera:
                    species_dict = genus_dict[int(ge)]
                    species_ids = list(species_dict.keys())

                    chosen_species = rng.choice(
                        species_ids,
                        size=self.species_per_genus,
                        replace=len(species_ids) < self.species_per_genus,
                    )

                    for sp in chosen_species:
                        idxs = species_dict[int(sp)]

                        chosen_indices = rng.choice(
                            idxs,
                            size=self.samples_per_species,
                            replace=len(idxs) < self.samples_per_species,
                        )

                        batch.extend([int(i) for i in chosen_indices])

            rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return self.steps_per_epoch


# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------

class TaxonomyProjectionHead(nn.Module):
    """
    A small trainable head that maps frozen image embeddings into a
    mollusc-taxonomy-aware metric space.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 1024,
        output_dim: int = 256,
        dropout: float = 0.10,
    ):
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
        z = self.net(x)
        z = F.normalize(z, dim=-1)
        return z


# ---------------------------------------------------------------------
# Taxonomy-aware supervised contrastive loss
# ---------------------------------------------------------------------

def masked_supcon_loss(
    z: torch.Tensor,
    pos_mask: torch.Tensor,
    denom_mask: torch.Tensor,
    temperature: float,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, int]:
    """
    Supervised contrastive loss with explicit positive and denominator masks.

    pos_mask[i, j] = True means j is a positive for i.
    denom_mask[i, j] = True means j is allowed in the contrastive denominator.

    Pairs excluded from denom_mask are neither positives nor negatives.
    This is important for hierarchy:
        genus loss should not treat same-species pairs as negatives
        family loss should not treat same-genus pairs as negatives
    """

    device = z.device
    bsz = z.shape[0]

    eye = torch.eye(bsz, dtype=torch.bool, device=device)

    pos_mask = pos_mask & (~eye)
    denom_mask = denom_mask & (~eye)
    pos_mask = pos_mask & denom_mask

    pos_count = pos_mask.sum(dim=1)
    valid = pos_count > 0

    if valid.sum() == 0:
        return z.new_tensor(0.0), 0

    sim = torch.matmul(z, z.T) / temperature

    masked_sim = sim.masked_fill(~denom_mask, -1e9)
    row_max = masked_sim.max(dim=1, keepdim=True).values.detach()

    sim_stable = sim - row_max
    exp_sim = torch.exp(sim_stable) * denom_mask.float()

    denom = exp_sim.sum(dim=1, keepdim=True).clamp_min(eps)
    log_prob = sim_stable - torch.log(denom)

    mean_log_prob_pos = (
        (log_prob * pos_mask.float()).sum(dim=1)
        / pos_count.clamp_min(1).float()
    )

    loss = -mean_log_prob_pos[valid].mean()

    return loss, int(valid.sum().item())


def taxonomy_contrastive_loss(
    z: torch.Tensor,
    y_species: torch.Tensor,
    y_genus: torch.Tensor,
    y_family: torch.Tensor,
    species_weight: float,
    genus_weight: float,
    family_weight: float,
    species_temperature: float,
    genus_temperature: float,
    family_temperature: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Hierarchical objective:

        species loss:
            positives = same species

        genus loss:
            positives = same genus but different species
            ignored   = same species

        family loss:
            positives = same family but different genus
            ignored   = same genus

    This produces a smoother hierarchy:
        same species should be closest
        same genus should be close
        same family should be somewhat close
        different families should be farther away
    """

    y_species = y_species.view(-1)
    y_genus = y_genus.view(-1)
    y_family = y_family.view(-1)

    same_species = y_species[:, None] == y_species[None, :]
    same_genus = y_genus[:, None] == y_genus[None, :]
    same_family = y_family[:, None] == y_family[None, :]

    bsz = z.shape[0]
    device = z.device
    not_self = ~torch.eye(bsz, dtype=torch.bool, device=device)

    # Level 1: species
    species_pos = same_species & not_self
    species_denom = not_self

    # Level 2: genus but not same species
    genus_pos = same_genus & (~same_species) & not_self
    genus_denom = (~same_species) & not_self

    # Level 3: family but not same genus
    family_pos = same_family & (~same_genus) & not_self
    family_denom = (~same_genus) & not_self

    sp_loss, sp_valid = masked_supcon_loss(
        z,
        species_pos,
        species_denom,
        temperature=species_temperature,
    )

    ge_loss, ge_valid = masked_supcon_loss(
        z,
        genus_pos,
        genus_denom,
        temperature=genus_temperature,
    )

    fa_loss, fa_valid = masked_supcon_loss(
        z,
        family_pos,
        family_denom,
        temperature=family_temperature,
    )

    loss = (
        species_weight * sp_loss
        + genus_weight * ge_loss
        + family_weight * fa_loss
    )

    parts = {
        "loss_total": float(loss.detach().cpu()),
        "loss_species": float(sp_loss.detach().cpu()),
        "loss_genus": float(ge_loss.detach().cpu()),
        "loss_family": float(fa_loss.detach().cpu()),
        "valid_species_anchors": sp_valid,
        "valid_genus_anchors": ge_valid,
        "valid_family_anchors": fa_valid,
    }

    return loss, parts


# ---------------------------------------------------------------------
# Train/validation split
# ---------------------------------------------------------------------

def stratified_split_by_species(
    y_species: np.ndarray,
    val_fraction: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)

    train_idx: List[int] = []
    val_idx: List[int] = []

    for sp in np.unique(y_species):
        idxs = np.where(y_species == sp)[0]
        rng.shuffle(idxs)

        if val_fraction <= 0 or len(idxs) < 4:
            train_idx.extend(idxs.tolist())
            continue

        n_val = max(1, int(round(len(idxs) * val_fraction)))

        # Keep at least two images per species in training.
        n_val = min(n_val, len(idxs) - 2)

        if n_val <= 0:
            train_idx.extend(idxs.tolist())
        else:
            val_idx.extend(idxs[:n_val].tolist())
            train_idx.extend(idxs[n_val:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    return np.asarray(train_idx, dtype=np.int64), np.asarray(val_idx, dtype=np.int64)


# ---------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------

@torch.no_grad()
def transform_embeddings(
    model: nn.Module,
    x: torch.Tensor,
    device: torch.device,
    batch_size: int = 4096,
) -> torch.Tensor:
    model.eval()

    outs = []

    for start in range(0, len(x), batch_size):
        xb = x[start : start + batch_size].to(device)
        zb = model(xb).cpu()
        outs.append(zb)

    return torch.cat(outs, dim=0)


@torch.no_grad()
def validation_knn_metrics(
    model: nn.Module,
    x_candidates: torch.Tensor,
    y_species: np.ndarray,
    y_genus: np.ndarray,
    y_family: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    device: torch.device,
    k: int,
    batch_size: int,
) -> Dict[str, float]:
    if len(val_idx) == 0:
        return {}

    z_train = transform_embeddings(
        model,
        x_candidates[train_idx],
        device=device,
        batch_size=batch_size,
    ).numpy()

    z_val = transform_embeddings(
        model,
        x_candidates[val_idx],
        device=device,
        batch_size=batch_size,
    ).numpy()

    metrics: Dict[str, float] = {}

    for name, y in [
        ("species", y_species),
        ("genus", y_genus),
        ("family", y_family),
    ]:
        y_train = y[train_idx]
        y_val = y[val_idx]

        if len(np.unique(y_train)) < 2:
            metrics[f"val_{name}_knn@{k}"] = float("nan")
            continue

        kk = min(k, len(train_idx))

        clf = KNeighborsClassifier(
            n_neighbors=kk,
            metric="cosine",
            algorithm="brute",
        )

        clf.fit(z_train, y_train)
        pred = clf.predict(z_val)

        metrics[f"val_{name}_knn@{k}"] = float((pred == y_val).mean())

    return metrics


# ---------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    args.backbone_name = str(args.backbone_name).strip() or "clip_vit_b32"
    if args.embedding_type is None or str(args.embedding_type).strip() == "":
        args.embedding_type = f"{slugify_name(args.backbone_name)}_taxonomy_projection"
    else:
        args.embedding_type = str(args.embedding_type).strip()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )

    print(f"Device: {device}")
    print(f"Backbone name: {args.backbone_name}")
    print(f"Output embedding type: {args.embedding_type}")

    train_pt = Path(args.train_pt)
    metadata_csv = Path(args.metadata_csv)

    x_all, image_paths, original_data = load_pt_embeddings(train_pt)

    print(f"Loaded embeddings: {tuple(x_all.shape)} from {train_pt}")

    label_df = build_training_dataframe(
        paths=image_paths,
        metadata_csv=metadata_csv,
        image_col=args.image_col,
        species_col=args.species_col,
        genus_col=args.genus_col,
        family_col=args.family_col,
        match_mode=args.match_mode,
        drop_unknown_higher_taxa=not args.keep_unknown_higher_taxa,
        min_images_per_species=args.min_images_per_species,
    )

    label_df.to_csv(output_dir / "training_taxonomy_labels_used.csv", index=False)

    candidate_indices = label_df["embedding_idx"].to_numpy(dtype=np.int64)
    x_candidates = x_all[candidate_indices].contiguous()

    y_species, species_classes, species_map = encode_labels(label_df["species"])
    y_genus, genus_classes, genus_map = encode_labels(label_df["genus"])
    y_family, family_classes, family_map = encode_labels(label_df["family"])

    train_idx, val_idx = stratified_split_by_species(
        y_species,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )

    print(f"Train embeddings: {len(train_idx):,}")
    print(f"Val embeddings  : {len(val_idx):,}")

    train_ds = EmbeddingTaxonomyDataset(
        x=x_candidates,
        y_species=y_species,
        y_genus=y_genus,
        y_family=y_family,
        indices=train_idx,
    )

    nominal_batch_size = (
        args.families_per_batch
        * args.genera_per_family
        * args.species_per_genus
        * args.samples_per_species
    )

    steps_per_epoch = args.steps_per_epoch
    if steps_per_epoch is None:
        steps_per_epoch = max(1, math.ceil(len(train_ds) / nominal_batch_size))

    print(f"Nominal batch size: {nominal_batch_size}")
    print(f"Steps per epoch   : {steps_per_epoch}")

    sampler = HierarchicalBatchSampler(
        y_species=train_ds.y_species.numpy(),
        y_genus=train_ds.y_genus.numpy(),
        y_family=train_ds.y_family.numpy(),
        families_per_batch=args.families_per_batch,
        genera_per_family=args.genera_per_family,
        species_per_genus=args.species_per_genus,
        samples_per_species=args.samples_per_species,
        steps_per_epoch=steps_per_epoch,
        seed=args.seed,
    )

    loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    input_dim = x_all.shape[1]

    if args.expected_input_dim > 0 and input_dim != args.expected_input_dim:
        raise ValueError(
            f"Expected {args.expected_input_dim}-dimensional embeddings for "
            f"{args.backbone_name}, but got input_dim={input_dim}. "
            "Set --expected_input_dim 0 to disable this check, or set the correct "
            "CLIP image embedding dimension, e.g. --expected_input_dim 512, "
            "--expected_input_dim 768, or --expected_input_dim 1024."
        )

    model = TaxonomyProjectionHead(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.05,
    )

    best_score = -1.0
    best_epoch = -1
    history = []

    ckpt_path = output_dir / "taxonomy_head_best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()

        running = {
            "loss_total": [],
            "loss_species": [],
            "loss_genus": [],
            "loss_family": [],
            "valid_species_anchors": [],
            "valid_genus_anchors": [],
            "valid_family_anchors": [],
        }

        for xb, ysp, yge, yfa in loader:
            xb = xb.to(device, non_blocking=True)
            ysp = ysp.to(device, non_blocking=True)
            yge = yge.to(device, non_blocking=True)
            yfa = yfa.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            z = model(xb)

            loss, parts = taxonomy_contrastive_loss(
                z=z,
                y_species=ysp,
                y_genus=yge,
                y_family=yfa,
                species_weight=args.species_weight,
                genus_weight=args.genus_weight,
                family_weight=args.family_weight,
                species_temperature=args.species_temperature,
                genus_temperature=args.genus_temperature,
                family_temperature=args.family_temperature,
            )

            loss.backward()

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            optimizer.step()

            for k2, v in parts.items():
                running[k2].append(v)

        scheduler.step()

        train_summary = {
            k2: float(np.mean(v)) if len(v) > 0 else float("nan")
            for k2, v in running.items()
        }

        val_metrics = validation_knn_metrics(
            model=model,
            x_candidates=x_candidates,
            y_species=y_species,
            y_genus=y_genus,
            y_family=y_family,
            train_idx=train_idx,
            val_idx=val_idx,
            device=device,
            k=args.val_knn_k,
            batch_size=args.transform_batch_size,
        )

        # Species matters most, but genus/family should improve too.
        if val_metrics:
            score = (
                val_metrics.get(f"val_species_knn@{args.val_knn_k}", 0.0)
                + 0.50 * val_metrics.get(f"val_genus_knn@{args.val_knn_k}", 0.0)
                + 0.25 * val_metrics.get(f"val_family_knn@{args.val_knn_k}", 0.0)
            )
        else:
            # If no validation split exists, use negative training loss.
            score = -train_summary["loss_total"]

        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            **train_summary,
            **val_metrics,
            "selection_score": float(score),
        }

        history.append(row)

        print(json.dumps(row, indent=2))

        if score > best_score:
            best_score = float(score)
            best_epoch = epoch

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_dim": input_dim,
                    "hidden_dim": args.hidden_dim,
                    "output_dim": args.output_dim,
                    "dropout": args.dropout,
                    "backbone_name": args.backbone_name,
                    "embedding_type": args.embedding_type,
                    "species_classes": species_classes,
                    "genus_classes": genus_classes,
                    "family_classes": family_classes,
                    "species_map": species_map,
                    "genus_map": genus_map,
                    "family_map": family_map,
                    "args": vars(args),
                    "best_epoch": best_epoch,
                    "best_score": best_score,
                },
                ckpt_path,
            )

            print(f"Saved best checkpoint: {ckpt_path}")

    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)

    print(f"Best epoch: {best_epoch}")
    print(f"Best score: {best_score:.6f}")

    # Reload best checkpoint before saving transformed embeddings.
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model = TaxonomyProjectionHead(
        input_dim=ckpt["input_dim"],
        hidden_dim=ckpt["hidden_dim"],
        output_dim=ckpt["output_dim"],
        dropout=ckpt["dropout"],
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Transform the full training .pt file, not only filtered labelled rows.
    transformed_all = transform_embeddings(
        model,
        x_all,
        device=device,
        batch_size=args.transform_batch_size,
    )

    out_train_pt = output_dir / f"{train_pt.stem}_taxonomy.pt"

    transformed_data = dict(original_data)
    transformed_data["embeddings"] = transformed_all
    transformed_data["image_paths"] = image_paths
    transformed_data["source_embedding_file"] = str(train_pt)
    transformed_data["taxonomy_head_checkpoint"] = str(ckpt_path)
    transformed_data["backbone_name"] = args.backbone_name
    transformed_data["embedding_type"] = args.embedding_type

    torch.save(transformed_data, out_train_pt)

    print(f"Saved transformed training embeddings: {out_train_pt}")

    # Optionally transform test/OOD embedding files using the same learned head.
    for apply_path_str in args.apply_pt:
        apply_path = Path(apply_path_str)

        x_apply, paths_apply, apply_data = load_pt_embeddings(apply_path)

        z_apply = transform_embeddings(
            model,
            x_apply,
            device=device,
            batch_size=args.transform_batch_size,
        )

        out_apply_pt = output_dir / f"{apply_path.stem}_taxonomy.pt"

        out_data = dict(apply_data)
        out_data["embeddings"] = z_apply
        out_data["image_paths"] = paths_apply
        out_data["source_embedding_file"] = str(apply_path)
        out_data["taxonomy_head_checkpoint"] = str(ckpt_path)
        out_data["backbone_name"] = args.backbone_name
        out_data["embedding_type"] = args.embedding_type

        torch.save(out_data, out_apply_pt)

        print(f"Saved transformed embeddings: {out_apply_pt}")


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train taxonomy-aware metric head on frozen CLIP image embeddings."
    )

    parser.add_argument(
        "--train_pt",
        default="/home/reshma/Mollusc_AI/M0/embedding_final/clip_mollusc_public_embeddings.pt",
        help="Path to precomputed CLIP image embeddings for the labelled public mollusc images.",
    )

    parser.add_argument(
        "--metadata_csv",
        default="../Input_processing/Final_public.csv",
        help="CSV containing image_id, species, genus, and family labels.",
    )

    parser.add_argument(
        "--output_dir",
        default="results_final/clip_taxonomy_metric",
        help="Where to save checkpoint, logs, and transformed embeddings.",
    )

    parser.add_argument(
        "--backbone_name",
        default="clip_vit_b32",
        help=(
            "Name stored in checkpoint/output metadata. This script assumes "
            "the embeddings have already been extracted."
        ),
    )

    parser.add_argument(
        "--embedding_type",
        default=None,
        help=(
            "Output embedding_type metadata. If omitted, this becomes "
            "'<backbone_name>_taxonomy_projection'."
        ),
    )

    parser.add_argument(
        "--apply_pt",
        nargs="*",
        default=[],
        help="Optional extra .pt files to transform using the trained head, e.g. test/OOD.",
    )

    parser.add_argument("--image_col", default=None)
    parser.add_argument("--species_col", default=None)
    parser.add_argument("--genus_col", default=None)
    parser.add_argument("--family_col", default=None)

    parser.add_argument(
        "--match_mode",
        choices=["basename", "fullpath"],
        default="basename",
        help="How to match metadata rows to image_paths in the .pt file.",
    )

    parser.add_argument(
        "--keep_unknown_higher_taxa",
        action="store_true",
        help="Keep rows with Unknown genus/family. Usually not recommended.",
    )

    parser.add_argument(
        "--min_images_per_species",
        type=int,
        default=2,
        help="Minimum number of images per species required for training.",
    )

    parser.add_argument(
        "--expected_input_dim",
        type=int,
        default=512,
        help=(
            "Optional dimensionality check for the input embeddings. "
            "Use 512 for OpenAI CLIP ViT-B/32 or ViT-B/16 image features; "
            "use 768 for CLIP ViT-L/14-style features; use 1024 or higher "
            "for some OpenCLIP variants; set 0 to disable."
        ),
    )

    parser.add_argument("--output_dim", type=int, default=256)
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.10)

    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument("--species_weight", type=float, default=1.00)
    parser.add_argument("--genus_weight", type=float, default=0.50)
    parser.add_argument("--family_weight", type=float, default=0.25)

    parser.add_argument("--species_temperature", type=float, default=0.07)
    parser.add_argument("--genus_temperature", type=float, default=0.10)
    parser.add_argument("--family_temperature", type=float, default=0.15)

    parser.add_argument("--families_per_batch", type=int, default=8)
    parser.add_argument("--genera_per_family", type=int, default=2)
    parser.add_argument("--species_per_genus", type=int, default=2)
    parser.add_argument("--samples_per_species", type=int, default=2)

    parser.add_argument(
        "--steps_per_epoch",
        type=int,
        default=None,
        help="If not set, computed from dataset size and nominal batch size.",
    )

    parser.add_argument("--val_fraction", type=float, default=0.10)
    parser.add_argument("--val_knn_k", type=int, default=5)
    parser.add_argument("--transform_batch_size", type=int, default=4096)

    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # Defaults (override via CLI args):
    #   --train_pt      ../M0/embeddings/clip_public_56000_embeddings.pt
    #   --metadata_csv  ../Input_processing/Final_public.csv
    #   --output_dir    results/clip_taxonomy_metric
    #   --apply_pt      ../M0/embeddings_new/clip_test_embeddings.pt
    #                   ../M0/embeddings_new/clip_mollusc_ood_embeddings.pt
    train(args)