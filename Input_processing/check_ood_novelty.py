"""
Check which OOD images are novel at species, genus, and family level
relative to the public (training) set.

Novelty definitions:
    species_novel — accepted_species_name not seen in Final_public.csv
    genus_novel   — genus not seen in Final_public.csv
    family_novel  — family not seen in Final_public.csv

A 4th column summarises the finest level of novelty:
    novelty_level — "species" | "genus" | "family" | "known"

Output:
    Final_ood_novelty.csv  (same folder as input CSVs)

Usage:
    python check_ood_novelty.py
    python check_ood_novelty.py --public Final_public.csv --ood Final_ood.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(
        description="Annotate OOD images with species/genus/family novelty flags"
    )
    p.add_argument("--public",
                   default="Final_public.csv",
                   help="Path to public training metadata CSV")
    p.add_argument("--ood",
                   default="Final_ood.csv",
                   help="Path to OOD metadata CSV")
    p.add_argument("--output",
                   default="Final_ood_novelty.csv",
                   help="Output CSV path")
    args = p.parse_args()

    pub_csv = Path(args.public)
    ood_csv = Path(args.ood)
    out_csv = Path(args.output)

    pub = pd.read_csv(pub_csv)
    ood = pd.read_csv(ood_csv)

    # Build known sets from public set
    known_species = set(pub["accepted_species_name"].dropna().str.strip().unique())
    known_genera  = set(pub["genus"].dropna().str.strip().unique())
    known_families = set(pub["family"].dropna().str.strip().unique())

    print(f"Public set — known species : {len(known_species):,}")
    print(f"Public set — known genera  : {len(known_genera):,}")
    print(f"Public set — known families: {len(known_families):,}")
    print(f"OOD images                 : {len(ood):,}")
    print()

    result = ood.copy()

    result["species_novel"] = ~result["accepted_species_name"].str.strip().isin(known_species)
    result["genus_novel"]   = ~result["genus"].str.strip().isin(known_genera)
    result["family_novel"]  = ~result["family"].str.strip().isin(known_families)

    # Finest level of novelty
    def novelty_level(row) -> str:
        if row["family_novel"]:
            return "family"
        if row["genus_novel"]:
            return "genus"
        if row["species_novel"]:
            return "species"
        return "known"

    result["novelty_level"] = result.apply(novelty_level, axis=1)

    # Summary
    print("=== Novelty summary ===")
    print(f"  species_novel : {result['species_novel'].sum():,} / {len(result):,}")
    print(f"  genus_novel   : {result['genus_novel'].sum():,} / {len(result):,}")
    print(f"  family_novel  : {result['family_novel'].sum():,} / {len(result):,}")
    print()
    print("=== Novelty level breakdown ===")
    print(result["novelty_level"].value_counts().to_string())
    print()

    # Per-species breakdown
    sp_summary = (
        result.groupby("accepted_species_name", observed=True)
        .agg(
            images=("image_id", "count"),
            genus=("genus", "first"),
            family=("family", "first"),
            species_novel=("species_novel", "first"),
            genus_novel=("genus_novel", "first"),
            family_novel=("family_novel", "first"),
            novelty_level=("novelty_level", "first"),
        )
        .reset_index()
        .sort_values("novelty_level")
    )
    print("=== Per-species novelty ===")
    print(sp_summary[["accepted_species_name", "genus", "family",
                       "species_novel", "genus_novel", "family_novel",
                       "novelty_level", "images"]].to_string(index=False))
    print()

    result.to_csv(out_csv, index=False)
    print(f"Saved → {out_csv}  ({len(result):,} rows)")

    # Also save per-species summary
    sp_out = out_csv.parent / (out_csv.stem + "_per_species.csv")
    sp_summary.to_csv(sp_out, index=False)
    print(f"Saved → {sp_out}  ({len(sp_summary):,} species)")


if __name__ == "__main__":
    main()
