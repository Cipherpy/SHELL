import csv


def get_taxonomy(filepath):
    species = set()
    genus = set()
    family = set()
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sp = row.get("accepted_species_name", "").strip()
            ge = row.get("genus", "").strip()
            fa = row.get("family", "").strip()
            if sp:
                species.add(sp)
            if ge:
                genus.add(ge)
            if fa:
                family.add(fa)
    return species, genus, family


def write_overlap_csvs(label, pub_set, ood_set, col):
    in_both     = sorted(pub_set & ood_set)
    pub_only    = sorted(pub_set - ood_set)
    ood_only    = sorted(ood_set - pub_set)
    all_items   = sorted(pub_set | ood_set)

    fieldnames = [col, "in_public", "in_ood"]

    def save(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved: {path}")

    save(f"{label}_overlap_summary_ood.csv",
         [{col: x, "in_public": x in pub_set, "in_ood": x in ood_set} for x in all_items])
    save(f"{label}_overlap_in_both_ood.csv",
         [{col: x, "in_public": True, "in_ood": True} for x in in_both])
    save(f"{label}_overlap_public_only_ood.csv",
         [{col: x, "in_public": True, "in_ood": False} for x in pub_only])
    save(f"{label}_overlap_ood_only.csv",
         [{col: x, "in_public": False, "in_ood": True} for x in ood_only])

    print(f"\n[{label.upper()}]")
    print(f"  In public          : {len(pub_set)}")
    print(f"  In OOD             : {len(ood_set)}")
    print(f"  Present in both    : {len(in_both)}")
    print(f"  Public only        : {len(pub_only)}")
    print(f"  OOD only           : {len(ood_only)}")

    return in_both, pub_only, ood_only


public_species, public_genus, public_family = get_taxonomy("Final_public.csv")
ood_species,    ood_genus,    ood_family    = get_taxonomy("Final_ood.csv")

write_overlap_csvs("species", public_species, ood_species, "species")
write_overlap_csvs("genus",   public_genus,   ood_genus,   "genus")
write_overlap_csvs("family",  public_family,  ood_family,  "family")
