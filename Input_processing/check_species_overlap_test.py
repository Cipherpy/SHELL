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


def write_overlap_csvs(label, pub_set, test_set, col):
    in_both     = sorted(pub_set & test_set)
    pub_only    = sorted(pub_set - test_set)
    test_only   = sorted(test_set - pub_set)
    all_items   = sorted(pub_set | test_set)

    fieldnames = [col, "in_public", "in_test"]

    def save(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved: {path}")

    save(f"{label}_overlap_summary.csv",
         [{col: x, "in_public": x in pub_set, "in_test": x in test_set} for x in all_items])
    save(f"{label}_overlap_in_both.csv",
         [{col: x, "in_public": True, "in_test": True} for x in in_both])
    save(f"{label}_overlap_public_only.csv",
         [{col: x, "in_public": True, "in_test": False} for x in pub_only])
    save(f"{label}_overlap_test_only.csv",
         [{col: x, "in_public": False, "in_test": True} for x in test_only])

    print(f"\n[{label.upper()}]")
    print(f"  In public          : {len(pub_set)}")
    print(f"  In test            : {len(test_set)}")
    print(f"  Present in both    : {len(in_both)}")
    print(f"  Public only        : {len(pub_only)}")
    print(f"  Test only          : {len(test_only)}")

    return in_both, pub_only, test_only


public_species, public_genus, public_family = get_taxonomy("Final_public.csv")
test_species,   test_genus,   test_family   = get_taxonomy("Final_test.csv")

write_overlap_csvs("species", public_species, test_species, "species")
write_overlap_csvs("genus",   public_genus,   test_genus,   "genus")
write_overlap_csvs("family",  public_family,  test_family,  "family")
