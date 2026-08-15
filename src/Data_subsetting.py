import pandas as pd

def load_and_preprocess_subspecies_data(
    damage_path="tp-damage.tsv",
    lca_path="tp-lca.summary.tsv.gz",
    metadata_path="metadata.tsv"
):
    """
    Loads tp-damage, tp-lca-summary, and metadata files, merges them,
    and returns a DataFrame containing only subspecies-level taxa.
    """
    damage_data = pd.read_csv(damage_path, sep="\t", low_memory=False)
    lca_data = pd.read_csv(lca_path, sep="\t", low_memory=False)
    metadata = pd.read_csv(metadata_path, sep="\t", low_memory=False)

    required_damage = ["label", "taxid", "A", "Zfit", "sigmaD", "c", "q", "phi",
                       "nreads", "nalign", "mean_rlen", "var_rlen", "mean_gc", "var_gc"]
    missing_damage = [c for c in required_damage if c not in damage_data.columns]
    if missing_damage:
        raise ValueError(f"Missing required columns in {damage_path}: {missing_damage}")

    # Ensure keys match types
    damage_data["taxid"] = damage_data["taxid"].astype(str)
    lca_data["taxid"] = lca_data["taxid"].astype(str)
    damage_data["label"] = damage_data["label"].astype(str)
    lca_data["label"] = lca_data["label"].astype(str)
    metadata["label"] = metadata["label"].astype(str)

    # Merge
    merged = damage_data.merge(lca_data, on=["label", "taxid"], how="left", validate="many_to_one")
    merged = merged.merge(metadata, on="label", how="left", validate="many_to_one")

    # Filter subspecies
    subspecies_data = merged[merged["rank"].str.lower() == "subspecies"].copy()
    return subspecies_data

if __name__ == "__main__":
    subspecies_df = load_and_preprocess_subspecies_data()
    print("Loaded subspecies dataset shape:", subspecies_df.shape)
    subspecies_df.head(20).to_csv("subspecies_data_head.csv", index=False)
