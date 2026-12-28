#!/usr/bin/env python3
##Generate a reference file for integrated weights per gene per pathway to be used in the association testing.

from pathlib import Path
import pandas as pd

weights_file = Path("results/reactome_czi_giant_weights.tsv")
membership_file = Path("results/reactome_unique_membership.tsv")

out = Path("results")

weights = pd.read_csv(
    weights_file,
    sep="\t",
    dtype={
        "pathway_id": str,
        "ensembl_gene_id": str
    }
)

reference = weights[
    [
        "pathway_id",
        "ensembl_gene_id",
        "combined_weight"
    ]
].copy()

# Add the pathway name from the Reactome membership table.
names = pd.read_csv(
    membership_file,
    sep="\t",
    usecols=["pathway_id", "pathway_name"],
    dtype=str
).drop_duplicates()


reference = reference.merge(
    names,
    on="pathway_id",
    how="left",
    validate="many_to_one"
)

if reference["pathway_name"].isna().any():
    raise ValueError("Reference pathways missing a pathway name")

reference.to_csv(
    out / "reference.tsv",
    sep="\t",
    index=False
)
