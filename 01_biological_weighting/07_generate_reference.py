#!/usr/bin/env python3
##Generate a reference file for integrated weights per gene per pathway to be used in the association testing.

from pathlib import Path
import pandas as pd

weights_file = Path("results/reactome_czi_giant_weights.tsv")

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

reference.to_csv(
    out / "reference.tsv",
    sep="\t",
    index=False
)
