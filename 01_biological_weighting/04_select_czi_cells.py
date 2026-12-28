#!/usr/bin/env python3

##Select corneal cells from the CZI ocular surface atlas.

import argparse
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd


TISSUES = ["cornea","substantia propria of cornea","corneal epithelium","corneal endothelium"]

CELL_TYPES = ["epithelial cell","keratocyte","fibroblast"]


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--h5ad",
        default="raw/scrna/ocular_surface_all_cells.h5ad",
    )
    ap.add_argument(
        "--out",
        default="results/selected_local_h5ad_cells.parquet",
    )
    ap.add_argument(
        "--min-cells",
        type=int,
        default=20,
    )

    args = ap.parse_args()

##Read H5AD metadata

    adata = ad.read_h5ad(args.h5ad, backed="r")

    try:
        meta = adata.obs.copy()
        n_obs = adata.n_obs
    finally:
        adata.file.close()

    meta["matrix_row"] = np.arange(
        n_obs, dtype=np.int64
    )

##Select corneal cells from "normal" donors

    selected = meta.loc[
        meta["tissue"].astype(str).isin(TISSUES)
        & meta["cell_type"].astype(str).isin(CELL_TYPES)
        & meta["disease"].astype(str).str.lower().eq("normal")
    ].copy()

##Construct qualified donor IDs

    selected["donor_key"] = (
        selected["study"].astype(str)
        + "::"
        + selected["donor_id"].astype(str)
    )

##Donor-celltype QC

    group_sizes = (
        selected.groupby(
            ["donor_key", "cell_type"],
            observed=True,
        )
        .size()
        .reset_index(name="n_cells")
    )

    eligible = group_sizes.loc[
        group_sizes["n_cells"] >= args.min_cells,
        ["donor_key", "cell_type"],
    ]

    selected = selected.merge(
        eligible,
        on=["donor_key", "cell_type"],
        how="inner",
        validate="many_to_one",
    )

##Save selected metadata

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    selected.to_parquet(out, index=False)

if __name__ == "__main__":
    main()
