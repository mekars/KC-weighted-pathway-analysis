#!/usr/bin/env python3

##Calculate donor-balanced corneal gene detection from CZI scRNA-seq.

import argparse
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


# Cell types must match CELL_TYPES in the previous step
CELL_TYPES = ("epithelial cell","keratocyte","fibroblast")


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--h5ad",
        default="raw/scrna/ocular_surface_all_cells.h5ad",
    )
    p.add_argument(
        "--selected",
        default="results/selected_local_h5ad_cells.parquet",
    )
    p.add_argument(
        "--reactome",
        default="results/reactome_unique_membership.tsv",
    )
    p.add_argument(
        "--out",
        default="results/cornea_gene_expression.tsv",
    )
## Number of cells read from disk per chunk
    p.add_argument("--chunk-rows", type=int, default=2048)
## Minimum cells per donor x cell type
    p.add_argument("--min-cells", type=int, default=20)
## Minimum number of donors required for each cell type.
    p.add_argument("--min-donors", type=int, default=2)

    args = p.parse_args()

##Read the selected cell metadata from the previous step and the Reactome genes

    selected = pd.read_parquet(args.selected)

    membership = pd.read_csv(
        args.reactome, sep="\t", dtype=str
    )

##Unique Reactome genes
    reactome_genes = sorted(
        set(membership["gene_id"].dropna())
    )

##Open H5AD and check cell alignment
    a = ad.read_h5ad(args.h5ad, backed="r")

    try:
 ##Detection is counted on a.raw
        if a.raw is None:
            raise ValueError("H5AD has no raw matrix")

##Matrix_row from the previous step must point to a valid row of the H5AD.
        if (
            selected.matrix_row.min() < 0
            or selected.matrix_row.max() >= a.n_obs
        ):
            raise ValueError("Selected row outside H5AD")

##Re-read metadata for the selected rows and confirm it matches the parquet
        rows = selected.matrix_row.to_numpy()
        local = a.obs.iloc[rows]

        for col in (
            "donor_id", "study", "cell_type",
            "tissue", "disease",
        ):
            if not np.array_equal(
                local[col].astype(str).to_numpy(),
                selected[col].astype(str).to_numpy(),
            ):
                raise ValueError(
                    f"Row alignment failed for {col}"
                )

##Prepare donor-celltype groups
        group_sizes = selected.groupby(
            ["donor_key", "cell_type"],
            observed=True,
        ).size()

        if (group_sizes < args.min_cells).any():
            raise ValueError(
                "Groups below minimum cell count"
            )

##Give each (donor_key, cell_type) group a fixed row number in sorted order.
        group_keys = sorted(group_sizes.index.tolist())

        group_index = {
            key: i for i, key in enumerate(group_keys)
        }

## Tag every cell with its group's row number.
        selected["group_idx"] = [
            group_index[(str(d), str(c))]
            for d, c in zip(
                selected["donor_key"],
                selected["cell_type"],
            )
        ]

##Cell count per group in the same order as group_keys.
        n_cells = group_sizes.reindex(
            group_keys
        ).to_numpy(dtype=np.int64)

##Match Reactome genes to H5AD

##Gene IDs of the raw matrix columns (Ensembl IDs in the CZI file).
        raw_ids = pd.Index(a.raw.var_names.astype(str))

        if not raw_ids.is_unique:
            raise ValueError("Duplicate raw gene IDs")

##Map each gene ID to its column number in the matrix.
        id_to_col = {
            gene: j for j, gene in enumerate(raw_ids)
        }

##Reactome genes measured in the cell expression dataset. Others get no expression score.
        present = [
            gene for gene in reactome_genes
            if gene in id_to_col
        ]

        if not present:
            raise ValueError("No matching Reactome genes")

##Matrix column positions of those genes.
        gene_cols = np.array(
            [id_to_col[gene] for gene in present],
            dtype=np.int64,
        )

        n_groups = len(group_keys)
        n_genes = len(present)

## detected[group, gene] =number of cells in the group with at least one count for that gene.
        detected = np.zeros(
            (n_groups, n_genes),
            dtype=np.int32,
        )

##Count detected cells in chunks
##Sort cells by file row so each chunk reads one contiguous slice from disk.
        selected = selected.sort_values(
            "matrix_row"
        ).reset_index(drop=True)

        rows = selected["matrix_row"].to_numpy()
        grp = selected["group_idx"].to_numpy()

        processed = 0

##Process the selected cells chunk_rows at a time.
        for start in range(0, len(rows), args.chunk_rows):
            end = min(start + args.chunk_rows, len(rows))

            # File rows (r) and group numbers (g) of the cells in this chunk.
            r = rows[start:end]
            g = grp[start:end]

##Read the contiguous row range spanning this chunk then keep only the selected cells and the Reactome gene columns.
            block = a.raw.X[
                int(r[0]):int(r[-1]) + 1, :
            ]

            block = block[
                r - r[0], :
            ][:, gene_cols]

##Sparse matrix
            if sparse.issparse(block):
                block = block.tocsr()

## Turn counts into 1/0 (detection) flags.
                block.data = (
                    block.data > 0
                ).astype(np.int8)

                block.eliminate_zeros()
                block = block.astype(np.int32)

##indicator[group, cell] = 1 if the cell belongs to the group. indicator @ block adds up the detection flags of each group's cells.
                indicator = sparse.csr_matrix(
                    (
                        np.ones(len(g), dtype=np.int32),
                        (g, np.arange(len(g))),
                    ),
                    shape=(n_groups, len(g)),
                )

                detected += (indicator @ block).toarray()

            else:
##Dense matrix: count detecting cells group by group.
                block = np.asarray(block)

                for group in np.unique(g):
                    detected[group] += np.count_nonzero(
                        block[g == group] > 0,
                        axis=0,
                    )

            processed += len(r)

##Print progress roughly every 10 chunks and at the end
            if (
                processed % (args.chunk_rows * 10)
                < args.chunk_rows
                or processed == len(rows)
            ):
                print(
                    f"Processed {processed:,}/{len(rows):,} cells",
                    flush=True,
                )

##Sanity check
        if np.any(detected > n_cells[:, None]):
            raise AssertionError(
                "Detected cells exceed group sizes"
            )

##Calculate donor-balanced detection

##Detection fraction: share of each group's cells in which each gene is detected.
        fractions = detected / n_cells[:, None]

        balanced = {}

##Per cell type: average the fractions over donors so every donor counts equally regardless of how many cells it contributed.
        for ct in CELL_TYPES:
            idx = np.array([
                i for i, (_, cell_type)
                in enumerate(group_keys)
                if cell_type == ct
            ])

            if len(idx) < args.min_donors:
                raise ValueError(
                    f"{ct}: only {len(idx)} donor groups"
                )

            balanced[ct] = fractions[idx].mean(axis=0)

##Calculate final corneal expression score

##One row per measured gene, one column per cell type.
        wide = pd.DataFrame(balanced,index=present)

##Corneal expression score = highest donor-balanced detection across the cell types.
        score = wide.max(axis=1)
##Output covers all Reactome genes; genes not in the atlas get NaN scores.
        result = pd.DataFrame({
            "ensembl_gene_id": reactome_genes
        })

##Per-cell-type columns
        for ct in CELL_TYPES:
            col = ct.replace(" ", "_") + "_balanced_detection"

            result[col] = result["ensembl_gene_id"].map(
                wide[ct]
            )

        result["cornea_expression_score"] = (
            result["ensembl_gene_id"].map(score)
        )

        result["expression_available"] = (
            result["ensembl_gene_id"].isin(present)
        )

##Save the final expression table

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)

        result.to_csv(out, sep="\t", index=False)
        
    finally:
        a.file.close()


if __name__ == "__main__":
    main()
