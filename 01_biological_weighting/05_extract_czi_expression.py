#!/usr/bin/env python3
##Calculate donor-balanced corneal gene detection from CZI scRNA-seq.

import argparse
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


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
    p.add_argument("--chunk-rows", type=int, default=2048)
    p.add_argument("--min-cells", type=int, default=20)
    p.add_argument("--min-donors", type=int, default=2)

    args = p.parse_args()

##Read the selected cell metadata from the previous step and the Reactome genes

    selected = pd.read_parquet(args.selected)

    membership = pd.read_csv(
        args.reactome, sep="\t", dtype=str
    )

    gene_col = next(
        (
            c for c in ("ensembl_gene_id", "gene_id")
            if c in membership.columns
        ),
        None,
    )
    reactome_genes = sorted(
        set(membership[gene_col].dropna())
    )

##Open H5AD and check cell alignment

    a = ad.read_h5ad(args.h5ad, backed="r")

    try:
        if a.raw is None:
            raise ValueError("H5AD has no raw matrix")

        if (
            selected.matrix_row.min() < 0
            or selected.matrix_row.max() >= a.n_obs
        ):
            raise ValueError("Selected row outside H5AD")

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

        recomputed = (
            local["study"].astype(str).to_numpy()
            + "::"
            + local["donor_id"].astype(str).to_numpy()
        )

        if not np.array_equal(
            recomputed,
            selected["donor_key"].astype(str).to_numpy(),
        ):
            raise ValueError("Donor key mismatch")

#Prepare donor-celltype groups

        group_sizes = selected.groupby(
            ["donor_key", "cell_type"],
            observed=True,
        ).size()

        if (group_sizes < args.min_cells).any():
            raise ValueError(
                "Groups below minimum cell count"
            )

        group_keys = sorted(group_sizes.index.tolist())

        group_index = {
            key: i for i, key in enumerate(group_keys)
        }

        selected["group_idx"] = [
            group_index[(str(d), str(c))]
            for d, c in zip(
                selected["donor_key"],
                selected["cell_type"],
            )
        ]

        n_cells = group_sizes.reindex(
            group_keys
        ).to_numpy(dtype=np.int64)

##Match Reactome genes to H5AD

        raw_ids = pd.Index(a.raw.var_names.astype(str))

        if not raw_ids.is_unique:
            raise ValueError("Duplicate raw gene IDs")

        id_to_col = {
            gene: j for j, gene in enumerate(raw_ids)
        }

        present = [
            gene for gene in reactome_genes
            if gene in id_to_col
        ]

        if not present:
            raise ValueError("No matching Reactome genes")

        gene_cols = np.array(
            [id_to_col[gene] for gene in present],
            dtype=np.int64,
        )

        n_groups = len(group_keys)
        n_genes = len(present)

        detected = np.zeros(
            (n_groups, n_genes),
            dtype=np.int32,
        )

##Count detected cells in chunks

        selected = selected.sort_values(
            "matrix_row"
        ).reset_index(drop=True)

        rows = selected["matrix_row"].to_numpy()
        grp = selected["group_idx"].to_numpy()

        processed = 0

        for start in range(0, len(rows), args.chunk_rows):
            end = min(start + args.chunk_rows, len(rows))

            r = rows[start:end]
            g = grp[start:end]

            block = a.raw.X[
                int(r[0]):int(r[-1]) + 1, :
            ]

            block = block[
                r - r[0], :
            ][:, gene_cols]

            if sparse.issparse(block):
                block = block.tocsr()

                block.data = (
                    block.data > 0
                ).astype(np.int8)

                block.eliminate_zeros()
                block = block.astype(np.int32)

                indicator = sparse.csr_matrix(
                    (
                        np.ones(len(g), dtype=np.int32),
                        (g, np.arange(len(g))),
                    ),
                    shape=(n_groups, len(g)),
                )

                detected += (indicator @ block).toarray()

            else:
                block = np.asarray(block)

                for group in np.unique(g):
                    detected[group] += np.count_nonzero(
                        block[g == group] > 0,
                        axis=0,
                    )

            processed += len(r)

            if (
                processed % (args.chunk_rows * 10)
                < args.chunk_rows
                or processed == len(rows)
            ):
                print(
                    f"Processed {processed:,}/{len(rows):,} cells",
                    flush=True,
                )

        if np.any(detected > n_cells[:, None]):
            raise AssertionError(
                "Detected cells exceed group sizes"
            )

##Calculate donor-balanced detection

        fractions = detected / n_cells[:, None]

        balanced = {}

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

        wide = pd.DataFrame(balanced,index=present)

        score = wide.max(axis=1)

        result = pd.DataFrame({
            "ensembl_gene_id": reactome_genes
        })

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
