#!/usr/bin/env python3
##Integrate CZI corneal expression with within-pathway GIANT scores.

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()

##Per gene-pathway GIANT connectivity table
    ap.add_argument(
        "--network",
        type=Path,
        default=Path("results/reactome_within_pathway_giant.tsv"),
    )
##Per gene corneal expression table
    ap.add_argument(
        "--expression",
        type=Path,
        default=Path("results/cornea_gene_expression.tsv"),
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("results/reactome_czi_giant_weights.tsv"),
    )
##Combined_weight = 1 + alpha * expression_score + beta * network_score: every weight is between 1 and 2.
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=0.5)

    args = ap.parse_args()

    network = pd.read_csv(
        args.network,
        sep="\t",
        dtype={
            "pathway_id": str,
            "ensembl_gene_id": str,
        },
    )

    expr = pd.read_csv(
        args.expression,
        sep="\t",
        dtype={"ensembl_gene_id": str},
    )

    keys = ["pathway_id", "ensembl_gene_id"]

##Sanity check: Each gene must appear at most once per pathway
    if network.duplicated(keys).any():
        raise ValueError("Duplicate gene-pathway pairs")

##Merge CZI expression with GIANT annotations

##Expression columns to attach to every gene-pathway row.
    expression_columns = [
        "ensembl_gene_id",
        "cornea_expression_score",
        "expression_available",
        "epithelial_cell_balanced_detection",
        "keratocyte_balanced_detection",
        "fibroblast_balanced_detection",
    ]
##Merge: keep every gene-pathway row; genes absent from the expression table get NaN
    df = network.merge(
        expr[expression_columns],
        on="ensembl_gene_id",
        how="left",
        validate="many_to_one",
    )

##Process CZI expression scores

    df["expression_score"] = pd.to_numeric(
        df["cornea_expression_score"],
        errors="coerce",
    )

    raw_avail = (
        df["expression_available"]
        .astype("string")
        .str.lower()
        .eq("true")
        .fillna(False)
    )

##Sanity checks: a gene counts as having expression only if it is flagged and has a score.
    df["expression_score_available"] = (
        raw_avail & df["expression_score"].notna()
    )

##A gene flagged as available must have a score.
    if (
        raw_avail & df["expression_score"].isna()
    ).any():
        raise ValueError(
            "Expression marked available but score missing"
        )

##Present scores must be fractions in [0, 1].
    valid_expr = df["expression_score"].dropna()

    if not valid_expr.between(0, 1).all():
        raise ValueError("Expression scores outside [0, 1]")

##Process GIANT network scores

##Network score N: weighted within-pathway connectivity
    df["network_score"] = pd.to_numeric(
        df["within_pathway_weighted_fraction"],
        errors="coerce",
    )

##Number of the pathway's genes that are in the thresholded GIANT network.
    df["n_pathway_network_genes"] = pd.to_numeric(
        df["n_pathway_network_genes"],
        errors="raise",
    )

##Sanity checks: N can only be undefined when the pathway has fewer than 2 network genes
    missing = df["network_score"].isna()

    unexpected = (
        missing
        & df["n_pathway_network_genes"].ge(2)
    )

    if unexpected.any():
        raise ValueError(
            f"{unexpected.sum()} undefined network scores "
            "with >=2 network genes"
        )

 ##Present scores must be fractions in [0, 1].
    valid_network = df["network_score"].dropna()

    if not valid_network.between(0, 1).all():
        raise ValueError("Network scores outside [0, 1]")

##A gene has a network score only if it is in the network and N is defined.
    df["network_score_available"] = (
        df["network_mapping_status"].eq("mapped_in_network")
        & df["network_score"].notna()
    )

##Calculate combined gene-pathway weights

##Network bonus: N, or 0 if undefined.
    df["network_bonus_score"] = (
        df["network_score"].fillna(0.0)
    )

##Expression bonus: E if available, otherwise 0.
    df["expression_bonus_score"] = (
        df["expression_score"]
        .where(df["expression_score_available"], 0.0)
        .fillna(0.0)
    )

##Final weight: 1 for every gene, plus bonuses for corneal expression and network connectivity. Genes with no data keep a baseline weight of 1.
    df["combined_weight"] = (
        1.0
        + args.alpha * df["expression_bonus_score"]
        + args.beta * df["network_bonus_score"]
    )

##Sanity checks: weights must be finite and between 1 and 1 + alpha + beta.
    if not np.isfinite(
        df["combined_weight"].to_numpy()
    ).all():
        raise ValueError("Non-finite weights")

    if not df["combined_weight"].between(
        1.0,
        1.0 + args.alpha + args.beta,
    ).all():
        raise ValueError(
            "Weights outside expected bounds"
        )

##Save final weights
    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        args.output,
        sep="\t",
        index=False,

    )

if __name__ == "__main__":
    main()
