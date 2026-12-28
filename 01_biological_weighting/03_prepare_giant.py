#!/usr/bin/env python3

## Annotate Reactome genes with within-pathway GIANT connectivity

import argparse
import gzip
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd


def norm_entrez(x):
    if pd.isna(x) or str(x).strip() == "":
        return None
    s = str(x).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    return s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--membership",
        default="results/reactome_unique_membership.tsv"
    )
    ap.add_argument(
        "--hgnc",
        default="raw/hgnc/hgnc_complete_set.txt"
    )
    ap.add_argument(
        "--giant",
        default="raw/giant/cornea_top.gz"
    )
    ap.add_argument(
        "--out",
        default="results/reactome_within_pathway_giant.tsv"
    )
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    if not 0 <= args.threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")

    m = pd.read_csv(args.membership, sep="\t", dtype=str)

    required = {"pathway_id", "gene_id"}
    if not required.issubset(m.columns):
        raise ValueError(
            f"Membership missing {required - set(m.columns)}"
        )

    m = m.rename(columns={"gene_id": "ensembl_gene_id"})

    if m[["pathway_id", "ensembl_gene_id"]].isna().any().any():
        raise ValueError("Missing pathway or gene identifiers")

    if m.duplicated(["pathway_id", "ensembl_gene_id"]).any():
        raise ValueError("Duplicate gene-pathway pairs")

 
## Build HGNC Ensembl-to-Entrez reference

    h = pd.read_csv(
        args.hgnc, sep="\t", dtype=str, low_memory=False
    )

    required_h = {
        "ensembl_gene_id", "entrez_id",
        "hgnc_id", "status"
    }
    if not required_h.issubset(h.columns):
        raise ValueError(
            f"HGNC missing {required_h - set(h.columns)}"
        )

    h = h.loc[
        h["status"].eq("Approved"),
        list(required_h)
    ].copy()

    h = h.dropna(subset=["ensembl_gene_id"])

    h["ensembl_gene_id"] = (
        h["ensembl_gene_id"]
        .str.replace(r"\.\d+$", "", regex=True)
    )

    counts = (
        h.groupby("ensembl_gene_id")["hgnc_id"]
        .nunique()
    )
    ambiguous_ensembl = set(
        counts[counts > 1].index
    )

    h = (
        h.loc[
            ~h["ensembl_gene_id"].isin(ambiguous_ensembl)
        ]
        .drop_duplicates("ensembl_gene_id")
        .copy()
    )

    h["entrez_norm"] = h["entrez_id"].map(norm_entrez)

## Build one row per Reactome gene
    genes = m[["ensembl_gene_id"]].drop_duplicates()

    genes = genes.merge(
        h[["ensembl_gene_id", "entrez_norm"]],
        on="ensembl_gene_id",
        how="left",
        validate="one_to_one"
    )
## Add Entrez IDs to Reactome membership
    counts_entrez = (
        genes.dropna(subset=["entrez_norm"])
        .groupby("entrez_norm")["ensembl_gene_id"]
        .nunique()
    )
    ambiguous_entrez = set(
        counts_entrez[counts_entrez > 1].index
    )

    genes.loc[
        genes["entrez_norm"].isin(ambiguous_entrez),
        "entrez_norm"
    ] = None

    m = m.merge(
        genes,
        on="ensembl_gene_id",
        how="left",
        validate="many_to_one"
    )

##Index pathway membership

    pathway_nodes = {}
    node_paths = defaultdict(set)

    for pid, group in m.groupby("pathway_id"):
        nodes = set(group["entrez_norm"].dropna())
        pathway_nodes[pid] = nodes

        for node in nodes:
            node_paths[node].add(pid)

    edge_counts = defaultdict(int)
    weight_sums = defaultdict(float)
    network_nodes = set()

    with gzip.open(args.giant, "rt") as f:
        for line in f:
            parts = line.split()

            if len(parts) < 3:
                continue

            try:
                w = float(parts[2])
            except ValueError:
                continue

            if not np.isfinite(w) or w < args.threshold:
                continue

            a = norm_entrez(parts[0])
            b = norm_entrez(parts[1])

            if a is None or b is None or a == b:
                continue

            network_nodes.add(a)
            network_nodes.add(b)

            common = (
                node_paths.get(a, set())
                & node_paths.get(b, set())
            )

            for pid in common:
                for node in (a, b):
                    edge_counts[(pid, node)] += 1
                    weight_sums[(pid, node)] += w

##Calculate within-pathway connectivity

##Flag genes whose Entrez ID appears in at least one GIANT edge at or above the threshold.
    m["giant_node_present"] = (
        m["entrez_norm"].isin(network_nodes)
    )

##Degree: number of thresholded edges linking this gene to other genes in the same pathway (0 if no Entrez ID).
    m["within_pathway_degree"] = [
        edge_counts[(p, e)] if pd.notna(e) else 0
        for p, e in zip(m.pathway_id, m.entrez_norm)
    ]

##Weighted degree: sum of edge posteriors to other genes in the same pathway.
    m["within_pathway_weight_sum"] = [
        weight_sums[(p, e)] if pd.notna(e) else 0.0
        for p, e in zip(m.pathway_id, m.entrez_norm)
    ]

##Count each pathway's genes that are nodes in the thresholded network.
    pathway_network_counts = {
        p: len(nodes & network_nodes)
        for p, nodes in pathway_nodes.items()
    }

##Add that count to every gene row of the pathway.
    m["n_pathway_network_genes"] = (
        m["pathway_id"]
        .map(pathway_network_counts)
        .astype(int)
    )

##Maximum possible within-pathway partners for a gene, which is network genes in the pathway minus itself.
    denom = (
        m["n_pathway_network_genes"] - 1
    ).clip(lower=0)

##Fraction of possible partners the gene is connected to. NaN when the pathway has fewer than 2 network genes.
    m["within_pathway_degree_fraction"] = np.where(
        denom > 0,
        m["within_pathway_degree"]
        / denom.replace(0, np.nan),
        np.nan
    )

##Weighted connectivity (weight sum / possible partners)
    m["within_pathway_weighted_fraction"] = np.where(
        denom > 0,
        m["within_pathway_weight_sum"]
        / denom.replace(0, np.nan),
        np.nan
    )

##Average posterior of the gene's within-pathway edges. NaN if it has none
    m["within_pathway_mean_edge_posterior"] = np.where(
        m["within_pathway_degree"] > 0,
        m["within_pathway_weight_sum"]
        / m["within_pathway_degree"].replace(0, np.nan),
        np.nan
    )

##Label why a gene has or lacks a network score: No unique Entrez ID, absent from the thresholded network or mapped.
    m["network_mapping_status"] = np.select(
        [
            m["entrez_norm"].isna(),
            ~m["giant_node_present"]
        ],
        [
            "unmapped_or_ambiguous",
            "not_in_thresholded_network"
        ],
        default="mapped_in_network"
    )

##Sanity check: each gene-pathway pair must appear once.
    if m.duplicated(
        ["pathway_id", "ensembl_gene_id"]
    ).any():
        raise AssertionError("Duplicate output gene-pathway pairs")

 ##Weighted fractions must be in between 0 and 1
    scores = m["within_pathway_weighted_fraction"].dropna()

    if not scores.between(0, 1).all():
        raise ValueError("Network scores outside [0, 1]")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

##Sort and write the tsv
    m = m.sort_values(
        ["pathway_id", "ensembl_gene_id"]
    )

    m.to_csv(out, sep="\t", index=False)

if __name__ == "__main__":
    main()
